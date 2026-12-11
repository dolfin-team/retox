//! Clock-free materialization plus a per-request clock overlay.
//!
//! [`ClockFree::new`] splits the rules in two:
//! - **O**, the overlay rules: the clock-dependent rules
//!   ([`clock_dependent_with`], schema- and hierarchy-aware) closed under
//!   "reads what O writes", a whole rule at a time ([`clock_overlay_with`]);
//! - the rest, materialized **once** into the shared base. Its entailed set
//!   does not depend on `now`: no rule of it reads `time:currentTime` or a key
//!   O writes.
//!
//! **O never depends on `now`.** `new` decides it by a monotone fixpoint over
//! clock-free materializations only:
//! 1. T₀ = O of the stated schema (base ∪ asserted, entailed empty), no
//!    hierarchy. Every rule reading `time:currentTime` is in T₀ (syntactic).
//! 2. Materialize without T; recompute the schema over base ∪ asserted ∪ that
//!    clock-free entailed set, and O over it with the hierarchy of that run,
//!    seeded with T (union: plain recomputation is antitone and could
//!    oscillate). Repeat until O = T.
//!
//! No materialize in the loop runs a rule that reads the clock, so the schema
//! and hierarchy it reads, hence O, are the same at every clock: a split and
//! its cache key need no `now`. Exact: O writes no schema, hierarchy or
//! identity key (refusal below), so base ∪ asserted ∪ E(rules − O) has the
//! schema of a full run at every `now`. The union can over-approximate (a rule
//! stays in O after a later step no longer reaches it): results stay exact,
//! the per-request layer just runs more rules than the minimum.
//!
//! [`ClockFree::at`] / [`ClockSplit::at`] build an [`Overlay`] for one pinned
//! `now`: a second `ReasoningDataset` whose base is a read-only seeding view
//! of the shared base ([`Stored`]), whose only rules are O, and whose clock is
//! pinned. It runs its own Rete and its own strata from 1 over base + overlay,
//! so a tainted rule's clock-free firings (`rdfs2-domain` over base facts) are
//! derived there at every `now`. Reads see base + overlay; the base is never
//! mutated (`&` only, no interior state of the base is written: the layer
//! owns its own Rete, `Now` and indices), so overlays at different `now`
//! share it across threads.
//!
//! **Validity.** [`ClockFree::into_parts`] hands out the base and its
//! [`ClockSplit`]. `ClockSplit::at` is exact only over:
//! - the base it was split from, or
//! - that base after A-box edits applied with `assert_base_triple` /
//!   `retract_base_triple` that returned `Maintained::Incremental`, for quads
//!   outside every `forces_recompute` class (`retract.rs`: T-box, hierarchy,
//!   identity and list-axiom quads). `Incremental` alone is not enough: an
//!   `rdfs:domain` edit can return it and still change O.
//!
//! `NeedsMaterialize`, `reset()`, `materialize()` of the base, a rule change
//! or a T-box edit invalidate the split: rebuild with `ClockFree::new` on the
//! full rule set. Nothing enforces this.
//!
//! **Seeding.** The layer is seeded from the default graph + the base's
//! entailed set + its own copy of the asserted facts, never from named graphs:
//! splash-reasoning writes its named copies and its mirror graph after
//! materialize (`from_quads_at`, ba6f7e2b), so the full path's rules never see
//! them, and seeding them would seed each triple twice. Every read the
//! layer's `materialize` makes of [`Stored`]:
//! 1. `run_chaining_scoped` seeds from `quads_matching(None, None, None, None)`:
//!    default graph + base entailed, kept only when O's Rete rules can read
//!    them, plus the T-box (`SeedFilter`, below).
//! 2. `default_base_has` (`Some(DefaultGraph)`): base stated + base entailed,
//!    so base and layer entailed sets stay disjoint.
//! 3. `quads_matching_core` → `inverse_expand` → `lookup` →
//!    `quads_matching_sources` Source 1, with the pattern's own graph (through
//!    `BackwardOracle` in `solved_heads`, and the index expanders): a named
//!    graph answers empty.
//! 4. `contains_sources` → `contains`, through `quads_matching`: as 1-3.
//! 5. `contains_any_graph` → `stored_quads` → `stored_matching`: **every**
//!    graph, unfiltered. These are proof leaves, not seeds: `explain` finds a
//!    witness in a named file graph or a minted asserted graph as a full run
//!    does.
//!
//! Limit: a fact that is only in a named graph at split time is seen by the
//! base's materialize (it seeds every graph) but not by O. Exact for
//! splash-reasoning's layout (named graphs are copies or the mirror); a
//! caller with named-only data must seed it explicitly.
//!
//! **Mirror.** With `mirror = Some(g)`, the layer's inferred triples (no
//! reports), in every `owl:inverseOf` form, are also read in `g`, as a full
//! store's persisted mirror reads back. Overlay reads: default graph = the
//! layer; a named graph = the base's (the mirror gains the layer's set);
//! wildcard = layer ∪ base's named graphs ∪ mirror, deduplicated, so a quad
//! is never returned twice. spareval 0.2.6 (`eval.rs`
//! `internal_quads_for_pattern`, default `QueryDatasetSpecification`) asks
//! the dataset for `Some(DefaultGraph)` on a plain BGP, `None` for
//! `GRAPH ?g` (default-graph quads then dropped on its side, and
//! `internal_named_graphs` uses the same call) and `Some(g)` for `GRAPH <g>`.
//!
//! **No stratum cut.** O is closed under readers and whole rules, so the base
//! holds no fact an O rule derives unless a clock-free rule derives it too, and
//! no base rule reads an O fact. Nothing in the base needs retracting: the
//! layer stratifies O alone and evaluates from stratum 1 (stage 3a's
//! `run_strata` / `eval_strata` as is). A fact derived both ways stays in the
//! base; the layer's dedup against its base drops the copy, so base and layer
//! entailed sets are disjoint.
//!
//! **Layered, not copied.** Measured before this module:
//! - 2c (commit c8667643, `dstore_delta_measure_clone_vs_build`): a quad-store
//!   copy is a lower bound at ~1/46 of a build (27 615 quads: build 3.0 s,
//!   copy 65 ms), but a reasoning store was not cloneable then.
//! - 1771a (commit 1c39ba14): `clone_onto` (Rete memories included) is only
//!   2.4-2.5x faster than a build (74 381 quads: build 10.8 s, fork 4.48 s),
//!   same RSS. Rete memories dominate. Not clearly cheaper: layer.
//!
//! **Per-request cost.** The layer does not redo the base's store-wide work:
//! - Rete seeding is filtered (`SeedFilter`, a core type): a stated quad is
//!   seeded only when its key `feeds` a read key of O's Rete rules, closed
//!   under sub-class, sub-property and inverse rewriting; the T-box always.
//!   rdfs9 / rdfs7 seeds still come from the kept quads.
//! - The indices (class, property, sameAs, inverse, reports) are cloned from
//!   the base passed to `at`, not rebuilt over the store (exact: O writes no
//!   schema or identity key). Memory: about 3x the index size, T-box sized.
//! - Derived quads the base holds are dropped by lookup (`default_base_has`),
//!   since the layer's `base_set` holds only the seeded subset.
//! - [`Stored`] answers fully bound patterns by hash lookup: the `notIncludes`
//!   solve made 9 908 of them per request, each a scan of the 16 003 base
//!   entailed quads (158 M quads scanned).
//!
//! Measured here (`tests/clock_overlay.rs`, `at_cost_big_ontology`, dev
//! profile; `big_ontology()` is a splash-web fixture, so a synthetic one: a
//! 1500-class tree, 4000 typed persons, RDFS presets, Oxigraph base, 59 403
//! quads, ~23 000 inferred; `at(T)` median of 3):
//! - O without a stratum rule (3 rules): full pinned materialize 1.25 s,
//!   `ClockFree::new` 1.17 s, `at(T)` 0.42 s: ratio 0.34 (0.75 s, ratio 0.62,
//!   before the filter). Left in `at`: rdfs9 / rdfs7 / scm seeding ~180 ms
//!   (`hierarchy_of` recomputes the T-box closure per round), O's own
//!   fixpoint ~117 ms, the filtered base pass ~30 ms, seeding ~26 ms.
//! - O with the `notIncludes` rule (4 rules): full 12.4 s, `new` 1.25 s,
//!   `at(T)` 4.05 s: ratio 0.33 (12.2 s, ratio 1.02, before). The rule's own
//!   backward solving (~3.6 s) is the rest: it is clock-dependent, so it runs
//!   per request either way.
//!
//! Verdict: `at(T)` is about a third of a full build on both cases, so the
//! "under half" target holds; "cheap" it is not. On the plain case what is
//! left is the T-box closure per seeding round and O's own work; with a
//! stratum rule, that rule's solving.
//!
//! Limits (besides those of `rules/clock.rs`, all kept):
//! - Refused ([`ClockFreeError::Unsplittable`], dataset handed back
//!   materialized with every rule at its clock): O writes `Key::Any`
//!   (variable predicate / class head), a schema key (hierarchy, domain /
//!   range, OWL restriction vocabulary) or an identity key (`sameAs`,
//!   `inverseOf`, `equivalentProperty`): their values would change indices,
//!   schema or canonical forms with `now`. Also refused: O holds a generated
//!   OWL list rule (regenerated at every materialize, not removable by name).
//! - An [`Overlay`] is read-only: no `add_quad` / `remove_quad`.
//! - `new` materializes once, plus once per taint growth step; a refusal after
//!   a growth step costs one more (the full rule set).
//! - ponytail: one full pass over the base per request (the `Stored` scan, which
//!   clones each base entailed quad, plus the memoised keep test), and
//!   `hierarchy_of` recomputes the T-box closure each seeding round. Upgrades:
//!   pull per fed predicate through a predicate index on the base entailed
//!   set; in a layer, seed rdfs9 / rdfs7 from the inherited indices. Partial
//!   patterns on `Stored` still scan the base entailed set (2 per request in
//!   the `notIncludes` case: not worth an index yet).
//! - `max_derived` caps base + layer, as a full run (`ClockSplit::at`).

use std::collections::BTreeSet;

use oxrdf::{GraphName, GraphNameRef, NamedNode, NamedNodeRef, NamedOrBlankNodeRef, Quad, QuadRef, TermRef, Triple};

use crate::{
  EngineStats, Proof, Rule,
  engine::forward_chain::EngineError,
  model::dataset::{Dataset, matches_pattern},
  rules::{
    clock::{ClockDeps, clock_dependent_with, clock_overlay_with},
    stratify::{Key, is_identity_key, is_schema_key, rule_reads},
  },
};

use super::{Inconsistency, ReasoningDataset, ReasoningError, inconsistency::inconsistencies_of, query::dedup_quads};

/// Read-only seeding view of a clock-free base, the overlay layer's base:
/// default graph + base entailed set (always default graph). Never the named
/// copies nor the mirror graph: splash-reasoning writes them after
/// materialize (`from_quads_at`, ba6f7e2b), so seeding them would seed each
/// triple twice. Asserted facts (minted graphs) are not here either: the
/// layer holds its own copies (`copy_run_settings_to`) and seeds them itself,
/// as a full materialize seeds `asserted_facts`. No index expansion: the layer
/// inherits the base's indices (`SeedFilter`, cloned per request) and indexes
/// only its own entailed facts. Reads here stay unfiltered: the layer's Rete
/// seeding is filtered, its backward / `notIncludes` solving and explain read
/// through this.
pub(crate) struct Stored<'a, D: Dataset>(&'a ReasoningDataset<D>);

impl<D: Dataset> Dataset for Stored<'_, D> {
  type Error = D::Error;

  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    if !matches!(graph_name, None | Some(GraphNameRef::DefaultGraph)) {
      return Box::new(std::iter::empty());
    }
    let base = self.0.base.quads_matching(subject, predicate, object, Some(GraphNameRef::DefaultGraph));
    // Fully bound (`default_base_has`, oracle probes): one hash lookup, the
    // entailed set being default-graph quads only.
    if let (Some(s), Some(p), Some(o)) = (subject, predicate, object) {
      let q = Quad::new(s.into_owned(), p.into_owned(), o.into_owned(), GraphName::DefaultGraph);
      return Box::new(base.chain(self.0.entailed.contains(&q).then_some(Ok(q))));
    }
    let (s, p, o) =
      (subject.map(|x| x.into_owned()), predicate.map(|x| x.into_owned()), object.map(|x| x.into_owned()));
    let entailed = self.0.entailed.iter().filter(move |q| {
      matches_pattern(
        q,
        s.as_ref().map(|x| x.as_ref()),
        p.as_ref().map(|x| x.as_ref()),
        o.as_ref().map(|x| x.as_ref()),
        None,
      )
    });
    Box::new(base.chain(entailed.cloned().map(Ok)))
  }

  /// Stated default-graph quads (`base.base`, not the base's asserted facts,
  /// which `Stored` leaves out) or base entailed, by lookup.
  fn contains(&self, quad: QuadRef) -> Result<bool, Self::Error> {
    Ok(
      (quad.graph_name.is_default_graph() && self.0.entailed.contains(&quad.into_owned()))
        || self.0.base.contains(quad)?,
    )
  }

  /// Proof leaves in any graph (named files, minted asserted graphs): what
  /// `explain` of a full materialize finds. The base's entailed facts are
  /// never leaves: the base rules rebuild them.
  fn stored_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    self.0.base.stored_matching(subject, predicate, object)
  }
}

/// O and its analysis, detached from the base it was split from: cheap to
/// clone, `Send + Sync`, valid over that base under the rule of the module
/// doc (**Validity**). Call [`at`](Self::at) per request.
#[derive(Clone, Default)]
pub struct ClockSplit {
  /// O, as loaded (not canonical).
  overlay_rules: Vec<Rule>,
  /// The clock-dependent rules proper (proof flags).
  clock: ClockDeps,
  /// O: names and the keys they write.
  overlay: ClockDeps,
  /// Read keys of O's Rete rules, schema instantiated: what the layer seeds.
  seed_reads: Vec<Key>,
}

const _: fn() = || {
  fn assert_send_sync<T: Send + Sync>() {}
  assert_send_sync::<ClockSplit>();
};

impl ClockSplit {
  /// No clock rule: every overlay shares the base, nothing is built.
  pub fn is_empty(&self) -> bool {
    self.overlay_rules.is_empty()
  }

  /// The clock-dependent rules proper (a subset of the overlay rules).
  pub fn clock_deps(&self) -> &ClockDeps {
    &self.clock
  }

  /// Names of the rules every overlay runs (O).
  pub fn overlay_rule_names(&self) -> &BTreeSet<String> {
    &self.overlay.names
  }

  /// The overlay at `now` over `base` (the base split from, see **Validity**):
  /// O run over the base with the clock pinned. Never reads the wall clock,
  /// never mutates `base`. `mirror`: the graph the caller persists the base's
  /// inferred triples to; the layer's inferred triples are shown there too.
  /// Fails as a full materialize would when base + layer pass `max_derived`.
  pub fn at<'a, D: Dataset>(
    &'a self,
    base: &'a ReasoningDataset<D>,
    now: oxsdatatypes::DateTime,
    mirror: Option<NamedNode>,
  ) -> Result<Overlay<'a, D>, ReasoningError<D::Error>> {
    debug_assert!(self.overlay_rules.iter().all(|r| base.rule(&r.name).is_none()), "base is not the one split from");
    debug_assert!(base.is_materialized(), "a split base is materialized");
    if self.is_empty() {
      return Ok(Overlay { base, split: self, layer: None, mirror });
    }
    let mut layer = ReasoningDataset::new(Stored(base))?;
    base.copy_run_settings_to(&mut layer);
    layer.add_rules(self.overlay_rules.iter().cloned())?;
    layer.pin_clock(Some(now));
    layer.set_seed_filter(self.seed_reads.clone(), base);
    layer.materialize()?;
    // Base and layer entailed sets are disjoint: their sum is a full run's.
    if base.entailed_count() + layer.entailed_count() > base.max_derived {
      return Err(EngineError::TooManyFacts { limit: base.max_derived }.into());
    }
    Ok(Overlay { base, split: self, layer: Some(layer), mirror })
  }
}

/// A materialization with the clock-dependent rules split off (module doc):
/// the base and its [`ClockSplit`], owned together.
/// `Send + Sync` when `D` is: share it (`Arc`) and call [`at`](Self::at) per
/// request, or take it apart with [`into_parts`](Self::into_parts).
pub struct ClockFree<D: Dataset> {
  /// `Current`, rules minus O.
  base: ReasoningDataset<D>,
  split: ClockSplit,
}

/// Why [`ClockFree::new`] failed.
pub enum ClockFreeError<D: Dataset> {
  Reasoning(ReasoningError<D::Error>),
  /// The split is refused (module doc); the dataset comes back materialized
  /// with all its rules at its clock (pin or wall clock), so the caller can
  /// keep its uncached path with no extra build.
  Unsplittable {
    dataset: Box<ReasoningDataset<D>>,
    reason: String,
  },
}

impl<D: Dataset> std::fmt::Debug for ClockFreeError<D> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Reasoning(e) => write!(f, "Reasoning({e:?})"),
      Self::Unsplittable { reason, .. } => write!(f, "Unsplittable({reason})"),
    }
  }
}

/// One taint analysis step over `ds` (whose rules lack `removed`): the
/// clock-dependent rules proper, and O = (clock ∪ `overlay`) closed under
/// readers. Hierarchy only once `ds` holds a clock-free materialization.
fn taint_step<D: Dataset>(
  ds: &ReasoningDataset<D>,
  removed: &[Rule],
  overlay: &ClockDeps,
  materialized: bool,
) -> Result<(ClockDeps, ClockDeps), ReasoningError<D::Error>> {
  let schema = ds.analysis_schema()?;
  let hierarchy = materialized.then_some((&ds.class_index, &ds.property_index));
  let canon: Vec<Rule> = ds.rules().chain(removed).map(|r| ds.inverse_index.canonicalize_rule(r)).collect();
  let clock = clock_dependent_with(&canon, Some(&schema), hierarchy);
  let mut seed = clock.clone();
  seed.names.extend(overlay.names.iter().cloned());
  let next = clock_overlay_with(&canon, Some(&schema), hierarchy, &seed);
  Ok((clock, next))
}

/// Why O cannot be split off, if it cannot: it writes `Key::Any`, a schema or
/// an identity key, or holds a generated OWL list rule.
fn refusal<D: Dataset>(overlay: &ClockDeps, ds: &ReasoningDataset<D>) -> Option<String> {
  let bad_key = overlay.keys.iter().find(|k| **k == Key::Any || is_schema_key(k) || is_identity_key(k));
  let list_rule = ds.owl_lists.as_ref().and_then(|l| l.names().iter().find(|n| overlay.names.contains(*n)));
  match (bad_key, list_rule) {
    (Some(k), _) => Some(format!("a clock-dependent rule writes {k:?}")),
    (None, Some(n)) => Some(format!("clock-dependent generated OWL list rule {n}")),
    (None, None) => None,
  }
}

/// Put `removed` back, materialize with every rule, hand the dataset back.
fn refuse<D: Dataset>(mut ds: ReasoningDataset<D>, removed: Vec<Rule>, reason: String) -> ClockFreeError<D> {
  if let Err(e) = ds.add_rules(removed).and_then(|()| ds.materialize()) {
    return ClockFreeError::Reasoning(e);
  }
  ClockFreeError::Unsplittable { dataset: Box::new(ds), reason }
}

impl<D: Dataset> ClockFree<D> {
  /// Split O off `ds` and materialize the rest (module doc: the taint
  /// fixpoint). Never reads `now`: the split is the same at every clock.
  pub fn new(mut ds: ReasoningDataset<D>) -> Result<Self, ClockFreeError<D>> {
    use ClockFreeError::Reasoning;
    let engine = |e: EngineError| Reasoning(e.into());
    // `reset` leaves `state` alone: mark stale so a caller's `Current`
    // dataset is materialized again, and track our own materialize.
    ds.reset().map_err(Reasoning)?;
    ds.mark_stale();
    let mut materialized = false;
    let mut removed: Vec<Rule> = Vec::new();
    let mut overlay = ClockDeps::default();
    let clock = loop {
      let (clock, next) = taint_step(&ds, &removed, &overlay, materialized).map_err(Reasoning)?;
      if next.names.is_empty() {
        ds.materialize().map_err(Reasoning)?;
        return Ok(Self { base: ds, split: ClockSplit::default() });
      }
      debug_assert!(overlay.names.is_subset(&next.names), "the taint only grows");
      if let Some(reason) = refusal(&next, &ds) {
        return Err(refuse(ds, removed, reason));
      }
      if materialized && next.names == overlay.names {
        break clock;
      }
      let new_names: Vec<String> = next.names.difference(&overlay.names).cloned().collect();
      removed.extend(new_names.iter().filter_map(|n| ds.rule(n).cloned()));
      ds.engine.remove_rules(&new_names).map_err(engine)?;
      ds.strata_rules.retain(|r| !new_names.contains(&r.name));
      ds.mark_stale();
      overlay = next;
      // No rule left reads the clock: this entailed set is now-independent.
      ds.materialize().map_err(Reasoning)?;
      materialized = true;
    };
    debug_assert!(ds.rules().all(|r| !r.uses_clock()));
    debug_assert_eq!(removed.len(), overlay.names.len());
    // The schema O was split with: O writes none, so it is the layer's too.
    let schema = ds.analysis_schema().map_err(Reasoning)?;
    let seed_reads = removed
      .iter()
      .filter(|r| !r.needs_strata())
      .flat_map(|r| rule_reads(&ds.inverse_index.canonicalize_rule(r), &schema))
      .collect();
    Ok(Self { base: ds, split: ClockSplit { overlay_rules: removed, clock, overlay, seed_reads } })
  }

  /// The base and its split, apart: edit the base under **Validity** (module
  /// doc) and call [`ClockSplit::at`] on it.
  pub fn into_parts(self) -> (ReasoningDataset<D>, ClockSplit) {
    (self.base, self.split)
  }

  /// The clock-free materialization.
  pub fn base(&self) -> &ReasoningDataset<D> {
    &self.base
  }

  pub fn split(&self) -> &ClockSplit {
    &self.split
  }

  /// The clock-dependent rules proper (a subset of the overlay rules).
  pub fn clock_deps(&self) -> &ClockDeps {
    self.split.clock_deps()
  }

  /// Names of the rules every overlay runs (O).
  pub fn overlay_rule_names(&self) -> &BTreeSet<String> {
    self.split.overlay_rule_names()
  }

  /// [`ClockSplit::at`] over the owned base, no mirror graph.
  pub fn at(&self, now: oxsdatatypes::DateTime) -> Result<Overlay<'_, D>, ReasoningError<D::Error>> {
    self.split.at(&self.base, now, None)
  }
}

/// A clock split at one `now`: the read and query surface of a materialized
/// `ReasoningDataset`. ponytail: no `why_not` / `add_quad` / `remove_quad`;
/// add them when a caller needs them (`why_not` needs the same extra-rules
/// plumbing as [`explain`](Self::explain)).
pub struct Overlay<'a, D: Dataset> {
  base: &'a ReasoningDataset<D>,
  split: &'a ClockSplit,
  /// `None`: no clock rules, reads go to the base.
  layer: Option<ReasoningDataset<Stored<'a, D>>>,
  /// Graph the layer's inferred triples are also shown in (module doc: mirror).
  mirror: Option<NamedNode>,
}

impl<D: Dataset> Overlay<'_, D> {
  /// Derived quads, base and overlay (disjoint), without inconsistency reports.
  pub fn inferred_triples(&self) -> Vec<&Quad> {
    let mut out = self.base.inferred_triples();
    out.extend(self.layer.iter().flat_map(|l| l.inferred_triples()));
    out
  }

  pub fn entailed_count(&self) -> usize {
    self.base.entailed_count() + self.layer.as_ref().map_or(0, |l| l.entailed_count())
  }

  /// Every quad of [`quads_matching`](Dataset::quads_matching), named graphs
  /// and mirror included.
  pub fn all_triples(&self) -> Vec<Quad> {
    self.quads_matching(None, None, None, None).filter_map(Result::ok).collect()
  }

  /// Statistics of the overlay's own run (`None` without one).
  pub fn stats(&self) -> Option<&EngineStats> {
    self.layer.as_ref().map(|l| l.stats())
  }

  /// Rules the overlay ran (empty without one).
  pub fn rule_names(&self) -> BTreeSet<&str> {
    self.layer.iter().flat_map(|l| l.rules()).map(|r| r.name.as_str()).collect()
  }

  /// [`ReasoningDataset::inconsistencies`] of base + layer: one per
  /// `(rule, terms)`, smallest `(sort_key, node)` kept, sorted.
  pub fn inconsistencies(&self) -> Vec<Inconsistency> {
    inconsistencies_of(self.base.reports.iter().chain(self.layer.iter().flat_map(|l| l.reports.iter())))
  }

  /// [`ReasoningDataset::explain`] on `&self`: candidate rules are O plus the
  /// base's, rule nodes of clock-dependent rules are flagged.
  pub fn explain<R>(
    &self,
    triple: &Triple,
    f: impl FnOnce(&mut dyn Iterator<Item = Proof>) -> R,
  ) -> Result<R, ReasoningError<D::Error>> {
    let clock = self.split.clock.names.clone();
    match &self.layer {
      Some(l) => l.explain_current(triple, self.base.proof_rules(), clock, f),
      None => self.base.explain_current(triple, Vec::new(), clock, f),
    }
  }

  /// The layer's inferred triples in the mirror graph, in every
  /// `owl:inverseOf` form (as a full store's persisted mirror reads back),
  /// matching the pattern. Empty without layer or mirror.
  /// ponytail: scans every layer-inferred triple per call; index by subject /
  /// predicate if bound lookups (SHACL) show up.
  fn mirror_quads(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
  ) -> Vec<Quad> {
    let (Some(l), Some(g)) = (&self.layer, &self.mirror) else { return Vec::new() };
    let in_g = Some(GraphNameRef::NamedNode(g.as_ref()));
    l.inferred_triples()
      .into_iter()
      .flat_map(|q| l.inverse_index.equivalent_triples(&Triple::from(q.clone())))
      .map(|t| t.in_graph(g.clone()))
      .filter(|q| matches_pattern(q, subject, predicate, object, in_g))
      .collect()
  }

  fn is_mirror(&self, g: GraphNameRef<'_>) -> bool {
    self.mirror.as_ref().is_some_and(|m| g == GraphNameRef::NamedNode(m.as_ref()))
  }

  #[cfg(feature = "sparql")]
  pub fn sparql_query(&self, query: &str) -> Result<oxigraph::sparql::QueryResults<'_>, Box<dyn std::error::Error>> {
    self.sparql_query_cancellable(query, spareval::CancellationToken::new())
  }

  /// [`ReasoningDataset::sparql_query_cancellable`] over this overlay's
  /// [`Dataset`] view (named copies and mirror included).
  #[cfg(feature = "sparql")]
  pub fn sparql_query_cancellable(
    &self,
    query: &str,
    cancel: spareval::CancellationToken,
  ) -> Result<oxigraph::sparql::QueryResults<'_>, Box<dyn std::error::Error>> {
    super::sparql::run_query(self, query, cancel)
  }
}

/// Base + layer + mirror (module doc). The default graph is the layer's alone;
/// named graphs are the base's, the mirror gaining the layer's inferred set.
impl<D: Dataset> Dataset for Overlay<'_, D> {
  type Error = ReasoningError<D::Error>;

  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    let Some(l) = &self.layer else {
      return self.base.quads_matching(subject, predicate, object, graph_name);
    };
    let base = |g| self.base.quads_matching(subject, predicate, object, g);
    let mirror = || self.mirror_quads(subject, predicate, object).into_iter().map(Ok);
    match graph_name {
      Some(GraphNameRef::DefaultGraph) => l.quads_matching(subject, predicate, object, graph_name),
      Some(g) if self.is_mirror(g) => Box::new(dedup_quads(base(graph_name).chain(mirror()))),
      Some(_) => base(graph_name),
      // ponytail: scans the base's default graph only to drop it; query its
      // named graphs alone if wildcard reads on big stores show up.
      None => Box::new(dedup_quads(
        l.quads_matching(subject, predicate, object, None)
          .chain(base(None).filter(|r| r.as_ref().map_or(true, |q| !q.graph_name.is_default_graph())))
          .chain(mirror()),
      )),
    }
  }

  fn contains(&self, quad: QuadRef) -> Result<bool, Self::Error> {
    let Some(l) = &self.layer else { return self.base.contains(quad) };
    if quad.graph_name.is_default_graph() {
      return l.contains(quad);
    }
    Ok(
      self.base.contains(quad)?
        || (self.is_mirror(quad.graph_name)
          && !self.mirror_quads(Some(quad.subject), Some(quad.predicate), Some(quad.object)).is_empty()),
    )
  }
}

#[cfg(feature = "sparql")]
impl<'a, 'o: 'a, D: Dataset + 'o> spareval::QueryableDataset<'a> for &'a Overlay<'o, D> {
  type InternalTerm = oxrdf::Term;
  type Error = ReasoningError<D::Error>;

  fn internal_quads_for_pattern(
    &self,
    subject: Option<&oxrdf::Term>,
    predicate: Option<&oxrdf::Term>,
    object: Option<&oxrdf::Term>,
    graph_name: Option<Option<&oxrdf::Term>>,
  ) -> impl Iterator<Item = Result<spareval::InternalQuad<oxrdf::Term>, Self::Error>> + use<'a, 'o, D> {
    let this: &'a Overlay<'o, D> = *self;
    super::sparql::internal_quads(this, this.base.hide_reports, subject, predicate, object, graph_name)
  }

  fn internalize_term(&self, term: oxrdf::Term) -> Result<oxrdf::Term, Self::Error> {
    Ok(term)
  }

  fn externalize_term(&self, term: oxrdf::Term) -> Result<oxrdf::Term, Self::Error> {
    Ok(term)
  }
}
