// The reasoning layer: wraps any `Dataset` and adds forward-chained
// entailment plus query-time hierarchy expansion.
//
// ┌----------------------------------------------------------┐
// │                  ReasoningDataset<D>                     │
// │                                                          │
// │  ┌-------------┐  ┌----------------┐  ┌--------------┐   │
// │  │ base: D     │  │ engine:        │  │ indices:     │   │
// │  │ (physical)  │  │ ForwardChain   │  │ class_hier   │   │
// │  │             │  │ Engine         │  │ prop_hier    │   │
// │  │             │  │ (no store!)    │  │ same_as      │   │
// │  └------┬------┘  └-------┬--------┘  └--------------┘   │
// │         │                 │                              │
// │         │    ┌------------┘                              │
// │         ▼    ▼                                           │
// │  ┌------------------┐                                    │
// │  │ entailed: Vec<Q> │  (derived triples, deduped)        │
// │  └------------------┘                                    │
// │                                                          │
// │  impl Dataset → chains base + entailed + hierarchy       │
// └----------------------------------------------------------┘
//
// ForwardChainEngine no longer owns storage. During materialization
// ReasoningDataset acts as the mediator:
//
//   1. Drains base dataset into engine via engine.assert_triple()
//   2. Engine calls back to check existence via a TripleSink/TripleSource
//   3. Engine emits derived triples → ReasoningDataset collects them
//
// This decoupling means the engine can run on top of *any* Dataset,
// enabling the stacking architecture.

use std::collections::{HashMap, HashSet};

use oxrdf::{GraphName, NamedNode, Quad};
use rdfs_hierarchy::SubsumptionIndex;

use crate::{
  EngineStats, ForwardChainEngine, Rule,
  engine::forward_chain::{DEFAULT_MAX_DERIVED, DEFAULT_MAX_ROUNDS, EngineError, validate_rule},
  index::{inverse_of::InverseIndex, same_as::SameAsIndex},
  model::dataset::Dataset,
  rules::{
    clock::{ClockDeps, clock_dependent_with},
    owl_lists::{ListAxiomError, OwlListState},
    placement::{Placement, rule_placement},
    stratify::{Key as RuleKey, RecursionInfo, Schema, Strata, StratifyError},
  },
};

mod clock_overlay;
mod explain;
mod hierarchy;
mod inconsistency;
mod lifts;
mod query;
pub(crate) mod retract;
mod seed_filter;
#[cfg(feature = "sparql")]
mod sparql;
mod strata;

use seed_filter::SeedFilter;

pub use clock_overlay::{ClockFree, ClockFreeError, ClockSplit, Overlay};
pub(crate) use explain::BackwardOracle;
pub use inconsistency::Inconsistency;
pub use retract::Maintained;
pub use strata::{RuleProfile, StratifyTboxError, builtin_rules, stratify_tbox};

// -- Error type --------------------------------------------------------------
/// Errors arising from a `ReasoningDataset`.
///
/// Wraps either the base dataset's error or a forward-chaining engine error.
/// The type parameter `E` is the error type of the underlying `Dataset`.
#[derive(Debug)]
pub enum ReasoningError<E: std::error::Error + Send + Sync + 'static> {
  /// Propagated from the wrapped base dataset.
  Base(E),
  /// From the forward-chaining engine (rule compilation, cycle, etc.).
  Engine(EngineError),
  /// Quantified rules that cannot be stratified.
  Stratify(StratifyError),
  /// A stratum still derived new heads after `max_rounds` rounds: its rules
  /// keep inventing terms. Raised instead of returning partial results.
  NoFixpoint { stratum: usize, rules: Vec<String> },
  /// [`explain`](ReasoningDataset::explain) cannot run on this dataset.
  ExplainUnsupported(String),
  /// [`remove_quad`](ReasoningDataset::remove_quad) of a quad that is not an
  /// asserted fact of the current scope (the base dataset is immutable).
  NotAsserted(Quad),
}

impl<E: std::error::Error + Send + Sync + 'static> std::fmt::Display for ReasoningError<E> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Base(e) => write!(f, "base dataset error: {e}"),
      Self::Engine(e) => write!(f, "forward chain error: {e}"),
      Self::Stratify(e) => write!(f, "stratification error: {e}"),
      Self::NoFixpoint { stratum, rules } => write!(
        f,
        "no fixpoint in stratum {stratum} (rules: {}): they keep deriving new terms",
        rules.join(", ")
      ),
      Self::ExplainUnsupported(why) => write!(f, "explain: {why}"),
      Self::NotAsserted(q) => {
        write!(f, "remove_quad: {q} is not an asserted fact (the base dataset is immutable)")
      }
    }
  }
}

impl<E: std::error::Error + Send + Sync + 'static> std::error::Error for ReasoningError<E> {
  fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
    match self {
      Self::Base(e) => Some(e),
      Self::Engine(e) => Some(e),
      Self::Stratify(e) => Some(e),
      Self::NoFixpoint { .. } | Self::ExplainUnsupported(_) | Self::NotAsserted(_) => None,
    }
  }
}

impl<E: std::error::Error + Send + Sync + 'static> From<StratifyError> for ReasoningError<E> {
  fn from(e: StratifyError) -> Self {
    Self::Stratify(e)
  }
}

impl<E: std::error::Error + Send + Sync + 'static> From<EngineError> for ReasoningError<E> {
  fn from(e: EngineError) -> Self {
    Self::Engine(e)
  }
}

// -- Materialization state ----------------------------------------------------

/// Tracks the materialization lifecycle so we can give clear diagnostics
/// and skip unnecessary work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaterializationState {
  /// No materialization has ever been performed.
  Never,
  /// Materialization completed; entailed set and indices are current.
  Current,
  /// Indices (subsumption / sameAs) were built via
  /// [`prepare_indices`](ReasoningDataset::prepare_indices) **without**
  /// populating the `entailed` set. Query-layer index expansion (Sources 3–6)
  /// is live, but materialized Source 2 is intentionally empty. Used by the
  /// backward-chaining oracle path. `is_materialized()` stays
  /// false — this is *not* a forward materialization.
  IndicesReady,
  /// Something changed (rule added, quad added without
  /// re-materialize) — the entailed set may be stale.
  Stale,
}

// -----------------------------------------------------------------------------
// ReasoningDataset
// -----------------------------------------------------------------------------

/// A `Dataset` layer that enriches a base dataset with forward-chained
/// entailment and subsumption / sameAs–aware query expansion.
///
/// # Ownership summary
///
/// | What                   | Owned by                |
/// |------------------------|-------------------------|
/// | Physical triples       | `base: D`               |
/// | Derived triples        | `self.entailed`         |
/// | Rete network + rules   | `self.engine`           |
/// | Class hierarchy        | `self.class_index`      |
/// | Property hierarchy     | `self.property_index`   |
/// | owl:sameAs equivalence | `self.same_as_index`    |
/// | owl:inverseOf classes  | `self.inverse_index`    |
/// | Generated OWL list rules | `self.engine`, names tracked in `owl_lists` |
///
/// `ForwardChainEngine` does **not** own any storage.  During materialization,
/// `ReasoningDataset` feeds triples into the engine and collects outputs.
///
/// # Stacking
///
/// `D` can itself be a `ReasoningDataset<E>`, giving arbitrarily deep
/// reasoning layers:
///
/// ```text
/// ReasoningDataset<ReasoningDataset<OxigraphDataset>>
///        ▲ domain rules    ▲ RDFS rules     ▲ physical store
/// ```
///
/// Each layer implements `Dataset`, so the one above sees a uniform
/// quad-pattern interface — exactly Jena's `InfGraph` pattern.
pub struct ReasoningDataset<D: Dataset> {
  // -- storage ----------------------------------------------------------
  /// The wrapped "layer below".  Could be `OxigraphDataset`, another
  /// `ReasoningDataset`, or any `impl Dataset`.
  base: D,

  /// Quads derived by forward chaining that do **not** already exist in
  /// `base`.  Always in the default graph.  Fast membership test lookup for dedup
  /// during materialization and `contains()`.
  entailed: HashSet<Quad>,

  // -- inference engine -------------------------------------------------
  /// The Rete-based forward-chaining engine.  Owns only the compiled
  /// network, the pending-work queue, and statistics — **no storage**.
  engine: ForwardChainEngine,

  /// Rules needing the stratified pass (quantified or property-path). Rete
  /// must never see them: they run in the stratum loop of `materialize`.
  strata_rules: Vec<Rule>,

  /// Strata of the last stratified `materialize`, reused by `add_quad`.
  strata: Option<Strata>,

  /// Stratum tags of the stratum heads: canonical head → lowest stratum whose
  /// quantified or path rules solved it, whether or not the Rete derives it
  /// too. A head is a Rete seed, never counted, so this is its only support
  /// record; every other inferred fact's support is its derivation count
  /// (strata.rs module doc). Cleared by `reset` and by a stratum cut.
  heads: HashMap<oxrdf::Triple, usize>,

  // -- indices ----------------------------------------------------------
  /// Transitive closure of `rdfs:subClassOf`.
  class_index: SubsumptionIndex,

  /// Transitive closure of `rdfs:subPropertyOf`.
  property_index: SubsumptionIndex,

  /// Equivalence classes for `owl:sameAs`.
  same_as_index: SameAsIndex,

  /// `owl:inverseOf` classes of properties. The engine rewrites every triple
  /// and rule into each class's reference property, so `entailed` holds the
  /// reference form only; queries expand it back to any member and
  /// orientation (see [`InverseIndex`]).
  inverse_index: InverseIndex,

  /// OWL 2 RL inconsistency report triples (`incons:` predicates) seen by
  /// the indices, read by [`inconsistencies`](Self::inconsistencies).
  reports: HashSet<oxrdf::Triple>,

  // -- asserted facts (spec A) ------------------------------------------
  /// User facts added via [`add_quad`](Self::add_quad). Each is tagged with
  /// a *minted asserted graph* `<source/asserted>` derived from the scope the
  /// assertion was made under. Unlike `entailed`, these **survive `reset()`**
  /// and are re-seeded on every `materialize*` — so re-materializing never
  /// drops them. Held here (not in `base`), so `D` needs no mutation bound.
  asserted_facts: Vec<Quad>,

  /// Provenance link triples `<minted-asserted-graph> retox:assertedFrom
  /// <source-graph>`, one per minted graph. Queryable, but **not** seeded
  /// into the engine (metadata, not facts to reason over).
  asserted_links: Vec<Quad>,

  /// The graph most recently materialized under (set by `materialize*`).
  /// `add_quad` attaches new facts to the asserted graph minted from this.
  current_scope: Option<GraphName>,

  /// Set only by `eval_strata` (restored on exit): the one base graph an
  /// open-graph read takes ([`base_matching`](Self::base_matching)) while the
  /// strata re-solve for `retract_base_triple` / `assert_base_triple`. Those
  /// seed from the default graph; named-graph quads written after
  /// `materialize` (named copies, the inferred mirror) were never seeded, so
  /// the re-solve must not read them either. None otherwise.
  solve_graph: Option<GraphName>,

  // -- bookkeeping ------------------------------------------------------
  /// Whether the entailed set / indices are up-to-date.
  state: MaterializationState,

  /// Cap on fixpoint rounds, shared by the stratum loop, the Rete and the
  /// backward engine (see [`with_max_rounds`](Self::with_max_rounds)).
  max_rounds: usize,

  /// Cap on derived triples in `entailed`, Rete and stratum heads alike (see
  /// [`with_max_derived`](Self::with_max_derived)).
  max_derived: usize,

  /// Instant every materialization uses for `time:currentTime`; `None` reads
  /// the system clock once per run (see [`pin_clock`](Self::pin_clock)).
  pinned_now: Option<oxsdatatypes::DateTime>,

  /// OWL 2 RL list-axiom rules (`rules::owl_lists`), regenerated at every
  /// chaining run; `None` unless [`add_builtin_profile`](Self::add_builtin_profile)
  /// loaded an OWL profile.
  owl_lists: Option<OwlListState>,

  /// Hide OWL 2 RL inconsistency reports (`incons:` predicates) from SPARQL,
  /// named predicate included (see [`set_hide_reports`](Self::set_hide_reports)).
  hide_reports: bool,

  /// Recursion analysis of the rules for [`remove_quad`](Self::remove_quad),
  /// built lazily; dropped by `reset` and by a T-box `add_quad`.
  recursion: Option<RecursionInfo>,

  /// Set only for a clock layer (`ClockSplit::at`): inherited indices and
  /// filtered Rete seeding ([`SeedFilter`]). `None` = normal materialize.
  seed_filter: Option<SeedFilter>,

  /// Which path the last `remove_quad` took (test hook).
  #[cfg(test)]
  last_removal: Option<retract::Removal>,

  /// Per stratum index: how many times `eval_strata` solved its rules (test hook).
  #[cfg(test)]
  strata_runs: Vec<usize>,
}

// -- Asserted-graph vocabulary (spec A) --------------------------------------

use crate::model::vocab::inconsistency::{is_report_predicate, retox_ns};

/// Property linking a minted asserted graph to the source graph its facts
/// were asserted under: `<G/asserted> retox:assertedFrom <G>`.
pub(crate) const ASSERTED_FROM_IRI: &str = concat!(retox_ns!(), "assertedFrom");
/// Asserted graph minted for facts asserted under the *default* graph.
pub(crate) const DEFAULT_ASSERTED_IRI: &str = concat!(retox_ns!(), "asserted");
/// Node standing in for the default graph as an assertion *source*.
pub(crate) const DEFAULT_SCOPE_IRI: &str = concat!(retox_ns!(), "defaultGraph");
/// Dedicated graph holding `assertedFrom` provenance links, so this metadata
/// never leaks into default-graph / unscoped queries over user data.
pub(crate) const ASSERTED_META_IRI: &str = concat!(retox_ns!(), "assertedMeta");

/// Mint the asserted-graph IRI for facts asserted under `source`.
fn mint_asserted_graph(source: &GraphName) -> NamedNode {
  match source {
    GraphName::NamedNode(n) => NamedNode::new_unchecked(format!("{}/asserted", n.as_str())),
    GraphName::BlankNode(b) => NamedNode::new_unchecked(format!("{}/asserted", b.as_str())),
    GraphName::DefaultGraph => NamedNode::new_unchecked(DEFAULT_ASSERTED_IRI),
  }
}

/// The node used as the `assertedFrom` object for `source`.
fn source_graph_node(source: &GraphName) -> NamedNode {
  match source {
    GraphName::NamedNode(n) => n.clone(),
    GraphName::BlankNode(_) | GraphName::DefaultGraph => {
      NamedNode::new_unchecked(DEFAULT_SCOPE_IRI)
    }
  }
}

// -- Construction --------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Wrap a base dataset with a fresh, empty reasoning layer.
  ///
  /// No rules are loaded and nothing is materialized.  Call
  /// [`add_rules`] then [`materialize`] to activate reasoning.
  pub fn new(base: D) -> Result<Self, ReasoningError<D::Error>> {
    Ok(Self {
      base,
      entailed: HashSet::new(),
      engine: ForwardChainEngine::new()?,
      strata_rules: Vec::new(),
      strata: None,
      heads: HashMap::new(),
      class_index: SubsumptionIndex::new("ci"),
      property_index: SubsumptionIndex::new("pi"),
      same_as_index: SameAsIndex::new(),
      inverse_index: InverseIndex::new(),
      reports: HashSet::new(),
      asserted_facts: Vec::new(),
      asserted_links: Vec::new(),
      current_scope: None,
      solve_graph: None,
      state: MaterializationState::Never,
      max_rounds: DEFAULT_MAX_ROUNDS,
      max_derived: DEFAULT_MAX_DERIVED,
      pinned_now: None,
      owl_lists: None,
      hide_reports: false,
      recursion: None,
      seed_filter: None,
      #[cfg(test)]
      last_removal: None,
      #[cfg(test)]
      strata_runs: Vec::new(),
    })
  }

  /// This dataset's reasoning state (entailed set, Rete memories and
  /// derivation counts, indices, strata, heads, reports, asserted facts,
  /// clock pin) over `base`, which must hold exactly the quads of
  /// `self.base()`: an `OxigraphDataset` clone shares its `Store`, pass a
  /// copy. `recursion` is `None` and the Rete join indexes are empty (both
  /// rebuilt lazily); the clock cell is detached (same instant if already
  /// read, else its own lazy cell), so nothing mutable is shared with `self`.
  pub fn clone_onto<E: Dataset>(&self, base: E) -> ReasoningDataset<E> {
    // Exhaustive (no `..`): a new field must force a decision here.
    ReasoningDataset {
      base,
      entailed: self.entailed.clone(),
      // `ReteNetwork::clone` empties the join indexes and detaches `now`.
      engine: self.engine.clone(),
      strata_rules: self.strata_rules.clone(),
      strata: self.strata.clone(),
      heads: self.heads.clone(),
      class_index: self.class_index.clone(),
      property_index: self.property_index.clone(),
      same_as_index: self.same_as_index.clone(),
      inverse_index: self.inverse_index.clone(),
      reports: self.reports.clone(),
      asserted_facts: self.asserted_facts.clone(),
      asserted_links: self.asserted_links.clone(),
      current_scope: self.current_scope.clone(),
      solve_graph: self.solve_graph.clone(),
      state: self.state,
      max_rounds: self.max_rounds,
      max_derived: self.max_derived,
      pinned_now: self.pinned_now,
      owl_lists: self.owl_lists.clone(),
      hide_reports: self.hide_reports,
      recursion: None,
      // A layer's seeding, not state of the materialization.
      seed_filter: None,
      #[cfg(test)]
      last_removal: None,
      #[cfg(test)]
      strata_runs: Vec::new(),
    }
  }

  /// Copy the run settings (round / derived caps, report hiding) and the
  /// asserted facts and links onto `other`, a layer that must reason as this
  /// dataset does (`ClockFree::at`). A new setting field goes here too.
  pub(super) fn copy_run_settings_to<E: Dataset>(&self, other: &mut ReasoningDataset<E>) {
    other.max_rounds = self.max_rounds;
    other.engine.set_max_rounds(self.max_rounds);
    other.max_derived = self.max_derived;
    other.engine.set_max_derived(self.max_derived);
    other.hide_reports = self.hide_reports;
    other.asserted_facts = self.asserted_facts.clone();
    other.asserted_links = self.asserted_links.clone();
  }

  /// Make this dataset a layer over a materialized base: seed only the quads
  /// `reads` can match and inherit `base`'s indices (`seed_filter.rs`).
  pub(super) fn set_seed_filter<E: Dataset>(&mut self, reads: Vec<RuleKey>, base: &ReasoningDataset<E>) {
    self.seed_filter = Some(SeedFilter::new(reads, base));
  }

  /// Pin `time:currentTime` to `at` for later materializations (`None`: the
  /// system clock, read once per run). Takes effect on the next `materialize*`.
  pub fn pin_clock(&mut self, at: Option<oxsdatatypes::DateTime>) {
    self.pinned_now = at;
  }

  /// Hide inconsistency reports from SPARQL even when the query names an
  /// `incons:` predicate (live stores: reports are for S058 only, read through
  /// [`inconsistencies`](Self::inconsistencies)). `quads_matching`, the Rete and
  /// materialization are unaffected; reports are still derived and stored.
  pub fn set_hide_reports(&mut self, hide: bool) {
    self.hide_reports = hide;
  }

  /// Cap fixpoint rounds (default [`DEFAULT_MAX_ROUNDS`]) in the stratum
  /// loop, the Rete run and Source-8 `prove`. Past it they fail with
  /// `NoFixpoint` rather than return partial results.
  pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
    self.max_rounds = max_rounds;
    self.engine.set_max_rounds(max_rounds);
    self
  }

  /// Cap derived triples (default [`DEFAULT_MAX_DERIVED`]), stratum heads
  /// included. Past it materialization fails with `TooManyFacts` instead of
  /// growing memory without bound (a cross-product rule).
  pub fn with_max_derived(mut self, max_derived: usize) -> Self {
    self.max_derived = max_derived;
    self.engine.set_max_derived(max_derived);
    self
  }

  /// Non-consuming [`with_max_derived`](Self::with_max_derived), on a built
  /// dataset (takes effect at the next `materialize`).
  pub fn set_max_derived(&mut self, max_derived: usize) {
    self.max_derived = max_derived;
    self.engine.set_max_derived(max_derived);
  }

  /// Convenience: wrap a base dataset and load rules in one step.
  pub fn with_rules(
    base: D,
    rules: impl IntoIterator<Item = Rule>,
  ) -> Result<Self, Box<dyn std::error::Error>> {
    let mut ds = Self::new(base)?;
    ds.add_rules(rules)?;
    Ok(ds)
  }
}

// -- Rule management ----------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Add a single rule.  Marks the materialization as stale.
  pub fn add_rule(&mut self, rule: Rule) -> Result<(), ReasoningError<D::Error>> {
    self.route_rule(rule)?;
    self.mark_stale();
    Ok(())
  }

  /// Add multiple rules.  Marks the materialization as stale.
  pub fn add_rules(
    &mut self,
    rules: impl IntoIterator<Item = Rule>,
  ) -> Result<(), ReasoningError<D::Error>> {
    for rule in rules {
      self.route_rule(rule)?;
    }
    self.mark_stale();
    Ok(())
  }

  /// [`add_rules`](Self::add_rules) that skips each rule the engine refuses
  /// (rule compilation, validation) instead of failing them all: the rest load.
  /// Returns `(rule name, error)` per skipped rule, in input order. Marks stale.
  /// Safe: `route_rule` validates or rolls back before it changes anything.
  /// ponytail: only errors raised at add time are isolated; a bad rule routed to
  /// `strata_rules` (quantified / path) or a `StratifyError` still fails at `materialize`.
  pub fn add_rules_lenient(&mut self, rules: impl IntoIterator<Item = Rule>) -> Vec<(String, EngineError)> {
    let mut skipped = Vec::new();
    for rule in rules {
      let name = rule.name.to_string();
      if let Err(e) = self.route_rule(rule) {
        skipped.push((name, e));
      }
    }
    self.mark_stale();
    skipped
  }

  /// Load the built-in rules of `p`; under `p.owl` also generate one rule per
  /// OWL list axiom (`owl:intersectionOf`, `owl:hasKey`, ...) at every
  /// materialization, from the stated quads. Marks stale.
  pub fn add_builtin_profile(&mut self, p: &RuleProfile) -> Result<(), ReasoningError<D::Error>> {
    self.add_rules(p.builtin_rules())?;
    if p.owl {
      self.owl_lists = Some(OwlListState::new(p.keep));
      self.mark_stale();
    }
    Ok(())
  }

  /// The list axioms the last generation skipped (malformed list, unusable
  /// member, rule refused). Empty without an OWL profile.
  pub fn owl_list_errors(&self) -> &[ListAxiomError] {
    self.owl_lists.as_ref().map_or(&[], |s| s.errors())
  }

  /// Swap the generated OWL list rules for those of `stated`; a no-op
  /// without an OWL profile or when they did not change. Call on a reset
  /// engine (see [`ForwardChainEngine::add_rule`]). A rule the engine refuses
  /// is recorded in [`owl_list_errors`](Self::owl_list_errors), not fatal.
  fn regenerate_list_rules<'a>(&mut self, stated: impl Iterator<Item = &'a Quad> + Clone) -> Result<(), EngineError> {
    let Some(mut state) = self.owl_lists.take() else { return Ok(()) };
    let out = state.generate(stated);
    if let Some((old, rules)) = state.replace(out) {
      let res = self.engine.remove_rules(&old);
      if res.is_ok() {
        self.strata_rules.retain(|r| !old.contains(&r.name));
        for rule in rules {
          if let Err(e) = self.route_rule(rule.clone()) {
            state.refuse(&rule, e.to_string());
          }
        }
      }
      self.owl_lists = Some(state);
      return res;
    }
    self.owl_lists = Some(state);
    Ok(())
  }

  /// Quantified and path rules go to `strata_rules`, the rest to the Rete engine.
  ///
  /// A same-name add replaces the old rule in both stores (engine and
  /// `strata_rules`), so `rule()`, `rules()` and `rule_count()` never see one
  /// name twice. Validation happens before any mutation.
  fn route_rule(&mut self, rule: Rule) -> Result<(), EngineError> {
    let name = rule.name.to_string();
    let strata_rule = if rule.needs_strata() {
      validate_rule(&rule)?;
      self.engine.remove_rule(&name)?; // old Rete version stops firing
      Some(rule)
    } else {
      self.engine.add_rule(rule)?; // validates; replaces a same-name Rete rule
      None
    };
    self.strata_rules.retain(|r| r.name != name);
    self.strata_rules.extend(strata_rule);
    Ok(())
  }

  /// Look up a rule by name.
  pub fn rule(&self, name: &str) -> Option<&Rule> {
    self
      .engine
      .get_rule(name)
      .or_else(|| self.strata_rules.iter().find(|r| r.name == name))
  }

  /// Iterate over all loaded rules.
  pub fn rules(&self) -> impl Iterator<Item = &Rule> {
    self.engine.rules().chain(&self.strata_rules)
  }

  /// Number of loaded rules.
  pub fn rule_count(&self) -> usize {
    self.engine.rule_count() + self.strata_rules.len()
  }

  /// Rules in reference form, like the Rete: a rule writing `?y r ?x` must
  /// feed one reading `?x q ?y` when `q inverseOf r`.
  fn canonical_rules(&self) -> Vec<Rule> {
    self.rules().map(|r| self.inverse_index.canonicalize_rule(r)).collect()
  }

  /// Schema = `known` ∪ whatever `self.entailed` holds at call time.
  fn current_schema<'q>(&'q self, known: impl Iterator<Item = &'q Quad>) -> Schema {
    Schema::from_quads(known.chain(self.entailed.iter()))
  }

  /// Clock-dependent rules among [`rules`](Self::rules) (user rules plus
  /// active RDFS/OWL presets) and the keys they write. Name- and key-based:
  /// iteration order is not load order. See [`clock_dependent_with`].
  ///
  /// Schema = base ∪ asserted ∪ `entailed` *as it is when called*; subsumption
  /// comes from the class/property indices as of the last `prepare_indices` /
  /// `materialize`. Limits:
  /// - `entailed` is what the last `materialize*` stored; `prepare_indices`
  ///   does not store derived facts. Without a prior materialize, schema facts
  ///   that are only derived (a rule deriving `rdfs:domain`) are unseen and
  ///   their readers under-flagged. Do not use the flag for cache-safety
  ///   decisions without a prior `materialize`. [`ClockFree`] does not use
  ///   this: it iterates the taint over clock-free materializations
  ///   (`clock_overlay.rs` module doc).
  /// - Before the first `prepare_indices` / `materialize`, subclass readers
  ///   are under-flagged.
  ///
  /// Forward-cache layers must answer these rules by backward chaining
  /// (`backward_chain.rs`, which honours the pinned `now`).
  pub fn clock_dependent_rules(&self) -> Result<ClockDeps, ReasoningError<D::Error>> {
    let schema = self.analysis_schema()?;
    Ok(clock_dependent_with(
      &self.canonical_rules(),
      Some(&schema),
      Some((&self.class_index, &self.property_index)),
    ))
  }

  /// [`rule_placement`] of [`rules`](Self::rules) (canonical, presets
  /// included) for each form's `loaded` key set, with the schema and indices
  /// of [`clock_dependent_rules`](Self::clock_dependent_rules), and its
  /// limits: call after `materialize`. No forms = no scan.
  pub fn placements_for_slices(
    &self,
    stored: &HashSet<RuleKey>,
    loaded: &[HashSet<RuleKey>],
  ) -> Result<Vec<Placement>, ReasoningError<D::Error>> {
    if loaded.is_empty() {
      return Ok(Vec::new());
    }
    let schema = self.analysis_schema()?;
    Ok(rule_placement(
      &self.canonical_rules(),
      stored,
      loaded,
      Some(&schema),
      Some((&self.class_index, &self.property_index)),
    ))
  }

  /// Schema for the static rule analyses: base ∪ asserted ∪ `entailed`.
  fn analysis_schema(&self) -> Result<Schema, ReasoningError<D::Error>> {
    // ponytail: full base scan; query only rdfs:domain / rdfs:range /
    // owl:inverseOf / rdf:type if this gets slow (runs on `explain` and deploy).
    let base: Vec<Quad> = self
      .base
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .map_err(ReasoningError::Base)?;
    Ok(self.current_schema(base.iter().chain(&self.asserted_facts)))
  }
}

impl<D: Dataset> ReasoningDataset<D> {
  /// Derived quads, without inconsistency reports (see
  /// [`inconsistencies`](Self::inconsistencies)).
  pub fn inferred_triples(&self) -> Vec<&Quad> {
    self.entailed.iter().filter(|q| !is_report_predicate(q.predicate.as_str())).collect()
  }

  /// All asserted quads (facts in their minted graphs + provenance links).
  pub fn asserted_quads(&self) -> impl Iterator<Item = &Quad> {
    self.asserted_facts.iter().chain(self.asserted_links.iter())
  }

  /// Drop every asserted fact and provenance link. Marks the reasoning stale
  /// so the next `materialize*` reflects the removal.
  pub fn clear_asserted(&mut self) {
    self.asserted_facts.clear();
    self.asserted_links.clear();
    self.mark_stale();
  }

  pub fn all_triples(&self) -> Vec<Quad> {
    self
      .quads_matching(None, None, None, None)
      .filter_map(|t| t.ok())
      .collect::<Vec<Quad>>()
  }
}

// -- Inspection & accessors ---------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Number of triples in the entailed set (excludes base).
  pub fn entailed_count(&self) -> usize {
    self.entailed.len()
  }

  /// Read-only access to the class subsumption index.
  pub fn class_index(&self) -> &SubsumptionIndex {
    &self.class_index
  }

  /// Read-only access to the property subsumption index.
  pub fn property_index(&self) -> &SubsumptionIndex {
    &self.property_index
  }

  /// Read-only access to the sameAs equivalence index.
  pub fn same_as_index(&self) -> &SameAsIndex {
    &self.same_as_index
  }

  /// Engine statistics (rule firings, triple counts, timings).
  pub fn stats(&self) -> &EngineStats {
    &self.engine.stats
  }

  /// Immutable access to the base dataset.
  pub fn base(&self) -> &D {
    &self.base
  }

  #[cfg(test)]
  pub(crate) fn base_mut(&mut self) -> &mut D {
    &mut self.base
  }
}

// -- Private helpers ----------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Flag the entailed set as out of date (`is_materialized()` false). A failed
  /// `materialize` keeps the previous state; a caller that edited the base
  /// before it calls this so its next pass re-materializes.
  pub fn mark_stale(&mut self) {
    if matches!(
      self.state,
      MaterializationState::Current | MaterializationState::IndicesReady
    ) {
      self.state = MaterializationState::Stale;
    }
  }
}

#[cfg(all(test, feature = "sparql"))]
mod clone_onto_tests {
  use std::{collections::HashSet, sync::Arc};

  use oxigraph::store::Store;
  use oxrdf::{GraphName, NamedNode, Quad, Triple};

  use super::{Maintained, ReasoningDataset};
  use crate::model::oxigraph_dataset::OxigraphDataset;

  type R = ReasoningDataset<OxigraphDataset>;

  /// A unary rule and a join (beta memories, cleared join indexes).
  const RULES: &str = "@prefix : <http://ex/> .
    { ?x :role :Lead } => { ?x a :Lead } .
    { ?x :worksFor ?d . ?d :dept ?y } => { ?x :inDept ?y } .";

  fn t(s: &str, p: &str, o: &str) -> Triple {
    let n = |x: &str| NamedNode::new(format!("http://ex/{x}")).unwrap();
    Triple::new(n(s), n(p), n(o))
  }

  fn copy_of(r: &R) -> Store {
    let copy = Store::new().unwrap();
    copy.extend(r.base().store().iter().map(Result::unwrap)).unwrap();
    copy
  }

  fn build(base: &[Triple], pin: bool) -> R {
    let store = Store::new().unwrap();
    for x in base {
      store.insert(&x.clone().in_graph(GraphName::DefaultGraph)).unwrap();
    }
    let mut r = ReasoningDataset::new(OxigraphDataset::new(store)).unwrap();
    if pin {
      r.pin_clock(Some("2026-01-01T00:00:00Z".parse().unwrap()));
    }
    r.add_rules(crate::load_n3_rules_from_str(RULES).unwrap().0).unwrap();
    r.materialize().unwrap();
    r
  }

  fn inferred(r: &R) -> HashSet<Quad> {
    r.inferred_triples().into_iter().cloned().collect()
  }

  #[test]
  fn clone_onto_then_edit_leaves_original() {
    let base = vec![t("a", "role", "Lead"), t("a", "worksFor", "d"), t("b", "worksFor", "d"), t("d", "dept", "Y")];
    let orig = build(&base, false);
    let (inf0, inc0) = (inferred(&orig), format!("{:?}", orig.inconsistencies()));
    assert!(inf0.contains(&t("a", "inDept", "Y").in_graph(GraphName::DefaultGraph)));

    let mut c = orig.clone_onto(OxigraphDataset::new(copy_of(&orig)));
    let added = t("c", "role", "Lead");
    let removed = t("a", "worksFor", "d");
    c.base().store().insert(&added.clone().in_graph(GraphName::DefaultGraph)).unwrap();
    assert_eq!(c.assert_base_triple(&added).unwrap(), Maintained::Incremental);
    c.base().store().remove(&removed.clone().in_graph(GraphName::DefaultGraph)).unwrap();
    assert_eq!(c.retract_base_triple(&removed).unwrap(), Maintained::Incremental);

    assert_eq!(inferred(&orig), inf0, "original inferred unchanged");
    assert_eq!(format!("{:?}", orig.inconsistencies()), inc0);
    assert!(orig.base().store().contains(&removed.clone().in_graph(GraphName::DefaultGraph)).unwrap());

    let mut final_base = base.clone();
    final_base.retain(|x| *x != removed);
    final_base.push(added);
    let f = build(&final_base, false);
    assert_eq!(inferred(&c), inferred(&f), "clone equals a fresh materialization");
    assert_eq!(c.engine().token_totals(), f.engine().token_totals());
    assert_eq!(format!("{:?}", c.inconsistencies()), format!("{:?}", f.inconsistencies()));

    // Clock: distinct cells; the clone's first read does not set the original's.
    assert!(!Arc::ptr_eq(orig.engine().now().cell(), c.engine().now().cell()));
    let _ = c.engine().now().get();
    assert!(orig.engine().now().cell().get().is_none());

    // Pinned: same instant, still distinct cells.
    let o2 = build(&base, true);
    let c2 = o2.clone_onto(OxigraphDataset::new(copy_of(&o2)));
    assert_eq!(c2.engine().now().get(), o2.engine().now().get());
    assert!(!Arc::ptr_eq(o2.engine().now().cell(), c2.engine().now().cell()));
  }
}
