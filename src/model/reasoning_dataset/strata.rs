//! Materialization and its incremental maintenance (`add_quad`; `remove_quad`
//! is in `retract.rs`, the stratum cut in both).
//!
//! # Evaluation order
//!
//! 1. **Stratum 0** ([`run_chaining_scoped`](ReasoningDataset::run_chaining_scoped)).
//!    The Rete is seeded with base ∪ asserted ∪ the declarations the inverse
//!    index entails, and run to fixpoint interleaved with the rdfs9 / rdfs7 /
//!    scm seeds (`assert_supertypes`, `assert_superproperties`,
//!    `assert_ancestors`) until no seed is new. Seeds are fed, never counted,
//!    never entailed. A derived `owl:inverseOf` restarts the run. Every Rete
//!    rule is in this one network, including the monotonic rules `stratify`
//!    places in a stratum k > 0: they stay live in every stratum. A layer with
//!    a seed filter (`seed_filter.rs`) seeds only the quads its Rete rules'
//!    read keys can match (`feeds`, closed under sub-class, sub-property and
//!    inverse) plus the T-box, and inherits its base's indices instead of
//!    rebuilding them.
//! 2. **Indices**: `rebuild_indices` over base ∪ asserted ∪ entailed.
//! 3. **Strata 1..K** ([`eval_strata`](ReasoningDataset::eval_strata)). Only the
//!    `needs_strata()` rules (quantified, path, clock) are solved, by
//!    `solve_heads` on a rule-free backward engine over the saturated store,
//!    with the stored `engine.now()`. Each head re-enters the Rete through
//!    `engine.assert_triple` as a **seed** (fed, not counted, no rdfs9 seeding)
//!    and `propagate()` derives its monotonic consequences, which are counted
//!    like any Rete derivation. A stratum loops until a round adds no head.
//!
//! # The cut point
//!
//! Stratum output feeds back into the Rete, so "the facts of strata ≥ k" are
//! the heads of strata ≥ k plus every Rete fact whose derivations use one of
//! them. The Rete itself is not layered. Only the heads carry a stratum tag
//! (`ReasoningDataset::heads`, lowest stratum wins, kept even when the Rete
//! derives the head too): a head is a seed, so its stratum is its only
//! support record. A Rete fact needs no tag: retracting the heads ≥ k from the
//! Rete takes away exactly the rule instances that used them, and the counting
//! cascade below removes what is left with no support. A tag on Rete facts
//! could only be an upper bound in a delta (a new fact joins facts of any
//! stratum), and a too-low bound leaves stale facts on cycles; derivation
//! counts are exact.
//!
//! Stratify guarantees a stratum's output is read only by its own and higher
//! strata, strictly only by higher ones. So a change whose key no rule of
//! stratum < k reads leaves strata < k saturated, and so does a cut at k.
//!
//! # Incremental maintenance
//!
//! Full re-materialization stays for list axioms (`owl_lists.touches`), a new
//! inverse generation, hierarchy edges, identity and T-box facts, schema keys
//! and `owl:sameAs` (`StratifyError::LateSameAs` is unchanged).
//! Everything else:
//!
//! - **Add**: the Rete runs the delta; [`Strata::affect`] of the quad and of what
//!   it derives gives the lowest stratum reading a changed key (`start`) and
//!   the lowest reading one inside a quantified formula (`cut`). Strata
//!   `start..cut` only grow; heads they add can lower `cut` (`affect` again).
//!   At `cut`: the stratum cut, then evaluation from scratch upward.
//! - **Remove**: the counting cascade (Motik et al. 2019) at the Rete level,
//!   heads treated as stated; a fact on a recursive rule's key that loses a
//!   derivation is over-deleted whatever its count, then re-fed if a live
//!   instance (count > 0) still derives it (DRed's overdelete / rederive, with
//!   counts as the rederive test). Then the cut at the lowest stratum reading
//!   any key the cascade retracted.
//! - **Stratum cut at k** (`cut_strata`): drop the head tags ≥ k, over-delete
//!   those heads through the same cascade, rederive, and `eval_strata` from k.
//!
//! ponytail: the over-delete covers a recursive key's whole downstream; the
//! backward phase of Forward/Backward/Forward would bound it.

use std::collections::HashSet;

use oxrdf::{
  GraphName, GraphNameRef, NamedNode, NamedNodeRef, NamedOrBlankNode, NamedOrBlankNodeRef, Quad,
  Term, TermRef, Triple,
  vocab::{rdf, rdfs},
};
use rdfs_hierarchy::SubsumptionIndex;

use crate::{
  BackwardChainEngine, ForwardChainEngine, Now, Rule,
  engine::forward_chain::EngineError,
  index::{inverse_of::InverseIndex, same_as::SameAsIndex},
  model::{dataset::Dataset, vocab::inconsistency::is_report_predicate},
  owl,
  rules::owl_lists::OwlListState,
  rules::stratify::{
    Schema, Strata, StratifyError, check_jointly_acyclic, hierarchy_preds, is_tbox_quad, stratify,
  },
};

use super::{
  ASSERTED_FROM_IRI, ASSERTED_META_IRI, BackwardOracle, MaterializationState, ReasoningDataset,
  ReasoningError, mint_asserted_graph, retract::Maintained, source_graph_node,
};

// -- Materialization ----------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  pub fn reset(&mut self) -> Result<(), ReasoningError<D::Error>> {
    self.entailed.clear();
    self.heads.clear();
    self.class_index = SubsumptionIndex::new("ci");
    self.property_index = SubsumptionIndex::new("pi");
    self.same_as_index = SameAsIndex::new();
    self.inverse_index = InverseIndex::new();
    self.reports.clear();
    self.recursion = None;
    self.engine.reset()?;
    Ok(())
  }

  /// Run forward chaining over the base dataset to a fixpoint.
  ///
  /// # What happens
  ///
  /// 1. The engine is reset (any prior Rete state is cleared).
  /// 2. Every quad in `base` is fed into the engine as a seed triple.
  /// 3. The engine fires rules until no new triples are produced.
  /// 4. Newly derived triples that are *not* in `base` are collected
  ///    into `self.entailed`.
  /// 5. Subsumption and sameAs indices are rebuilt from the union of
  ///    base and entailed triples.
  ///
  /// # The mediator pattern
  ///
  /// The engine does not read from `base` directly.  Instead,
  /// `ReasoningDataset` implements the [`TripleSource`] trait which the
  /// engine calls when it needs to check whether a triple already exists
  /// (duplicate suppression) or to enumerate triples matching a Rete
  /// node's pattern.  This is how the engine stays storage-agnostic.
  ///
  /// ```text
  ///  ReasoningDataset         ForwardChainEngine
  ///       │                          │
  ///       │--assert_triple(t)-------▶│
  ///       │                          │-- fires rules
  ///       │◀-exists(s,p,o)?----------│
  ///       │--true/false--------------▶│
  ///       │                          │-- emits derived
  ///       │◀-emit(derived_triple)----│
  ///       │--collect into entailed---│
  /// ```
  pub fn materialize(&mut self) -> Result<(), ReasoningError<D::Error>> {
    self.materialize_scoped(None)
  }

  /// Like [`materialize`](Self::materialize), but the engine is seeded with
  /// **only** the quads in `graph`. Because the Rete network sees nothing
  /// outside that subgraph, every rule fires only against triples in `graph`
  /// — i.e. reasoning is scoped to the subgraph (spec B1).
  ///
  /// Note: the engine is graph-blind once seeded (it works on bare triples),
  /// so this scopes by *what enters* the engine, not per-condition. A rule
  /// cannot match globally while restricting one condition to `graph`; the
  /// whole run is confined to `graph`. Derived triples land in
  /// `GraphName::DefaultGraph` as usual.
  pub fn materialize_graph(
    &mut self,
    graph: GraphNameRef<'_>,
  ) -> Result<(), ReasoningError<D::Error>> {
    self.materialize_scoped(Some(graph))
  }

  /// Shared materialization body. `graph == None` seeds from every graph
  /// (full materialization); `Some(g)` confines seeding to graph `g`.
  ///
  /// Steps 1–3 (reset, seed, run-to-fixpoint, collect derived) are delegated
  /// to [`run_chaining_scoped`](Self::run_chaining_scoped) — the same body
  /// [`prepare_indices`](Self::prepare_indices) reuses. The difference is the
  /// tail: `materialize_scoped` stores the derived triples into `entailed`
  /// (so they answer queries as Source 2); `prepare_indices` does not.
  fn materialize_scoped(
    &mut self,
    graph: Option<GraphNameRef<'_>>,
  ) -> Result<(), ReasoningError<D::Error>> {
    // ponytail: v1 rejects scoped stratification (`BackwardOracle` reads the
    // whole base); filter the oracle by scope to lift this.
    if graph.is_some() && !self.strata_rules.is_empty() {
      return Err(ReasoningError::Engine(EngineError::RuleCompilation(
        "quantified and path rules are not supported by materialize_graph; use materialize".into(),
      )));
    }
    let (base_quads, asserted_in_scope, derived) = self.run_chaining_scoped(graph)?;

    // -- Collect entailed triples (the materialize-only tail) ---------
    for quad in derived {
      // A layer seeded a subset of its base: `base_set` did not dedup the rest.
      if self.seed_filter.is_some() && self.default_base_has(&quad)? {
        continue;
      }
      self.insert_entailed(quad)?;
    }

    // -- Build indices from base \union asserted \union entailed ------
    rebuild_indices(
      &mut self.class_index,
      &mut self.property_index,
      &mut self.same_as_index,
      &mut self.inverse_index,
      &mut self.reports,
      base_quads
        .iter()
        .chain(asserted_in_scope.iter())
        .chain(self.entailed.iter()),
    );

    self.state = MaterializationState::Current;
    if !self.strata_rules.is_empty() {
      let known: HashSet<Quad> = base_quads.into_iter().chain(asserted_in_scope).collect();
      if let Err(e) = self.run_strata(&known) {
        self.state = MaterializationState::Stale;
        return Err(e);
      }
    }
    Ok(())
  }

  /// Stratified evaluation of the quantified and path rules, after the
  /// Rete fixpoint of stratum 0. `known` = base ∪ asserted, for the schema.
  ///
  /// Each stratum loops until a round adds nothing: solve its quantified and path
  /// rules over a rule-free backward engine on the saturated oracle, add the
  /// heads to `entailed`, and let Rete propagate their monotonic consequences.
  fn run_strata(&mut self, known: &HashSet<Quad>) -> Result<(), ReasoningError<D::Error>> {
    let schema = self.current_schema(known.iter());
    let strata = stratify_canonical(self.rules(), &self.inverse_index, &schema, &self.class_index, &self.property_index)?;
    self.eval_strata(&strata, 1, None, false, None)?;
    self.strata = Some(strata);
    Ok(())
  }

  /// Run strata `start..K` to fixpoint (module doc).
  ///
  /// `delta`: the store only grew since the strata were last saturated, so
  /// heads only grow until a cut. Each round's new quads are checked with
  /// [`Strata::affect`]: a strict read of one lowers `cut`. At stratum `cut`,
  /// [`cut_strata`](Self::cut_strata) retracts every head from there up and
  /// evaluation goes on from scratch (no more checks). `Ok(false)`: a schema
  /// or `owl:sameAs` quad or a refused cut; the caller re-materializes.
  ///
  /// An `owl:sameAs` that merges two nodes only after stratum 0 is refused
  /// ([`StratifyError::LateSameAs`]): quantified heads already solved read
  /// `same_as_index`.
  ///
  /// `base`: the stated graph (as [`cut_strata`](Self::cut_strata)); while
  /// solving, open-graph base reads take only it (`solve_graph`).
  pub(super) fn eval_strata(
    &mut self,
    strata: &Strata,
    start: usize,
    cut: Option<usize>,
    delta: bool,
    base: Option<&GraphName>,
  ) -> Result<bool, ReasoningError<D::Error>> {
    let prev = std::mem::replace(&mut self.solve_graph, base.cloned());
    let res = self.eval_strata_in(strata, start, cut, delta, base);
    self.solve_graph = prev;
    res
  }

  fn eval_strata_in(
    &mut self,
    strata: &Strata,
    start: usize,
    mut cut: Option<usize>,
    mut delta: bool,
    base: Option<&GraphName>,
  ) -> Result<bool, ReasoningError<D::Error>> {
    for (idx, stratum) in strata.strata.iter().enumerate().skip(start.max(1)) {
      if delta && cut == Some(idx) {
        if !self.cut_strata(idx, base)? {
          return Ok(false);
        }
        delta = false;
      }
      let own: Vec<&Rule> = stratum.iter().filter(|r| r.needs_strata()).collect();
      let mut rounds = 0;
      loop {
        #[cfg(test)]
        {
          if self.strata_runs.len() <= idx {
            self.strata_runs.resize(idx + 1, 0);
          }
          self.strata_runs[idx] += 1;
        }
        let heads = self.solve_heads(&own, idx)?;
        if heads.is_empty() {
          break;
        }
        rounds += 1;
        if rounds > self.max_rounds {
          return Err(ReasoningError::NoFixpoint {
            stratum: idx,
            rules: own.iter().map(|r| r.name.clone()).collect(),
          });
        }
        for q in &heads {
          self.engine.assert_triple(Triple::new(q.subject.clone(), q.predicate.clone(), q.object.clone()));
          self.insert_indexed(q.clone())?;
        }
        let derived = self.propagate()?;
        if delta {
          let a = strata.affect_all(heads.iter().chain(&derived), &self.class_index, &self.property_index);
          // Stratify sends a stratum's output to strict reads above it only.
          if a.full || a.cut.is_some_and(|j| j <= idx) {
            return Ok(false);
          }
          cut = cut.into_iter().chain(a.cut).min();
        }
        for q in derived {
          let generation = self.same_as_index.generation();
          let merge = (q.predicate == owl::SAME_AS)
            .then(|| (q.subject.to_string(), q.object.to_string()));
          self.entail_unless_base(q)?;
          if let Some((subject, object)) = merge {
            if self.same_as_index.generation() != generation {
              return Err(StratifyError::LateSameAs { stratum: idx, subject, object }.into());
            }
          }
        }
        self.class_index.rebuild();
        self.property_index.rebuild();
      }
    }
    // Every stratum stays saturated once higher ones ran (no stratum-k
    // head reaches a lower strict read), strata below `start` included.
    if cfg!(test) {
      let all: Vec<&Rule> = strata.strata.iter().skip(1).flatten().filter(|r| r.needs_strata()).collect();
      debug_assert!(
        self.solved_heads(&all).is_ok_and(|h| h.iter().all(|c| self.entailed.contains(c))),
        "a lower stratum was invalidated"
      );
    }
    Ok(true)
  }

  /// Run the Rete to fixpoint on what was asserted since, as default-graph quads.
  fn propagate(&mut self) -> Result<Vec<Quad>, ReasoningError<D::Error>> {
    let mut out = Vec::new();
    self.engine.run_to_fixpoint_with_sink(|t| {
      out.push(Quad::new(
        t.subject.clone(),
        t.predicate.clone(),
        t.object.clone(),
        GraphName::DefaultGraph,
      ))
    })?;
    Ok(out)
  }

  /// `add_quad` with quantified rules loaded, after `quad` was asserted into
  /// the Rete: grow the strata from the lowest one reading a changed key, and
  /// cut where a quantified condition reads one (module doc). `Ok(false)`:
  /// the caller re-materializes.
  fn add_quad_stratified(&mut self, quad: &Quad, base: Option<&GraphName>) -> Result<bool, ReasoningError<D::Error>> {
    let Some(strata) = self.strata.take() else {
      return Ok(false);
    };
    let res = self.grow_strata(&strata, quad, base);
    self.strata = Some(strata);
    res
  }

  fn grow_strata(
    &mut self,
    strata: &Strata,
    quad: &Quad,
    base: Option<&GraphName>,
  ) -> Result<bool, ReasoningError<D::Error>> {
    let derived = self.propagate()?;
    let a = strata.affect_all(std::iter::once(quad).chain(&derived), &self.class_index, &self.property_index);
    if a.full {
      return Ok(false);
    }
    for q in derived {
      self.entail_unless_base(q)?;
    }
    self.class_index.rebuild();
    self.property_index.rebuild();
    match a.start {
      None => Ok(true),
      Some(start) => self.eval_strata(strata, start, a.cut, true, base),
    }
  }

  /// [`solved_heads`](Self::solved_heads) of `rules`, each tagged with stratum
  /// `idx` in `heads` (lowest wins); returns those not yet in `entailed`.
  fn solve_heads(&mut self, rules: &[&Rule], idx: usize) -> Result<Vec<Quad>, ReasoningError<D::Error>> {
    let mut new = Vec::new();
    for c in self.solved_heads(rules)? {
      let t = Triple::new(c.subject.clone(), c.predicate.clone(), c.object.clone());
      let s = self.heads.entry(t).or_insert(idx);
      *s = (*s).min(idx);
      if !self.entailed.contains(&c) {
        new.push(c);
      }
    }
    Ok(new)
  }

  /// Canonical heads of `rules` over the current saturated state (Sources
  /// 1–7, no rules: quantifiers are sound only there), default-graph base
  /// quads aside.
  fn solved_heads(&self, rules: &[&Rule]) -> Result<HashSet<Quad>, ReasoningError<D::Error>> {
    let oracle = BackwardOracle(self);
    let eng = BackwardChainEngine::new(vec![], &oracle)
      .with_now(self.engine.now().clone())
      .with_units(self.engine.units().clone());
    let mut out: HashSet<Quad> = HashSet::new();
    for rule in rules {
      let frontier = rule.frontier();
      for b in eng.solve(&rule.conditions) {
        let b = crate::rules::model::skolemize(&rule.name, &rule.existentials, &frontier, &b);
        for t in rule.conclusions.iter().filter_map(|h| h.instantiate(&b)) {
          let q = Quad::new(t.subject, t.predicate, t.object, GraphName::DefaultGraph);
          // A head `a q b` is stored as `b r a`.
          for c in self.inverse_index.canonicalize_quad(&q) {
            if !self.default_base_has(&c)? && out.insert(c) && out.len() > self.max_derived {
              return Err(EngineError::TooManyFacts { limit: self.max_derived }.into());
            }
          }
        }
      }
    }
    Ok(out)
  }

  /// The one writer of `entailed`: `Ok(true)` when `q` is new, `TooManyFacts`
  /// past `max_derived`.
  fn insert_entailed(&mut self, q: Quad) -> Result<bool, EngineError> {
    let new = self.entailed.insert(q);
    if self.entailed.len() > self.max_derived {
      return Err(EngineError::TooManyFacts { limit: self.max_derived });
    }
    Ok(new)
  }

  /// Insert `q` and index it when new.
  fn insert_indexed(&mut self, q: Quad) -> Result<(), EngineError> {
    if self.insert_entailed(q.clone())? {
      self.update_indices_for_quad(&q);
    }
    Ok(())
  }

  /// As `materialize`: a derived default-graph base quad is not entailed.
  pub(super) fn entail_unless_base(&mut self, q: Quad) -> Result<(), ReasoningError<D::Error>> {
    if self.default_base_has(&q)? {
      return Ok(());
    }
    Ok(self.insert_indexed(q)?)
  }

  /// Build the subsumption / sameAs indices **without** populating the
  /// `entailed` set (the prerequisite for the backward oracle).
  ///
  /// Runs the same forward pass as [`materialize`](Self::materialize) — reset,
  /// seed, fire to fixpoint — but discards the derived triples after they have
  /// fed the indices, instead of storing them as queryable Source 2. The
  /// transitive closures of `rdfs:subClassOf` / `rdfs:subPropertyOf` /
  /// `owl:sameAs` are computed by the indices themselves, so query-layer
  /// expansion (Sources 3–6) is fully live afterwards; only the
  /// forward-materialized derivations (e.g. rdfs2-domain `rdf:type`) are
  /// absent — those are meant to be re-proven on demand by the backward engine.
  ///
  /// Leaves the layer in [`MaterializationState::IndicesReady`]:
  /// [`is_materialized`](Self::is_materialized) stays `false`, but the indices
  /// answer index-driven goals.
  ///
  /// The forward pass feeds the indices with the edges rules derive: the OWL
  /// 2 RL rules (`owl_rl_rules`) conclude subClassOf (scm-*) and sameAs
  /// (prp-fp, cls-maxc2, …) from non-index premises.
  pub fn prepare_indices(&mut self) -> Result<(), ReasoningError<D::Error>> {
    // Quantified rules need the full stratified pass (decision 4). Path rules
    // do not: they are in `backward_rules`, so Source 8 proves their heads.
    if self.strata_rules.iter().any(Rule::is_non_monotonic) {
      return self.materialize();
    }
    let (base_quads, asserted_in_scope, derived) = self.run_chaining_scoped(None)?;

    // Feed the indices from base ∪ asserted ∪ derived, but DO NOT retain the
    // derived triples in `entailed` — that is the whole point of the decouple.
    rebuild_indices(
      &mut self.class_index,
      &mut self.property_index,
      &mut self.same_as_index,
      &mut self.inverse_index,
      &mut self.reports,
      base_quads
        .iter()
        .chain(asserted_in_scope.iter())
        .chain(derived.iter()),
    );

    self.state = MaterializationState::IndicesReady;
    Ok(())
  }

  /// Reset, seed the in-scope base + asserted facts into the engine, run the
  /// Rete network to a fixpoint, and return
  /// `(base_quads, asserted_in_scope, derived)`. Shared by
  /// [`materialize_scoped`](Self::materialize_scoped) and
  /// [`prepare_indices`](Self::prepare_indices); neither the `entailed` set nor
  /// the indices are touched here — the caller owns that tail.
  ///
  /// `derived` are the fixpoint triples not already in `base ∪ asserted`,
  /// wrapped as `Quad`s in `GraphName::DefaultGraph`.
  fn run_chaining_scoped(
    &mut self,
    graph: Option<GraphNameRef<'_>>,
  ) -> Result<(Vec<Quad>, Vec<Quad>, Vec<Quad>), ReasoningError<D::Error>> {
    // -- Reset --------------------------------------------------------
    // NB: `reset()` deliberately preserves `asserted_facts` / `asserted_links`
    // / `current_scope` — that persistence is the whole point of spec A.
    self.reset()?;
    // A layer starts from its base's indices: its rules write no schema or
    // identity key, so they are final. Cloned, not shared: they are T-box and
    // identity sized, far cheaper than indexing the store, and every index
    // writer stays as is.
    if let Some(f) = &self.seed_filter {
      self.class_index = f.class_index.clone();
      self.property_index = f.property_index.clone();
      self.same_as_index = f.same_as_index.clone();
      self.inverse_index = f.inverse_index.clone();
      self.reports = f.reports.clone();
    }
    // One instant for the whole run: every Rete round, stratum and backward
    // proof until the next materialization reads this one.
    self.engine.set_now(self.pinned_now.map_or_else(Now::default, Now::pinned));

    // Record the scope so a later `add_quad` attaches to the right graph.
    self.current_scope = graph.map(GraphName::from);

    // -- 1. Seed: drain the in-scope base quads into the engine -------
    //
    // We collect first to release the borrow on `self.base` before
    // mutably borrowing `self.engine`.
    // A layer (`seed_filter`) takes only the quads its Rete rules can read,
    // plus the T-box; `base_quads` is then that seeded subset.
    let mut keep = self.seed_filter.as_ref().map(|f| f.keeper());
    let mut kept = |q: &Quad| keep.as_mut().is_none_or(|k| k(q));
    let base_quads: Vec<Quad> = self
      .base
      .quads_matching(None, None, None, graph)
      .filter(|r| r.as_ref().map_or(true, &mut kept))
      .collect::<Result<Vec<_>, _>>()
      .map_err(ReasoningError::Base)?;

    // In-scope asserted facts: when scoped to `G`, only facts minted under
    // `<G/asserted>`; when unscoped (full materialize), every asserted fact.
    let want = graph.map(|g| GraphName::NamedNode(mint_asserted_graph(&GraphName::from(g))));
    let asserted_in_scope: Vec<Quad> = self
      .asserted_facts
      .iter()
      .filter(|q| want.as_ref().is_none_or(|w| q.graph_name == *w) && kept(q))
      .cloned()
      .collect();
    drop(keep);

    let mut base_set: HashSet<Quad> = base_quads.iter().cloned().collect();
    base_set.extend(asserted_in_scope.iter().cloned());

    // The inverseOf classes declared by the facts: the engine rewrites seeds,
    // derivations and rules into their reference properties.
    for quad in base_quads.iter().chain(asserted_in_scope.iter()) {
      self.inverse_index.update_for_quad(quad);
    }

    // OWL list axioms -> generated rules, on the reset engine (before the
    // acyclicity check: report rules have existentials).
    // ponytail: only stated quads; a list axiom only rules derive is unseen.
    self.regenerate_list_rules(base_quads.iter().chain(asserted_in_scope.iter()))?;

    // Reject non-terminating existential rules before the chase (`max_derived`
    // would only stop it late). NB: after `reset()`, so a dataset re-materialized
    // with a cyclic rule loses its previous entailment before the `Err`.
    if self.rules().any(|r| !r.existentials.is_empty()) {
      let seed = || base_quads.iter().chain(asserted_in_scope.iter());
      check_jointly_acyclic(
        &self.canonical_rules(),
        &self.current_schema(seed()),
        &hierarchy_of(seed(), rdfs::SUB_CLASS_OF, "ci"),
        &hierarchy_of(seed(), rdfs::SUB_PROPERTY_OF, "pi"),
      )?;
    }

    loop {
      self.engine.set_inverse_index(self.inverse_index.clone()).map_err(ReasoningError::Engine)?;

      // Seed both base and asserted facts (the engine is graph-blind, so the
      // asserted graph tag is dropped here and the fact reasons like any other),
      // plus the declarations the inverse index entails (`q inverseOf p`,
      // `A sameAs C` from a chain), which queries answer too: rules must see
      // them, or forward and backward answers would differ.
      let declarations = self.inverse_index.entailed_declarations();
      let declarations = declarations.iter().filter(|q| !base_set.contains(q));
      for quad in base_quads
        .iter()
        .chain(asserted_in_scope.iter())
        .chain(declarations)
      {
        self.engine.assert_triple(Triple::new(
          quad.subject.clone(),
          quad.predicate.clone(),
          quad.object.clone(),
        ));
      }

      // -- 2. Run the Rete network to fixpoint -------------------------
      //
      // The engine may call back into us via `TripleSource` to check
      // triple existence.  We provide a closure that checks `base_set`
      // so the engine sees the full virtual graph.
      let mut newly_derived: Vec<Quad> = Vec::new();
      let mut typed = HashSet::new();
      let mut lifted = HashSet::new();

      loop {
        self.engine.run_to_fixpoint_with_sink(|triple| {
          let quad = Quad::new(
            triple.subject.clone(),
            triple.predicate.clone(),
            triple.object.clone(),
            GraphName::DefaultGraph,
          );
          // Deduplicate against base and against previously derived.
          if !base_set.contains(&quad) {
            newly_derived.push(quad);
          }
        })?;

        // Subclass typing for the rules, over the subClassOf closure of the
        // facts and of what the rules derived so far.
        let stated = base_quads
          .iter()
          .chain(asserted_in_scope.iter())
          .chain(newly_derived.iter());
        let classes = hierarchy_of(stated.clone(), rdfs::SUB_CLASS_OF, "rdfs9");
        let props = hierarchy_of(stated.clone(), rdfs::SUB_PROPERTY_OF, "rdfs7");
        let more_types =
          Self::assert_supertypes(&mut self.engine, &classes, stated.clone(), &mut typed);
        let more_props =
          Self::assert_superproperties(&mut self.engine, &props, stated.clone(), &mut lifted);
        // scm-sco / scm-spo for the rules: the OWL RL scm-* rules read
        // `?a rdfs:subClassOf ?b` over the closure, which the indices hold.
        // Seeded from stated subClassOf edges only: a pure `C ≡ D` seeds no
        // `C rdfs:subClassOf D` triple (scm-eqc1 is not materialized).
        // ponytail: O(edges·depth) seeds per run; seed lazily if T-boxes get huge.
        let more_edges = [(rdfs::SUB_CLASS_OF, &classes), (rdfs::SUB_PROPERTY_OF, &props)]
          .into_iter()
          .fold(false, |any, (pred, idx)| {
            let edges = stated.clone().filter(|q| q.predicate == pred);
            let key = |q: &Quad| Term::from(q.subject.clone());
            let make = |q: &Quad, sup: &Term| {
              (*sup != key(q)).then(|| Triple::new(q.subject.clone(), pred, sup.clone()))
            };
            Self::assert_ancestors(&mut self.engine, idx, edges, &mut lifted, key, make) | any
          });
        if !(more_types || more_props || more_edges) {
          break;
        }
      }

      // A rule derived a new inverseOf declaration: what ran was rewritten
      // with a stale index, so run again from the seeds with the grown one.
      // The index only grows (finitely many properties), so this ends.
      let generation = self.inverse_index.generation();
      for quad in &newly_derived {
        self.inverse_index.update_for_quad(quad);
      }
      if self.inverse_index.generation() == generation {
        return Ok((base_quads, asserted_in_scope, newly_derived));
      }
      self.engine.reset()?;
    }
  }

  /// Returns `true` when `materialize` has been called and nothing has
  /// changed since (no new rules, no stale `add_quad`).
  pub fn is_materialized(&self) -> bool {
    self.state == MaterializationState::Current
  }

  /// Returns `true` when the entailed set may be out of date.
  pub fn is_stale(&self) -> bool {
    self.state == MaterializationState::Stale
  }
}

// -- Incremental assertion ----------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Assert a new ground quad and (if already materialized) propagate it
  /// incrementally through the Rete network.
  ///
  /// If not yet materialized the triple is buffered in the engine and
  /// will participate in the next `materialize()` call.
  ///
  /// **The passed quad's `graph_name` is ignored.** The fact is persisted into
  /// the asserted graph minted from the *current scope* — i.e. the graph last
  /// passed to [`materialize_graph`](Self::materialize_graph), or the default
  /// graph after a plain [`materialize`](Self::materialize). To assert a
  /// "global" fact after scoping to a graph, call `materialize()` first to
  /// reset the scope to default.
  pub fn add_quad(&mut self, quad: Quad) -> Result<(), ReasoningError<D::Error>> {
    // -- Persist (spec A): store the fact in the asserted graph minted from
    // the current scope, plus a one-time provenance link, so it survives the
    // next `reset()` / `materialize*`.
    let source = self
      .current_scope
      .clone()
      .unwrap_or(GraphName::DefaultGraph);
    let asserted_graph = mint_asserted_graph(&source);
    let fact = Quad::new(
      quad.subject.clone(),
      quad.predicate.clone(),
      quad.object.clone(),
      GraphName::NamedNode(asserted_graph.clone()),
    );
    if !self.asserted_facts.contains(&fact) {
      self.asserted_facts.push(fact);
    }
    let link = Quad::new(
      asserted_graph,
      NamedNode::new_unchecked(ASSERTED_FROM_IRI),
      source_graph_node(&source),
      GraphName::NamedNode(NamedNode::new_unchecked(ASSERTED_META_IRI)),
    );
    if !self.asserted_links.contains(&link) {
      self.asserted_links.push(link);
    }

    let scope = self.current_scope.clone();
    if self.propagate_added(&quad, scope.as_ref())? == Maintained::NeedsMaterialize {
      return self.materialize();
    }
    Ok(())
  }

  /// Maintain `entailed` after the caller inserted `t`'s default-graph quad
  /// into `base`. Never materializes; `asserted_facts` untouched.
  ///
  /// As `materialize`, only the exact default-graph base quad leaves
  /// `entailed`; other canonical forms of `t` are different quads and stay.
  /// Precondition: `current_scope` is None or DefaultGraph. The strata
  /// re-solve reads the default graph only, as `retract_base_triple`.
  pub fn assert_base_triple(&mut self, t: &Triple) -> Result<Maintained, ReasoningError<D::Error>> {
    if self.state != MaterializationState::Current {
      self.mark_stale();
      return Ok(Maintained::NeedsMaterialize);
    }
    let q = t.clone().in_graph(GraphName::DefaultGraph);
    self.entailed.remove(&q);
    self.propagate_added(&q, Some(&GraphName::DefaultGraph)).inspect_err(|_| self.mark_stale())
  }

  /// Feed a new stated quad to the Rete and indices and propagate it.
  /// Never materializes: a recompute trigger marks stale and returns
  /// `NeedsMaterialize`. Not Current: the quad is only buffered (`Incremental`).
  /// `base`: the stated graph the strata re-solve reads (`eval_strata`).
  fn propagate_added(&mut self, quad: &Quad, base: Option<&GraphName>) -> Result<Maintained, ReasoningError<D::Error>> {
    let inverse_generation = self.inverse_index.generation();
    // A new T-box fact changes the schema `remove_quad`'s recursion check
    // instantiates rules with (hierarchy edges re-materialize, which resets it).
    if is_tbox_quad(quad) {
      self.recursion = None;
    }
    self.engine.assert_triple(Triple::new(
      quad.subject.clone(),
      quad.predicate.clone(),
      quad.object.clone(),
    ));
    self.update_indices_for_quad(quad);

    // A list axiom (or a cell of a walked list) changes the generated rules.
    // ponytail: a bulk T-box load through `add_quad` re-materializes once per
    // such quad; build the base and `materialize` once for bulk loads.
    if self.stale_if(self.owl_lists.as_ref().is_some_and(|s| s.touches(quad))) {
      return Ok(Maintained::NeedsMaterialize);
    }

    // A new inverseOf class changes the reference form of the entailed
    // triples and of the compiled rules: re-materializing is the
    // recanonicalization (idempotent, the index is rebuilt from the facts).
    if self.stale_if(self.inverse_index.generation() != inverse_generation) {
      return Ok(Maintained::NeedsMaterialize);
    }

    if self.state == MaterializationState::Current && !self.strata_rules.is_empty() {
      match self.add_quad_stratified(quad, base) {
        Ok(true) => return Ok(Maintained::Incremental),
        Ok(false) => {}
        Err(e) => {
          self.mark_stale();
          return Err(e);
        }
      }
      self.mark_stale();
      return Ok(Maintained::NeedsMaterialize);
    }

    // A new hierarchy edge reseeds the rules: recompute.
    if self.stale_if(is_hierarchy_edge(quad.predicate.as_ref())) {
      return Ok(Maintained::NeedsMaterialize);
    }
    if self.state == MaterializationState::Current {
      // Incremental: run only the delta.
      let new_quads = self.run_delta(vec![quad.clone()])?;

      let new_edge = new_quads
        .iter()
        .any(|q| is_hierarchy_edge(q.predicate.as_ref()));
      if new_quads.iter().any(is_tbox_quad) {
        self.recursion = None;
      }
      for q in new_quads {
        self.entail_unless_base(q)?;
      }
      // A derived inverseOf declaration or hierarchy edge: recompute as above.
      if new_edge || self.inverse_index.generation() != inverse_generation {
        self.mark_stale();
        return Ok(Maintained::NeedsMaterialize);
      }
      // State remains Current — incremental update keeps us consistent.
    }
    // If Never or Stale, the triple is simply buffered in the engine.
    self.class_index.rebuild();
    self.property_index.rebuild();

    Ok(Maintained::Incremental)
  }
}

// -- Private helpers ----------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Run the Rete to fixpoint on what was fed since, with the rdfs9 / rdfs7
  /// seeds of `round` and of every quad derived (see `assert_supertypes`).
  /// Returns the derived quads.
  // ponytail: `typed` only knows this delta, so a supertype the store
  // already holds is re-seeded; the engine's `fed` drops it.
  pub(super) fn run_delta(&mut self, mut round: Vec<Quad>) -> Result<Vec<Quad>, ReasoningError<D::Error>> {
    let mut typed = HashSet::new();
    let mut lifted = HashSet::new();
    Self::assert_supertypes(&mut self.engine, &self.class_index, round.iter(), &mut typed);
    Self::assert_superproperties(&mut self.engine, &self.property_index, round.iter(), &mut lifted);
    let mut out: Vec<Quad> = Vec::new();
    loop {
      round.clear();
      self.engine.run_to_fixpoint_with_sink(|triple| {
        round.push(Quad::new(
          triple.subject.clone(),
          triple.predicate.clone(),
          triple.object.clone(),
          GraphName::DefaultGraph,
        ));
      })?;
      out.extend(round.iter().cloned());
      let more_types = Self::assert_supertypes(&mut self.engine, &self.class_index, round.iter(), &mut typed);
      let more_props = Self::assert_superproperties(&mut self.engine, &self.property_index, round.iter(), &mut lifted);
      if !(more_types || more_props) {
        return Ok(out);
      }
    }
  }

  /// When `cond` holds on a current materialization: mark stale and return
  /// true (`propagate_added`'s full-recompute triggers).
  fn stale_if(&mut self, cond: bool) -> bool {
    let hit = cond && self.state == MaterializationState::Current;
    if hit {
      self.mark_stale();
    }
    hit
  }

  /// Incrementally update indices for a single newly entailed quad.
  fn update_indices_for_quad(&mut self, quad: &Quad) {
    index_quad(
      &mut self.class_index,
      &mut self.property_index,
      &mut self.same_as_index,
      &mut self.inverse_index,
      &mut self.reports,
      quad,
    );
  }

  /// rdfs9 for the rules. Queries answer subclass typing virtually
  /// ([`expand_type_hierarchy`](Self::expand_type_hierarchy)), but a rule over
  /// `?a a Animal` must also fire for a Dog: assert into `engine` `x a S` for
  /// each `x a C` of `stated` and each superclass `S` of `C` in `classes`,
  /// unless `typed` (the types stated or asserted so far) has it. Returns
  /// whether anything was asserted. The supertypes are seeds, not derived
  /// triples: they never reach `entailed`.
  fn assert_supertypes<'a>(
    engine: &mut ForwardChainEngine,
    classes: &SubsumptionIndex,
    stated: impl Iterator<Item = &'a Quad> + Clone,
    typed: &mut HashSet<(NamedOrBlankNode, Term)>,
  ) -> bool {
    let types = stated.filter(|q| q.predicate == rdf::TYPE);
    typed.extend(types.clone().map(|q| (q.subject.clone(), q.object.clone())));
    let mut any = false;
    for q in types {
      for t in type_seeds(classes, &q.subject, &q.object) {
        if typed.insert((t.subject.clone(), t.object.clone())) {
          engine.assert_triple(t);
          any = true;
        }
      }
    }
    any
  }

  /// rdfs7 for the rules, like [`assert_supertypes`](Self::assert_supertypes):
  /// assert into `engine` `s q o` for each `s p o` of `stated` and each
  /// super-property `q` of `p` in `props`, unless `lifted` has it. Returns
  /// whether anything was asserted. Seeds only, never `entailed`: queries
  /// answer them through Source 5.
  fn assert_superproperties<'a>(
    engine: &mut ForwardChainEngine,
    props: &SubsumptionIndex,
    stated: impl Iterator<Item = &'a Quad>,
    lifted: &mut HashSet<Triple>,
  ) -> bool {
    let mut any = false;
    for q in stated {
      for t in property_seeds(props, &q.subject, &q.predicate, &q.object) {
        if lifted.insert(t.clone()) {
          engine.assert_triple(t);
          any = true;
        }
      }
    }
    any
  }

  /// Whether `q`'s triple is a default-graph base quad under the current scope:
  /// `materialize` keeps such derived triples out of `entailed` (its `base_set`
  /// holds the in-scope base quads, so only the default graph matches).
  pub(super) fn default_base_has(&self, q: &Quad) -> Result<bool, ReasoningError<D::Error>> {
    if !matches!(self.current_scope, None | Some(GraphName::DefaultGraph)) {
      return Ok(false);
    }
    Ok(self.base.quads_matching(
      Some(q.subject.as_ref()),
      Some(q.predicate.as_ref()),
      Some(q.object.as_ref()),
      Some(GraphNameRef::DefaultGraph),
    ).next().transpose().map_err(ReasoningError::Base)?.is_some())
  }

  /// For each quad `q` of `stated` and each ancestor `a` of `key(q)` in `idx`,
  /// assert `make(q, a)` into `engine` unless `seen` has it. Returns whether
  /// anything was asserted. Seeds only, never `entailed`.
  fn assert_ancestors<'a>(
    engine: &mut ForwardChainEngine,
    idx: &SubsumptionIndex,
    stated: impl Iterator<Item = &'a Quad>,
    seen: &mut HashSet<Triple>,
    key: impl Fn(&Quad) -> Term,
    make: impl Fn(&Quad, &Term) -> Option<Triple>,
  ) -> bool {
    let mut any = false;
    for q in stated {
      for t in idx.ancestors(&key(q)).into_iter().flatten().filter_map(|a| make(q, a)) {
        if seen.insert(t.clone()) {
          engine.assert_triple(t);
          any = true;
        }
      }
    }
    any
  }
}

// -- Free helpers -------------------------------------------------------------

/// Rebuild all three indices from an iterator over quads.
fn rebuild_indices<'a>(
  class_index: &mut SubsumptionIndex,
  property_index: &mut SubsumptionIndex,
  same_as_index: &mut SameAsIndex,
  inverse_index: &mut InverseIndex,
  reports: &mut HashSet<Triple>,
  quads: impl Iterator<Item = &'a Quad>,
) {
  for quad in quads {
    index_quad(class_index, property_index, same_as_index, inverse_index, reports, quad);
  }

  class_index.rebuild();
  property_index.rebuild();
  // SameAsIndex computes equivalence classes on insert; no separate
  // closure step needed (union-find).
}

/// Feed one quad to the index it belongs to (no closure rebuild): the one
/// per-quad dispatch of [`rebuild_indices`] and the incremental path.
fn index_quad(
  class_index: &mut SubsumptionIndex,
  property_index: &mut SubsumptionIndex,
  same_as_index: &mut SameAsIndex,
  inverse_index: &mut InverseIndex,
  reports: &mut HashSet<Triple>,
  quad: &Quad,
) {
  if is_report_predicate(quad.predicate.as_str()) {
    reports.insert(Triple::new(quad.subject.clone(), quad.predicate.clone(), quad.object.clone()));
    return;
  }
  // Filters its own predicates (owl:inverseOf, owl:equivalentProperty).
  inverse_index.update_for_quad(quad);
  class_edges(class_index, quad);
  if quad.predicate == rdfs::SUB_PROPERTY_OF {
    add_hierarchy_edge(property_index, quad);
  } else if quad.predicate == owl::SAME_AS {
    if let (Some(a), b) = (
      as_term_node_from_subject(quad.subject.as_ref()),
      quad.object.as_ref(),
    ) {
      same_as_index.merge(a, b);
    }
  }
}

/// [`hierarchy_preds`]: edges the subsumption indices own, never lifted or
/// re-propagated by rdfs7.
pub(super) fn is_hierarchy_edge(p: NamedNodeRef) -> bool {
  hierarchy_preds().contains(&p.as_str())
}

/// rdfs9 seeds of the fact `s a c` for the rules: `s a S` for each strict
/// superclass `S` of `c` in `classes`. Seeds feed the Rete only, never `entailed`.
pub(super) fn type_seeds(classes: &SubsumptionIndex, s: &NamedOrBlankNode, c: &Term) -> Vec<Triple> {
  let sups = classes.ancestors(c).into_iter().flatten().filter(|sup| *sup != c);
  sups.map(|sup| Triple::new(s.clone(), rdf::TYPE, sup.clone())).collect()
}

/// rdfs7 seeds of the fact `s p o` for the rules: `s q o` for each
/// super-property `q` of `p` in `props` that is a [`lift_target`].
pub(super) fn property_seeds(props: &SubsumptionIndex, s: &NamedOrBlankNode, p: &NamedNode, o: &Term) -> Vec<Triple> {
  let sups = props.ancestors(&Term::NamedNode(p.clone())).into_iter().flatten();
  sups.filter_map(|sup| lift_target(p, sup)).map(|q| Triple::new(s.clone(), q.clone(), o.clone())).collect()
}

/// Every rdfs9 / rdfs7 seed the rules get from the stated or derived fact `t`
/// (hierarchy-edge seeds aside: edges never leave by counting).
pub(super) fn seeds_of(classes: &SubsumptionIndex, props: &SubsumptionIndex, t: &Triple) -> Vec<Triple> {
  let mut out = property_seeds(props, &t.subject, &t.predicate, &t.object);
  if t.predicate == rdf::TYPE {
    out.extend(type_seeds(classes, &t.subject, &t.object));
  }
  out
}

/// `sup` as an rdfs7 lift target of property `p`: not `p` itself (a cycle's
/// self-ancestor) and not a hierarchy edge, which belongs to its own index.
pub(super) fn lift_target<'a>(p: &NamedNode, sup: &'a Term) -> Option<&'a NamedNode> {
  match sup {
    Term::NamedNode(s) if s != p && !is_hierarchy_edge(s.as_ref()) => Some(s),
    _ => None,
  }
}

/// Class-hierarchy edges of one quad (other predicates are ignored):
/// `C rdfs:subClassOf D`, or `C owl:equivalentClass D` as `C ⊑ D` and
/// `D ⊑ C`. A blank side counts: `C ≡ [ owl:intersectionOf (A B) ]` types
/// `C` what cls-int1 types the blank class expression (OWL RL step 4).
fn class_edges(idx: &mut SubsumptionIndex, quad: &Quad) {
  if quad.predicate.as_str() == owl::EQUIVALENT_CLASS {
    let (c, d) = (quad.subject.as_ref().into(), quad.object.as_ref());
    if !d.is_literal() {
      idx.add_direct(c, d);
      idx.add_direct(d, c);
    }
  } else if quad.predicate == rdfs::SUB_CLASS_OF {
    add_hierarchy_edge(idx, quad);
  }
}

/// Record `quad` (`sub ⊑ sup`) in `idx`. A blank-node subject counts: OWL
/// restrictions are usually blank nodes (`_:r rdfs:subClassOf :C`).
fn add_hierarchy_edge(idx: &mut SubsumptionIndex, quad: &Quad) {
  idx.add_direct(quad.subject.as_ref().into(), quad.object.as_ref());
}

/// Subsumption index over the `pred` edges of `stated`; the class hierarchy
/// (`pred` = `rdfs:subClassOf`) also takes `owl:equivalentClass` edges.
fn hierarchy_of<'a>(
  stated: impl Iterator<Item = &'a Quad>,
  pred: NamedNodeRef,
  label: &str,
) -> SubsumptionIndex {
  let mut idx = SubsumptionIndex::new(label);
  for quad in stated {
    if pred == rdfs::SUB_CLASS_OF {
      class_edges(&mut idx, quad);
    } else if quad.predicate == pred {
      add_hierarchy_edge(&mut idx, quad);
    }
  }
  idx.rebuild();
  idx
}

fn as_term_node_from_subject(subject: NamedOrBlankNodeRef) -> Option<TermRef> {
  match subject {
    NamedOrBlankNodeRef::NamedNode(nn) => Some(TermRef::NamedNode(nn)),
    _ => None,
  }
}

/// `run_strata`'s stratification step: `rules` in reference form (a rule writing
/// `?y r ?x` feeds one reading `?x q ?y` when `q inverseOf r`), over `schema`.
fn stratify_canonical<'r>(
  rules: impl Iterator<Item = &'r Rule>,
  inverse: &InverseIndex,
  schema: &Schema,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> Result<Strata, StratifyError> {
  let all: Vec<Rule> = rules.map(|r| inverse.canonicalize_rule(r)).collect();
  stratify(&all, schema, classes, props)
}

/// Why [`stratify_tbox`] gave no verdict, or its verdict.
#[derive(Debug, thiserror::Error)]
pub enum StratifyTboxError {
  /// The T-box does not parse: no verdict.
  #[error("T-box: {0}")]
  Parse(String),
  /// The rules cannot be stratified.
  #[error(transparent)]
  Stratify(#[from] StratifyError),
}

/// The stratification `materialize` would compute for `rules` over the Turtle
/// T-box `tbox_ttl` alone: no data, no materialization. Same schema, hierarchy
/// indices and `owl:inverseOf` canonicalization as `run_strata`, except that
/// T-box facts only rules derive are unseen (a miss, never a false cycle).
/// Under `profile.owl` the rules generated from the T-box list axioms
/// (`rules::owl_lists`) are stratified too; `rules` are the caller's.
pub fn stratify_tbox(rules: &[Rule], tbox_ttl: &str, profile: &RuleProfile) -> Result<Strata, StratifyTboxError> {
  use oxrdfio::{RdfFormat, RdfParser};
  let quads = RdfParser::from_format(RdfFormat::Turtle)
    .for_slice(tbox_ttl.as_bytes())
    .collect::<Result<Vec<Quad>, _>>()
    .map_err(|e| StratifyTboxError::Parse(e.to_string()))?;
  let mut classes = SubsumptionIndex::new("ci");
  let mut props = SubsumptionIndex::new("pi");
  let mut inverse = InverseIndex::new();
  rebuild_indices(&mut classes, &mut props, &mut SameAsIndex::new(), &mut inverse, &mut HashSet::new(), quads.iter());
  // Malformed lists generate no rule (no false cycle); their errors are
  // reported by the dataset, not here.
  let generated = profile.owl.then(|| OwlListState::new(profile.keep).generate(quads.iter()).rules).unwrap_or_default();
  Ok(stratify_canonical(rules.iter().chain(&generated), &inverse, &Schema::from_quads(&quads), &classes, &props)?)
}

/// A reasoning profile: RDFS and/or OWL built-ins, filtered by name with
/// `keep`. The one argument shape of [`ReasoningDataset::add_builtin_profile`]
/// and [`stratify_tbox`], so the two cannot drift apart.
pub struct RuleProfile<'a> {
  pub rdfs: bool,
  pub owl: bool,
  pub keep: &'a dyn Fn(&str) -> bool,
}

fn keep_all(_: &str) -> bool {
  true
}

impl RuleProfile<'_> {
  /// Every built-in rule of `(rdfs, owl)`.
  pub fn all(rdfs: bool, owl: bool) -> RuleProfile<'static> {
    RuleProfile { rdfs, owl, keep: &keep_all }
  }

  /// [`builtin_rules`] of this profile (not the generated list rules).
  pub fn builtin_rules(&self) -> Vec<Rule> {
    builtin_rules(self.rdfs, self.owl, self.keep)
  }
}

/// The built-in rules of a reasoning profile, in load order: RDFS, then
/// OWL-simple, OWL 2 RL (`owl_rl_rules`) and its inconsistency rules
/// (`owl_inconsistency_rules`); RDFS and OWL 2 RL rules are those
/// `keep` accepts, by name.
pub fn builtin_rules(rdfs: bool, owl: bool, keep: impl Fn(&str) -> bool) -> Vec<Rule> {
  let mut out: Vec<Rule> = Vec::new();
  if rdfs {
    out.extend(crate::rdfs_rules().into_iter().filter(|r| keep(&r.name)));
  }
  if owl {
    out.extend(crate::owl_simple_rules());
    out.extend(crate::owl_rl_rules().into_iter().filter(|r| keep(&r.name)));
    out.extend(crate::owl_inconsistency_rules().into_iter().filter(|r| keep(&r.name)));
  }
  out
}

#[cfg(test)]
mod stratify_tbox_tests {
  use super::*;

  /// Counts the `C`s and writes the count with `p`: reads `a C` under an
  /// aggregate. Guarded by `?c ex:q ?x`, not `?c a ex:C`: the domain rule's
  /// `?c a ex:C` would otherwise be an echo of a premise (no cycle).
  const COUNT_RULE: &str = "@prefix ex: <http://e/> .\n@prefix log: <http://www.w3.org/2000/10/swap/log#> .\n\
    @prefix list: <http://www.w3.org/2000/10/swap/list#> .\n\
    { ?c ex:q ?x . ( ?o { ?o a ex:C } ?l ) log:collectAllIn ?_scope . ?l list:length ?n . } => { ?c ex:p ?n } .\n";

  fn rules() -> Vec<Rule> {
    let mut r = builtin_rules(true, false, |_| true);
    r.extend(crate::load_n3_rules_from_str(COUNT_RULE).expect("n3").0);
    r
  }

  #[test]
  fn stratify_tbox_domain_closes_aggregate_cycle() {
    let ttl = "<http://e/p> <http://www.w3.org/2000/01/rdf-schema#domain> <http://e/C> .";
    assert!(matches!(stratify_tbox(&rules(), ttl, &RuleProfile::all(false, false)), Err(StratifyTboxError::Stratify(_))));
  }

  #[test]
  fn stratify_tbox_without_domain_is_ok() {
    assert!(stratify_tbox(&rules(), "", &RuleProfile::all(false, false)).is_ok());
  }

  #[test]
  fn stratify_tbox_broken_turtle_is_parse_error() {
    assert!(matches!(stratify_tbox(&rules(), "<<<", &RuleProfile::all(false, false)), Err(StratifyTboxError::Parse(_))));
  }

  #[test]
  fn builtin_rules_filters_rdfs_and_appends_owl() {
    let names: Vec<String> =
      builtin_rules(true, true, |n| crate::rule_kept(false, n)).into_iter().map(|r| r.name.to_string()).collect();
    assert!(!names.iter().any(|n| crate::DOMAIN_RANGE_RULES.contains(&n.as_str())));
    assert!(names.iter().any(|n| n == "owl-sameAs-sym"));
    assert!(names.iter().any(|n| n == "cls-svf1"));
    assert!(!names.iter().any(|n| crate::VALUE_TYPING_RULES.contains(&n.as_str())));
    assert!(!names.iter().any(|n| crate::SAME_AS_RULES.contains(&n.as_str())));
    let all: Vec<String> = builtin_rules(true, true, |_| true).into_iter().map(|r| r.name.to_string()).collect();
    assert!(crate::VALUE_TYPING_RULES.iter().all(|v| all.iter().any(|n| n == v)));
    assert!(builtin_rules(false, false, |_| true).is_empty());
  }
}
