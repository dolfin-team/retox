use std::convert::identity;

use oxrdf::{
  GraphName, GraphNameRef, NamedNode, NamedNodeRef, NamedOrBlankNode, NamedOrBlankNodeRef, Quad,
  QuadRef, Term, TermRef, Triple,
  vocab::{rdf, rdfs},
};
use rdfs_hierarchy::SubsumptionIndex;

use crate::engine::explain::why_not::{
  FailNode, FailProvenance, NearMiss, Step, WalkError, Walker, WhyNot, WhyNotOptions, WhyNotQuery,
};
use crate::engine::explain::{ClosureKind, Just, OracleProvenance, Proof, bfs_chain};
use crate::engine::origin::Origin;
use crate::{
  BackwardChainEngine, Rule,
  model::dataset::{Dataset, matches_pattern},
  owl,
};

use super::strata::is_hierarchy_edge;
use super::{MaterializationState, ReasoningDataset, ReasoningError};

// -- Backward-chaining engine construction ------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Rule provenance for backward chaining (Source 8) — the rules loaded on
  /// this dataset, **not** a hardcoded `rdfs_rules()` + `owl_simple_rules()`
  /// preset.
  ///
  /// # Decision
  ///
  /// Backward chaining must reason over the *same* rule set forward
  /// materialization does, because the P5/D7 acceptance gate requires
  /// `prove(?s ?p ?o)` to enumerate exactly the triple set `materialize()`
  /// produces. Forward chaining fires the rules held in `self.engine`
  /// ([`rules`](Self::rules)); sourcing the backward engine from the same place
  /// makes that parity hold *by construction*, regardless of which rules the
  /// caller actually loaded. A fixed preset would silently diverge the moment a
  /// caller adds a domain rule or omits one of the OWL presets.
  ///
  /// The rules already live in one place — `self.engine` — so no new `Vec<Rule>`
  /// field is introduced; this just clones a snapshot for the backward engine to
  /// own (it standardizes rules apart per activation, so it needs owned copies).
  ///
  /// Only the monotonic rules: the Rete rules plus the path rules of the
  /// strata. Quantifiers are sound only over a saturated oracle, never through
  /// a rule-ful backward engine; paths are, since their answers only grow
  /// across fixpoint rounds.
  ///
  /// Plus one synthetic rdfs7 lift per (rule head, strict ancestor), and per
  /// indexed edge when a rule has a variable head
  /// ([`subproperty_lifts`](super::lifts::subproperty_lifts)): forward seeds
  /// those lifts (`assert_superproperties`), so prove must too (P5/D7).
  pub(crate) fn backward_rules(&self) -> Vec<Rule> {
    let lifts = super::lifts::subproperty_lifts(self.monotonic_rules(), &self.property_index);
    self
      .monotonic_rules()
      .cloned()
      .chain(lifts)
      .map(|r| self.inverse_index.canonicalize_rule(&r))
      .collect()
  }

  /// The Rete rules plus the monotonic strata rules, as loaded.
  fn monotonic_rules(&self) -> impl Iterator<Item = &Rule> {
    self.engine.rules().chain(self.strata_rules.iter().filter(|r| !r.is_non_monotonic()))
  }

  /// Build a fresh [`BackwardChainEngine`] over `oracle` and the loaded rules
  /// ([`backward_rules`](Self::backward_rules)).
  ///
  /// # Lifecycle decision: construct per call, do not cache
  ///
  /// The engine borrows its fact oracle (`oracle: &'a O`) and owns a `RefCell`
  /// memo table. Caching an instance inside `self` would make it
  /// self-referential — the engine's oracle would borrow the very
  /// `ReasoningDataset` that stores it — which Rust's borrow checker forbids
  /// without `unsafe`/self-ref crates. So [`quads_matching`](Self::quads_matching)
  /// builds one per call instead. The cost is cheap: clone + index a
  /// handful of rules and allocate an empty table. The memo table's payoff is
  /// *within* a single [`prove`](BackwardChainEngine::prove) fixpoint anyway, so
  /// a per-call table loses nothing across calls.
  ///
  /// `oracle` is generic over any [`Dataset`] rather than tied to the concrete
  /// [`BackwardOracle`] view, so this stays independent of it: `quads_matching` passes the
  /// recursion-safe oracle (Sources 1–7, no Source 8) here; tests can pass any
  /// dataset.
  pub(crate) fn backward_engine<'a, O: Dataset>(
    &self,
    oracle: &'a O,
  ) -> BackwardChainEngine<'a, O> {
    self.engine_over(self.backward_rules(), oracle)
  }

  /// [`backward_engine`](Self::backward_engine) over an explicit rule set.
  fn engine_over<'a, O: Dataset>(&self, rules: Vec<Rule>, oracle: &'a O) -> BackwardChainEngine<'a, O> {
    BackwardChainEngine::new(rules, oracle)
      .with_max_rounds(self.max_rounds)
      .with_now(self.engine.now().clone())
      .with_units(self.engine.units().clone())
  }

  /// Lazy positive explanations of the ground `triple`, handed to `f`: an
  /// iterator of [`Proof`] trees, empty when `triple` is not derived. See
  /// [`BackwardChainEngine::explain`] for the order and laziness.
  ///
  /// The iterator borrows an engine and an oracle built for this call, so it
  /// cannot be returned; callers use it inside `f` (`ds.explain(&t, |it| ..)`).
  /// [`BackwardChainEngine::explain`] does return its cursor.
  ///
  /// Always the backward path: the materialized Source 2 keeps no history.
  /// Without quantified rules, a materialized, stale or never-prepared dataset is first switched to
  /// `IndicesReady` with [`prepare_indices`](Self::prepare_indices), which drops
  /// the entailed set (queries stay complete through Source 8; call
  /// [`materialize`](Self::materialize) again to bring Source 2 back). The
  /// engine is [`backward_engine`](Self::backward_engine) over
  /// [`BackwardOracle`] (Sources 1–7, no Source 8), as for Source 8 itself, and
  /// the oracle's answers are rebuilt as stored facts or index closures.
  ///
  /// With quantified (non-monotonic) rules, `prepare_indices` materializes
  /// fully, so the dataset is `Current` (`entailed` kept; an already current
  /// dataset is not re-materialized, so proofs use its `now`) and stays so.
  /// The quantified rules are then added as candidate rules, judged over the
  /// saturated oracle as [`why_not`](Self::why_not) does. Entailed facts are
  /// never `Fact` leaves: they are rebuilt by a rule or an index closure, and
  /// a quantified rule's node carries `NotIncludes`, `Aggregate` or `ForAll`
  /// leaves.
  ///
  /// Rule nodes carry `clock_dependent` from
  /// [`clock_dependent_rules`](Self::clock_dependent_rules) (schema- and
  /// hierarchy-aware; same limits).
  ///
  /// A `NoFixpoint` while proving, before or during `f`, is returned as `Err`.
  pub fn explain<R>(
    &mut self,
    triple: &Triple,
    f: impl FnOnce(&mut dyn Iterator<Item = Proof>) -> R,
  ) -> Result<R, ReasoningError<D::Error>> {
    let quantified = self.strata_rules.iter().any(Rule::is_non_monotonic);
    let ready = match self.state {
      MaterializationState::IndicesReady => true,
      MaterializationState::Current => quantified,
      _ => false,
    };
    if !ready {
      self.prepare_indices()?;
    }
    let clock = self.clock_dependent_rules()?.names;
    self.explain_current(triple, Vec::new(), clock, f)
  }

  /// [`explain`](Self::explain) without its readiness step, for callers that
  /// must not mutate (the clock overlay). Needs [`indices_ready`](Self::indices_ready).
  /// Candidate rules = [`proof_rules`](Self::proof_rules) + `extra` (the rules
  /// of the layer below); rule nodes in `clock` are flagged clock-dependent.
  pub(super) fn explain_current<R>(
    &self,
    triple: &Triple,
    extra: Vec<Rule>,
    clock: std::collections::BTreeSet<String>,
    f: impl FnOnce(&mut dyn Iterator<Item = Proof>) -> R,
  ) -> Result<R, ReasoningError<D::Error>> {
    debug_assert!(self.indices_ready());
    let oracle = BackwardOracle(self);
    // ponytail: in `Current` every answer is born in round 0, so "first proof
    // = shortest" is a heuristic there (may backtrack); record births from the
    // strata loop if proofs come out long.
    let mut rules = self.proof_rules();
    rules.extend(extra);
    let engine = self.engine_over(rules, &oracle);
    let mut it = engine.explain_with(triple, Box::new(BackwardOracle(self)), clock)?;
    let out = f(&mut it);
    match it.take_error() {
      Some(e) => Err(e.into()),
      None => Ok(out),
    }
  }
}

// -- Why-not -------------------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Whether [`why_not`](Self::why_not) can run without `prepare_indices`.
  pub fn indices_ready(&self) -> bool {
    matches!(self.state, MaterializationState::IndicesReady | MaterializationState::Current)
  }

  /// Why the ground `triple` is not derivable from current data and rules:
  /// the root of a lazily expandable failure tree (see the
  /// [`why_not` module](crate::engine::explain::why_not)), or
  /// [`WhyNot::Derivable`] when it is, for [`explain`](Self::explain).
  ///
  /// Needs prepared indices (`prepare_indices` or `materialize`), like any
  /// query. Always the backward path over [`BackwardOracle`] (Sources 1–7). A
  /// dataset with quantified rules is fully materialized (`Current`): the
  /// oracle then includes the entailed set, the closure every subgoal is
  /// judged against, and the quantified rules are replayed over it as
  /// `solve_heads` evaluates them.
  ///
  /// A `NoFixpoint` while proving is returned as `Err`, never as a node.
  pub fn why_not(&self, triple: &Triple) -> Result<WhyNot, ReasoningError<D::Error>> {
    self.why_not_walk(&WhyNotOptions::default(), |w| w.root(triple))
  }

  /// The node at `path` from the root of `q`: the only way to get a child.
  /// Stateless: builds a fresh engine, walks `path`, and builds only its last
  /// node. [`Step::AllFailing`] on a rule node switches that node alone to
  /// [`BlameMode::AllFailing`](crate::BlameMode::AllFailing).
  pub fn why_not_expand(
    &self,
    q: &WhyNotQuery,
    path: &[Step],
    opts: &WhyNotOptions,
  ) -> Result<FailNode, ReasoningError<D::Error>> {
    self.why_not_walk(opts, |w| w.expand(q, path))
  }

  /// The quantified (non-monotonic) strata rules in reference form: not in
  /// `backward_rules`, sound only over the saturated `Current` oracle.
  fn quantified_rules(&self) -> Vec<Rule> {
    self
      .strata_rules
      .iter()
      .filter(|r| r.is_non_monotonic())
      .map(|r| self.inverse_index.canonicalize_rule(r))
      .collect()
  }

  /// Candidate rules of positive proofs: `backward_rules`, plus the quantified
  /// rules when `Current`. Sound only because `Current` is the saturated
  /// closure: every quantified body is judged against complete answers.
  pub(super) fn proof_rules(&self) -> Vec<Rule> {
    let mut rules = self.backward_rules();
    if self.state == MaterializationState::Current {
      rules.extend(self.quantified_rules());
    }
    rules
  }

  fn why_not_walk<R>(
    &self,
    opts: &WhyNotOptions,
    f: impl FnOnce(&Walker<'_, '_, BackwardOracle<'_, D>>) -> Result<R, WalkError>,
  ) -> Result<R, ReasoningError<D::Error>> {
    if !self.indices_ready() {
      return Err(ReasoningError::ExplainUnsupported(
        "why_not needs current indices: call prepare_indices or materialize first".into(),
      ));
    }
    let oracle = BackwardOracle(self);
    let engine = self.backward_engine(&oracle);
    // Witness proofs of NegationBlocked: the same rules as `explain`.
    // ponytail: built eagerly per walk; make it a OnceCell in Walker if engine
    // setup shows up in profiles.
    let proof_engine = self.engine_over(self.proof_rules(), &oracle);
    let extra = self.quantified_rules();
    f(&Walker::new(&engine, &proof_engine, extra, &oracle, opts)).map_err(|e| match e {
      WalkError::Engine(e) => e.into(),
      WalkError::BadPath(why) => ReasoningError::ExplainUnsupported(format!("why_not: {why}")),
    })
  }
}

impl<D: Dataset> FailProvenance for BackwardOracle<'_, D> {
  fn proofs(&self) -> &dyn OracleProvenance {
    self
  }

  /// Base quads through the base's own pattern lookup, plus the asserted
  /// facts (a short in-memory list); never `entailed` nor index expansion.
  fn near_misses(&self, fact: &Triple, cap: usize) -> Vec<NearMiss> {
    let ds = self.0;
    let (s, p, o) = (fact.subject.as_ref(), fact.predicate.as_ref(), fact.object.as_ref());
    let exact = (s, p, o);
    let probes = [
      ([true, true, false], Some(s), Some(p), None),
      ([true, false, true], Some(s), None, Some(o)),
      ([false, true, true], None, Some(p), Some(o)),
    ];
    let mut out = Vec::new();
    for (matched, s, p, o) in probes {
      let asserted = ds.asserted_quads().filter(|q| matches_pattern(q, s, p, o, None)).cloned().map(Ok);
      let hits = ds
        .base
        .quads_matching(s, p, o, None)
        .chain(asserted)
        .filter_map(Result::ok)
        .filter(|q| (q.subject.as_ref(), q.predicate.as_ref(), q.object.as_ref()) != exact)
        .take(cap);
      out.extend(hits.map(|q| NearMiss {
        matched,
        origin: Origin::fallback(&q.graph_name),
        triple: Triple::from(q).to_string(),
      }));
    }
    out
  }

  fn closure(&self, kind: ClosureKind, of: &Term) -> Vec<Term> {
    let ds = self.0;
    let sorted = |it: &mut dyn Iterator<Item = Term>| {
      let mut v: Vec<Term> = it.filter(|t| t != of).collect();
      v.sort_by_cached_key(Term::to_string);
      v.dedup();
      v
    };
    match kind {
      ClosureKind::SubClassOf | ClosureKind::TypeHierarchy => {
        sorted(&mut ds.class_index.ancestors(of).into_iter().flatten().cloned())
      }
      ClosureKind::SubPropertyOf => sorted(&mut ds.property_index.ancestors(of).into_iter().flatten().cloned()),
      ClosureKind::SameAs => sorted(&mut ds.same_as_index.equivalence_class(of).into_iter()),
      ClosureKind::InverseOf => match of {
        Term::NamedNode(p) => sorted(&mut ds.inverse_index.equivalents(p).into_iter().map(|(m, _)| m.into())),
        _ => Vec::new(),
      },
    }
  }
}

// -- Backward oracle ----------------------------------------------

/// The recursion-safe view the backward engine proves against: its
/// `quads_matching` is [`ReasoningDataset::quads_matching_core`] (Sources 1–7),
/// never the public Source-8 path, so the leaf goals of
/// [`BackwardChainEngine::prove`] cannot re-enter Source 8.
///
/// Source 2 (`entailed`) is part of the core but is empty in `IndicesReady`,
/// the only state Source 8 runs in, so the oracle sees base + index expansion
/// + asserted facts: exactly the saturated-hierarchy view the engine needs.
/// `explain` / `why_not` also run it in `Current` when quantified rules are
/// loaded: the oracle then answers the whole closure.
///
/// A borrowing newtype, built per `quads_matching` call: nothing to cache or
/// invalidate, and no way to outlive the layer it views.
pub(crate) struct BackwardOracle<'a, D: Dataset>(pub(crate) &'a ReasoningDataset<D>);

impl<D: Dataset> Dataset for BackwardOracle<'_, D> {
  type Error = ReasoningError<D::Error>;

  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    // Source-8-free: route straight to the forward-sources core. A
    // variable-predicate body never reads inconsistency reports.
    super::query::without_reports(
      predicate.is_none(),
      self.0.quads_matching_core(subject, predicate, object, graph_name),
    )
  }
}

impl<D: Dataset> OracleProvenance for BackwardOracle<'_, D> {
  /// How Sources 1–7 answer the ground `fact`, mirroring
  /// [`quads_matching_core`](ReasoningDataset::quads_matching_core): stored
  /// quads (base, asserted facts and links; `entailed` is never reported as
  /// stored, even in `Current`), then each index
  /// closure with its witness from the expanders' own witness cores and its
  /// chain rebuilt by BFS over the index edges.
  ///
  /// ponytail: one shortest chain per witness; sameAs / inverseOf chains walk
  /// stored edges only, so a pair joined only through a rule-derived edge is
  /// skipped (the fact may then be `Unexplained`).
  fn oracle_justifications(&self, fact: &Triple) -> Vec<Just> {
    let ds = self.0;
    let (s, p, o) = (fact.subject.as_ref(), fact.predicate.as_ref(), &fact.object);
    let mut out: Vec<Just> = ds
      .stored_quads(Some(s), Some(p), Some(o.as_ref()))
      .into_iter()
      .map(|q| Just::stored(q.graph_name))
      .collect();
    if ds.state == MaterializationState::Never {
      return out;
    }
    let subject: Term = fact.subject.clone().into();
    let predicate: Term = fact.predicate.clone().into();

    // Sources 3 and 4: `s a D` / `s ⊑ D` lifted along `D ⊑ … ⊑ o`.
    let hierarchy = [(rdf::TYPE, ClosureKind::TypeHierarchy), (rdfs::SUB_CLASS_OF, ClosureKind::SubClassOf)];
    if let (Some((pred, kind)), Term::NamedNode(_)) = (hierarchy.into_iter().find(|(h, _)| *h == p), o) {
      for w in ds.stored_first(ds.hierarchy_witnesses(s, pred, o).collect()) {
        let Some(steps) = bfs_chain(&w.object, o, |c| ds.class_parent_edges(c))
        else {
          continue;
        };
        let w = Triple::from(w);
        out.push(match kind {
          ClosureKind::TypeHierarchy => Just::closure(kind, Some(w), steps),
          // A subClassOf witness is itself the chain's first edge.
          _ => Just::closure(kind, None, std::iter::once(w).chain(steps).collect()),
        });
      }
    }

    // Source 5 (rdfs7): `s sub o` lifted along `sub ⊑ … ⊑ p`.
    if !is_hierarchy_edge(p) {
      // A rule-derived witness is not stored in `IndicesReady`: prove it
      // (Source 8). `Current` has it in `entailed`.
      let prove = ds.state == MaterializationState::IndicesReady;
      let witnesses = ds.property_witnesses(Some(s), p, Some(o.as_ref()), prove);
      let mut stored: Vec<(NamedNode, Quad)> = Vec::new();
      let mut rest = Vec::new();
      for (sub, w) in witnesses {
        if ds.is_stored(&w) { stored.push((sub, w)) } else { rest.push((sub, w)) }
      }
      for (sub, w) in stored.into_iter().chain(rest) {
        let edges = |c: &Term| ds.parent_edges(&ds.property_index, rdfs::SUB_PROPERTY_OF, c);
        if let Some(steps) = bfs_chain(&sub.into(), &predicate, edges) {
          out.push(Just::closure(ClosureKind::SubPropertyOf, Some(w.into()), steps));
        }
      }
    }

    // Source 6: `s' p o'` with `s' ~ s`, `o' ~ o`.
    if !ds.same_as_index.is_empty() {
      let same_as = NamedNode::new_unchecked(owl::SAME_AS);
      let edges = |x: &Term| ds.stored_neighbours(x, same_as.as_ref());
      for w in ds.stored_first(ds.same_as_witnesses(&subject, &fact.predicate, o, true).collect()) {
        let w_subject: Term = w.subject.clone().into();
        if let (Some(a), Some(b)) = (bfs_chain(&w_subject, &subject, edges), bfs_chain(&w.object, o, edges)) {
          out.push(Just::closure(ClosureKind::SameAs, Some(w.into()), [a, b].concat()));
        }
      }
    }

    // owl:inverseOf / owl:equivalentProperty: a stored form under member `m`.
    let idx = &ds.inverse_index;
    let inverse_edges = |x: &Term| {
      let mut e = ds.stored_neighbours(x, NamedNodeRef::new_unchecked(owl::INVERSE_OF));
      e.extend(ds.stored_neighbours(x, NamedNodeRef::new_unchecked(owl::EQUIVALENT_PROPERTY)));
      e
    };
    for (m, swap) in idx.equivalents(&fact.predicate) {
      let form = match (swap, term_as_subject(o)) {
        (false, _) => Triple::new(fact.subject.clone(), m.clone(), o.clone()),
        (true, Some(os)) => Triple::new(os, m.clone(), subject.clone()),
        (true, None) => continue,
      };
      let held = form != *fact
        && ds
          .lookup(Some(form.subject.as_ref()), Some(m.as_ref()), Some(form.object.as_ref()), None, false, true)
          .any(|r| r.is_ok());
      if held {
        // ponytail: `p` inverse of itself (symmetric class) gets no steps.
        let steps = bfs_chain(&predicate, &m.into(), inverse_edges).unwrap_or_default();
        out.push(Just::closure(ClosureKind::InverseOf, Some(form), steps));
      }
    }
    // Declarations the inverse index entails (`q inverseOf p` from `p inverseOf q`).
    if [owl::INVERSE_OF, owl::SAME_AS].contains(&p.as_str())
      && idx.entailed_declarations().contains(&fact.clone().in_graph(GraphName::DefaultGraph))
      && let Some(steps) = bfs_chain(&subject, o, inverse_edges)
    {
      out.push(Just::closure(ClosureKind::InverseOf, None, steps));
    }
    out
  }
}

impl<D: Dataset> ReasoningDataset<D> {
  /// Stored quads matching the pattern in any graph, or only `solve_graph`
  /// while set (Sources 1 and 7: base, asserted facts and provenance links).
  fn stored_quads(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
  ) -> Vec<Quad> {
    let stored = match &self.solve_graph {
      Some(g) => self.base_matching(subject, predicate, object, Some(g.as_ref())),
      None => self.base.stored_matching(subject, predicate, object),
    };
    let mut out: Vec<Quad> = stored.filter_map(Result::ok).collect();
    out.extend(
      self
        .asserted_facts
        .iter()
        .chain(&self.asserted_links)
        .filter(|q| matches_pattern(q, subject, predicate, object, None))
        .cloned(),
    );
    out
  }

  /// Whether `q`'s triple is stored (in any graph).
  fn is_stored(&self, q: &Quad) -> bool {
    !self.stored_quads(Some(q.subject.as_ref()), Some(q.predicate.as_ref()), Some(q.object.as_ref())).is_empty()
  }

  /// Whether `quad`'s triple holds as a closure witness: [`contains_with_opts`]
  /// on `quad` itself, or one of its `owl:inverseOf` forms stored in any
  /// graph (named file graphs, minted asserted graphs). With `hierarchy`
  /// false, nothing here re-enters the class-hierarchy expanders.
  ///
  /// [`contains_with_opts`]: Self::contains_with_opts
  pub(super) fn contains_any_graph(&self, quad: QuadRef<'_>, rdfs7: bool, hierarchy: bool) -> bool {
    self.contains_with_opts(quad, rdfs7, hierarchy).is_ok_and(identity)
      || self.inverse_index.equivalent_triples(&Triple::from(quad.into_owned())).into_iter().any(|f| {
        !self.stored_quads(Some(f.subject.as_ref()), Some(f.predicate.as_ref()), Some(f.object.as_ref())).is_empty()
      })
  }

  /// `quads` with the stored ones first, each part in N-Triples order: closure
  /// witnesses come from hash sets, and a stored witness gives the shortest
  /// proof.
  fn stored_first(&self, mut quads: Vec<Quad>) -> Vec<Quad> {
    quads.sort_by_cached_key(|q| (!self.is_stored(q), q.to_string()));
    quads
  }

  /// The direct-parent edges `c pred parent` of `c` in a subsumption index.
  fn parent_edges(&self, idx: &SubsumptionIndex, pred: NamedNodeRef<'_>, c: &Term) -> Vec<(Term, Triple)> {
    let Some(child) = term_as_subject(c) else { return Vec::new() };
    idx
      .direct_parents(c)
      .into_iter()
      .flatten()
      .map(|d| (d.clone(), Triple::new(child.clone(), pred, d.clone())))
      .collect()
  }

  /// [`parent_edges`](Self::parent_edges) of the class index, each step the
  /// fact that made the edge: `c rdfs:subClassOf d` when a flat source holds
  /// it, else the `owl:equivalentClass` between `c` and `d`, either
  /// direction, when it holds (proved by the rules in `IndicesReady`: a
  /// derived equivalence is not in `entailed` there). Otherwise the
  /// `rdfs:subClassOf` step stays, for Source 8 to prove.
  fn class_parent_edges(&self, c: &Term) -> Vec<(Term, Triple)> {
    let eqc = NamedNodeRef::new_unchecked(owl::EQUIVALENT_CLASS);
    let prove = self.state == MaterializationState::IndicesReady;
    let flat = |t: &Triple| self.contains_any_graph(t.as_ref().in_graph(GraphNameRef::DefaultGraph), true, false);
    let eqc_holds = |t: &Triple| {
      let (s, o) = (t.subject.as_ref(), t.object.as_ref());
      self.lookup(Some(s), Some(eqc), Some(o), None, prove, false).any(|r| r.is_ok())
    };
    self
      .parent_edges(&self.class_index, rdfs::SUB_CLASS_OF, c)
      .into_iter()
      .map(|(d, t)| {
        if flat(&t) {
          return (d, t);
        }
        let forward = Triple::new(t.subject.clone(), eqc, d.clone());
        let backward = term_as_subject(&d).map(|ds| Triple::new(ds, eqc, c.clone()));
        let step = [Some(forward), backward].into_iter().flatten().find(|e| eqc_holds(e)).unwrap_or(t);
        (d, step)
      })
      .collect()
  }

  /// The stored `pred` edges touching `x`, either direction, as written.
  fn stored_neighbours(&self, x: &Term, pred: NamedNodeRef<'_>) -> Vec<(Term, Triple)> {
    let mut out = Vec::new();
    if let Some(xs) = term_as_subject(x) {
      for q in self.stored_quads(Some(xs.as_ref()), Some(pred), None) {
        let t = Triple::from(q);
        out.push((t.object.clone(), t));
      }
    }
    for q in self.stored_quads(None, Some(pred), Some(x.as_ref())) {
      let t = Triple::from(q);
      out.push((t.subject.clone().into(), t));
    }
    out
  }
}

// -- Free helpers -------------------------------------------------------------

/// A term as a subject: `None` for a literal or a triple term.
fn term_as_subject(t: &Term) -> Option<NamedOrBlankNode> {
  match t {
    Term::NamedNode(n) => Some(n.clone().into()),
    Term::BlankNode(b) => Some(b.clone().into()),
    _ => None,
  }
}
