//! Incremental retraction of asserted facts by counting.
//!
//! B. Motik, Y. Nenov, R. Piro, I. Horrocks, "Maintenance of datalog
//! materialisations revisited", Artificial Intelligence 269 (2019): the
//! counting algorithm. Each rule-derived triple carries the number of rule
//! instances deriving it (`ForwardChainEngine::known`, taken at the terminals
//! before deduplication). Removing a fact retracts it from the Rete; every rule
//! instance that stops firing decrements its heads, and a head that reaches 0
//! and is not stated leaves in turn (a worklist, so A → B → C retracts fully).
//!
//! Counting alone is sound only when no fact the removal reaches supports
//! itself through a cycle. A fact on a key a recursive rule instance writes
//! ([`RecursionInfo`]) that loses a derivation is therefore over-deleted
//! whatever its count, and re-fed at the end if a live instance still derives
//! it (DRed's overdelete / rederive, the count as rederive test). Stratum
//! heads are cut and re-solved from the lowest stratum reading a retracted
//! key (strata.rs module doc). T-box, hierarchy, identity and list-axiom facts,
//! and T-box writers reachable from the fact, re-materialize like `add_quad`'s
//! recompute triggers.
//!
//! Counting is always on: its cost is a `u32` per derived triple in place of
//! a set entry, plus the lazily built [`RecursionInfo`]. Measured with
//! `examples/measure_materialize.rs` (release, median of 3, 2026-12-09):
//!
//! | fixture                      | `materialize` HEAD → counting | peak RSS HEAD → counting | `remove_quad` 1st / 2nd |
//! |------------------------------|-------------------------------|--------------------------|-------------------------|
//! | RDFS, 20k instances, 40k links | 4.22 s → 4.55 s (+8 %)      | 2366 → 2369 MiB          | 0.40 s / 0.37 s         |
//! | OWL 2 RL, 2k instances       | 5.38 s → 5.67 s (+5.5 %)      | 4313 → 4317 MiB          | 1.83 s / 2.38 s         |
//!
//! Both removals took the counting path. Their cost was the O(memory)
//! `retain` + re-index of big alpha memories (`?x ?p ?y`) per retracted triple.
//! The Rete memories remove in O(1) (tombstones, `rete::beta::Memory`)
//! and update their join indexes in place, so a removal costs the tokens it
//! touches (2026-12-10, same fixtures; `materialize` unchanged):
//!
//! | fixture                        | `remove_quad` 1st / 2nd before → after |
//! |--------------------------------|----------------------------------------|
//! | RDFS, 20k instances, 40k links | 0.39 s / 0.37 s → 0.38 s / 0.004 s     |
//! | OWL 2 RL, 2k instances         | 1.77 s / 2.26 s → 0.98 s / 0.003 s     |
//!
//! The first removal pays one-time O(memory) builds: each touched memory's
//! position map (built lazily so `materialize` never pays it) and join indexes.

use std::collections::HashSet;

use oxrdf::{GraphName, NamedNode, NamedOrBlankNodeRef, Quad, Term, Triple, vocab::rdf};

use crate::{
  model::{dataset::Dataset, vocab::inconsistency::is_report_predicate},
  rules::stratify::{Key, Reach, fact_key, is_identity_key, is_tbox_quad, recursive_rules},
};

use super::{
  MaterializationState, ReasoningDataset, ReasoningError, mint_asserted_graph,
  strata::{is_hierarchy_edge, lift_target, seeds_of},
};

/// Why [`ReasoningDataset::remove_quad`] re-materialized instead of counting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum FallbackReason {
  /// `rdfs:subClassOf` / `rdfs:subPropertyOf` / `owl:equivalentClass`: the
  /// hierarchy every seed and the recursion check read.
  Hierarchy,
  /// Another T-box fact: the schema rules are instantiated with.
  TBox,
  /// `owl:sameAs` / `owl:inverseOf` / `owl:equivalentProperty`: they
  /// canonicalize terms (`SameAsIndex`, `InverseIndex`).
  Identity,
  /// An OWL list axiom or list cell: it changes the generated rules.
  ListAxiom,
  /// A rule instance writing a T-box read is reachable from the fact: a cycle
  /// through it is invisible to the recursion analysis.
  TBoxWriter,
  /// The cascade met a fact of one of the kinds above (backstop).
  Cascade,
}

/// The path the last `remove_quad` took (recorded in tests only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Removal {
  Counting,
  /// Not materialized: only `asserted_facts` changed.
  Deferred,
  Fallback(FallbackReason),
  /// Over-delete / rederive: `cut` = the stratum recomputed from, `scc` = a
  /// recursive rule instance was reachable.
  Recompute { cut: Option<usize>, scc: bool },
}

/// What [`ReasoningDataset::retract_base_triple`] /
/// [`ReasoningDataset::assert_base_triple`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maintained {
  /// `entailed` and the Rete now match the edited base; state stays Current.
  Incremental,
  /// The caller must `materialize`. State is Stale, or it was Never/Stale
  /// already (`mark_stale` only changes Current/IndicesReady).
  NeedsMaterialize,
}

pub(super) fn quad_of(t: &Triple) -> Quad {
  t.clone().in_graph(GraphName::DefaultGraph)
}

impl<D: Dataset> ReasoningDataset<D> {
  /// Retract an asserted fact, mirroring [`add_quad`](Self::add_quad)'s scope
  /// rules: **the passed quad's graph name is ignored**, the fact is looked up
  /// in the asserted graph minted from the current scope, and that graph's
  /// provenance link goes once no fact remains under it.
  ///
  /// A quad that is not an asserted fact there (e.g. only in `base`, which is
  /// immutable) is refused with [`ReasoningError::NotAsserted`] and nothing
  /// changes. Not materialized: only the asserted fact goes; the next
  /// `materialize` reflects it.
  ///
  /// Materialized: incremental (module doc), except for a T-box or hierarchy
  /// edge, an identity fact, a list axiom or a reachable T-box writer, which
  /// re-materialize.
  pub fn remove_quad(&mut self, quad: Quad) -> Result<(), ReasoningError<D::Error>> {
    let source = self.current_scope.clone().unwrap_or(GraphName::DefaultGraph);
    let graph = mint_asserted_graph(&source);
    let t = Triple::new(quad.subject.clone(), quad.predicate.clone(), quad.object.clone());
    let fact = t.clone().in_graph(graph.clone());
    let Some(at) = self.asserted_facts.iter().position(|q| *q == fact) else {
      return Err(ReasoningError::NotAsserted(quad));
    };
    self.asserted_facts.remove(at);
    if !self.asserted_facts.iter().any(|q| q.graph_name == fact.graph_name) {
      self.asserted_links.retain(|l| l.subject.as_ref() != NamedOrBlankNodeRef::NamedNode(graph.as_ref()));
    }

    if self.state != MaterializationState::Current {
      self.mark_stale();
      self.record(|| Removal::Deferred);
      return Ok(());
    }
    if let Some(r) = self.forces_recompute(&t) {
      return self.fallback(r);
    }
    let scope = self.current_scope.clone();
    match self.retract_maintained(&t, scope.as_ref()) {
      Ok(Ok(r)) => {
        self.record(|| r);
        Ok(())
      }
      Ok(Err(r)) => self.fallback(r),
      Err(e) => {
        self.mark_stale();
        Err(e)
      }
    }
  }

  /// Maintain `entailed` after the caller deleted `t`'s default-graph quad
  /// from `base`. Never materializes; `asserted_facts` untouched.
  ///
  /// Preconditions: `current_scope` is None or DefaultGraph. Stated support
  /// is read from the default graph only (plus asserted facts): named-graph
  /// quads (`from_quads`' named copies, the inferred mirror) are written after
  /// `materialize`, were never seeded, and must not keep derived facts alive.
  /// The strata re-solve reads the default graph only too.
  pub fn retract_base_triple(&mut self, t: &Triple) -> Result<Maintained, ReasoningError<D::Error>> {
    if self.state != MaterializationState::Current || self.forces_recompute(t).is_some() {
      self.mark_stale();
      return Ok(Maintained::NeedsMaterialize);
    }
    // Base is already edited: any non-Incremental exit goes Stale.
    let res = self.retract_maintained(t, Some(&GraphName::DefaultGraph)).and_then(|r| {
      if r.is_err() {
        return Ok(false);
      }
      self.reentail_still_derived(t)?;
      Ok(true)
    });
    match res {
      Ok(true) => Ok(Maintained::Incremental),
      Ok(false) => {
        self.mark_stale();
        Ok(Maintained::NeedsMaterialize)
      }
      Err(e) => {
        self.mark_stale();
        Err(e)
      }
    }
  }

  /// `t` left base but may still be derived: put it back in `entailed`.
  fn reentail_still_derived(&mut self, t: &Triple) -> Result<(), ReasoningError<D::Error>> {
    for f in self.inverse_index.canonicalize_triple(t) {
      if self.engine.derivations(&f) > 0 {
        self.entail_unless_base(quad_of(&f))?;
      }
    }
    Ok(())
  }

  #[cfg(test)]
  fn record(&mut self, r: impl FnOnce() -> Removal) {
    self.last_removal = Some(r());
  }

  #[cfg(not(test))]
  fn record(&mut self, _: impl FnOnce() -> Removal) {}

  #[cfg(test)]
  pub(crate) fn last_removal(&self) -> Option<Removal> {
    self.last_removal
  }

  #[cfg(test)]
  pub(crate) fn engine(&self) -> &crate::ForwardChainEngine {
    &self.engine
  }

  #[cfg(test)]
  pub(crate) fn has_strata_rules(&self) -> bool {
    !self.strata_rules.is_empty()
  }

  #[cfg(test)]
  pub(crate) fn strata_runs(&self) -> &[usize] {
    &self.strata_runs
  }

  /// The one place deciding that removing `t` cannot be counted, whatever
  /// the rules: the same triggers `add_quad` re-materializes on.
  fn forces_recompute(&self, t: &Triple) -> Option<FallbackReason> {
    let q = quad_of(t);
    if is_hierarchy_edge(t.predicate.as_ref()) {
      Some(FallbackReason::Hierarchy)
    } else if is_identity_key(&fact_key(&t.predicate, &t.object)) {
      Some(FallbackReason::Identity)
    } else if is_tbox_quad(&q) {
      Some(FallbackReason::TBox)
    } else if self.owl_lists.as_ref().is_some_and(|s| s.touches(&q)) {
      Some(FallbackReason::ListAxiom)
    } else {
      None
    }
  }

  /// Re-materialize (the recompute `add_quad` falls back to).
  fn fallback(&mut self, r: FallbackReason) -> Result<(), ReasoningError<D::Error>> {
    self.record(|| Removal::Fallback(r));
    self.mark_stale();
    self.materialize()
  }

  /// [`RecursionInfo::reach`] of the keys of `facts` (reference form). The
  /// analysis is cached until `reset` or a T-box `add_quad`. It reads
  /// `class_index` / `property_index`: on a current materialization they hold
  /// exactly the hierarchy the seeding loop used (both are built from base ∪
  /// asserted ∪ derived, and any hierarchy change re-materializes).
  fn reach(&mut self, facts: &[Triple]) -> Result<Reach, ReasoningError<D::Error>> {
    let rules = self.canonical_rules();
    if self.recursion.is_none() {
      let schema = self.analysis_schema()?;
      self.recursion = Some(recursive_rules(&rules, &schema, &self.class_index, &self.property_index));
    }
    let starts: HashSet<Key> = facts.iter().map(|f| fact_key(&f.predicate, &f.object)).collect();
    let starts: Vec<Key> = starts.into_iter().collect();
    let info = self.recursion.as_ref().expect("built above");
    Ok(info.reach(&starts, &rules, &self.class_index, &self.property_index))
  }

  /// Retract the fact `t`, no longer stated (`base` as in
  /// [`justified`](Self::justified)): the cascade from `t`, then the stratum
  /// cut at the lowest stratum reading a retracted key. `Ok(Err(reason))`:
  /// the caller re-materializes, which also discards what was half retracted.
  fn retract_maintained(
    &mut self,
    t: &Triple,
    base: Option<&GraphName>,
  ) -> Result<Result<Removal, FallbackReason>, ReasoningError<D::Error>> {
    if !self.strata_rules.is_empty() && self.strata.is_none() {
      return Ok(Err(FallbackReason::Cascade));
    }
    let reach = self.reach(&self.inverse_index.canonicalize_triple(t))?;
    if reach.tbox {
      return Ok(Err(FallbackReason::TBoxWriter));
    }
    let mut work = Vec::new();
    self.queue_with_seeds(t, &mut work);
    let mut gone = HashSet::new();
    if !self.cascade(Vec::new(), work, reach.recursive, base, &mut gone)? {
      return Ok(Err(FallbackReason::Cascade));
    }
    if reach.recursive {
      self.rederive(&gone, base)?;
    }
    let gone: Vec<Quad> = gone.iter().map(quad_of).collect();
    let affect = self.strata.as_ref().map(|s| s.affect_all(&gone, &self.class_index, &self.property_index));
    if affect.is_some_and(|a| a.full) {
      return Ok(Err(FallbackReason::Cascade));
    }
    let cut = affect.and_then(|a| a.start);
    if let Some(k) = cut {
      if !self.cut_strata(k, base)? {
        return Ok(Err(FallbackReason::Cascade));
      }
      let strata = self.strata.take().expect("checked above");
      let done = self.eval_strata(&strata, k, None, false, base);
      self.strata = Some(strata);
      if !done? {
        return Ok(Err(FallbackReason::Cascade));
      }
    }
    Ok(Ok(match (cut, reach.recursive) {
      (None, false) => Removal::Counting,
      (cut, scc) => Removal::Recompute { cut, scc },
    }))
  }

  /// The stratum cut at `k` (strata.rs module doc): drop the head tags ≥ k,
  /// over-delete those heads and what only they support, rederive. The caller
  /// then evaluates the strata from `k`. `Ok(false)`: refused (a reachable
  /// T-box writer, or a fact `forces_recompute` refuses).
  pub(super) fn cut_strata(&mut self, k: usize, base: Option<&GraphName>) -> Result<bool, ReasoningError<D::Error>> {
    let over: Vec<Triple> = self.heads.iter().filter(|(_, s)| **s >= k).map(|(h, _)| h.clone()).collect();
    self.heads.retain(|_, s| *s < k);
    for h in &over {
      if self.engine.derivations(h) == 0 {
        self.unentail(h);
      }
    }
    let reach = self.reach(&over)?;
    if reach.tbox {
      return Ok(false);
    }
    let mut gone = HashSet::new();
    if !self.cascade(over, Vec::new(), reach.recursive, base, &mut gone)? {
      return Ok(false);
    }
    self.rederive(&gone, base)?;
    Ok(true)
  }

  /// The cascade (module doc), into `gone`. Worklists of triples in reference
  /// form: `work` holds triples whose support may have dropped, retracted
  /// unless [`justified`](Self::justified); `force` holds triples retracted
  /// unless a kept head, as is a counted triple on a recursive key. A retracted triple's lost rule instances
  /// stop: a head whose count hits 0 leaves `entailed` and is queued with its
  /// seeds; one still counted but on a recursive key (`recursive`) is forced,
  /// for [`rederive`](Self::rederive) to re-feed if still derived.
  ///
  /// `Ok(false)`: the cascade met a triple `forces_recompute` refuses (e.g. a
  /// derived hierarchy edge); the caller re-materializes, which also discards
  /// what was half retracted.
  fn cascade(
    &mut self,
    mut force: Vec<Triple>,
    mut work: Vec<Triple>,
    recursive: bool,
    base: Option<&GraphName>,
    gone: &mut HashSet<Triple>,
  ) -> Result<bool, ReasoningError<D::Error>> {
    let rec: HashSet<Key> = match (&self.recursion, recursive) {
      (Some(info), true) => info.recursive_writes(),
      _ => HashSet::new(),
    };
    let on_cycle = |h: &Triple| rec.contains(&Key::Any) || rec.contains(&fact_key(&h.predicate, &h.object));
    loop {
      let (f, forced) = match force.pop() {
        Some(f) => (f, true),
        None => match work.pop() {
          Some(f) => (f, false),
          None => return Ok(true),
        },
      };
      // A count on a recursive key may be self-support: it justifies nothing.
      let forced = forced || (self.engine.derivations(&f) > 0 && on_cycle(&f));
      if gone.contains(&f) || self.heads.contains_key(&f) || (!forced && self.justified(&f, base)?) {
        continue;
      }
      if self.forces_recompute(&f).is_some() {
        return Ok(false);
      }
      if self.engine.derivations(&f) == 0 && is_report_predicate(f.predicate.as_str()) {
        self.reports.remove(&f);
      }
      gone.insert(f.clone());
      for (_, heads) in self.engine.retract_canonical(&f) {
        for h in heads {
          if self.engine.derivations(&h) == 0 {
            if !self.heads.contains_key(&h) {
              self.unentail(&h);
            }
            self.queue_with_seeds(&h, &mut work);
          } else if on_cycle(&h) {
            force.push(h);
          }
        }
      }
    }
  }

  /// Re-feed every triple of `gone` still [`justified`](Self::justified) (a
  /// live rule instance derives it, or it is stated, a seed or a kept head),
  /// run the Rete over them and entail what it derives again.
  fn rederive(&mut self, gone: &HashSet<Triple>, base: Option<&GraphName>) -> Result<(), ReasoningError<D::Error>> {
    let mut back = Vec::new();
    for f in gone {
      if self.justified(f, base)? {
        self.engine.assert_triple(f.clone());
        back.push(quad_of(f));
      }
    }
    for q in self.run_delta(back)? {
      self.entail_unless_base(q)?;
    }
    self.class_index.rebuild();
    self.property_index.rebuild();
    Ok(())
  }

  /// `f` (reference form) is no longer derived: out of `entailed` and `reports`.
  fn unentail(&mut self, f: &Triple) {
    self.entailed.remove(&quad_of(f));
    if is_report_predicate(f.predicate.as_str()) {
      self.reports.remove(f);
    }
  }

  /// Queue the reference forms of `t` and of the seeds `t` gave the rules
  /// (`seeds_of` on the form the seeding loop saw: stated as stated, derived in
  /// reference form).
  fn queue_with_seeds(&self, t: &Triple, work: &mut Vec<Triple>) {
    for x in std::iter::once(t.clone()).chain(seeds_of(&self.class_index, &self.property_index, t)) {
      work.extend(self.inverse_index.canonicalize_triple(&x));
    }
  }

  /// Whether the reference-form triple `f` must stay fed: it is a kept stratum
  /// head, or some form of it is stated in scope, derived, or a seed of a
  /// stated or derived fact. Entailed
  /// `owl:inverseOf` / `owl:sameAs` declarations are not checked: they are
  /// identity facts, which `forces_recompute` refuses before any retraction.
  fn justified(&self, f: &Triple, base: Option<&GraphName>) -> Result<bool, ReasoningError<D::Error>> {
    if self.engine.derivations(f) > 0 || self.heads.contains_key(f) {
      return Ok(true);
    }
    for e in self.inverse_index.equivalent_triples(f) {
      let stated = self.stated_po(&e, base)?;
      let present = |p: &NamedNode, o: &Term| {
        stated.contains(&(p.clone(), o.clone()))
          || self.engine.derivations(&Triple::new(e.subject.clone(), p.clone(), o.clone())) > 0
      };
      if present(&e.predicate, &e.object) {
        return Ok(true);
      }
      // A seed `s q o` of some present `s p o`, `p` a sub-property of `q`.
      let q = Term::NamedNode(e.predicate.clone());
      let lifted = self.property_index.descendants(&q).into_iter().flatten().any(|p| match p {
        Term::NamedNode(p) => lift_target(p, &q).is_some() && present(p, &e.object),
        _ => false,
      });
      // A seed `s a S` of some present `s a C`, `C` a strict subclass of `S`.
      let typed = e.predicate == rdf::TYPE
        && self
          .class_index
          .descendants(&e.object)
          .into_iter()
          .flatten()
          .any(|c| *c != e.object && present(&e.predicate, c));
      if lifted || typed {
        return Ok(true);
      }
    }
    Ok(false)
  }

  /// `(predicate, object)` of every triple stated with `t`'s subject: base
  /// quads in graph `base` (None = every graph) and asserted facts of the
  /// current scope, exact form. `base` filters the base read only; the
  /// asserted facts stay keyed on `current_scope`, as `materialize` seeds them.
  // ponytail: linear scan of `asserted_facts` per check; index it by subject if
  // large asserted sets are removed from often.
  fn stated_po(
    &self,
    t: &Triple,
    base: Option<&GraphName>,
  ) -> Result<HashSet<(NamedNode, Term)>, ReasoningError<D::Error>> {
    let scope = self.current_scope.as_ref();
    let mut out: HashSet<(NamedNode, Term)> = self
      .base
      .quads_matching(Some(t.subject.as_ref()), None, None, base.map(GraphName::as_ref))
      .map(|q| q.map(|q| (q.predicate, q.object)))
      .collect::<Result<_, _>>()
      .map_err(ReasoningError::Base)?;
    let minted = scope.map(|s| GraphName::NamedNode(mint_asserted_graph(s)));
    out.extend(
      self
        .asserted_facts
        .iter()
        .filter(|q| q.subject == t.subject && minted.as_ref().is_none_or(|g| q.graph_name == *g))
        .map(|q| (q.predicate.clone(), q.object.clone())),
    );
    Ok(out)
  }
}
