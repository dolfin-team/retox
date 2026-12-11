use std::collections::HashSet;

use oxrdf::{
  GraphName, GraphNameRef, NamedNode, NamedNodeRef, NamedOrBlankNode, NamedOrBlankNodeRef, Quad,
  QuadRef, Term, TermRef, Triple,
  vocab::{rdf, rdfs},
};

use crate::{PatternTerm, TriplePattern, Variable, model::dataset::Dataset, model::vocab::inconsistency::is_report_predicate, owl};

use super::{BackwardOracle, MaterializationState, ReasoningDataset, ReasoningError};

// -- Query core (recursion-safe base) -----------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Recursion-safe pattern resolution: the forward sources only.
  ///
  /// Chains, deduplicated:
  ///
  /// 1. **Base** — physical triples from `D`.
  /// 2. **Entailed** — forward-chained derived triples (empty unless
  ///    `state == Current`; naturally inert in `IndicesReady`).
  /// 3. **rdf:type** hierarchy expansion (RDFS `rdfs9`).
  /// 4. **rdfs:subClassOf** hierarchy expansion.
  /// 5. **rdfs:subPropertyOf** property propagation (RDFS `rdfs7`).
  /// 6. **owl:sameAs** propagation.
  /// 7. **Asserted** facts + provenance links.
  ///
  /// Sources 2–6 are only active once `state != Never`.
  ///
  /// This deliberately **excludes Source 8** (backward chaining). It is the
  /// view the backward-chaining oracle ([`BackwardOracle`]) queries: routing
  /// `prove`'s leaves through here — not the public [`Dataset::quads_matching`]
  /// — is what breaks the Source-8-re-enters-Source-8 recursion.
  ///
  /// Answers are expanded through the `owl:inverseOf` index
  /// ([`inverse_expand`](Self::inverse_expand)).
  pub(crate) fn quads_matching_core(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, ReasoningError<D::Error>>> + '_> {
    self.inverse_expand(subject, predicate, object, graph_name, false, true)
  }

  /// Sources 1–7 for the pattern as written, plus Source 8 when `prove`.
  /// `rdfs7: false` drops Source 5: a witness lookup for rdfs7 must not
  /// re-enter it (in a cycle `p ⊑ q ⊑ p` each is the other's witness).
  pub(super) fn lookup(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
    prove: bool,
    rdfs7: bool,
  ) -> Box<dyn Iterator<Item = Result<Quad, ReasoningError<D::Error>>> + '_> {
    let core = self.quads_matching_sources(subject, predicate, object, graph_name, prove, rdfs7);
    if !prove {
      return core;
    }
    let proved = self.prove_quads(subject, predicate, object, graph_name);
    // Dedup across the *whole* chain: `prove`'s leaves return base/Source-1–7
    // facts, so Source 8 largely supersets the core — the seen-set must span
    // both, not just the proved tail.
    let mut seen = HashSet::<Quad>::new();
    Box::new(core.chain(proved).filter(move |result| match result {
      Ok(q) => seen.insert(q.clone()),
      Err(_) => true, // always propagate errors
    }))
  }

  /// Answer a pattern through the `owl:inverseOf` index, over
  /// [`lookup`](Self::lookup).
  ///
  /// Stored triples use any member of a class, in its orientation (base and
  /// asserted facts as written, `entailed` in the reference form), so:
  ///
  /// - a bound member predicate `q` is looked up as every member `m`, s/o
  ///   swapped when `m` is inverted relative to `q`, and the answers are
  ///   restated with `q` in the asked orientation;
  /// - a wildcard predicate returns every equivalent form of each answer
  ///   (the reference form and the inverse forms), like a full
  ///   materialization would, so `?s ?p ?o` agrees with every bound
  ///   predicate. With a bound subject (object) it also looks the term up as
  ///   object (subject), to find the triples it is the subject of only once
  ///   swapped;
  /// - `owl:inverseOf` / `owl:sameAs` (bound or wildcard) also return what
  ///   the index entails: `q inverseOf p` from `p inverseOf q`, chains, and
  ///   `A sameAs C` from `A inverseOf B`, `B inverseOf C`. Declarations are
  ///   kept as written (never rewritten).
  ///
  /// Graph names are kept. The answers are deduplicated.
  pub(super) fn inverse_expand(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
    prove: bool,
    rdfs7: bool,
  ) -> Box<dyn Iterator<Item = Result<Quad, ReasoningError<D::Error>>> + '_> {
    let idx = &self.inverse_index;
    let declaration =
      predicate.is_none_or(|p| [owl::INVERSE_OF, owl::SAME_AS].contains(&p.as_str()));
    let member = predicate.map(NamedNode::from).filter(|p| idx.contains(p));
    if idx.is_empty() || (!declaration && member.is_none()) {
      return self.lookup(subject, predicate, object, graph_name, prove, rdfs7);
    }
    let matches = |q: &Quad| {
      subject.is_none_or(|s| q.subject.as_ref() == s)
        && object.is_none_or(|o| q.object.as_ref() == o)
    };
    // `subject` as an object and `object` as a subject (`None`: a literal).
    let as_object = subject.map(TermRef::from);
    let as_subject = match object {
      None => Some(None),
      Some(TermRef::NamedNode(n)) => Some(Some(n.into())),
      Some(TermRef::BlankNode(b)) => Some(Some(b.into())),
      Some(_) => None,
    };
    let mut out: Vec<Result<Quad, ReasoningError<D::Error>>> = Vec::new();

    if let Some(asked) = member {
      for (m, swap) in idx.equivalents(&asked) {
        if !swap {
          let found = self.lookup(subject, Some(m.as_ref()), object, graph_name, prove, rdfs7);
          out.extend(
            found.map(|r| r.map(|q| Quad::new(q.subject, asked.clone(), q.object, q.graph_name))),
          );
        } else if let Some(swapped_subject) = as_subject {
          let found = self.lookup(
            swapped_subject,
            Some(m.as_ref()),
            as_object,
            graph_name,
            prove,
            rdfs7,
          );
          for r in found {
            match r {
              Err(e) => out.push(Err(e)),
              Ok(q) => out.extend(swap_quad(&q, &asked).map(Ok)),
            }
          }
        }
      }
    } else {
      let mut found: Vec<Result<Quad, ReasoningError<D::Error>>> = self
        .lookup(subject, predicate, object, graph_name, prove, rdfs7)
        .collect();
      if predicate.is_none()
        && (subject.is_some() || object.is_some())
        && let Some(swapped_subject) = as_subject
      {
        found.extend(
          self
            .lookup(swapped_subject, None, as_object, graph_name, prove, rdfs7)
            .filter(|r| r.as_ref().is_ok_and(|q| idx.contains(&q.predicate))),
        );
      }
      for r in found {
        let q = match r {
          Err(e) => {
            out.push(Err(e));
            continue;
          }
          Ok(q) => q,
        };
        let t = Triple::new(q.subject, q.predicate, q.object);
        for form in idx.equivalent_triples(&t) {
          let form = form.in_graph(q.graph_name.clone());
          if matches(&form) {
            out.push(Ok(form));
          }
        }
      }
      let default_graph = graph_name.is_none_or(|g| g == GraphNameRef::DefaultGraph);
      if self.state != MaterializationState::Never && default_graph {
        out.extend(
          idx
            .entailed_declarations()
            .into_iter()
            .filter(|d| predicate.is_none_or(|p| d.predicate.as_ref() == p) && matches(d))
            .map(Ok),
        );
      }
    }

    let mut seen = HashSet::<Quad>::new();
    Box::new(out.into_iter().filter(move |result| match result {
      Ok(q) => seen.insert(q.clone()),
      Err(_) => true,
    }))
  }

  /// `base.quads_matching`, an open graph narrowed to `solve_graph` when set
  /// (the strata re-solve of a base-triple edit).
  pub(super) fn base_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, D::Error>> + '_> {
    let graph_name = graph_name.or(self.solve_graph.as_ref().map(GraphName::as_ref));
    self.base.quads_matching(subject, predicate, object, graph_name)
  }

  /// Sources 1–7 for the pattern as written (no inverseOf expansion);
  /// Source 5 only when `rdfs7`, its witnesses proved when `prove`.
  fn quads_matching_sources(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
    prove: bool,
    rdfs7: bool,
  ) -> Box<dyn Iterator<Item = Result<Quad, ReasoningError<D::Error>>> + '_> {
    // Convert to owned so the iterator doesn't capture parameter lifetimes
    let subject_owned = subject.map(NamedOrBlankNode::from);
    let predicate_owned = predicate.map(NamedNode::from);
    let object_owned = object.map(Term::from);
    let graph_name_owned = graph_name.map(GraphName::from);

    // Now convert back to refs tied to the owned locals (which will be moved into closures)
    // Pass owned values to base, and filter entailed/hierarchy with owned values

    // -- Source 1: base dataset ---------------------------------------
    let base_iter = self
      .base_matching(
        subject_owned.as_ref().map(|s| s.as_ref()),
        predicate_owned.as_ref().map(|p| p.as_ref()),
        object_owned.as_ref().map(|o| o.as_ref()),
        graph_name_owned.as_ref().map(|g| g.as_ref()),
      )
      .map(|r| r.map_err(ReasoningError::Base));

    if self.state == MaterializationState::Never {
      return Box::new(base_iter);
    }

    let s2 = subject_owned.clone();
    let p2 = predicate_owned.clone();
    let o2 = object_owned.clone();
    let g2 = graph_name_owned.clone();

    // -- Source 2: entailed triples -----------------------------------
    let entailed_iter = self
      .entailed
      .iter()
      .filter(move |q| {
        s2.as_ref().map_or(true, |s| q.subject == *s)
          && p2.as_ref().map_or(true, |p| q.predicate == *p)
          && o2.as_ref().map_or(true, |o| q.object == *o)
          && g2.as_ref().map_or(true, |g| q.graph_name == *g)
      })
      .cloned()
      .map(Ok::<Quad, ReasoningError<D::Error>>);

    // -- Source 3: hierarchy expansion (rdf:type only) ----------------
    let hierarchy_quads = if predicate_owned.clone().is_none_or(|p| p == rdf::TYPE) {
      self.expand_type_hierarchy(
        subject_owned.as_ref().map(|s| s.as_ref()),
        object_owned.as_ref().map(|o| o.as_ref()),
        graph_name_owned.as_ref().map(|g| g.as_ref()),
      )
    } else {
      Vec::new()
    };

    let s3 = subject_owned.clone();
    let p3 = predicate_owned.clone();
    let o3 = object_owned.clone();
    let g3 = graph_name_owned.clone();

    let hierarchy_iter = hierarchy_quads
      .into_iter()
      .filter(move |q| {
        s3.as_ref().map_or(true, |s| q.subject == *s)
          && p3.as_ref().map_or(true, |p| q.predicate == *p)
          && o3.as_ref().map_or(true, |o| q.object == *o)
          && g3.as_ref().map_or(true, |g| q.graph_name == *g)
      })
      .map(Ok::<Quad, ReasoningError<D::Error>>);

    // -- Source 4: hierarchy expansion (rdfs:subClassOf only) ----------------
    let hierarchy_sub_quads = if predicate_owned
      .clone()
      .is_none_or(|p| p == rdfs::SUB_CLASS_OF)
    {
      self.expand_subClassOf_hierarchy(
        subject_owned.as_ref().map(|s| s.as_ref()),
        object_owned.as_ref().map(|o| o.as_ref()),
        graph_name_owned.as_ref().map(|g| g.as_ref()),
      )
    } else {
      Vec::new()
    };

    let s4 = subject_owned.clone();
    let p4 = predicate_owned.clone();
    let o4 = object_owned.clone();
    let g4 = graph_name_owned.clone();

    let hierarchy_sub_iter = hierarchy_sub_quads
      .into_iter()
      .filter(move |q| {
        s4.as_ref().map_or(true, |s| q.subject == *s)
          && p4.as_ref().map_or(true, |p| q.predicate == *p)
          && o4.as_ref().map_or(true, |o| q.object == *o)
          && g4.as_ref().map_or(true, |g| q.graph_name == *g)
      })
      .map(Ok::<Quad, ReasoningError<D::Error>>);

    // -- Source 5: property propagation (rdfs:subPropertyOf, rdfs7) ----------
    //
    // Emit `?s q ?o` when `?s p ?o` exists for some subproperty `p` of `q`
    // in the property index.
    let property_quads = if rdfs7 {
      self.expand_property_hierarchy(
        subject_owned.as_ref().map(|s| s.as_ref()),
        predicate_owned.as_ref().map(|p| p.as_ref()),
        object_owned.as_ref().map(|o| o.as_ref()),
        graph_name_owned.as_ref().map(|g| g.as_ref()),
        prove,
      )
    } else {
      Vec::new()
    };

    let s5 = subject_owned.clone();
    let p5 = predicate_owned.clone();
    let o5 = object_owned.clone();
    let g5 = graph_name_owned.clone();

    let property_iter = property_quads
      .into_iter()
      .filter(move |q| {
        s5.as_ref().map_or(true, |s| q.subject == *s)
          && p5.as_ref().map_or(true, |p| q.predicate == *p)
          && o5.as_ref().map_or(true, |o| q.object == *o)
          && g5.as_ref().map_or(true, |g| q.graph_name == *g)
      })
      .map(Ok::<Quad, ReasoningError<D::Error>>);

    // -- Source 6: owl:sameAs propagation -----------------------------
    //
    // Given a bound `?s ?p ?o`, emit it when a witness exists for any member
    // of the subject's / object's owl:sameAs equivalence class.
    let same_as_quads = self.expand_same_as(
      subject_owned.as_ref().map(|s| s.as_ref()),
      predicate_owned.as_ref().map(|p| p.as_ref()),
      object_owned.as_ref().map(|o| o.as_ref()),
      graph_name_owned.as_ref().map(|g| g.as_ref()),
      rdfs7,
    );

    let s6 = subject_owned.clone();
    let p6 = predicate_owned.clone();
    let o6 = object_owned.clone();
    let g6 = graph_name_owned.clone();

    let same_as_iter = same_as_quads
      .into_iter()
      .filter(move |q| {
        s6.as_ref().map_or(true, |s| q.subject == *s)
          && p6.as_ref().map_or(true, |p| q.predicate == *p)
          && o6.as_ref().map_or(true, |o| q.object == *o)
          && g6.as_ref().map_or(true, |g| q.graph_name == *g)
      })
      .map(Ok::<Quad, ReasoningError<D::Error>>);

    // -- Source 7: asserted facts + provenance links (spec A) ---------
    //
    // These live in their minted asserted graphs, so the graph filter on the
    // pattern naturally scopes them.
    let s7 = subject_owned.clone();
    let p7 = predicate_owned.clone();
    let o7 = object_owned.clone();
    let g7 = graph_name_owned.clone();

    let asserted_iter = self
      .asserted_facts
      .iter()
      .chain(self.asserted_links.iter())
      .filter(move |q| {
        s7.as_ref().map_or(true, |s| q.subject == *s)
          && p7.as_ref().map_or(true, |p| q.predicate == *p)
          && o7.as_ref().map_or(true, |o| q.object == *o)
          && g7.as_ref().map_or(true, |g| q.graph_name == *g)
      })
      .cloned()
      .map(Ok::<Quad, ReasoningError<D::Error>>);

    // -- Combine and deduplicate --------------------------------------
    //
    // We use a `HashSet<Quad>` to suppress duplicates across the
    // sources.  The set is built lazily inside a scan-style iterator.
    let deduped = dedup_quads(
      base_iter
        .chain(entailed_iter)
        .chain(asserted_iter)
        .chain(hierarchy_iter)
        .chain(hierarchy_sub_iter)
        .chain(property_iter)
        .chain(same_as_iter),
    );

    Box::new(deduped)
  }
}

/// Each quad once (lazy `HashSet` filter); errors always pass. Shared with `Overlay`.
pub(super) fn dedup_quads<E>(it: impl Iterator<Item = Result<Quad, E>>) -> impl Iterator<Item = Result<Quad, E>> {
  let mut seen = HashSet::<Quad>::new();
  it.filter(move |result| match result {
    Ok(q) => seen.insert(q.clone()),
    Err(_) => true, // always propagate errors
  })
}

// -- Dataset implementation ---------------------------------------------------

impl<D: Dataset> Dataset for ReasoningDataset<D> {
  type Error = ReasoningError<D::Error>;

  /// Resolve a quad pattern against the full entailed dataset.
  ///
  /// Sources 1–7 come from [`Self::quads_matching_core`];
  /// **Source 8** (lazy backward chaining) is layered on top here.
  ///
  /// Chains, deduplicated across all sources:
  ///
  /// 1. **Base** — physical triples from `D`.
  /// 2. **Entailed** — forward-chained derived triples.
  /// 3–6. **Index expansion** — `rdf:type` (rdfs9), `rdfs:subClassOf`,
  ///    `rdfs:subPropertyOf` (rdfs7) and `owl:sameAs` propagation.
  ///    Sources 2–6 need `state != Never`; Source 2 is only populated by
  ///    `materialize*` (`Current`), so it is
  ///    empty in `IndicesReady`).
  /// 7. **Asserted** facts + provenance links.
  ///
  /// Sources 1–7 are [`Self::quads_matching_core`], the recursion-safe core.
  /// On top of them:
  ///
  /// 8. **Backward chaining** — the goal (bound positions as constants, unbound
  ///    ones as fresh variables) is proved lazily against the loaded rules
  ///    (`backward_rules`) by
  ///    [`BackwardChainEngine::prove`] (`IndicesReady` only, default graph only).
  ///
  /// The proved answers mostly overlap the core (the engine's leaves *are* the
  /// core), so the dedup seen-set spans the whole chain, not just the Source 8
  /// tail.
  ///
  /// A miss in Sources 1–7 is therefore not final in `IndicesReady`: what the
  /// forward engine would have derived is derived on demand instead — the point
  /// of [`prepare_indices`](Self::prepare_indices): live indices without
  /// the eager `entailed` set.
  ///
  /// Callers that must not trigger Source 8 (the backward engine itself, parity
  /// harnesses) go through [`BackwardOracle`] /
  /// [`Self::quads_matching_core`] instead.
  ///
  ///
  /// # Source 8 gating
  ///
  /// Source 8 fires **only** in [`MaterializationState::IndicesReady`] — the
  /// one state where `entailed` is empty by design (Source 2 inert) while the
  /// hierarchy indices are live. In `Current` the forward engine already derived
  /// everything (proving again would only duplicate); in `Never` / `Stale` there are no
  /// indices to reason over. Gating on `IndicesReady` is what keeps Source 8
  /// from silently double-counting (`Current`) or no-op'ing (`Never`).
  ///
  /// # Recursion
  ///
  /// The backward engine's leaf goals resolve against a [`BackwardOracle`]
  /// (Sources 1–7 via `quads_matching_core`), never against `self` — they never call
  /// back into this method — so Source 8 can never re-enter Source 8. The break
  /// is per layer, not global (D5): a stacked
  ///
  /// `ReasoningDataset` used as `base` may legitimately trigger its own Source 8
  /// through Source 1 — a different layer, with its own oracle and its own break.
  ///
  /// # Borrowing
  ///
  /// The engine borrows the oracle, which borrows `self`; the engine's memo table
  /// is a `RefCell`, so the whole proof runs on `&self`. [`prove`] returns owned
  /// triples, so both borrows end before the returned iterator is built.
  ///
  /// # Graphs
  ///
  /// The forward engine is graph-blind and derives into the default graph; Source
  /// 8 mirrors that: a pattern on the default graph (or no graph) gets the proved
  /// triples tagged `DefaultGraph`, while a pattern pinned to
  /// a non-default graph therefore gets no Source 8 contribution.
  ///
  /// [`prove`]: BackwardChainEngine::prove
  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    // Source 8 gate: only in `IndicesReady`. `Current` already materialized
    // forward (proving again would only duplicate); `Never` / `Stale` have no
    // indices to reason over.
    let prove = self.state == MaterializationState::IndicesReady;
    without_reports(predicate.is_none(), self.inverse_expand(subject, predicate, object, graph_name, prove, true))
  }

  /// Optimised existence check: avoids full iterator construction.
  ///
  /// Through the `owl:inverseOf` index: true when any equivalent form is
  /// stored, or when the index entails the declaration itself.
  fn contains(&self, quad: QuadRef) -> Result<bool, Self::Error> {
    self.contains_with(quad, true)
  }
}

impl<D: Dataset> ReasoningDataset<D> {
  /// [`Dataset::contains`], with rdfs7 (Source 5) only when `rdfs7`.
  pub(super) fn contains_with(&self, quad: QuadRef, rdfs7: bool) -> Result<bool, ReasoningError<D::Error>> {
    self.contains_with_opts(quad, rdfs7, true)
  }

  /// [`contains_with`](Self::contains_with), with the class-hierarchy
  /// expansion (Sources 3 and 4) only when `hierarchy`.
  pub(super) fn contains_with_opts(
    &self,
    quad: QuadRef,
    rdfs7: bool,
    hierarchy: bool,
  ) -> Result<bool, ReasoningError<D::Error>> {
    let idx = &self.inverse_index;
    let declaration = [owl::INVERSE_OF, owl::SAME_AS].contains(&quad.predicate.as_str());
    if idx.is_empty() || (!declaration && !idx.contains(&quad.predicate.into_owned())) {
      return self.contains_sources(quad, rdfs7, hierarchy);
    }
    let owned = quad.into_owned();
    if declaration
      && self.state != MaterializationState::Never
      && owned.graph_name == GraphName::DefaultGraph
      && idx.entailed_declarations().contains(&owned)
    {
      return Ok(true);
    }
    let t = Triple::new(owned.subject, owned.predicate, owned.object);
    for form in idx.equivalent_triples(&t) {
      if self.contains_sources(form.in_graph(owned.graph_name.clone()).as_ref(), rdfs7, hierarchy)? {
        return Ok(true);
      }
    }
    Ok(false)
  }

  /// [`Dataset::contains`] over the stored forms only (no inverseOf).
  fn contains_sources(&self, quad: QuadRef, rdfs7: bool, hierarchy: bool) -> Result<bool, ReasoningError<D::Error>> {
    // 1. Base
    if self.base.contains(quad).map_err(ReasoningError::Base)? {
      return Ok(true);
    }

    // 1b. Asserted facts / provenance links (spec A) — present regardless of
    // materialization state, since they are physical, not derived.
    if self
      .asserted_facts
      .iter()
      .chain(self.asserted_links.iter())
      .any(|q| q.as_ref() == quad)
    {
      return Ok(true);
    }

    if self.state == MaterializationState::Never {
      return Ok(false);
    }

    // 2. Entailed (O(1) via HashSet)
    let needle = Quad::new(
      quad.subject.into_owned(),
      quad.predicate.into_owned(),
      quad.object.into_owned(),
      quad.graph_name.into_owned(),
    );
    if self.entailed.contains(&needle) {
      return Ok(true);
    }

    // 3. Hierarchy expansion
    if hierarchy && quad.predicate == rdf::TYPE {
      let expanded =
        self.expand_type_hierarchy(Some(quad.subject), Some(quad.object), Some(quad.graph_name));
      if expanded.contains(&needle) {
        return Ok(true);
      }
    }

    if hierarchy && quad.predicate == rdfs::SUB_CLASS_OF {
      let exanded = self.expand_subClassOf_hierarchy(
        Some(quad.subject),
        Some(quad.object),
        Some(quad.graph_name),
      );
      if exanded.contains(&needle) {
        return Ok(true);
      }
    }

    // 5. rdfs7
    if rdfs7
      && quad.graph_name == GraphNameRef::DefaultGraph
      && self
        .expand_property_hierarchy(
          Some(quad.subject),
          Some(quad.predicate),
          Some(quad.object),
          Some(quad.graph_name),
          false,
        )
        .contains(&needle)
    {
      return Ok(true);
    }

    Ok(false)
  }
}

impl<D: Dataset> ReasoningDataset<D> {
  /// Source 8: prove the goal (bound positions as constants, unbound ones as
  /// fresh variables) against the loaded rules. Callers gate it on
  /// `IndicesReady`.
  fn prove_quads(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Vec<Result<Quad, ReasoningError<D::Error>>> {
    // Source 8 derives into the default graph; a query pinned to a named graph
    // gets nothing from it.
    let default_graph = graph_name.is_none_or(|g| g == GraphNameRef::DefaultGraph);

    // Eagerly prove the goal: the engine borrows the oracle which borrows
    // `self`, but `prove` returns an owned `Vec<Triple>`, so both borrows are
    // gone before we build the iterator below. A `NoFixpoint` surfaces as one
    // `Err` item, never as truncated answers.
    if default_graph {
      let goal = TriplePattern::new(
        match subject {
          Some(s) => PatternTerm::Concrete(NamedOrBlankNode::from(s).into()),
          None => PatternTerm::Variable(Variable::new("s")),
        },
        match predicate {
          Some(p) => PatternTerm::Concrete(NamedNode::from(p).into()),
          None => PatternTerm::Variable(Variable::new("p")),
        },
        match object {
          Some(o) => PatternTerm::Concrete(Term::from(o)),
          None => PatternTerm::Variable(Variable::new("o")),
        },
      );
      let oracle = BackwardOracle(self);
      let engine = self.backward_engine(&oracle);
      match engine.prove(&goal) {
        Ok(ts) => ts
          .into_iter()
          .map(|t| Ok(t.in_graph(GraphName::DefaultGraph)))
          .collect(),
        Err(e) => vec![Err(e.into())],
      }
    } else {
      Vec::new()
    }
  }
}

// -- Free helpers -------------------------------------------------------------

/// `o asked s` from `s m o` (the answer to a swapped lookup), in the same
/// graph. `None` when the object is a literal.
fn swap_quad(q: &Quad, asked: &NamedNode) -> Option<Quad> {
  let subject = match &q.object {
    Term::NamedNode(n) => NamedOrBlankNode::NamedNode(n.clone()),
    Term::BlankNode(b) => NamedOrBlankNode::BlankNode(b.clone()),
    _ => return None,
  };
  Some(Quad::new(
    subject,
    asked.clone(),
    q.subject.clone(),
    q.graph_name.clone(),
  ))
}

/// `it` without inconsistency reports when `wildcard` (no predicate given).
/// Reports are not user data: SPARQL `?p`, `all_triples`, SHACL and every
/// variable-predicate rule body skip them; naming `incons:rule` still finds
/// them. The same holds in the Rete ([`TriplePattern::matches`]), which keeps
/// the report rules from feeding other rules (`check_jointly_acyclic`).
pub(super) fn without_reports<'a, E: 'a>(
  wildcard: bool,
  it: Box<dyn Iterator<Item = Result<Quad, E>> + 'a>,
) -> Box<dyn Iterator<Item = Result<Quad, E>> + 'a> {
  if !wildcard {
    return it;
  }
  Box::new(it.filter(|r| r.as_ref().map_or(true, |q| !is_report_predicate(q.predicate.as_str()))))
}
