use std::collections::HashSet;

use oxrdf::{
  GraphName, GraphNameRef, NamedNode, NamedNodeRef, NamedOrBlankNode, NamedOrBlankNodeRef, Quad,
  Term, TermRef,
  vocab::{rdf, rdfs},
};

use crate::model::dataset::Dataset;

use super::strata::{is_hierarchy_edge, lift_target};
use super::{MaterializationState, ReasoningDataset};

// -- Query-time hierarchy expansion -------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  /// Query-time hierarchy expansion for `rdf:type` patterns.
  ///
  /// Given `?s rdf:type ?C`, emits synthetic quads `?s rdf:type C'` for
  /// each `C'` that is a superclass of `C` in the class index.
  ///
  /// Only fires when:
  /// - The predicate is `rdf:type` (or wildcard).
  /// - The object (class) is a bound `NamedNode`, or unbound (then every
  ///   superclass of the subject's types).
  /// - The graph name is default or wildcard.
  pub(super) fn expand_type_hierarchy<'a>(
    &'a self,
    subject: Option<NamedOrBlankNodeRef<'a>>,
    object: Option<TermRef<'a>>,
    graph_name: Option<GraphNameRef<'a>>,
  ) -> Vec<Quad> {
    if self.state == MaterializationState::Never {
      return Vec::new();
    }

    // Only applies to default graph (or wildcard).
    let graph_ok = match graph_name {
      None | Some(GraphNameRef::DefaultGraph) => true,
      _ => false,
    };
    if !graph_ok {
      return Vec::new();
    }

    // We need a bound class (object) to look up superclasses.
    match object {
      Some(TermRef::NamedNode(nn)) => {
        let class_iri = Term::NamedNode(nn.into_owned());
        let Some(subclasses) = self.class_index.descendants(&class_iri) else {
          return Vec::new();
        };
        if subclasses.is_empty() {
          return Vec::new();
        }
        match subject {
          Some(s) => {
            if self.hierarchy_witnesses(s, rdf::TYPE, &class_iri).next().is_some() {
              return vec![Quad::new(s.into_owned(), rdf::TYPE, class_iri, GraphName::DefaultGraph)];
            } else {
              return Vec::new();
            }
          }
          // Unbound subject: enumerate instances of every descendant class.
          // `descendants` is the closure, so direct sources (base, entailed,
          // asserted) suffice and nothing recurses.
          None => {
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for sub in subclasses {
              let Term::NamedNode(sub) = sub else { continue };
              let base = self
                .base_matching(None, Some(rdf::TYPE), Some(sub.as_ref().into()), None)
                .filter_map(Result::ok);
              let derived = self
                .entailed
                .iter()
                .chain(&self.asserted_facts)
                .filter(|q| {
                  q.predicate == rdf::TYPE
                    && matches!(&q.object, Term::NamedNode(o) if o.as_str() == sub.as_str())
                })
                .cloned();
              for q in base.chain(derived) {
                if seen.insert(q.subject.clone()) {
                  out.push(Quad::new(
                    q.subject,
                    rdf::TYPE,
                    class_iri.clone(),
                    GraphName::DefaultGraph,
                  ));
                }
              }
            }
            out
          }
        }
      }
      // Unbound class: every superclass of each direct type of the subject
      // (or of every typed individual). `ancestors` is the closure, so
      // direct sources suffice and nothing recurses.
      None => {
        let base = self
          .base_matching(subject, Some(rdf::TYPE), None, None)
          .filter_map(Result::ok);
        let derived = self
          .entailed
          .iter()
          .chain(&self.asserted_facts)
          .filter(|q| q.predicate == rdf::TYPE && subject.is_none_or(|s| q.subject.as_ref() == s))
          .cloned();
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for q in base.chain(derived) {
          for sup in self.class_index.ancestors(&q.object).into_iter().flatten() {
            if seen.insert((q.subject.clone(), sup.clone())) {
              out.push(Quad::new(
                q.subject.clone(),
                rdf::TYPE,
                sup.clone(),
                GraphName::DefaultGraph,
              ));
            }
          }
        }
        out
      }
      _ => return Vec::new(),
    }
  }

  /// Query-time hierarchy expansion for `rdfs:subClassOf` patterns.
  ///
  /// Given `?s rdfs:subClassOf ?C`, emits synthetic quads `?s rdfs:subClassOf C'` for
  /// each `C'` that is a superclass of `C` in the class index.
  ///
  /// Only fires when:
  /// - The predicate is `rdfs:subClassOf` (or wildcard).
  /// - The object (class) is a bound `NamedNode`.
  /// - The graph name is default or wildcard.
  pub(super) fn expand_subClassOf_hierarchy<'a>(
    &'a self,
    subject: Option<NamedOrBlankNodeRef<'a>>,
    object: Option<TermRef<'a>>,
    graph_name: Option<GraphNameRef<'a>>,
  ) -> Vec<Quad> {
    if self.state == MaterializationState::Never {
      return Vec::new();
    }

    // Only applies to default graph (or wildcard).
    let graph_ok = match graph_name {
      None | Some(GraphNameRef::DefaultGraph) => true,
      _ => false,
    };
    if !graph_ok {
      return Vec::new();
    }

    // We need a bound class (object) to look up superclasses.
    match object {
      Some(TermRef::NamedNode(nn)) => {
        let class_iri = Term::NamedNode(nn.into_owned());
        match subject {
          Some(s) => {
            if self.hierarchy_witnesses(s, rdfs::SUB_CLASS_OF, &class_iri).next().is_some() {
              return vec![Quad::new(
                s.into_owned(),
                rdfs::SUB_CLASS_OF,
                class_iri,
                GraphName::DefaultGraph,
              )];
            } else {
              return Vec::new();
            }
          }
          _ => return Vec::new(),
        }
      }
      _ => return Vec::new(),
    }
  }

  /// The witnesses that lift `s pred class` through the class index (Sources
  /// 3 and 4 with a bound subject): every `s pred D`, `D` a descendant of
  /// `class`, that holds in any graph
  /// ([`contains_any_graph`](Self::contains_any_graph)). Lazy, so the
  /// expanders stop at the first; `explain` takes them all.
  pub(crate) fn hierarchy_witnesses<'b>(
    &'b self,
    s: NamedOrBlankNodeRef<'_>,
    pred: NamedNodeRef<'static>,
    class: &Term,
  ) -> impl Iterator<Item = Quad> + 'b {
    let individual = s.into_owned();
    let class_owned = class.clone();
    self
      .class_index
      .descendants(class)
      .into_iter()
      .flatten()
      // A cycle makes `class` its own descendant: `s pred class` is the very
      // fact asked, and testing it would recurse into this expansion.
      .filter(move |sub| **sub != class_owned)
      .map(move |sub| Quad::new(individual.clone(), pred, sub.clone(), GraphName::DefaultGraph))
      // `descendants` is the closure, so re-expanding a witness adds nothing,
      // and on a cycle (`C ≡ D`) it would recurse back here forever.
      .filter(|q| self.contains_any_graph(q.as_ref(), true, false))
  }

  /// The rdfs7 witnesses of `subject q object` (bound `q`): each strict
  /// subproperty `p` of `q` with every `s p o` found for it, through
  /// `owl:inverseOf`, proved when `prove`, never through Source 5 again.
  pub(crate) fn property_witnesses(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    q: NamedNodeRef<'_>,
    object: Option<TermRef<'_>>,
    prove: bool,
  ) -> Vec<(NamedNode, Quad)> {
    let subs = self.property_index.descendants(&Term::NamedNode(q.into_owned()));
    let mut out = Vec::new();
    for sub in subs.into_iter().flatten() {
      let Term::NamedNode(sub) = sub else { continue };
      if sub.as_ref() == q {
        continue; // a cycle makes q its own descendant
      }
      out.extend(
        self
          .inverse_expand(subject, Some(sub.as_ref()), object, None, prove, false)
          .filter_map(Result::ok)
          .map(|w| (sub.clone(), w)),
      );
    }
    out
  }

  /// The `owl:sameAs` witnesses of `s pred o`: every `s' pred o'` with `s'`
  /// (`o'`) in the subject's (object's) equivalence class that
  /// holds in any graph (`contains_any_graph`). Lazy, so `expand_same_as`
  /// stops at the first.
  pub(crate) fn same_as_witnesses<'b>(
    &'b self,
    s: &Term,
    pred: &NamedNode,
    o: &Term,
    rdfs7: bool,
  ) -> impl Iterator<Item = Quad> + 'b {
    let obj_class = self.same_as_index.equivalence_class(o);
    let pred = pred.clone();
    self
      .same_as_index
      .equivalence_class(s)
      .into_iter()
      // Subjects must be named or blank nodes.
      .filter_map(|s_alt| match s_alt {
        Term::NamedNode(n) => Some(NamedOrBlankNode::from(n)),
        Term::BlankNode(b) => Some(b.into()),
        _ => None,
      })
      .flat_map(move |s_alt| {
        let pred = pred.clone();
        obj_class
          .clone()
          .into_iter()
          .map(move |o_alt| Quad::new(s_alt.clone(), pred.clone(), o_alt, GraphName::DefaultGraph))
      })
      .filter(move |q| self.contains_any_graph(q.as_ref(), rdfs7, true))
  }

  /// Query-time property propagation for `rdfs:subPropertyOf` (RDFS rule rdfs7).
  ///
  /// Emits `s q o` for each witness `s p o` with `p` a subproperty of `q` in
  /// the property index: a bound `q` looks up every descendant `p`, a wildcard
  /// predicate lifts every answer to every ancestor of its predicate. The
  /// index holds the transitive closure, so chains resolve in one pass. The
  /// object stays a `Term` (literals included).
  ///
  /// Witnesses come from any graph (asserted facts live in minted graphs, as
  /// in [`expand_type_hierarchy`](Self::expand_type_hierarchy)), through
  /// `owl:inverseOf`, proved when `prove`, and never through Source 5 again.
  /// Hierarchy edges are left to their indices.
  ///
  /// Only fires on the default graph (or wildcard).
  pub(super) fn expand_property_hierarchy<'a>(
    &'a self,
    subject: Option<NamedOrBlankNodeRef<'a>>,
    predicate: Option<NamedNodeRef<'a>>,
    object: Option<TermRef<'a>>,
    graph_name: Option<GraphNameRef<'a>>,
    prove: bool,
  ) -> Vec<Quad> {
    if self.state == MaterializationState::Never
      || self.property_index.is_empty()
      || !matches!(graph_name, None | Some(GraphNameRef::DefaultGraph))
    {
      return Vec::new();
    }
    let witnesses = |p: Option<NamedNodeRef<'_>>| {
      self
        .inverse_expand(subject, p, object, None, prove, false)
        .filter_map(Result::ok)
        .collect::<Vec<_>>()
    };
    let mut out = Vec::new();
    match predicate {
      Some(q) if !is_hierarchy_edge(q) => {
        out.extend(
          self
            .property_witnesses(subject, q, object, prove)
            .into_iter()
            .map(|(_, w)| Quad::new(w.subject, q.into_owned(), w.object, GraphName::DefaultGraph)),
        );
      }
      Some(_) => {}
      // ponytail: a wildcard predicate scans the pattern once more (and with
      // `prove` proves it once more); index witnesses by predicate if
      // `?s ?p ?o` over large data gets slow.
      None => {
        for w in witnesses(None) {
          let sups = self
            .property_index
            .ancestors(&Term::NamedNode(w.predicate.clone()));
          for sup in sups.into_iter().flatten() {
            if let Some(sup) = lift_target(&w.predicate, sup) {
              out.push(Quad::new(
                w.subject.clone(),
                sup.clone(),
                w.object.clone(),
                GraphName::DefaultGraph,
              ));
            }
          }
        }
      }
    }
    out
  }

  /// Query-time `owl:sameAs` propagation.
  ///
  /// Given a fully-bound pattern `?s ?p ?o`, emits it when a witness `s' p o'`
  /// exists for some `s'` in the subject's equivalence class and `o'` in the
  /// object's equivalence class.  The predicate is held fixed (properties are
  /// not expanded).  Base triples are stored under whichever class member was
  /// asserted — not necessarily the union-find root — so we enumerate the full
  /// class rather than only canonicalizing.
  ///
  /// Only fires when:
  /// - Subject, predicate and object are all bound (mirrors the bound-pattern
  ///   style of the other expanders; unbound enumeration is not supported).
  /// - At least one of subject/object actually has a sameAs equivalence.
  /// - The graph name is default or wildcard.
  pub(super) fn expand_same_as<'a>(
    &'a self,
    subject: Option<NamedOrBlankNodeRef<'a>>,
    predicate: Option<NamedNodeRef<'a>>,
    object: Option<TermRef<'a>>,
    graph_name: Option<GraphNameRef<'a>>,
    rdfs7: bool,
  ) -> Vec<Quad> {
    if self.state == MaterializationState::Never {
      return Vec::new();
    }

    let graph_ok = matches!(graph_name, None | Some(GraphNameRef::DefaultGraph));
    if !graph_ok {
      return Vec::new();
    }

    let (Some(s), Some(pred), Some(o)) = (subject, predicate, object) else {
      return Vec::new();
    };

    let subject_term: Term = s.into_owned().into();
    let object_term: Term = o.into_owned();

    let subj_class = self.same_as_index.equivalence_class(&subject_term);
    let obj_class = self.same_as_index.equivalence_class(&object_term);

    // No sameAs information to exploit — leave it to the base/entailed sources.
    if subj_class.len() <= 1 && obj_class.len() <= 1 {
      return Vec::new();
    }

    let queried_predicate = pred.into_owned();
    if self
      .same_as_witnesses(&subject_term, &queried_predicate, &object_term, rdfs7)
      .next()
      .is_some()
    {
      return vec![Quad::new(s.into_owned(), queried_predicate, object_term, GraphName::DefaultGraph)];
    }
    Vec::new()
  }
}
