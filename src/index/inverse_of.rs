// src/index/inverse_of.rs

use oxrdf::vocab::{rdf, rdfs};
use oxrdf::{GraphName, NamedNode, NamedOrBlankNode, Quad, Term, Triple};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::model::vocab::owl;
use crate::{Condition, PatternTerm, Rule, TriplePattern};

const OWL_SYMMETRIC: &str = "http://www.w3.org/2002/07/owl#SymmetricProperty";
const OWL_TRANSITIVE: &str = "http://www.w3.org/2002/07/owl#TransitiveProperty";

/// Union-find over properties tracking `owl:inverseOf` and
/// `owl:equivalentProperty`, with orientation.
///
/// Each property points to a parent with a parity bit: `true` when it is the
/// inverse of its parent. Chains compose (`A inverseOf B`, `B inverseOf C`
/// put A and C in one class with parity "same", i.e. A ≡ C).
///
/// Every class has a **reference** property, its lexicographically smallest
/// IRI: deterministic, independent of declaration order and stable under
/// merges. Triples are rewritten into the reference (s/o swapped when the
/// property is inverted relative to it), so one stored form answers every
/// member of the class.
///
/// A class where some property ends up inverted relative to itself
/// (`p inverseOf p`, or a parity conflict) is **symmetric**: every member is
/// then its own inverse, and the canonical form of `x p y` is both
/// `x ref y` and `y ref x`.
///
/// `owl:inverseOf` / `owl:sameAs` / `owl:equivalentProperty` themselves are
/// never members, and only named properties take part (`[ owl:inverseOf p ]`
/// blank nodes are ignored).
#[derive(Debug, Clone, Default)]
pub struct InverseIndex {
  /// Parent pointer and parity relative to it. Roots are absent.
  parent: FxHashMap<NamedNode, (NamedNode, bool)>,
  /// Members per root (the root included), sorted by IRI: `[0]` is the
  /// reference.
  members: FxHashMap<NamedNode, Vec<NamedNode>>,
  /// Roots of symmetric classes.
  symmetric: FxHashSet<NamedNode>,
  generation: u64,
}

impl InverseIndex {
  pub fn new() -> Self {
    Self::default()
  }

  /// Bumped on every change (merge or new symmetric class).
  pub fn generation(&self) -> u64 {
    self.generation
  }

  pub fn is_empty(&self) -> bool {
    self.members.is_empty()
  }

  /// Whether `p` belongs to some inverse class.
  pub fn contains(&self, p: &NamedNode) -> bool {
    self.parent.contains_key(p) || self.members.contains_key(p)
  }

  /// Record a `p owl:inverseOf q` declaration.
  pub fn declare(&mut self, p: &Term, q: &Term) {
    self.relate(p, q, true);
  }

  /// Record a `p owl:equivalentProperty q` declaration (same direction).
  pub fn declare_equivalent(&mut self, p: &Term, q: &Term) {
    self.relate(p, q, false);
  }

  /// Shared guard: only two named properties, neither of them the
  /// vocabulary itself (`owl:inverseOf`, `owl:sameAs`,
  /// `owl:equivalentProperty`). A blank-node object
  /// (`p owl:equivalentProperty [ owl:inverseOf q ]`) is ignored.
  fn relate(&mut self, p: &Term, q: &Term, inverted: bool) {
    let (Term::NamedNode(p), Term::NamedNode(q)) = (p, q) else {
      return;
    };
    if [p, q].iter().any(|n| {
      [owl::INVERSE_OF, owl::SAME_AS, owl::EQUIVALENT_PROPERTY].contains(&n.as_str())
    }) {
      return;
    }
    self.union(p, q, inverted);
  }

  /// Update from a quad if it is an `owl:inverseOf` or
  /// `owl:equivalentProperty` declaration.
  pub fn update_for_quad(&mut self, quad: &Quad) {
    let subject = || quad.subject.clone().into();
    match quad.predicate.as_str() {
      owl::INVERSE_OF => self.declare(&subject(), &quad.object),
      owl::EQUIVALENT_PROPERTY => self.declare_equivalent(&subject(), &quad.object),
      _ => {}
    }
  }

  /// Root of `p` and the parity of `p` relative to it.
  ///
  /// ponytail: no path compression (read-only); declared properties are few.
  /// Compress in `union` if ontologies with long inverse chains show up.
  fn find(&self, p: &NamedNode) -> (NamedNode, bool) {
    let mut cur = p.clone();
    let mut parity = false;
    while let Some((up, inv)) = self.parent.get(&cur) {
      parity ^= inv;
      cur = up.clone();
    }
    (cur, parity)
  }

  fn union(&mut self, p: &NamedNode, q: &NamedNode, inverted: bool) {
    for n in [p, q] {
      if !self.contains(n) {
        self.members.insert(n.clone(), vec![n.clone()]);
      }
    }
    let (rp, pp) = self.find(p);
    let (rq, pq) = self.find(q);
    if rp == rq {
      // Same class: a conflicting parity makes it symmetric.
      if pp ^ pq != inverted && self.symmetric.insert(rp) {
        self.generation += 1;
      }
      return;
    }
    // Attach the smaller class under the larger one, so that
    // parity(q) = parity(p) ^ inverted holds afterwards.
    let (big, small) = if self.members[&rp].len() >= self.members[&rq].len() {
      (rp, rq)
    } else {
      (rq, rp)
    };
    let mut moved = self.members.remove(&small).unwrap_or_default();
    self
      .parent
      .insert(small.clone(), (big.clone(), pp ^ pq ^ inverted));
    let list = self.members.get_mut(&big).expect("root has members");
    list.append(&mut moved);
    list.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    if self.symmetric.remove(&small) {
      self.symmetric.insert(big);
    }
    self.generation += 1;
  }

  /// Whether `p` is in a symmetric class (its own inverse).
  pub fn is_symmetric(&self, p: &NamedNode) -> bool {
    self.contains(p) && self.symmetric.contains(&self.find(p).0)
  }

  /// The reference property of `p`'s class, and whether `x p y` must be
  /// swapped to `y ref x`. `(p, false)` for a property outside the index;
  /// never swaps in a symmetric class (both orientations are kept there).
  pub fn canonical_property(&self, p: &NamedNode) -> (NamedNode, bool) {
    if !self.contains(p) {
      return (p.clone(), false);
    }
    let (root, parity) = self.find(p);
    let reference = self.members[&root][0].clone();
    if self.symmetric.contains(&root) {
      return (reference, false);
    }
    let swap = parity ^ self.find(&reference).1;
    (reference, swap)
  }

  /// Every member of `p`'s class with whether it is inverted relative to
  /// `p` (`p` itself included, unswapped). Empty outside the index. In a
  /// symmetric class each member is both, so it is listed twice.
  pub fn equivalents(&self, p: &NamedNode) -> Vec<(NamedNode, bool)> {
    if !self.contains(p) {
      return Vec::new();
    }
    let (root, parity) = self.find(p);
    let symmetric = self.symmetric.contains(&root);
    let mut out = Vec::new();
    for m in &self.members[&root] {
      if symmetric {
        out.push((m.clone(), false));
        out.push((m.clone(), true));
      } else {
        out.push((m.clone(), self.find(m).1 ^ parity));
      }
    }
    out
  }

  /// The canonical form(s) of a triple: its predicate rewritten into the
  /// reference, s/o swapped when inverted. A symmetric class yields both
  /// orientations. A literal object is never swapped: a triple needing a swap
  /// stays as written (inverse properties with literal values are invalid
  /// anyway).
  ///
  /// Schema facts about a member property are also restated for the
  /// reference, *next to* the original (`q rdfs:domain C` ⇒ `ref rdfs:range C`
  /// when `q` is inverted; `rdf:type owl:SymmetricProperty` /
  /// `owl:TransitiveProperty` carry over unchanged), so rules joining a
  /// variable predicate with them (`rdfs2`, `owl-symmetric`, …) still fire on
  /// the rewritten data.
  pub fn canonicalize_triple(&self, t: &Triple) -> Vec<Triple> {
    if self.is_empty() {
      return vec![t.clone()];
    }
    if let Some(schema) = self.restate_schema(t) {
      return schema;
    }
    if !self.contains(&t.predicate) {
      return vec![t.clone()];
    }
    let (reference, swap) = self.canonical_property(&t.predicate);
    let straight = Triple::new(t.subject.clone(), reference.clone(), t.object.clone());
    let swapped = swap_triple(&t.subject, &reference, &t.object);
    // A literal object is renamed like any other (as `canonicalize_pattern`
    // does), only a needed swap is refused.
    match (swapped, self.is_symmetric(&t.predicate), swap) {
      (Some(s), true, _) => vec![straight, s],
      (None, true, _) | (_, false, false) => vec![straight],
      (Some(s), false, true) => vec![s],
      (None, false, true) => vec![t.clone()],
    }
  }

  /// [`canonicalize_triple`](Self::canonicalize_triple) for a quad, keeping
  /// its graph.
  pub fn canonicalize_quad(&self, q: &Quad) -> Vec<Quad> {
    let t = Triple::new(q.subject.clone(), q.predicate.clone(), q.object.clone());
    self
      .canonicalize_triple(&t)
      .into_iter()
      .map(|t| t.in_graph(q.graph_name.clone()))
      .collect()
  }

  fn restate_schema(&self, t: &Triple) -> Option<Vec<Triple>> {
    let NamedOrBlankNode::NamedNode(p) = &t.subject else {
      return None;
    };
    if !self.contains(p) {
      return None;
    }
    let pred = t.predicate.as_ref();
    let carried = pred == rdf::TYPE
      && matches!(&t.object, Term::NamedNode(c) if [OWL_SYMMETRIC, OWL_TRANSITIVE].contains(&c.as_str()));
    if !carried && pred != rdfs::DOMAIN && pred != rdfs::RANGE {
      return None;
    }
    let (reference, swap) = self.canonical_property(p);
    let mut out = vec![t.clone()];
    let mut restate = |pred: NamedNode| {
      let r = Triple::new(reference.clone(), pred, t.object.clone());
      if !out.contains(&r) {
        out.push(r);
      }
    };
    if carried {
      restate(t.predicate.clone());
    } else {
      let flipped = if pred == rdfs::DOMAIN {
        rdfs::RANGE
      } else {
        rdfs::DOMAIN
      };
      if self.is_symmetric(p) {
        restate(t.predicate.clone());
        restate(flipped.into_owned());
      } else if swap {
        restate(flipped.into_owned());
      } else {
        restate(t.predicate.clone());
      }
    }
    Some(out)
  }

  /// Every triple equivalent to `t` through its predicate's class (one per
  /// member and orientation, `t` included), skipping swaps of a literal.
  pub fn equivalent_triples(&self, t: &Triple) -> Vec<Triple> {
    let eq = self.equivalents(&t.predicate);
    if eq.is_empty() {
      return vec![t.clone()];
    }
    let mut out = Vec::new();
    for (m, swap) in eq {
      let form = if swap {
        swap_triple(&t.subject, &m, &t.object)
      } else {
        Some(Triple::new(t.subject.clone(), m, t.object.clone()))
      };
      if let Some(form) = form
        && !out.contains(&form)
      {
        out.push(form);
      }
    }
    out
  }

  /// The `owl:inverseOf` (inverted pairs, `p p` in a symmetric class) and
  /// `owl:sameAs` (distinct same-direction pairs, e.g. A ≡ C from
  /// `A inverseOf B`, `B inverseOf C`) facts the index entails, in the
  /// default graph.
  // Same-direction pairs are entailed as owl:sameAs (historical; also covers
  // owl:equivalentProperty declarations). Switching to owl:equivalentProperty
  // means updating the declaration filters in reasoning_dataset.rs
  // (inverse_expand, contains_with) and chain_composes_to_same_direction.
  pub fn entailed_declarations(&self) -> Vec<Quad> {
    let inverse_of = NamedNode::new_unchecked(owl::INVERSE_OF);
    let same_as = NamedNode::new_unchecked(owl::SAME_AS);
    let mut out = Vec::new();
    for members in self.members.values() {
      for a in members {
        for (b, swap) in self.equivalents(a) {
          let pred = if swap {
            &inverse_of
          } else if &b != a {
            &same_as
          } else {
            continue;
          };
          out.push(Quad::new(
            a.clone(),
            pred.clone(),
            b,
            GraphName::DefaultGraph,
          ));
        }
      }
    }
    out
  }

  /// A pattern with its concrete predicate rewritten into the reference (s/o
  /// swapped when inverted; left alone when the object is a concrete
  /// literal). Symmetric classes keep their orientation: both are stored.
  pub fn canonicalize_pattern(&self, p: &TriplePattern) -> TriplePattern {
    let PatternTerm::Concrete(Term::NamedNode(pred)) = &p.predicate else {
      return p.clone();
    };
    if !self.contains(pred) {
      return p.clone();
    }
    let (reference, swap) = self.canonical_property(pred);
    let reference = PatternTerm::Concrete(Term::NamedNode(reference));
    if !swap {
      return TriplePattern::new(p.subject.clone(), reference, p.object.clone());
    }
    if matches!(&p.object, PatternTerm::Concrete(Term::Literal(_))) {
      return p.clone();
    }
    TriplePattern::new(p.object.clone(), reference, p.subject.clone())
  }

  /// A rule with every concrete-predicate pattern (body, nested formulas,
  /// head) canonicalized. Property paths are left alone: they are evaluated
  /// over query views that already answer every member of a class.
  pub fn canonicalize_rule(&self, rule: &Rule) -> Rule {
    if self.is_empty() {
      return rule.clone();
    }
    let mut r = rule.clone();
    r.conditions = self.canonicalize_conditions(&rule.conditions);
    r.conclusions = rule
      .conclusions
      .iter()
      .map(|p| self.canonicalize_pattern(p))
      .collect();
    r
  }

  fn canonicalize_conditions(&self, conds: &[Condition]) -> Vec<Condition> {
    conds
      .iter()
      .map(|c| match c {
        Condition::Pattern(p) => Condition::Pattern(self.canonicalize_pattern(p)),
        Condition::NotIncludes { formula } => Condition::NotIncludes {
          formula: self.canonicalize_conditions(formula),
        },
        Condition::Aggregate {
          op,
          select,
          formula,
          out,
        } => Condition::Aggregate {
          op: *op,
          select: select.clone(),
          formula: self.canonicalize_conditions(formula),
          out: out.clone(),
        },
        Condition::ForAll { domain, body } => Condition::ForAll {
          domain: self.canonicalize_conditions(domain),
          body: self.canonicalize_conditions(body),
        },
        other => other.clone(),
      })
      .collect()
  }
}

/// `o p s`, or `None` when the object is a literal (cannot be a subject).
fn swap_triple(s: &NamedOrBlankNode, p: &NamedNode, o: &Term) -> Option<Triple> {
  let subject = match o {
    Term::NamedNode(n) => NamedOrBlankNode::NamedNode(n.clone()),
    Term::BlankNode(b) => NamedOrBlankNode::BlankNode(b.clone()),
    _ => return None,
  };
  Some(Triple::new(subject, p.clone(), s.clone()))
}

#[cfg(test)]
mod tests {
  use super::*;
  use oxrdf::{BlankNode, Literal};

  fn nn(s: &str) -> NamedNode {
    NamedNode::new_unchecked(format!("http://ex.org/{s}"))
  }

  fn t(s: &str) -> Term {
    nn(s).into()
  }

  fn triple(s: &str, p: &str, o: &str) -> Triple {
    Triple::new(nn(s), nn(p), nn(o))
  }

  #[test]
  fn equivalent_is_same_direction() {
    let mut idx = InverseIndex::new();
    idx.declare_equivalent(&t("q"), &t("p"));
    assert_eq!(idx.canonical_property(&nn("q")), (nn("p"), false));
    assert_eq!(
      idx.canonicalize_triple(&triple("a", "q", "b")),
      vec![triple("a", "p", "b")]
    );
    assert!(!idx.is_symmetric(&nn("p")));
  }

  #[test]
  fn equivalent_literal_is_renamed_not_swapped() {
    let mut idx = InverseIndex::new();
    idx.declare_equivalent(&t("q"), &t("p"));
    let lit: Term = Literal::new_simple_literal("x").into();
    let got = idx.canonicalize_triple(&Triple::new(nn("a"), nn("q"), lit.clone()));
    assert_eq!(got, vec![Triple::new(nn("a"), nn("p"), lit)]);
  }

  #[test]
  fn equivalent_and_inverse_conflict_is_symmetric() {
    let mut idx = InverseIndex::new();
    idx.declare(&t("p"), &t("q"));
    idx.declare_equivalent(&t("p"), &t("q"));
    assert!(idx.is_symmetric(&nn("p")));
  }

  #[test]
  fn equivalent_vocabulary_and_blank_ignored() {
    let mut idx = InverseIndex::new();
    for v in [owl::EQUIVALENT_PROPERTY, owl::INVERSE_OF, owl::SAME_AS] {
      let v: Term = NamedNode::new_unchecked(v).into();
      idx.declare_equivalent(&t("p"), &v);
      idx.declare_equivalent(&v, &t("p"));
    }
    idx.declare_equivalent(&t("p"), &BlankNode::default().into());
    assert!(idx.is_empty());
    let q = Quad::new(
      nn("p"),
      NamedNode::new_unchecked(owl::EQUIVALENT_PROPERTY),
      BlankNode::default(),
      GraphName::DefaultGraph,
    );
    idx.update_for_quad(&q);
    assert!(idx.is_empty());
  }

  #[test]
  fn simple_pair_picks_smallest_iri_and_swaps() {
    let mut idx = InverseIndex::new();
    idx.declare(&t("parentOf"), &t("childOf"));
    assert_eq!(
      idx.canonical_property(&nn("childOf")),
      (nn("childOf"), false)
    );
    assert_eq!(
      idx.canonical_property(&nn("parentOf")),
      (nn("childOf"), true)
    );
    assert_eq!(
      idx.canonicalize_triple(&triple("alice", "parentOf", "bob")),
      vec![triple("bob", "childOf", "alice")]
    );
    assert_eq!(idx.generation(), 1);
  }

  #[test]
  fn chain_composes_to_same_direction() {
    // A inverseOf B, B inverseOf C ⇒ A ≡ C (A sameAs C).
    let mut idx = InverseIndex::new();
    idx.declare(&t("C"), &t("B"));
    idx.declare(&t("B"), &t("A"));
    assert_eq!(idx.canonical_property(&nn("A")), (nn("A"), false));
    assert_eq!(idx.canonical_property(&nn("C")), (nn("A"), false));
    assert_eq!(idx.canonical_property(&nn("B")), (nn("A"), true));
    let decls = idx.entailed_declarations();
    let same = NamedNode::new_unchecked(owl::SAME_AS);
    let a_same_c = Quad::new(nn("A"), same, t("C"), GraphName::DefaultGraph);
    assert!(decls.contains(&a_same_c), "{decls:?}");
  }

  #[test]
  fn reference_is_order_independent() {
    let decls = [("q", "p"), ("r", "q"), ("s", "r"), ("z", "s")];
    let mut fwd = InverseIndex::new();
    let mut rev = InverseIndex::new();
    for (a, b) in decls {
      fwd.declare(&t(a), &t(b));
    }
    for (a, b) in decls.iter().rev() {
      rev.declare(&t(b), &t(a));
    }
    for p in ["p", "q", "r", "s", "z"] {
      assert_eq!(
        fwd.canonical_property(&nn(p)),
        rev.canonical_property(&nn(p)),
        "{p}"
      );
    }
    assert_eq!(fwd.canonical_property(&nn("z")).0, nn("p"));
  }

  #[test]
  fn self_inverse_is_symmetric() {
    let mut idx = InverseIndex::new();
    idx.declare(&t("knows"), &t("knows"));
    assert!(idx.is_symmetric(&nn("knows")));
    let got = idx.canonicalize_triple(&triple("a", "knows", "b"));
    assert_eq!(got.len(), 2);
    assert!(got.contains(&triple("a", "knows", "b")));
    assert!(got.contains(&triple("b", "knows", "a")));
    // Re-declaring changes nothing.
    let g = idx.generation();
    idx.declare(&t("knows"), &t("knows"));
    assert_eq!(idx.generation(), g);
  }

  #[test]
  fn parity_conflict_is_symmetric() {
    // p inv q, q inv r ⇒ p ≡ r; p inv r conflicts ⇒ symmetric class.
    let mut idx = InverseIndex::new();
    idx.declare(&t("p"), &t("q"));
    idx.declare(&t("q"), &t("r"));
    assert!(!idx.is_symmetric(&nn("p")));
    idx.declare(&t("p"), &t("r"));
    for p in ["p", "q", "r"] {
      assert!(idx.is_symmetric(&nn(p)), "{p}");
    }
  }

  #[test]
  fn literal_and_blank_objects() {
    let mut idx = InverseIndex::new();
    idx.declare(&t("parentOf"), &t("childOf"));
    let lit = Triple::new(nn("a"), nn("parentOf"), Literal::new_simple_literal("x"));
    assert_eq!(idx.canonicalize_triple(&lit), vec![lit.clone()]);
    let b = BlankNode::new_unchecked("b");
    let blank = Triple::new(nn("a"), nn("parentOf"), b.clone());
    assert_eq!(
      idx.canonicalize_triple(&blank),
      vec![Triple::new(b, nn("childOf"), nn("a"))]
    );
  }

  #[test]
  fn vocabulary_is_never_a_member() {
    let mut idx = InverseIndex::new();
    idx.declare(
      &Term::NamedNode(NamedNode::new_unchecked(owl::INVERSE_OF)),
      &t("p"),
    );
    idx.declare(&BlankNode::new_unchecked("b").into(), &t("p"));
    assert!(idx.is_empty());
  }

  #[test]
  fn domain_of_inverted_member_restates_as_range() {
    let mut idx = InverseIndex::new();
    idx.declare(&t("parentOf"), &t("childOf"));
    let domain = Triple::new(nn("parentOf"), rdfs::DOMAIN, t("Parent"));
    let got = idx.canonicalize_triple(&domain);
    assert_eq!(
      got,
      vec![domain, Triple::new(nn("childOf"), rdfs::RANGE, t("Parent"))]
    );
  }
}
