// src/same_as.rs

use oxrdf::{NamedNode, NamedOrBlankNode, Term, TermRef, Triple};
use rustc_hash::FxHashMap;
use std::collections::HashMap;

/// Union-find structure tracking owl:sameAs equivalence classes.
///
/// Instead of materializing all sameAs consequences as triples,
/// we maintain equivalence classes and canonicalize terms at lookup time.
///
/// Uses path compression for near-O(1) amortized find operations.
#[derive(Debug, Clone)]
pub struct SameAsIndex {
  /// Union-find parent pointers. If a term is absent, it is its own root.
  parent: FxHashMap<Term, Term>,
  /// Rank for union-by-rank (keeps tree balanced)
  rank: HashMap<Term, usize>,
  generation: u64,
}

impl SameAsIndex {
  pub fn new() -> Self {
    Self {
      parent: FxHashMap::default(),
      rank: HashMap::new(),
      generation: 0u64,
    }
  }

  pub fn generation(&self) -> u64 {
    self.generation
  }

  /// Returns true if the index is tracking any equivalences.
  pub fn is_empty(&self) -> bool {
    self.parent.is_empty()
  }

  /// Returns the number of terms that have been merged into equivalence classes.
  pub fn len(&self) -> usize {
    self.parent.len()
  }

  /// Declare two terms as equivalent (owl:sameAs).
  /// Merges their equivalence classes using union-by-rank.
  pub fn merge(&mut self, x: TermRef, y: TermRef) {
    let rx = self.find(x);
    let ry = self.find(y);
    if rx == ry {
      return;
    }

    let rank_x = self.rank.get(&rx).copied().unwrap_or(0);
    let rank_y = self.rank.get(&ry).copied().unwrap_or(0);

    match rank_x.cmp(&rank_y) {
      std::cmp::Ordering::Less => {
        self.parent.insert(rx, ry);
      }
      std::cmp::Ordering::Greater => {
        self.parent.insert(ry, rx);
      }
      std::cmp::Ordering::Equal => {
        self.parent.insert(ry, rx.clone());
        *self.rank.entry(rx).or_insert(0) += 1;
      }
    }
    self.generation += 1;
  }

  /// Find the canonical representative for a term.
  /// Applies path compression so subsequent lookups are O(α(n)) ≈ O(1).
  pub fn find(&mut self, term: TermRef) -> Term {
    let owned = term.into_owned();
    if !self.parent.contains_key(&owned) {
      return owned;
    }

    // Collect the chain
    let mut path = Vec::new();
    let mut current = owned;

    loop {
      match self.parent.get(&current) {
        Some(p) if *p != current => {
          path.push(current.clone());
          current = p.clone();
        }
        _ => break,
      }
    }

    // Path compression — point everything directly to root
    for node in path {
      self.parent.insert(node, current.clone());
    }

    current
  }

  /// Non-mutating find — chases pointers without path compression.
  /// Useful when you only have a shared reference.
  pub fn find_readonly(&self, term: &Term) -> Term {
    let mut current = term.clone();
    loop {
      match self.parent.get(&current) {
        Some(p) if *p != current => {
          current = p.clone();
        }
        _ => return current,
      }
    }
  }

  /// Canonicalize a triple — replace subject, predicate, object
  /// with their canonical representatives.
  pub fn canonicalize_triple(&self, triple: &Triple) -> Triple {
    let canon_s = self.canonicalize_subject(&triple.subject);
    let canon_p = self.canonicalize_named_node(&triple.predicate);
    let canon_o = self.canonicalize_term(&triple.object);
    Triple::new(canon_s, canon_p, canon_o)
  }

  /// Canonicalize a subject.
  pub fn canonicalize_subject(&self, subject: &NamedOrBlankNode) -> NamedOrBlankNode {
    let term: Term = match subject {
      NamedOrBlankNode::NamedNode(n) => Term::NamedNode(n.clone()),
      NamedOrBlankNode::BlankNode(b) => Term::BlankNode(b.clone()),
    };

    let canon = self.find_readonly(&term);
    match canon {
      Term::NamedNode(n) => NamedOrBlankNode::NamedNode(n),
      Term::BlankNode(b) => NamedOrBlankNode::BlankNode(b),
      _ => subject.clone(),
    }
  }

  /// Canonicalize a named node (for predicates).
  pub fn canonicalize_named_node(&self, node: &NamedNode) -> NamedNode {
    let term = Term::NamedNode(node.clone());
    let canon = self.find_readonly(&term);
    match canon {
      Term::NamedNode(n) => n,
      _ => node.clone(),
    }
  }

  /// Canonicalize a term (for objects).
  pub fn canonicalize_term(&self, term: &Term) -> Term {
    self.find_readonly(term)
  }

  /// Returns all terms in the same equivalence class as the given term.
  pub fn equivalence_class(&self, term: &Term) -> Vec<Term> {
    let root = self.find_readonly(term);
    let mut members = vec![root.clone()];
    for (k, _) in &self.parent {
      if self.find_readonly(k) == root && *k != root {
        members.push(k.clone());
      }
    }
    members
  }
}

impl Default for SameAsIndex {
  fn default() -> Self {
    Self::new()
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use oxrdf::NamedNode;

  fn nn(s: &str) -> Term {
    Term::NamedNode(NamedNode::new_unchecked(s))
  }

  #[test]
  fn test_find_self() {
    let idx = SameAsIndex::new();
    let a = nn("http://ex.org/a");
    assert_eq!(idx.find_readonly(&a), a);
  }

  #[test]
  fn test_merge_and_find() {
    let mut idx = SameAsIndex::new();
    let a = nn("http://ex.org/a");
    let b = nn("http://ex.org/b");

    idx.merge(a.as_ref(), b.as_ref());

    let ra = idx.find_readonly(&a);
    let rb = idx.find_readonly(&b);
    assert_eq!(ra, rb);
  }

  #[test]
  fn test_transitivity() {
    let mut idx = SameAsIndex::new();
    let a = nn("http://ex.org/a");
    let b = nn("http://ex.org/b");
    let c = nn("http://ex.org/c");

    idx.merge(a.as_ref(), b.as_ref());
    idx.merge(b.as_ref(), c.as_ref());

    let ra = idx.find_readonly(&a);
    let rc = idx.find_readonly(&c);
    assert_eq!(ra, rc);
  }

  #[test]
  fn test_canonicalize_triple() {
    let mut idx = SameAsIndex::new();
    let alice = nn("http://ex.org/alice");
    let bob = nn("http://ex.org/bob");
    idx.merge(alice.as_ref(), bob.as_ref());

    let triple = Triple::new(
      NamedNode::new_unchecked("http://ex.org/alice"),
      NamedNode::new_unchecked("http://ex.org/knows"),
      nn("http://ex.org/charlie"),
    );

    let canonical = idx.canonicalize_triple(&triple);

    // Subject should be the canonical representative
    let alice_canon = idx.find_readonly(&alice);
    let canon_subj = Term::from(canonical.subject);
    assert_eq!(canon_subj, alice_canon);
  }

  #[test]
  fn test_equivalence_class() {
    let mut idx = SameAsIndex::new();
    let a = nn("http://ex.org/a");
    let b = nn("http://ex.org/b");
    let c = nn("http://ex.org/c");

    idx.merge(a.as_ref(), b.as_ref());
    idx.merge(b.as_ref(), c.as_ref());

    let class = idx.equivalence_class(&a);
    assert_eq!(class.len(), 3);
    assert!(class.contains(&a));
    assert!(class.contains(&b));
    assert!(class.contains(&c));
  }

  #[test]
  fn test_path_compression() {
    let mut idx = SameAsIndex::new();
    let a = nn("http://ex.org/a");
    let b = nn("http://ex.org/b");
    let c = nn("http://ex.org/c");
    let d = nn("http://ex.org/d");

    // Build a chain: a->b->c->d
    idx.merge(a.as_ref(), b.as_ref());
    idx.merge(b.as_ref(), c.as_ref());
    idx.merge(c.as_ref(), d.as_ref());

    // find with compression
    let root = idx.find(a.as_ref());
    // After compression, a should point directly to root
    assert_eq!(idx.find(a.as_ref()), root);
    assert_eq!(idx.find(b.as_ref()), root);
    assert_eq!(idx.find(c.as_ref()), root);
    assert_eq!(idx.find(d.as_ref()), root);
  }
}
