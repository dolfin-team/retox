//! OWL 2 RL inconsistency reports (`incons:` triples) read back as
//! [`Inconsistency`] values. See `model/vocab/inconsistency.rs`.

use std::collections::{BTreeMap, HashMap};

use oxrdf::{NamedOrBlankNode, Term};

use super::ReasoningDataset;
use crate::{model::dataset::Dataset, model::vocab::inconsistency as incons, symmetric_roles};

/// One violated OWL 2 RL axiom: the W3C rule id and the offending terms in
/// W3C role order. `node` is the report's Skolem node (the subject of its
/// `incons:rule` triple, e.g. to `explain` it); equality and order ignore it.
#[derive(Debug, Clone)]
pub struct Inconsistency {
  pub rule: String,
  pub terms: Vec<Term>,
  pub node: NamedOrBlankNode,
}

impl Inconsistency {
  /// Sort key: rule, then terms in N-Triples form (`Term` has no `Ord`).
  fn sort_key(&self) -> (&str, Vec<String>) {
    (
      &self.rule,
      self.terms.iter().map(ToString::to_string).collect(),
    )
  }

  /// Dedup key: [`sort_key`](Self::sort_key) with the rule's interchangeable
  /// roles in order.
  fn dedup_key(&self) -> (String, Vec<String>) {
    let (rule, mut t) = self.sort_key();
    if let Some((i, j)) = symmetric_roles(rule).filter(|&(i, j)| i.max(j) < t.len()) {
      if t[j] < t[i] {
        t.swap(i, j);
      }
    }
    (rule.to_owned(), t)
  }
}

impl PartialEq for Inconsistency {
  fn eq(&self, o: &Self) -> bool {
    (&self.rule, &self.terms) == (&o.rule, &o.terms)
  }
}
impl Eq for Inconsistency {}
impl PartialOrd for Inconsistency {
  fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
    Some(self.cmp(o))
  }
}
impl Ord for Inconsistency {
  fn cmp(&self, o: &Self) -> std::cmp::Ordering {
    self.sort_key().cmp(&o.sort_key())
  }
}

impl<D: Dataset> ReasoningDataset<D> {
  /// The OWL 2 RL violations the last reasoning pass reported, sorted, one per
  /// (rule, terms) with symmetric axioms reported once (`A disjointWith B`
  /// and `B disjointWith A`). Read from the reports the indices collected, so
  /// it also answers after `explain` (indices ready, no `entailed`).
  pub fn inconsistencies(&self) -> Vec<Inconsistency> {
    inconsistencies_of(self.reports.iter())
  }
}

/// Report triples grouped by node, one [`Inconsistency`] per dedup key (the
/// smallest `(sort_key, node)` wins), sorted. A node fed twice is harmless.
/// Shared by [`ReasoningDataset::inconsistencies`] and `Overlay`.
pub(super) fn inconsistencies_of<'a>(reports: impl Iterator<Item = &'a oxrdf::Triple>) -> Vec<Inconsistency> {
  let mut nodes: HashMap<&NamedOrBlankNode, (Option<String>, BTreeMap<usize, Term>)> =
    HashMap::new();
  for t in reports {
    let e = nodes.entry(&t.subject).or_default();
    if t.predicate.as_str() == incons::RULE {
      if let Term::Literal(l) = &t.object {
        e.0 = Some(l.value().to_owned());
      }
    } else if let Some(i) = incons::term_index(t.predicate.as_str()) {
      e.1.insert(i, t.object.clone());
    }
  }
  // Per dedup key, the smallest report wins (deterministic node).
  let mut best: HashMap<(String, Vec<String>), Inconsistency> = HashMap::new();
  for (node, (rule, terms)) in nodes {
    let Some(rule) = rule else { continue };
    let inc = Inconsistency {
      rule,
      terms: terms.into_values().collect(),
      node: node.clone(),
    };
    let key = inc.dedup_key();
    match best.get(&key) {
      Some(b) if (b.sort_key(), b.node.to_string()) <= (inc.sort_key(), inc.node.to_string()) => {
      }
      _ => {
        best.insert(key, inc);
      }
    }
  }
  let mut out: Vec<Inconsistency> = best.into_values().collect();
  out.sort();
  out
}
