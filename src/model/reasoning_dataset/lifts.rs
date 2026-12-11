//! Backward-only rdfs7 lift rules for rule-derived triples.

use std::collections::BTreeSet;

use oxrdf::{NamedNode, Term};
use rdfs_hierarchy::SubsumptionIndex;

use super::strata::{is_hierarchy_edge, lift_target};
use crate::{PatternTerm, Rule, TriplePattern, Variable};

/// One synthetic rule `?s h ?o => ?s q ?o` per (rule head `h`, strict
/// ancestor `q` in `index`). Forward `assert_superproperties` lifts every
/// derived triple, so prove must lift rule-derived ones too (P5/D7); stored
/// facts are already lifted by Source 5. A variable-head rule may derive any
/// predicate, so it lifts every indexed edge. An empty index gives no lifts.
///
/// Parity holds for monotonic rules only: forward also lifts quantified-rule
/// outputs, which `Current` answers from `entailed` (Source 5 reads it) and
/// `IndicesReady` never derives on either side.
// ponytail: one rule per (rule head, strict ancestor), rebuilt on every
// `backward_engine` call. Ceiling: very wide property hierarchies; upgrade:
// cache keyed on `property_index.generation()`, or lift only reachable heads.
pub(super) fn subproperty_lifts<'r>(rules: impl Iterator<Item = &'r Rule>, index: &SubsumptionIndex) -> Vec<Rule> {
  if index.is_empty() {
    return Vec::new();
  }
  let mut heads: BTreeSet<NamedNode> = BTreeSet::new();
  let mut any_var_head = false;
  for c in rules.flat_map(|r| &r.conclusions) {
    match &c.predicate {
      PatternTerm::Concrete(Term::NamedNode(h)) => {
        heads.insert(h.clone());
      }
      PatternTerm::Variable(_) => any_var_head = true,
      _ => {}
    }
  }
  if any_var_head {
    heads.extend(index.children().filter_map(|c| match c {
      Term::NamedNode(h) if !is_hierarchy_edge(h.as_ref()) => Some(h.clone()),
      _ => None,
    }));
  }
  let pairs: BTreeSet<(NamedNode, NamedNode)> = heads
    .iter()
    .flat_map(|h| {
      let ancestors = index.ancestors(&Term::NamedNode(h.clone())).into_iter().flatten();
      ancestors.filter_map(move |a| lift_target(h, a).map(|q| (h.clone(), q.clone())))
    })
    .collect();
  let var = |n: &str| PatternTerm::Variable(Variable::new(n));
  let pattern = |p: &NamedNode| TriplePattern::new(var("s"), PatternTerm::Concrete(p.clone().into()), var("o"));
  pairs
    .into_iter()
    .map(|(h, q)| {
      Rule::new(format!("rdfs7-lift:{}->{}", h.as_str(), q.as_str()), [pattern(&h)], vec![pattern(&q)]).into_synthetic()
    })
    .collect()
}
