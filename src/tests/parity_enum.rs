//! The all-wildcard enumeration entry.
//!
//! `prove(?s ?p ?o)` — every position a wildcard — is the heaviest goal the
//! tabled engine sees: it must try every rule (the concrete-predicate index AND
//! `var_head_rules`), key correctly in the memo table, terminate on the cyclic
//! fixture, and return the *full* closure, not a subset.

#[cfg(test)]
mod parity_enum {
  use std::collections::HashSet;

  use oxrdf::{GraphName, Quad, Triple};

  use crate::model::reasoning_dataset::BackwardOracle;
  use crate::tests::parity::{all_quads, parity_fixtures, reasoner_with_both_presets};
  use crate::{PatternTerm, TriplePattern, Variable};

  /// `?s ?p ?o`.
  fn all_wildcard() -> TriplePattern {
    TriplePattern::new(
      PatternTerm::Variable(Variable::new("s")),
      PatternTerm::Variable(Variable::new("p")),
      PatternTerm::Variable(Variable::new("o")),
    )
  }

  fn as_triples(quads: HashSet<Quad>) -> HashSet<Triple> {
    quads.into_iter().map(Triple::from).collect()
  }

  /// Raw `prove(?,?,?)` over the recursion-safe oracle terminates on every
  /// fixture (the cyclic one included) and, together with the core it proves
  /// against, yields exactly the forward closure.
  #[test]
  fn prove_all_wildcard_terminates_and_is_complete() {
    for fx in parity_fixtures() {
      // Forward reference.
      let mut forward = reasoner_with_both_presets(&fx.facts);
      forward.materialize().unwrap();
      let want = as_triples(all_quads(&forward));

      // Lazy reasoner: prepare_indices() then raw prove(?,?,?).
      let mut lazy = reasoner_with_both_presets(&fx.facts);
      lazy.prepare_indices().unwrap();
      let oracle = BackwardOracle(&lazy);
      let engine = lazy.backward_engine(&oracle);
      let proved: HashSet<Triple> = engine.prove(&all_wildcard()).unwrap().into_iter().collect();

      for t in &fx.expected {
        assert!(proved.contains(t), "[{}] prove(?,?,?) misses {t}", fx.name);
      }
      let core = as_triples(all_quads(&oracle));
      let got: HashSet<Triple> = core.union(&proved).cloned().collect();
      let missing: Vec<_> = want.difference(&got).collect();
      let extra: Vec<_> = got.difference(&want).collect();
      assert!(
        missing.is_empty() && extra.is_empty(),
        "[{}] prove(?,?,?) ∪ core != forward closure\n  missing: {missing:?}\n  extra: {extra:?}",
        fx.name
      );
    }
  }

  /// A second `prove` of the same goal hits the completed memo entry and
  /// returns the same answer set.
  #[test]
  fn repeated_prove_returns_cached_complete_answer() {
    for fx in parity_fixtures() {
      let mut reasoner = reasoner_with_both_presets(&fx.facts);
      reasoner.prepare_indices().unwrap();
      let oracle = BackwardOracle(&reasoner);
      let engine = reasoner.backward_engine(&oracle);
      let first: HashSet<Triple> = engine.prove(&all_wildcard()).unwrap().into_iter().collect();
      let second: HashSet<Triple> = engine.prove(&all_wildcard()).unwrap().into_iter().collect();
      assert_eq!(first, second, "[{}] cached answer differs", fx.name);
      assert!(
        fx.expected
          .iter()
          .all(|t| second.contains(t) || fx.facts.contains(t)),
        "[{}] cached answer incomplete",
        fx.name
      );
      // The proved triples are default-graph answers of the full dataset too.
      let all = all_quads(&reasoner);
      for t in &second {
        assert!(all.contains(&t.clone().in_graph(GraphName::DefaultGraph)));
      }
    }
  }
}
