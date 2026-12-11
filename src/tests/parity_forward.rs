//! The forward ground-truth harness.
//!
//! [`forward_set`] is the reference answer set the parity gate compares the lazy
//! backward path against. It builds the reasoner with
//! [`reasoner_with_both_presets`], runs `materialize()`, and enumerates via the
//! all-wildcard `quads_matching(None, None, None, None)` access path through
//! [`all_quads`] — base ∪ entailed ∪ index expansion.
//!
//! `backward_set` uses the same construction and the same access path;
//! the only difference between the two harnesses is the
//! pre-enumeration step — `materialize()` here vs `prepare_indices()` there.

use std::collections::HashSet;

use oxrdf::{Quad, Triple};

use crate::tests::parity::{all_quads, reasoner_with_both_presets};

/// The full answer set produced by forward materialization.
pub(crate) fn forward_set(facts: &[Triple]) -> HashSet<Quad> {
  let mut reasoner = reasoner_with_both_presets(facts);
  reasoner.materialize().unwrap();
  all_quads(&reasoner)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::tests::parity::parity_fixtures;
  use oxrdf::GraphName;

  /// The forward closure over each fixture contains every `expected`
  /// derivation (in the default graph).
  #[test]
  fn forward_set_contains_expected_derivations() {
    for fx in parity_fixtures() {
      let answers = forward_set(&fx.facts);
      for t in &fx.expected {
        let q = t.clone().in_graph(GraphName::DefaultGraph);
        assert!(
          answers.contains(&q),
          "[{}] forward_set must contain expected derivation {t}",
          fx.name
        );
      }
    }
  }
}
