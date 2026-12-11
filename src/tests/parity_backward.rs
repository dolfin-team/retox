//! The lazy Source-8 backward-chaining enumeration harness.
//!
//! [`backward_set`] is the backward twin of `forward_set`. It builds the
//! SAME reasoner (via [`reasoner_with_both_presets`]) and enumerates via the
//! SAME access path — `quads_matching(None, None, None, None)` through
//! [`all_quads`]. The ONLY difference from the forward harness is that it calls
//! [`prepare_indices`](crate::model::reasoning_dataset::ReasoningDataset::prepare_indices)
//! instead of `materialize()`, leaving the reasoner in the `IndicesReady` state
//! where the all-wildcard enumeration triggers the lazy Source-8 backward path.
//!
//! Keeping the access path identical is what lets the parity gate isolate exactly the
//! property under test (forward materialization vs. lazy backward chaining).

use std::collections::HashSet;

use oxrdf::{Quad, Triple};

use crate::tests::parity::{all_quads, reasoner_with_both_presets};

/// The full answer set produced by the lazy Source-8 backward path.
///
/// Builds the combined-preset reasoner over `facts`, prepares its indices
/// (NOT `materialize()`), then enumerates every quad via the all-wildcard
/// `quads_matching(None, None, None, None)` access path — which drives the lazy
/// backward chaining in the `IndicesReady` state.
pub(crate) fn backward_set(facts: &[Triple]) -> HashSet<Quad> {
  let mut reasoner = reasoner_with_both_presets(facts);
  reasoner.prepare_indices().unwrap();
  all_quads(&reasoner)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::tests::parity::parity_fixtures;
  use oxrdf::GraphName;

  /// The lazy backward enumeration over each fixture must be non-empty and must
  /// contain every `expected` derivation (in the default graph). Because each
  /// fixture's `expected` triples are genuine derivations absent from the base
  /// facts, this pins non-vacuity: a rule-derived closure is actually produced by
  /// the Source-8 path, not merely echoed back from the base store.
  #[test]
  fn backward_set_contains_expected_derivations() {
    for fx in parity_fixtures() {
      let answers = backward_set(&fx.facts);
      assert!(
        !answers.is_empty(),
        "[{}] backward_set must be non-empty",
        fx.name
      );

      for t in &fx.expected {
        let q = t.clone().in_graph(GraphName::DefaultGraph);
        assert!(
          answers.contains(&q),
          "[{}] backward_set must contain expected derivation {t}",
          fx.name
        );
      }
    }
  }
}
