//! The parity gate — the acceptance test for the backward track.
//!
//! For every parity fixture, the forward harness ([`forward_set`]: `materialize()`)
//! and the lazy backward harness
//! ([`backward_set`]: `prepare_indices()` + Source 8) must return the EXACT same
//! quad set. On mismatch the symmetric difference is printed (forward-only vs
//! backward-only) so a gap is debuggable rather than just a red bar. Both
//! harnesses share construction and access path; the only difference is
//! `materialize()` vs
//! `prepare_indices()`.

use std::collections::HashSet;

use oxrdf::Quad;

/// Render the symmetric difference of two answer sets, sorted, for messages.
pub(crate) fn diff_report(forward: &HashSet<Quad>, backward: &HashSet<Quad>) -> String {
  let mut fwd_only: Vec<String> = forward.difference(backward).map(|q| q.to_string()).collect();
  let mut bwd_only: Vec<String> = backward.difference(forward).map(|q| q.to_string()).collect();
  fwd_only.sort();
  bwd_only.sort();
  format!(
    "forward-only ({}):\n  {}\nbackward-only ({}):\n  {}",
    fwd_only.len(),
    fwd_only.join("\n  "),
    bwd_only.len(),
    bwd_only.join("\n  ")
  )
}

#[cfg(test)]
mod tests {
  use oxrdf::GraphName;

  use super::*;
  use crate::tests::parity::{
    all_quads, core_quads, parity_fixtures, reasoner_with_both_presets,
  };
  use crate::tests::parity_backward::backward_set;
  use crate::tests::parity_forward::forward_set;

  /// The gate: forward == backward on every fixture.
  #[test]
  fn forward_backward_parity_over_all_fixtures() {
    for fx in parity_fixtures() {
      let forward = forward_set(&fx.facts);
      let backward = backward_set(&fx.facts);
      assert!(
        forward == backward,
        "[{}] forward/backward parity broken\n{}",
        fx.name,
        diff_report(&forward, &backward)
      );
    }
  }

  /// Parity must not hold trivially: each fixture's closure strictly extends
  /// its base facts, and contains every expected derivation.
  #[test]
  fn parity_is_non_vacuous_for_every_fixture() {
    for fx in parity_fixtures() {
      let forward = forward_set(&fx.facts);
      let base: HashSet<Quad> = fx
        .facts
        .iter()
        .map(|t| t.clone().in_graph(GraphName::DefaultGraph))
        .collect();
      assert!(
        forward.len() > base.len() && forward.is_superset(&base),
        "[{}] closure does not extend the base facts",
        fx.name
      );
      for t in &fx.expected {
        assert!(forward.contains(&t.clone().in_graph(GraphName::DefaultGraph)));
      }
    }
  }

  /// The backward side really goes through Source 8: without it (core only)
  /// at least one fixture loses derivations that the full lazy view returns.
  #[test]
  fn backward_parity_leans_on_source8() {
    let mut leaned = false;
    for fx in parity_fixtures() {
      let mut lazy = reasoner_with_both_presets(&fx.facts);
      lazy.prepare_indices().unwrap();
      let core = core_quads(&lazy);
      let all = all_quads(&lazy);
      assert!(all.is_superset(&core), "[{}] Source 8 dropped core answers", fx.name);
      leaned |= all.len() > core.len();
    }
    assert!(leaned, "no fixture needed Source 8: the gate would be vacuous");
  }
}
