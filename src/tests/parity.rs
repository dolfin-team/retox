//! Parity fixtures, plus the reasoner/enumeration helpers the
//! forward, backward and gate harnesses share.
//!
//! Every fixture is a small default-graph fact set that triggers at least one
//! derivation of the combined `rdfs_rules()` + `owl_simple_rules()` presets, with
//! the derived triples it must produce listed in `expected` (none of them is a
//! base fact), so parity over the fixtures is never vacuous.
//!
//! The helpers ([`reasoner_with_both_presets`], [`all_quads`], [`core_quads`])
//! fix the one construction and the one access path every harness uses, so the
//! harnesses differ only in how the reasoner is prepared — `materialize()`
//! (forward) or `prepare_indices()` (lazy Source 8) — and other harnesses can
//! reuse them without re-deriving the interface.
//!
//! The fixture data is reconstructed, not taken from an external suite.
use std::collections::HashSet;

use oxrdf::{GraphName, NamedNode, Quad, Triple};

use crate::model::dataset::{Dataset, InMemoryDataset};
use crate::model::reasoning_dataset::{BackwardOracle, ReasoningDataset};
use crate::{owl_simple_rules, rdfs_rules};

const EX: &str = "http://example.org/";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const RDFS_DOMAIN: &str = "http://www.w3.org/2000/01/rdf-schema#domain";
const RDFS_RANGE: &str = "http://www.w3.org/2000/01/rdf-schema#range";
const OWL_SAME_AS: &str = "http://www.w3.org/2002/07/owl#sameAs";
const OWL_TRANSITIVE: &str = "http://www.w3.org/2002/07/owl#TransitiveProperty";

/// One parity fixture.
pub(crate) struct ParityFixture {
  /// Short name, used in assertion messages.
  pub(crate) name: &'static str,
  /// Base facts (loaded into the default graph).
  pub(crate) facts: Vec<Triple>,
  /// Triples the closure must contain that are NOT base facts.
  pub(crate) expected: Vec<Triple>,
  /// Whether `expected` is produced by rules only (no query-time index source
  /// answers it), i.e. in `IndicesReady` only Source 8 can find it.
  pub(crate) rule_derived: bool,
}

fn ex(local: &str) -> NamedNode {
  NamedNode::new(format!("{EX}{local}")).unwrap()
}

fn iri(full: &str) -> NamedNode {
  NamedNode::new(full).unwrap()
}

/// `:s <p> :o`, `p` given as a local name under `EX` or as a full IRI.
fn t(s: &str, p: &str, o: &str) -> Triple {
  let p = if p.starts_with("http") { iri(p) } else { ex(p) };
  let o = if o.starts_with("http") { iri(o) } else { ex(o) };
  Triple::new(ex(s), p, o)
}

/// The parity fixtures: one per active rule family, plus a cyclic graph.
pub(crate) fn parity_fixtures() -> Vec<ParityFixture> {
  vec![
    ParityFixture {
      name: "rdfs2-domain",
      facts: vec![t("hasPet", RDFS_DOMAIN, "Person"), t("alice", "hasPet", "rex")],
      expected: vec![t("alice", RDF_TYPE, "Person")],
      rule_derived: true,
    },
    ParityFixture {
      name: "rdfs3-range",
      facts: vec![t("hasPet", RDFS_RANGE, "Animal"), t("alice", "hasPet", "rex")],
      expected: vec![t("rex", RDF_TYPE, "Animal")],
      rule_derived: true,
    },
    ParityFixture {
      name: "owl-transitive",
      facts: vec![
        t("ancestor", RDF_TYPE, OWL_TRANSITIVE),
        t("a", "ancestor", "b"),
        t("b", "ancestor", "c"),
        t("c", "ancestor", "d"),
      ],
      expected: vec![
        t("a", "ancestor", "c"),
        t("a", "ancestor", "d"),
        t("b", "ancestor", "d"),
      ],
      rule_derived: true,
    },
    ParityFixture {
      name: "owl-sameAs-trans",
      facts: vec![t("a", OWL_SAME_AS, "b"), t("b", OWL_SAME_AS, "c")],
      expected: vec![t("a", OWL_SAME_AS, "c"), t("c", OWL_SAME_AS, "a")],
      rule_derived: false,
    },
    ParityFixture {
      name: "cyclic",
      facts: vec![
        t("linked", RDF_TYPE, OWL_TRANSITIVE),
        t("a", "linked", "b"),
        t("b", "linked", "a"),
      ],
      expected: vec![t("a", "linked", "a"), t("b", "linked", "b")],
      rule_derived: true,
    },
  ]
}

/// A reasoner over `facts` (default graph) with both presets loaded, neither
/// materialized nor prepared: harnesses call `materialize()` (forward) or
/// `prepare_indices()` (lazy Source 8) themselves.
pub(crate) fn reasoner_with_both_presets(facts: &[Triple]) -> ReasoningDataset<InMemoryDataset> {
  let mut dataset = InMemoryDataset::new();
  dataset.insert_many(
    facts
      .iter()
      .cloned()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
  );
  let mut reasoner = ReasoningDataset::new(dataset).unwrap();
  reasoner.add_rules(rdfs_rules()).unwrap();
  reasoner.add_rules(owl_simple_rules()).unwrap();
  reasoner
}

/// A reasoner over the facts and rules of the N3 text `n3` (default graph), no
/// presets, neither materialized nor prepared, plus its base facts as quads.
pub(crate) fn reasoner_with_n3(n3: &str) -> (ReasoningDataset<InMemoryDataset>, HashSet<Quad>) {
  let (rules, facts) = crate::load_n3_rules_from_str(n3).unwrap();
  let base: HashSet<Quad> = facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)).collect();
  let mut dataset = InMemoryDataset::new();
  dataset.insert_many(base.iter().cloned());
  let mut reasoner = ReasoningDataset::new(dataset).unwrap();
  reasoner.add_rules(rules).unwrap();
  (reasoner, base)
}

/// Every quad the dataset answers for the all-wildcard pattern.
pub(crate) fn all_quads<Dq: Dataset>(d: &Dq) -> HashSet<Quad> {
  d.quads_matching(None, None, None, None)
    .filter_map(|r| r.ok())
    .collect()
}

/// The core (Sources 1–7) answer set, via the recursion-safe [`BackwardOracle`].
///
/// This deliberately bypasses the lazy Source-8 backward chaining so callers can
/// isolate Source-8-only derivations.
pub(crate) fn core_quads(reasoner: &ReasoningDataset<InMemoryDataset>) -> HashSet<Quad> {
  let oracle = BackwardOracle(reasoner);
  oracle
    .quads_matching(None, None, None, None)
    .filter_map(|r| r.ok())
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  fn quad(t: &Triple) -> Quad {
    t.clone().in_graph(GraphName::DefaultGraph)
  }

  /// Non-vacuity: every `expected` triple is absent from the base facts and
  /// present in the forward closure.
  #[test]
  fn fixtures_expected_in_closure_and_not_in_base() {
    for fx in parity_fixtures() {
      assert!(!fx.expected.is_empty(), "[{}] needs expected triples", fx.name);
      let mut forward = reasoner_with_both_presets(&fx.facts);
      forward.materialize().unwrap();
      let closure = all_quads(&forward);
      for t in &fx.expected {
        assert!(!fx.facts.contains(t), "[{}] {t} is a base fact", fx.name);
        assert!(closure.contains(&quad(t)), "[{}] closure lacks {t}", fx.name);
      }
    }
  }

  /// The P2 cycle `a → b → a` over a transitive property closes with the
  /// reflexive edges, and terminates.
  #[test]
  fn cyclic_fixture_closes_reflexive_edges() {
    let fx = parity_fixtures()
      .into_iter()
      .find(|f| f.name == "cyclic")
      .unwrap();
    let mut forward = reasoner_with_both_presets(&fx.facts);
    forward.materialize().unwrap();
    let closure = all_quads(&forward);
    for (s, o) in [("a", "a"), ("b", "b"), ("a", "b"), ("b", "a")] {
      assert!(closure.contains(&quad(&t(s, "linked", o))), "{s} linked {o}");
    }
  }

  /// In `IndicesReady` the rule-derived `expected` triples are invisible to the
  /// core (Sources 1–7) and supplied by Source 8 alone.
  #[test]
  fn rule_derived_fixtures_are_source8_only() {
    for fx in parity_fixtures().into_iter().filter(|f| f.rule_derived) {
      let mut lazy = reasoner_with_both_presets(&fx.facts);
      lazy.prepare_indices().unwrap();
      let core = core_quads(&lazy);
      let all = all_quads(&lazy);
      for t in &fx.expected {
        assert!(!core.contains(&quad(t)), "[{}] core already has {t}", fx.name);
        assert!(all.contains(&quad(t)), "[{}] Source 8 misses {t}", fx.name);
      }
    }
  }
}
