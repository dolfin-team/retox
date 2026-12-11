//! Clock-dependent rules: a rule whose body reads `time:currentTime`, or
//! reads a key (predicate, or `rdf:type` class) written by a clock-dependent
//! rule. Static, per rule set; built on stratify's rule graph, so the key and
//! edge logic is the same one stratification uses.
//!
//! A forward-materialization cache must not store these rules' heads: route
//! them to backward chaining (`engine/backward_chain.rs`), which honours the
//! pinned `now` (`ReasoningDataset::pin_clock`), or split them off with
//! [`clock_overlay_with`]: `ClockFree` (`model/reasoning_dataset/clock_overlay.rs`)
//! materializes the other rules once and re-runs these per request.
//!
//! Limits, all on the conservative side unless stated:
//! - **Variable-predicate reads are conservative.** `?s ?p ?o` with no schema
//!   is `Key::Any` and is fed by any tainted write. A tainted head with a
//!   variable predicate or class writes `Key::Any`, which taints every rule
//!   that reads data.
//! - Consequence: without a schema, an active `rdfs2-domain` / `rdfs3-range`
//!   preset next to a clock rule taints almost everything. Pass a schema.
//! - **Subclass / subproperty** only through `hierarchy`, with stratify's
//!   `feeds`: only edges already in the indices count (under-flags otherwise).
//! - **Schema**: only the schema facts handed in are seen. A rule that derives
//!   `rdfs:domain` is missed unless the schema already holds it (same limit
//!   as stratification).
//! - `time:currentTime` and other builtins are never keys (`reads` skips them).
//! - **Overlay split** ([`clock_overlay_with`]): whole rules by name, so the
//!   overlay can hold more than the tainted instances (exact, maybe slower).
//!   `ClockFree::new` refuses a split whose overlay writes `Key::Any`, a
//!   schema or identity key, or holds a generated OWL list rule.

use std::collections::{BTreeSet, HashSet};

use rdfs_hierarchy::SubsumptionIndex;

use crate::Rule;
use crate::rules::stratify::{GraphEdges, Key, RuleGraph, Schema, rule_graph_seeded};

/// Label of the empty subsumption index used when no hierarchy is given.
const CLOCK_INDEX_NAME: &str = "clock";

/// Result of [`clock_dependent`].
#[derive(Debug, Clone, Default)]
pub struct ClockDeps {
  /// Names of the clock-dependent rules (as `Justification::Rule::name`).
  /// Name-based on purpose: rule order in `ReasoningDataset` is not load order.
  pub names: BTreeSet<String>,
  /// Keys written by a clock-dependent rule (`Key::Any` when a tainted head
  /// has a variable predicate/class). Never contains `time:currentTime`.
  pub keys: HashSet<Key>,
}

/// [`clock_dependent_with`] with no schema and no hierarchy.
pub fn clock_dependent(rules: &[Rule]) -> ClockDeps {
  clock_dependent_with(rules, None, None)
}

/// Clock-dependent rules of `rules` and the keys they write. `schema`
/// instantiates variable positions (else `Key::Any`); `hierarchy` is
/// `(classes, props)` for subclass / subproperty reads (else exact match).
/// Forward-cache layers must answer these rules by backward chaining.
pub fn clock_dependent_with(
  rules: &[Rule],
  schema: Option<&Schema>,
  hierarchy: Option<(&SubsumptionIndex, &SubsumptionIndex)>,
) -> ClockDeps {
  seeded(rules, schema, hierarchy, false, &Rule::uses_clock)
}

/// The overlay rule set of a clock split: `clock.names` closed under "reads a
/// key an overlay rule writes", a whole rule at a time (reaching one instance
/// takes every instance, then walks on from all of them). Superset of
/// `clock.names`; the other rules never read what the overlay writes, so they
/// can be materialized once, without `now`. Echo edges stay dropped: an echo
/// reader only re-derives premises already present.
pub fn clock_overlay_with(
  rules: &[Rule],
  schema: Option<&Schema>,
  hierarchy: Option<(&SubsumptionIndex, &SubsumptionIndex)>,
  clock: &ClockDeps,
) -> ClockDeps {
  seeded(rules, schema, hierarchy, true, &|r| clock.names.contains(&r.name))
}

/// Names and writes of the instances the seeded walk reaches.
fn seeded(
  rules: &[Rule],
  schema: Option<&Schema>,
  hierarchy: Option<(&SubsumptionIndex, &SubsumptionIndex)>,
  whole_rule: bool,
  is_seed: &dyn Fn(&Rule) -> bool,
) -> ClockDeps {
  let empty = SubsumptionIndex::new(CLOCK_INDEX_NAME);
  let (classes, props) = hierarchy.unwrap_or((&empty, &empty));
  // Instances always split: an instance's heads depend only on its own reads.
  let g = rule_graph_seeded(rules, schema, classes, props, false, GraphEdges::FromSeeds { whole_rule }, is_seed);
  collect(&g, rules)
}

fn collect(g: &RuleGraph, rules: &[Rule]) -> ClockDeps {
  let mut deps = ClockDeps::default();
  for v in (0..g.reached.len()).filter(|&v| g.reached[v]) {
    deps.names.insert(rules[g.rule_of[v]].name.clone());
    deps.keys.extend(g.writes[v].iter().cloned());
  }
  deps
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::load_n3_rules_from_str;

  const PFX: &str = "@prefix : <http://ex/> .\n@prefix math: <http://www.w3.org/2000/10/swap/math#> .\n@prefix time: <http://www.w3.org/2000/10/swap/time#> .\n@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n";

  fn names(body: &str) -> BTreeSet<String> {
    clock_dependent(&load_n3_rules_from_str(&format!("{PFX}{body}")).unwrap().0).names
  }

  #[test]
  fn self_recursive_clock_rule_terminates() {
    let n = names("{ ?x :p ?y . \"\" time:currentTime ?n } => { ?y :p ?x } .\n");
    assert!(n.contains("n3_rule_1"));
  }

  /// Rule 3 swaps subject and object: with `?x :p ?y` it would only echo
  /// rule 2's premise and its edges would be dropped.
  #[test]
  fn mutual_cycle_terminates() {
    let n = names(
      "{ ?x :b ?y . \"\" time:currentTime ?n } => { ?x :p ?y } .\n\
       { ?x :p ?y } => { ?x :q ?y } .\n\
       { ?x :q ?y } => { ?y :p ?x } .\n",
    );
    for r in ["n3_rule_1", "n3_rule_2", "n3_rule_3"] {
      assert!(n.contains(r), "{r}");
    }
  }

  /// Rule 2 only re-derives the `:link` rule 1 matched: the echo edge is
  /// dropped, so rule 2 is not clock-dependent. Its facts are rule 1's
  /// premises, held with their own writers.
  #[test]
  fn echo_of_tainted_premise_not_tainted() {
    let clock = "{ ?x :link ?y . \"\" time:currentTime ?n } => { ?x :uniq ?y } .\n";
    let n = names(&format!("{clock}{{ ?x :uniq ?y }} => {{ ?x :link ?y }} .\n"));
    assert!(!n.contains("n3_rule_2"), "{n:?}");
    let n = names(&format!("{clock}{{ ?x :uniq ?y }} => {{ ?y :link ?x }} .\n"));
    assert!(n.contains("n3_rule_2"), "{n:?}");
  }

  #[test]
  fn no_schema_var_predicate_reader_flagged() {
    let n = names(
      "{ ?x :b ?y . \"\" time:currentTime ?n } => { ?x :p ?y } .\n\
       { ?s ?p ?o } => { ?s :seen :yes } .\n",
    );
    assert!(n.contains("n3_rule_2"));
  }

  /// `rdfs_rules()` + `body`, the schema from `schema`'s facts: (clock, overlay).
  fn split(body: &str, schema: &str) -> (BTreeSet<String>, BTreeSet<String>) {
    let mut rs = crate::rdfs_rules();
    rs.extend(load_n3_rules_from_str(&format!("{PFX}{body}")).unwrap().0);
    let facts = load_n3_rules_from_str(&format!("{PFX}{schema}")).unwrap().1;
    let schema = Schema::from_quads(facts.into_iter().map(|t| t.in_graph(oxrdf::GraphName::DefaultGraph)));
    let clock = clock_dependent_with(&rs, Some(&schema), None);
    let overlay = clock_overlay_with(&rs, Some(&schema), None, &clock);
    assert!(overlay.names.is_superset(&clock.names));
    (clock.names, overlay.names)
  }

  const CLOCK_ELIGIBLE: &str =
    "{ ?p :birth ?b . \"\" time:currentTime ?n . ?b math:lessThan ?n } => { ?p :eligible :yes } .\n";

  /// `rdfs2-domain` is tainted through `:eligible → :Citizen` only; its
  /// `:other → :Thing` instance moves with it, so the `:Thing` reader does too.
  #[test]
  fn mixed_instance_reader_in_overlay() {
    let (clock, overlay) = split(
      &format!(
        "{CLOCK_ELIGIBLE}{{ ?x a :Thing }} => {{ ?x :thingy :yes }} .\n\
         {{ ?x :knows ?y }} => {{ ?x :acquainted ?y }} .\n"
      ),
      ":eligible rdfs:domain :Citizen .\n:other rdfs:domain :Thing .\n",
    );
    assert!(clock.contains("rdfs2-domain"), "{clock:?}");
    assert!(!clock.contains("n3_rule_2"), "{clock:?}");
    assert!(overlay.contains("rdfs2-domain") && overlay.contains("n3_rule_2"), "{overlay:?}");
    assert!(!clock.contains("n3_rule_3") && !overlay.contains("n3_rule_3"), "{overlay:?}");
  }

  /// `rdfs3-range` joins the overlay through its `:thingy` instance only, a
  /// rule downstream of the seeds; its `:knows → :Person` instance and the
  /// `:Person` reader follow.
  #[test]
  fn downstream_multi_instance_rule_expands() {
    let (clock, overlay) = split(
      "{ ?p :birth ?b . \"\" time:currentTime ?n . ?b math:lessThan ?n } => { ?p :flag :yes } .\n\
       { ?p :flag :yes } => { ?p :thingy :x } .\n\
       { ?y a :Person } => { ?y :seen :yes } .\n",
      ":thingy rdfs:range :X .\n:knows rdfs:range :Person .\n",
    );
    assert!(clock.contains("rdfs3-range") && !clock.contains("n3_rule_3"), "{clock:?}");
    assert!(overlay.contains("rdfs3-range") && overlay.contains("n3_rule_3"), "{overlay:?}");
  }
}
