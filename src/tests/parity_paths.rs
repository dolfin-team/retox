//! Property-path parity: every case is an
//! N3 string run forward (`materialize()`) and backward (`prepare_indices()`,
//! lazy Source 8), both enumerated through [`all_quads`]. The full derived sets
//! (all quads minus the base facts) must be equal, and equal the expected set.

use std::collections::HashSet;

use oxrdf::{GraphName, NamedNode, Quad};

use crate::tests::parity::{all_quads, reasoner_with_n3};
use crate::tests::rules_test::property_paths::within_5s;

const PREFIXES: &str = "@prefix : <http://example.org/> .
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

fn node(local: &str) -> NamedNode {
  NamedNode::new(format!("http://example.org/{local}")).unwrap()
}

/// Derived quads (not base facts) of `n3`, forward then backward.
fn derived(n3: &str) -> (HashSet<Quad>, HashSet<Quad>) {
  let src = format!("{PREFIXES}{n3}");
  let (mut forward, base) = reasoner_with_n3(&src);
  forward.materialize().unwrap();
  let (mut backward, _) = reasoner_with_n3(&src);
  backward.prepare_indices().unwrap();
  let strip = |all: HashSet<Quad>| all.difference(&base).cloned().collect();
  (strip(all_quads(&forward)), strip(all_quads(&backward)))
}

/// `(s, p, o)` local names (predicate `a` is `rdf:type`) as default-graph quads.
fn quads(triples: &[(&str, &str, &str)]) -> HashSet<Quad> {
  let pred = |p: &str| if p == "a" { NamedNode::new(RDF_TYPE).unwrap() } else { node(p) };
  triples
    .iter()
    .map(|(s, p, o)| Quad::new(node(s), pred(p), node(o), GraphName::DefaultGraph))
    .collect()
}

/// Forward and backward derive exactly `want`.
fn assert_parity(n3: &str, want: &[(&str, &str, &str)]) {
  let (forward, backward) = derived(n3);
  assert_eq!(forward, backward, "forward/backward mismatch for {n3}");
  assert_eq!(forward, quads(want), "unexpected derivations for {n3}");
}

/// `pred` pairs as `(s, pred, o)` triples.
fn edges<'a>(pred: &'a str, pairs: &[(&'a str, &'a str)]) -> Vec<(&'a str, &'a str, &'a str)> {
  pairs.iter().map(|&(s, o)| (s, pred, o)).collect()
}

const ANC: &str = "{ ?x :parentsOf+ ?y } => { ?x :anc ?y } .";

#[test]
fn plus_on_chain() {
  assert_parity(
    &format!(":a :parentsOf :b . :b :parentsOf :c . {ANC}"),
    &edges("anc", &[("a", "b"), ("b", "c"), ("a", "c")]),
  );
}

#[test]
fn plus_on_cycle_terminates() {
  within_5s(|| {
    assert_parity(
      &format!(":a :parentsOf :b . :b :parentsOf :a . {ANC}"),
      &edges("anc", &[("a", "b"), ("b", "a"), ("a", "a"), ("b", "b")]),
    )
  });
}

#[test]
fn plus_on_self_loop_terminates() {
  within_5s(|| assert_parity(&format!(":a :parentsOf :a . {ANC}"), &edges("anc", &[("a", "a")])));
}

const PEOPLE: &str = ":a :parentsOf :b . :b :parentsOf :c . :a a :Person . :b a :Person . ";

#[test]
fn star_with_bound_start_adds_zero_length() {
  assert_parity(
    &format!("{PEOPLE} {{ ?x a :Person . ?x :parentsOf* ?y }} => {{ ?x :r ?y }} ."),
    &edges("r", &[("a", "a"), ("a", "b"), ("a", "c"), ("b", "b"), ("b", "c")]),
  );
}

#[test]
fn optional_with_bound_start_adds_zero_length() {
  // `:parentsOf? ?y` lexes as ZeroOrOne then the variable.
  assert_parity(
    &format!("{PEOPLE} {{ ?x a :Person . ?x :parentsOf? ?y }} => {{ ?x :r ?y }} ."),
    &edges("r", &[("a", "a"), ("a", "b"), ("b", "b"), ("b", "c")]),
  );
}

#[test]
fn alternative() {
  assert_parity(
    ":a :motherOf :b . :c :fatherOf :d . :e :sisterOf :f .
     { ?x (:motherOf|:fatherOf) ?y } => { ?x :parent ?y } .",
    &edges("parent", &[("a", "b"), ("c", "d")]),
  );
}

#[test]
fn sequence() {
  assert_parity(
    ":a :parentsOf :b . :b :parentsOf :c . :c :parentsOf :d .
     { ?x :parentsOf/:parentsOf ?y } => { ?x :grand ?y } .",
    &edges("grand", &[("a", "c"), ("b", "d")]),
  );
}

#[test]
fn inverse() {
  assert_parity(
    ":a :p :b . :b :p :c . { ?x ^:p ?y } => { ?x :r ?y } .",
    &edges("r", &[("b", "a"), ("c", "b")]),
  );
}

#[test]
fn negated_set() {
  // Head `:r` edges are non-`:p` edges too: they re-derive themselves only.
  assert_parity(
    ":a :p :b . :a :q :c . :b :s :d . { ?x !(:p) ?y } => { ?x :r ?y } .",
    &edges("r", &[("a", "c"), ("b", "d")]),
  );
}

#[test]
fn uncle_mixture() {
  assert_parity(
    ":bob :brotherOf :tom . :tom :fatherOf :ann .
     :bob :brotherOf :eve . :eve :motherOf :max .
     :joe :fatherOf :kim . :carl :cousinOf :liz . :sam :brotherOf :liz .
     { ?u (:brotherOf/(:fatherOf|:motherOf))|(:fatherOf|:cousinOf) ?n } => { ?u :uncleOf ?n } .",
    &edges(
      "uncleOf",
      &[("bob", "ann"), ("bob", "max"), ("tom", "ann"), ("joe", "kim"), ("carl", "liz")],
    ),
  );
}

#[test]
fn recursive_path_rule_reaches_fixpoint() {
  let mut want = edges("q", &[("a", "b"), ("b", "c"), ("a", "c")]);
  want.push(("a", "p", "c"));
  within_5s(move || {
    assert_parity(
      ":a :p :b . :b :p :c .
       { ?x :p+ ?y } => { ?x :q ?y } .
       { ?x :q ?y } => { ?x :p ?y } .",
      &want,
    )
  });
}

#[test]
fn path_inside_not_includes_runs_after_path_heads() {
  // `:q` comes only from the path rule; the negation must see all of it, so
  // only the chain's last node is a leaf.
  assert_parity(
    ":a :p :b . :b :p :c . :a a :Person . :b a :Person . :c a :Person .
     { ?x :p+ ?y } => { ?x :q ?y } .
     { ?x a :Person . ?_scope log:notIncludes { ?x :q+ ?z } . } => { ?x a :Leaf } .",
    &[("a", "q", "b"), ("b", "q", "c"), ("a", "q", "c"), ("c", "a", "Leaf")],
  );
}

// -- rdfs7 over rule-derived triples ------------------------------

#[test]
fn subproperty_lift_of_rule_derived_parity() {
  let pairs = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")];
  let want: Vec<_> = ["p", "q", "r"].into_iter().flat_map(|p| edges(p, &pairs)).collect();
  assert_parity(
    ":p rdfs:subPropertyOf :q . :m :actor :a . :m :actor :b .
     { ?m :actor ?x . ?m :actor ?y } => { ?x :p ?y } .
     { ?x :q ?y } => { ?x :r ?y } .",
    &want,
  );
}

#[test]
fn subproperty_lift_of_variable_head_rule_parity() {
  assert_parity(
    ":p rdfs:subPropertyOf :q . :m :via :p . :m :a :x .
     { ?m :via ?pr . ?m :a ?o } => { ?o ?pr ?m } .
     { ?x :q ?y } => { ?x :r ?y } .",
    &[("x", "p", "m"), ("x", "q", "m"), ("x", "r", "m")],
  );
}
