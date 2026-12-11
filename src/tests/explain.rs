//! Tests for `explain` (positive reasoner debug mode). `tests::parity` is
//! private to `tests`, so these live here, not in `engine/explain.rs`.

use oxrdf::{GraphName, NamedNode, Triple};

use crate::engine::backward_chain::BackwardChainEngine;
use crate::engine::explain::{ClosureKind, Justification, OUTCOME_HELD, Proof};
use crate::model::dataset::InMemoryDataset;
use crate::model::reasoning_dataset::{DEFAULT_ASSERTED_IRI, ReasoningDataset};
use crate::tests::parity::reasoner_with_both_presets;
use crate::{owl_simple_rules, rdfs_rules};

const EX: &str = "http://example.org/";
/// The named graph `load_files_as_graphs` gives the first file.
const FILE_GRAPH: &str = "urn:retox:file:0";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const SUBCLASS: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";
const SAME_AS: &str = "http://www.w3.org/2002/07/owl#sameAs";
const TRANS: &str = "http://www.w3.org/2002/07/owl#TransitiveProperty";
const PREFIXES: &str = "@prefix : <http://example.org/> .
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .
  @prefix list: <http://www.w3.org/2000/10/swap/list#> .
  @prefix math: <http://www.w3.org/2000/10/swap/math#> .
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
";

fn node(s: &str) -> NamedNode {
  NamedNode::new(if s.starts_with("http") { s.to_string() } else { format!("{EX}{s}") }).unwrap()
}

fn t(s: &str, p: &str, o: &str) -> Triple {
  Triple::new(node(s), node(p), node(o))
}

/// The rules and facts of `n3` (after [`PREFIXES`]), facts in the default graph.
fn n3_data(n3: &str) -> (Vec<crate::Rule>, InMemoryDataset) {
  let (rules, facts) = crate::load_n3_rules_from_str(&format!("{PREFIXES}{n3}")).unwrap();
  let mut ds = InMemoryDataset::new();
  ds.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
  (rules, ds)
}

/// The first proof of `fact` by a direct engine over the N3 text `n3`.
fn first_proof(n3: &str, fact: &Triple) -> Proof {
  let (rules, ds) = n3_data(n3);
  let engine = BackwardChainEngine::new(rules, &ds);
  engine.explain(fact).unwrap().next().expect("derived")
}

/// The children of a proof node: premises, witness, steps.
fn children(p: &Proof) -> Vec<&Proof> {
  match &p.justification {
    Justification::Rule { premises, .. } => premises.iter().collect(),
    Justification::Closure { witness, steps, .. } => witness.iter().map(|b| &**b).chain(steps).collect(),
    Justification::Path { steps, .. } => steps.iter().collect(),
    _ => vec![],
  }
}

/// No fact repeats on its own root→leaf branch.
fn well_founded(p: &Proof, path: &mut Vec<Triple>) -> bool {
  if let Some(f) = &p.fact {
    if path.contains(f) {
      return false;
    }
    path.push(f.clone());
  }
  let ok = children(p).into_iter().all(|k| well_founded(k, path));
  if p.fact.is_some() {
    path.pop();
  }
  ok
}

/// Every node of a proof tree, preorder.
fn nodes(p: &Proof) -> Vec<&Proof> {
  let mut out = vec![p];
  for c in children(p) {
    out.extend(nodes(c));
  }
  out
}

fn pets() -> Vec<Triple> {
  vec![t("alice", "hasPet", "rex")]
}

fn zoo() -> Vec<Triple> {
  vec![t("x", RDF_TYPE, "Dog"), t("Dog", SUBCLASS, "Mammal"), t("Mammal", SUBCLASS, "Animal")]
}

#[test]
fn explain_data_fact_is_single_fact() {
  let mut ds = reasoner_with_both_presets(&pets());
  let ps = ds.explain(&t("alice", "hasPet", "rex"), |it| it.collect::<Vec<_>>()).unwrap();
  assert_eq!(ps.len(), 1, "{ps:?}");
  assert!(matches!(ps[0].justification, Justification::Fact { graph: GraphName::DefaultGraph }));
}

#[test]
fn explain_type_through_two_step_subclass_chain() {
  let mut ds = reasoner_with_both_presets(&zoo());
  let first = ds.explain(&t("x", RDF_TYPE, "Animal"), |it| it.next()).unwrap().unwrap();
  let Justification::Closure { kind, witness, steps } = first.justification else { panic!("not closure") };
  assert_eq!(kind, ClosureKind::TypeHierarchy);
  assert_eq!(steps.len(), 2);
  assert!(steps.iter().all(|s| matches!(s.justification, Justification::Fact { .. })));
  assert_eq!(steps[0].fact, Some(t("Dog", SUBCLASS, "Mammal")));
  assert_eq!(steps[1].fact, Some(t("Mammal", SUBCLASS, "Animal")));
  let witness = witness.unwrap();
  assert_eq!(witness.fact, Some(t("x", RDF_TYPE, "Dog")));
  assert!(matches!(witness.justification, Justification::Fact { .. }));
}

/// A reasoner over `facts` in the named graph `g`, both presets loaded.
fn reasoner_in_graph(facts: &[Triple], g: &str) -> ReasoningDataset<InMemoryDataset> {
  let g = GraphName::NamedNode(NamedNode::new(g).unwrap());
  let mut dataset = InMemoryDataset::new();
  dataset.insert_many(facts.iter().cloned().map(|t| t.in_graph(g.clone())));
  let mut reasoner = ReasoningDataset::new(dataset).unwrap();
  reasoner.add_rules(rdfs_rules()).unwrap();
  reasoner.add_rules(owl_simple_rules()).unwrap();
  reasoner
}

/// The first proof of `x a Animal` is a type-hierarchy closure whose witness
/// `x a Dog` is a fact stored in `graph`.
fn assert_type_closure_witness_in(ds: &mut ReasoningDataset<InMemoryDataset>, graph: &str) {
  let first = ds.explain(&t("x", RDF_TYPE, "Animal"), |it| it.next()).unwrap().expect("derivable");
  let Justification::Closure { kind, witness, steps } = first.justification else { panic!("not closure") };
  assert_eq!(kind, ClosureKind::TypeHierarchy);
  assert_eq!(steps.len(), 2);
  let w = witness.unwrap();
  assert_eq!(w.fact, Some(t("x", RDF_TYPE, "Dog")));
  let Justification::Fact { graph: g } = w.justification else { panic!("witness not a fact") };
  assert_eq!(g, GraphName::NamedNode(NamedNode::new(graph).unwrap()));
}

#[test]
fn explain_type_hierarchy_witness_in_named_graph() {
  let mut ds = reasoner_in_graph(&zoo(), FILE_GRAPH);
  assert_type_closure_witness_in(&mut ds, FILE_GRAPH);
}

#[test]
fn explain_type_hierarchy_witness_asserted() {
  // REPL path: add_quad stores into the minted asserted graph.
  let mut ds = reasoner_with_both_presets(&[]);
  for tr in zoo() {
    ds.add_quad(tr.in_graph(GraphName::DefaultGraph)).unwrap();
  }
  assert_type_closure_witness_in(&mut ds, DEFAULT_ASSERTED_IRI);
}

#[test]
fn explain_same_as_witness_in_named_graph() {
  // `a sameAs b` in the default graph, `b p c` in a file graph.
  let mut base = InMemoryDataset::new();
  base.insert_many([
    t("a", SAME_AS, "b").in_graph(GraphName::DefaultGraph),
    t("b", "p", "c").in_graph(GraphName::NamedNode(NamedNode::new(FILE_GRAPH).unwrap())),
  ]);
  let mut ds = ReasoningDataset::new(base).unwrap();
  ds.add_rules(rdfs_rules()).unwrap();
  ds.add_rules(owl_simple_rules()).unwrap();
  let ps = ds.explain(&t("a", "p", "c"), |it| it.collect::<Vec<_>>()).unwrap();
  assert!(
    ps.iter().any(|p| matches!(p.justification, Justification::Closure { kind: ClosureKind::SameAs, .. })),
    "{ps:?}"
  );
}

#[test]
fn explain_user_rule_two_conjuncts() {
  let p = first_proof(
    ":a :worksFor :acme .\n:acme :locatedIn :paris .\n\
     { ?x :worksFor ?o . ?o :locatedIn ?c } => { ?x :basedIn ?c } .\n",
    &t("a", "basedIn", "paris"),
  );
  let Justification::Rule { bindings, premises, .. } = p.justification else { panic!("not rule") };
  let names: Vec<&str> = bindings.iter().map(|(n, _)| n.as_str()).collect();
  assert_eq!(names, ["c", "o", "x"]);
  assert_eq!(premises.len(), 2);
  assert_eq!(premises[0].fact, Some(t("a", "worksFor", "acme")));
  assert_eq!(premises[1].fact, Some(t("acme", "locatedIn", "paris")));
  assert!(premises.iter().all(|p| matches!(p.justification, Justification::Fact { .. })));
}

#[test]
fn explain_transitive_cycle_terminates_well_founded() {
  let facts = vec![t("linked", RDF_TYPE, TRANS), t("a", "linked", "b"), t("b", "linked", "a"), t("b", "linked", "c")];
  let mut ds = reasoner_with_both_presets(&facts);
  let ps = ds.explain(&t("a", "linked", "c"), |it| it.take(1000).collect::<Vec<_>>()).unwrap();
  assert!(!ps.is_empty() && ps.len() < 1000, "must terminate, got {}", ps.len());
  assert!(ps.iter().all(|p| well_founded(p, &mut vec![])));
  let mut json: Vec<String> = ps.iter().map(|p| serde_json::to_string(p).unwrap()).collect();
  let n = json.len();
  json.sort();
  json.dedup();
  assert_eq!(json.len(), n, "duplicate proofs");
  let Justification::Rule { name, premises, .. } = &ps[0].justification else { panic!("{:?}", ps[0]) };
  assert_eq!(name, "owl-transitive");
  let f: Vec<_> = premises.iter().map(|p| p.fact.clone().unwrap()).collect();
  assert_eq!(f, [t("linked", RDF_TYPE, TRANS), t("a", "linked", "b"), t("b", "linked", "c")]);
  assert!(premises.iter().all(|p| matches!(p.justification, Justification::Fact { .. })));
}

#[test]
fn explain_two_derivations_shorter_first_and_lazy() {
  let mut n3 = String::from(
    ":a :p :b .\n:a :s50 :b .\n{ ?x :p ?y } => { ?x :q ?y } .\n{ ?x :s1 ?y } => { ?x :q ?y } .\n",
  );
  for i in 1..50 {
    n3 += &format!("{{ ?x :s{} ?y }} => {{ ?x :s{i} ?y }} .\n", i + 1);
  }
  let (rules, ds) = n3_data(&n3);
  let engine = BackwardChainEngine::new(rules, &ds);
  let mut it = engine.explain(&t("a", "q", "b")).unwrap();
  let first = it.next().unwrap();
  let Justification::Rule { premises, .. } = &first.justification else { panic!("{first:?}") };
  assert_eq!(premises.len(), 1);
  assert_eq!(premises[0].fact, Some(t("a", "p", "b")));
  assert!(matches!(premises[0].justification, Justification::Fact { .. }));
  assert!(it.expansions() <= 3, "second proof computed eagerly: {}", it.expansions());
  let second = it.next().unwrap();
  assert!(it.expansions() >= 50);
  fn depth(p: &Proof) -> usize {
    match &p.justification {
      Justification::Rule { premises, .. } => 1 + premises.iter().map(depth).max().unwrap_or(0),
      _ => 1,
    }
  }
  assert!(depth(&second) >= 50, "depth {}", depth(&second));
  assert!(it.next().is_none());
}

#[test]
fn explain_non_derived_is_empty() {
  let mut ds = reasoner_with_both_presets(&pets());
  assert!(ds.explain(&t("rex", "hasPet", "alice"), |it| it.next().is_none()).unwrap());
}

#[test]
fn explain_proof_serializes() {
  let mut ds = reasoner_with_both_presets(&zoo());
  let p = ds.explain(&t("x", RDF_TYPE, "Animal"), |it| it.next()).unwrap().unwrap();
  let s = serde_json::to_string(&p).unwrap();
  assert!(s.contains("\"kind\":\"closure\""), "{s}");
  assert!(s.contains("<http://example.org/"), "{s}");
}

#[test]
fn explain_condition_leaves_via_engine() {
  // Direct engine (no presets): the dataset path is covered by
  // `explain_quantified_rule_through_dataset`.
  let leaf = |n3: &str, fact: Triple, want: fn(&Justification) -> bool| {
    let p = first_proof(n3, &fact);
    let found = nodes(&p).into_iter().find(|n| want(&n.justification)).cloned();
    found.unwrap_or_else(|| panic!("no such leaf in {p:?}")).justification
  };

  let b = leaf(
    ":a :n 5 .\n{ ?x :n ?v . ?v math:greaterThan 3 . } => { ?x a :Big } .\n",
    t("a", RDF_TYPE, "Big"),
    |j| matches!(j, Justification::Builtin { .. }),
  );
  let Justification::Builtin { outcome, call } = b else { unreachable!() };
  assert_eq!(outcome, OUTCOME_HELD);
  assert!(call.contains("5\"^^") && call.contains(" > \"3\"^^") && !call.contains("greaterThan"), "{call}");

  let n = leaf(
    ":bob a :Customer .\n{ ?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c . } . } => { ?c a :Idle } .\n",
    t("bob", RDF_TYPE, "Idle"),
    |j| matches!(j, Justification::NotIncludes { .. }),
  );
  let Justification::NotIncludes { formula, .. } = n else { unreachable!() };
  assert!(
    !formula.contains("Pattern(") && !formula.contains("Variable(") && !formula.contains("TriplePattern"),
    "{formula}"
  );
  assert!(formula.contains("?r") && !formula.contains("?r#"), "{formula}");
  assert!(formula.contains("bob"), "bound ?c substituted: {formula}");

  let a = leaf(
    ":alice a :Customer . :r1 :customer :alice . :r2 :customer :alice . :r3 :customer :alice .\n\
     { ?c a :Customer . ( ?r { ?r :customer ?c . } ?_v1 ) log:collectAllIn ?_scope . \
       ?_v1 list:length ?_v2 . ?_v2 math:equalTo 3 . } => { ?c a :Three } .\n",
    t("alice", RDF_TYPE, "Three"),
    |j| matches!(j, Justification::Aggregate { .. }),
  );
  let Justification::Aggregate { values, .. } = a else { unreachable!() };
  assert_eq!(values.len(), 3);

  let p = leaf(
    ":a :p :b . :b :p :c .\n{ ?x :p/:p ?y } => { ?x :grand ?y } .\n",
    t("a", "grand", "c"),
    |j| matches!(j, Justification::Path { .. }),
  );
  let Justification::Path { steps, .. } = p else { unreachable!() };
  let edges: Vec<_> = steps.iter().map(|s| s.fact.clone().unwrap()).collect();
  assert_eq!(edges, [t("a", "p", "b"), t("b", "p", "c")]);
  assert!(steps.iter().all(|s| matches!(s.justification, Justification::Fact { .. })));
}

#[test]
fn explain_cycles_through_wrapper_terminate() {
  let mut ds = reasoner_with_both_presets(&[t("A", SUBCLASS, "B"), t("B", SUBCLASS, "A"), t("x", RDF_TYPE, "A")]);
  let ps = ds.explain(&t("x", RDF_TYPE, "B"), |it| it.take(1000).collect::<Vec<_>>()).unwrap();
  assert!(!ps.is_empty() && ps.len() < 1000, "{}", ps.len());
  assert!(ps.iter().all(|p| well_founded(p, &mut vec![])));
  let mut ds = reasoner_with_both_presets(&[t("a", SAME_AS, "b"), t("b", SAME_AS, "a")]);
  let ps = ds.explain(&t("b", SAME_AS, "a"), |it| it.take(1000).collect::<Vec<_>>()).unwrap();
  assert!(!ps.is_empty() && ps.len() < 1000, "{}", ps.len());
  assert!(ps.iter().all(|p| well_founded(p, &mut vec![])));
}

#[test]
fn explain_materialized_dataset_still_closure() {
  let mut ds = reasoner_with_both_presets(&zoo());
  ds.materialize().unwrap();
  let p = ds.explain(&t("x", RDF_TYPE, "Animal"), |it| it.next()).unwrap().unwrap();
  assert!(matches!(p.justification, Justification::Closure { .. }), "got {:?}", p.justification);
}

/// The all-form lowering irukame emits for `Valid: equivalent to Person
/// [ expires [ > now() ]]` and `Trusted: equivalent to Valid`
/// (`irukame/tests/n3_clock_deps.rs`), plus an unrelated subclass fact.
#[test]
fn explain_quantified_rule_through_dataset() {
  const Q: &str = "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    @prefix time: <http://www.w3.org/2000/10/swap/time#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    { ?this a :Person .
      ?_scope log:notIncludes { ?this :expires ?e . \"\" time:currentTime ?t . ?e math:notGreaterThan ?t . } .
    } => { ?this a :Valid . } .
    { ?this a :Trusted . } => { ?this a :Valid . } .
    { ?this a :Valid . } => { ?this a :Trusted . } .
    :alice a :Person ; :expires \"2099-01-01T09:00:00Z\"^^xsd:dateTime .
    :rex a :Dog . :Dog rdfs:subClassOf :Animal .";
  let (rules, base) = n3_data(Q);
  let mut ds = ReasoningDataset::with_rules(base, rules.into_iter().chain(rdfs_rules())).unwrap();
  ds.pin_clock(Some("2026-11-02T12:00:00Z".parse().unwrap()));

  // Unrelated fact: the normal closure path.
  let rex = ds.explain(&t("rex", RDF_TYPE, "Animal"), |it| it.next()).unwrap().expect("rex proven");
  assert!(matches!(rex.justification, Justification::Closure { .. }), "{rex:?}");

  // Quantified fact: a clock-dependent rule node with a negation leaf.
  let valid = t("alice", RDF_TYPE, "Valid");
  let trusted = t("alice", RDF_TYPE, "Trusted");
  let p = ds.explain(&valid, |it| it.next()).unwrap().expect("valid proven");
  assert!(matches!(p.justification, Justification::Rule { clock_dependent: true, .. }), "{p:?}");
  assert!(
    nodes(&p).iter().any(|n| matches!(n.justification, Justification::NotIncludes { .. } | Justification::ForAll { .. })),
    "{p:?}"
  );
  let neg = nodes(&p)
    .into_iter()
    .find_map(|n| match &n.justification {
      Justification::NotIncludes { formula, .. } => Some(formula.clone()),
      _ => None,
    })
    .expect("NotIncludes node");
  assert!(!neg.contains("Pattern("), "{neg}");
  assert!(neg.contains("now()") && neg.contains("≤") && neg.contains("alice"), "{neg}");
  assert!(well_founded(&p, &mut vec![]));

  // Trusted rests on the quantified Valid node (order is brittle in `Current`).
  let ps = ds.explain(&trusted, |it| it.take(5).collect::<Vec<_>>()).unwrap();
  assert!(
    ps.iter().any(|p| matches!(p.justification, Justification::Rule { clock_dependent: true, .. })
      && nodes(p).iter().any(|n| n.fact.as_ref() == Some(&valid) && matches!(n.justification, Justification::Rule { .. }))),
    "{ps:?}"
  );

  // No entailed fact comes back as a stored leaf.
  for n in ps.iter().chain([&p]).flat_map(nodes) {
    if matches!(n.justification, Justification::Fact { .. }) {
      assert!(n.fact.as_ref() != Some(&valid) && n.fact.as_ref() != Some(&trusted), "{n:?}");
    }
  }

  assert!(matches!(ds.why_not(&valid).unwrap(), crate::WhyNot::Derivable { .. }));

  // The proof uses the materialization's instant.
  ds.pin_clock(Some("2100-01-01T00:00:00Z".parse().unwrap()));
  ds.materialize().unwrap();
  let again = ds.explain(&valid, |it| it.collect::<Vec<_>>()).unwrap();
  assert!(again.is_empty(), "{again:?}");
}

// -- rdfs7 lift of rule-derived triples ---------------------------

const SUBPROP: &str = "http://www.w3.org/2000/01/rdf-schema#subPropertyOf";

/// `playedWith ⊑ meeting`; `playedWith` only through a rule.
pub(crate) const ACTORS: &str = ":playedWith rdfs:subPropertyOf :meeting .
  :spiderman :actor :TH . :spiderman :actor :Znd .
  { ?m :actor ?one . ?m :actor ?two } => { ?one :playedWith ?two } .";

/// The rules of `n3` and a dataset with its facts and those rules (no presets).
fn actors(n3: &str) -> (Vec<crate::Rule>, ReasoningDataset<InMemoryDataset>) {
  let (rules, base) = n3_data(n3);
  let mut ds = ReasoningDataset::new(base).unwrap();
  ds.add_rules(rules.clone()).unwrap();
  (rules, ds)
}

/// The closure witness and steps of a `SubPropertyOf` proof.
fn subprop_closure(p: &Proof) -> (&Proof, &[Proof]) {
  match &p.justification {
    Justification::Closure { kind: ClosureKind::SubPropertyOf, witness: Some(w), steps } => (w, steps),
    j => panic!("not a subPropertyOf closure: {j:?}"),
  }
}

#[test]
fn explain_subproperty_lift_of_rule_derived() {
  let (rules, mut ds) = actors(ACTORS);
  for (s, o) in [("TH", "Znd"), ("Znd", "TH")] {
    let p = ds.explain(&t(s, "meeting", o), |it| it.next()).unwrap().expect("proof");
    let (w, steps) = subprop_closure(&p);
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].fact, Some(t("playedWith", SUBPROP, "meeting")));
    assert!(matches!(steps[0].justification, Justification::Fact { .. }));
    assert_eq!(w.fact, Some(t(s, "playedWith", o)));
    let Justification::Rule { name, premises, .. } = &w.justification else { panic!("rule: {w:?}") };
    assert_eq!(name, &rules[0].name, "the user rule, never a lift");
    assert_eq!(premises.len(), 2);
    assert!(premises.iter().all(|k| matches!(k.justification, Justification::Fact { .. })));
    assert!(well_founded(&p, &mut vec![]));
  }
}

#[test]
fn explain_subproperty_stored_witness_single_proof() {
  let (_r, mut ds) = actors(":a :playedWith :b . :playedWith rdfs:subPropertyOf :meeting .");
  let ps = ds.explain(&t("a", "meeting", "b"), |it| it.collect::<Vec<_>>()).unwrap();
  assert_eq!(ps.len(), 1, "{ps:?}");
  let (w, steps) = subprop_closure(&ps[0]);
  assert!(matches!(w.justification, Justification::Fact { .. }));
  assert_eq!(steps.len(), 1);
}

#[test]
fn explain_user_rule_named_like_a_lift_is_kept() {
  // Lifts are hidden by their `synthetic` flag, never by name.
  let (mut rules, base) = n3_data(":a :q :b . { ?x :q ?y } => { ?x :r ?y } .");
  rules[0].name = "rdfs7-lift:x->y".into();
  let mut ds = ReasoningDataset::new(base).unwrap();
  ds.add_rules(rules).unwrap();
  let p = ds.explain(&t("a", "r", "b"), |it| it.next()).unwrap().expect("proof");
  let Justification::Rule { name, .. } = &p.justification else { panic!("rule: {p:?}") };
  assert_eq!(name, "rdfs7-lift:x->y");
}

#[test]
fn explain_subproperty_rule_not_firing_is_empty() {
  // Only `TH playedWith TH` is derived.
  let (_r, mut ds) = actors(&ACTORS.replace(" :spiderman :actor :Znd .", ""));
  let goal = t("TH", "meeting", "Znd");
  assert!(ds.explain(&goal, |it| it.next()).unwrap().is_none());
  let w = ds.why_not(&goal).unwrap(); // after explain: IndicesReady
  assert!(matches!(w, crate::engine::explain::why_not::WhyNot::NotDerivable(_)), "{w:?}");
}

#[test]
fn explain_subproperty_cycle_rule_derived_terminates() {
  crate::tests::rules_test::property_paths::within_5s(|| {
    let (_r, mut ds) =
      actors(":p rdfs:subPropertyOf :q . :q rdfs:subPropertyOf :p . :m :a :x . { ?m :a ?o } => { ?o :p ?m } .");
    for pred in ["q", "p"] {
      let ps = ds.explain(&t("x", pred, "m"), |it| it.collect::<Vec<_>>()).unwrap();
      assert!(!ps.is_empty(), "{pred}");
      assert!(ps.iter().all(|p| well_founded(p, &mut vec![])), "{ps:?}");
      let ends_in_rule = |p: &Proof| nodes(p).iter().any(|n| matches!(n.justification, Justification::Rule { .. }));
      assert!(ends_in_rule(&ps[0]), "{pred}: {:?}", ps[0]);
    }
  });
}

#[test]
fn explain_subproperty_cycle_stored_terminates() {
  crate::tests::rules_test::property_paths::within_5s(|| {
    let (_r, mut ds) = actors(":p rdfs:subPropertyOf :q . :q rdfs:subPropertyOf :p . :a :p :b .");
    for pred in ["q", "p"] {
      let ps = ds.explain(&t("a", pred, "b"), |it| it.collect::<Vec<_>>()).unwrap();
      assert!(!ps.is_empty(), "{pred}");
      assert!(ps.iter().all(|p| well_founded(p, &mut vec![])), "{ps:?}");
    }
  });
}

#[test]
fn explain_subproperty_lift_of_variable_head_rule() {
  let (rules, mut ds) =
    actors(":p rdfs:subPropertyOf :q . :m :via :p . :m :a :x . { ?m :via ?pr . ?m :a ?o } => { ?o ?pr ?m } .");
  let p = ds.explain(&t("x", "q", "m"), |it| it.next()).unwrap().expect("proof");
  let (w, _) = subprop_closure(&p);
  assert_eq!(w.fact, Some(t("x", "p", "m")));
  let Justification::Rule { name, .. } = &w.justification else { panic!("rule: {w:?}") };
  assert_eq!(name, &rules[0].name);
}
