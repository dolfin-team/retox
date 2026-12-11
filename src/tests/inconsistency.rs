//! OWL 2 RL inconsistency rules (`owl_inconsistency_rules`): one failing-data
//! test per rule (named by its W3C id), dedup, determinism, hiding, explain.

use oxrdf::{GraphName, Literal, NamedNode, Quad, Triple};

use super::quantifier_test::{iri, reasoner};
use crate::{
  Bindings, Inconsistency, Variable,
  engine::explain::{Justification, Proof},
  model::vocab::inconsistency as inc,
  model::{dataset::Dataset, dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset},
};

/// Dataset over `n3` plus every built-in rule (`rdfs,owl`), materialized.
fn rl(n3: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut r = reasoner(n3);
  r.add_builtin_profile(&crate::RuleProfile::all(true, true))
    .unwrap();
  r.materialize().unwrap();
  r
}

/// The only inconsistency of `n3`, asserting its rule id.
fn one(n3: &str, rule: &str) -> Inconsistency {
  let i = rl(n3).inconsistencies();
  assert_eq!(i.len(), 1, "{i:?}");
  assert_eq!(i[0].rule, rule);
  i[0].clone()
}

#[test]
fn eq_diff1() {
  let i = one(":a owl:sameAs :b . :a owl:differentFrom :b .", "eq-diff1");
  assert_eq!(i.terms, vec![iri("a").into(), iri("b").into()]);
}

#[test]
fn prp_irp() {
  let i = one(":p a owl:IrreflexiveProperty . :a :p :a .", "prp-irp");
  assert_eq!(i.terms, vec![iri("p").into(), iri("a").into()]);
}

#[test]
fn prp_asyp() {
  // Both directions match: (x,y) = (a,b) and (b,a), one violation.
  one(
    ":p a owl:AsymmetricProperty . :a :p :b . :b :p :a .",
    "prp-asyp",
  );
}

#[test]
fn prp_pdw() {
  one(
    ":p1 owl:propertyDisjointWith :p2 . :a :p1 :b . :a :p2 :b .",
    "prp-pdw",
  );
}

#[test]
fn prp_npa1() {
  one(
    "_:n owl:sourceIndividual :a ; owl:assertionProperty :p ; owl:targetIndividual :b . :a :p :b .",
    "prp-npa1",
  );
}

#[test]
fn prp_npa2() {
  one(
    "_:n owl:sourceIndividual :a ; owl:assertionProperty :p ; owl:targetValue \"v\" . :a :p \"v\" .",
    "prp-npa2",
  );
}

#[test]
fn cls_nothing2() {
  one(":x a owl:Nothing .", "cls-nothing2");
  one(":C rdfs:subClassOf owl:Nothing . :x a :C .", "cls-nothing2");
}

#[test]
fn cls_com() {
  one(":C1 owl:complementOf :C2 . :x a :C1, :C2 .", "cls-com");
}

#[test]
fn cls_maxc1() {
  // `math:equalTo 0` crosses datatypes: the typed form first.
  one(
    "_:r owl:maxCardinality \"0\"^^xsd:nonNegativeInteger ; owl:onProperty :p . :C rdfs:subClassOf _:r . :u a :C . :u :p :y .",
    "cls-maxc1",
  );
  one(
    "_:r owl:maxCardinality 0 ; owl:onProperty :p . :C rdfs:subClassOf _:r . :u a :C . :u :p :y .",
    "cls-maxc1",
  );
}

#[test]
fn cls_maxqc1() {
  one(
    "_:r owl:maxQualifiedCardinality 0 ; owl:onProperty :p ; owl:onClass :D . :C rdfs:subClassOf _:r . \
     :u a :C . :u :p :y . :y a :D .",
    "cls-maxqc1",
  );
}

#[test]
fn cls_maxqc2() {
  one(
    "_:r owl:maxQualifiedCardinality 0 ; owl:onProperty :p ; owl:onClass owl:Thing . :C rdfs:subClassOf _:r . \
     :u a :C . :u :p :y .",
    "cls-maxqc2",
  );
}

#[test]
fn cax_dw() {
  one(":A owl:disjointWith :B . :x a :A, :B .", "cax-dw");
  // Through owl:equivalentClass (class index).
  one(
    ":A owl:disjointWith :B . :E owl:equivalentClass :A . :x a :E, :B .",
    "cax-dw",
  );
}

#[test]
fn dt_not_type() {
  let i = one(":x :age \"abc\"^^xsd:integer .", "dt-not-type");
  let xsd_int = NamedNode::new("http://www.w3.org/2001/XMLSchema#integer").unwrap();
  assert_eq!(
    i.terms,
    vec![
      Literal::new_typed_literal("abc", xsd_int.clone()).into(),
      xsd_int.into()
    ]
  );
  assert!(
    rl(":x :age \"12\"^^xsd:integer .")
      .inconsistencies()
      .is_empty()
  );
}

#[test]
fn symmetric_dedup_is_per_rule() {
  one(
    ":A owl:disjointWith :B . :B owl:disjointWith :A . :x a :A, :B .",
    "cax-dw",
  );
  // (x,y) swapped is a different prp-pdw violation.
  let i = rl(":p1 owl:propertyDisjointWith :p2 . :a :p1 :b . :a :p2 :b . :b :p1 :a . :b :p2 :a .")
    .inconsistencies();
  assert_eq!(i.len(), 2, "{i:?}");
  // Two asymmetric properties: p differs, the pair is (x,y), not (p,x).
  let i = rl(
    ":p a owl:AsymmetricProperty . :q a owl:AsymmetricProperty . :a :p :b . :b :p :a . :a :q :b . :b :q :a .",
  )
  .inconsistencies();
  assert_eq!(i.len(), 2, "{i:?}");
}

#[test]
fn consistent_data_reports_none() {
  let n3 =
    ":p a owl:IrreflexiveProperty, owl:AsymmetricProperty . :p1 owl:propertyDisjointWith :p2 .
    :A owl:disjointWith :B . :C1 owl:complementOf :C2 . :a :p :b . :a :p1 :b . :a :p2 :c .
    :x a :A . :y a :B . :z a :C1 . :a owl:differentFrom :b . :n :age \"12\"^^xsd:integer .
    _:n owl:sourceIndividual :a ; owl:assertionProperty :p ; owl:targetIndividual :c .
    _:r owl:maxCardinality 0 ; owl:onProperty :q . :R rdfs:subClassOf _:r . :u a :R .";
  let i = rl(n3).inconsistencies();
  assert!(i.is_empty(), "{i:?}");
}

#[test]
fn reports_are_deterministic() {
  let n3 = ":p a owl:IrreflexiveProperty . :a :p :a .";
  let (a, b) = (rl(n3), rl(n3));
  assert_eq!(a.inconsistencies(), b.inconsistencies());
  assert_eq!(a.inconsistencies()[0].node, b.inconsistencies()[0].node);
  assert_eq!(a.entailed_count(), b.entailed_count());
  // Re-materializing the same dataset adds nothing.
  let mut c = rl(n3);
  let before = (c.inconsistencies(), c.entailed_count());
  c.materialize().unwrap();
  assert_eq!((c.inconsistencies(), c.entailed_count()), before);
  // Incremental: the violating fact added after materialize.
  let mut r = rl(":p a owl:IrreflexiveProperty .");
  assert!(r.inconsistencies().is_empty());
  r.add_quad(Quad::new(
    iri("a"),
    iri("p"),
    iri("a"),
    GraphName::DefaultGraph,
  ))
  .unwrap();
  assert_eq!(r.inconsistencies().len(), 1, "{:?}", r.inconsistencies());
  // Inconsistent sameAs + differentFrom terminates (no closure-size assertion).
  let r =
    rl(":a owl:sameAs :b . :b owl:sameAs :c . :a owl:differentFrom :c . :a owl:differentFrom :b .");
  assert!(r.inconsistencies().iter().all(|i| i.rule == "eq-diff1"));
  assert_eq!(r.inconsistencies().len(), 2, "{:?}", r.inconsistencies());
}

#[test]
fn reports_hidden_from_wildcard() {
  let r = rl(":p a owl:IrreflexiveProperty . :a :p :a .");
  assert!(
    r.all_triples()
      .iter()
      .all(|q| !inc::is_report_predicate(q.predicate.as_str()))
  );
  assert!(
    r.inferred_triples()
      .iter()
      .all(|q| !inc::is_report_predicate(q.predicate.as_str()))
  );
  let rule = NamedNode::new(inc::RULE).unwrap();
  let hit = r
    .quads_matching(None, Some(rule.as_ref()), None, None)
    .count();
  assert_eq!(hit, 1);
  #[cfg(feature = "sparql")]
  {
    let q = format!(
      "SELECT ?p {{ ?s ?p ?o FILTER(STRSTARTS(STR(?p), \"{}\")) }}",
      inc::NS
    );
    let Ok(oxigraph::sparql::QueryResults::Solutions(s)) = r.sparql_query(&q) else {
      panic!()
    };
    assert_eq!(s.count(), 0);
  }
}

/// Live stores (`set_hide_reports`): SPARQL never sees reports, even naming
/// `incons:rule`; `quads_matching` and `inconsistencies()` still do.
#[cfg(feature = "sparql")]
#[test]
fn hide_reports_hides_named_report_predicate() {
  let rows = |r: &ReasoningDataset<InMemoryDataset>| {
    let q = format!("SELECT * {{ ?s <{}> ?o }}", inc::RULE);
    let Ok(oxigraph::sparql::QueryResults::Solutions(s)) = r.sparql_query(&q) else {
      panic!("expected solutions")
    };
    s.count()
  };
  let mut r = rl(":A owl:disjointWith :B . :x a :A, :B .");
  assert!(rows(&r) > 0); // plain retox: naming incons:rule finds reports
  r.set_hide_reports(true);
  assert_eq!(rows(&r), 0);
  let q = format!("ASK {{ ?s ?p ?o FILTER(STRSTARTS(STR(?p), \"{}\")) }}", inc::NS);
  assert!(matches!(r.sparql_query(&q), Ok(oxigraph::sparql::QueryResults::Boolean(false))));
  let rule = NamedNode::new(inc::RULE).unwrap();
  assert!(r.quads_matching(None, Some(rule.as_ref()), None, None).count() > 0);
  assert_eq!(r.inconsistencies().len(), 1);
  assert_eq!(r.inconsistencies()[0].rule, "cax-dw");
}

fn has_rule(p: &Proof, name: &str) -> bool {
  match &p.justification {
    Justification::Rule {
      name: n, premises, ..
    } => n == name || premises.iter().any(|q| has_rule(q, name)),
    Justification::Closure { witness, steps, .. } => {
      witness.iter().any(|w| has_rule(w, name)) || steps.iter().any(|s| has_rule(s, name))
    }
    _ => false,
  }
}

fn report_triple(node: impl Into<oxrdf::NamedOrBlankNode>, rule: &str) -> Triple {
  Triple::new(
    node,
    NamedNode::new(inc::RULE).unwrap(),
    Literal::new_simple_literal(rule),
  )
}

fn proofs(r: &mut ReasoningDataset<InMemoryDataset>, t: &Triple) -> Vec<Proof> {
  r.explain(t, |it| it.collect::<Vec<_>>()).unwrap()
}

#[test]
fn explain_inconsistency() {
  let mut r = rl(":p a owl:IrreflexiveProperty . :a :p :a .");
  let t = report_triple(r.inconsistencies()[0].node.clone(), "prp-irp");
  let ps = proofs(&mut r, &t);
  assert!(!ps.is_empty());
  let Justification::Rule { name, premises, .. } = &ps[0].justification else {
    panic!("{:?}", ps[0])
  };
  assert_eq!(name, "prp-irp");
  let facts: Vec<_> = premises.iter().filter_map(|p| p.fact.clone()).collect();
  let rdf_type = NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap();
  let irr = NamedNode::new("http://www.w3.org/2002/07/owl#IrreflexiveProperty").unwrap();
  assert!(
    facts.contains(&Triple::new(iri("p"), rdf_type, irr)),
    "{facts:?}"
  );
  assert!(
    facts.contains(&Triple::new(iri("a"), iri("p"), iri("a"))),
    "{facts:?}"
  );
  // Still answers with indices ready (explain leaves no `entailed`).
  assert_eq!(r.inconsistencies().len(), 1);
}

#[test]
fn explain_inconsistency_skolem_target() {
  let mut r = rl(":p a owl:IrreflexiveProperty . :a :p :a .");
  let found = r.inconsistencies()[0].node.clone();
  // Rebuild the node from rule id + terms, without `inconsistencies()`.
  let rule = crate::owl_inconsistency_rules()
    .into_iter()
    .find(|r| r.name == "prp-irp")
    .unwrap();
  let mut b = Bindings::new();
  b.bind(&Variable::new("p"), iri("p").into());
  b.bind(&Variable::new("x"), iri("a").into());
  let sk = crate::rules::model::skolemize(&rule.name, &rule.existentials, &rule.frontier(), &b);
  let oxrdf::Term::BlankNode(node) = sk.get(&rule.existentials[0]).unwrap().clone() else {
    panic!()
  };
  assert_eq!(oxrdf::NamedOrBlankNode::from(node.clone()), found);
  let ps = proofs(&mut r, &report_triple(node, "prp-irp"));
  assert!(!ps.is_empty() && has_rule(&ps[0], "prp-irp"), "{ps:?}");
}

#[test]
fn explain_inconsistency_through_subclass() {
  use crate::{engine::origin::Origin, model::prefix_map::PrefixMap};
  let mut r = rl(":A owl:disjointWith :B . :D rdfs:subClassOf :A . :x a :D, :B .");
  let t = report_triple(r.inconsistencies()[0].node.clone(), "cax-dw");
  let ps = proofs(&mut r, &t);
  assert!(!ps.is_empty() && has_rule(&ps[0], "cax-dw"), "{ps:?}");
  let dbg = format!("{ps:?}");
  assert!(dbg.contains("Closure"), "{dbg}");
  assert!(!dbg.contains("Unexplained"), "{dbg}");
  let out = crate::render_proof(&ps[0], &PrefixMap::new(), &Origin::fallback);
  assert!(out.contains("cax-dw"), "{out}");
}

#[test]
fn owl_rules_jointly_acyclic() {
  // The Skolem nulls only reach `incons:` positions: a negation rule over the
  // owl profile materializes.
  let r = rl(
    ":A owl:disjointWith :B . :x a :A . { :x a :A . ?_s log:notIncludes { :x a :B } } => { :x a :C } .",
  );
  assert!(r.inconsistencies().is_empty());
  // A generic variable-predicate rule carries the null (Key::Any) to an object
  // position dt-not-type reads: pin today's verdict.
  let mut r = reasoner(":a :p :b . { ?x ?p ?y } => { ?y ?p ?x } .");
  r.add_builtin_profile(&crate::RuleProfile::all(true, true))
    .unwrap();
  let res = r.materialize();
  assert!(res.is_ok(), "{res:?}");
}
