//! OWL 2 RL rules over rdf:List axioms (`rules::owl_lists`): one generated
//! rule per axiom, unrolled, named `<w3c-id>:<subject>`.

use oxrdf::{GraphName, Literal, NamedNode, NamedOrBlankNode, Quad, Term, Triple};

use super::quantifier_test::{PREFIXES, has, iri};
use crate::{
  ListFault, RuleProfile, builtin_rules,
  engine::explain::{Justification, Proof},
  model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset, vocab::inconsistency as inc},
  rule_kept,
};

const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const SAME_AS: &str = "http://www.w3.org/2002/07/owl#sameAs";
const SUBCLASS: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";

/// Turtle (the N3 loader takes no fact lists) under [`PREFIXES`].
fn parse(src: &str) -> Vec<Quad> {
  let full = format!("{PREFIXES}\n@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n{src}");
  oxrdfio::RdfParser::from_format(oxrdfio::RdfFormat::Turtle).for_slice(full.as_bytes()).map(|q| q.unwrap()).collect()
}

fn ttl_raw(src: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut d = InMemoryDataset::new();
  d.insert_many(parse(src));
  ReasoningDataset::new(d).unwrap()
}

/// `src` under the `rdfs,owl` profile, materialized.
fn ttl(src: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut r = ttl_raw(src);
  r.add_builtin_profile(&RuleProfile::all(true, true)).unwrap();
  r.materialize().unwrap();
  r
}

fn names(r: &ReasoningDataset<InMemoryDataset>) -> Vec<String> {
  r.rules().map(|x| x.name.clone()).collect()
}

fn has_name(r: &ReasoningDataset<InMemoryDataset>, n: &str) -> bool {
  names(r).iter().any(|x| x == n)
}

fn count_prefix(r: &ReasoningDataset<InMemoryDataset>, p: &str) -> usize {
  names(r).iter().filter(|x| x.starts_with(p)).count()
}

/// `:{p}1 … :{p}{n}`.
fn members(n: usize, p: &str) -> String {
  (1..=n).map(|i| format!(":{p}{i}")).collect::<Vec<_>>().join(" ")
}

fn rule_names(p: &Proof, out: &mut Vec<String>) {
  match &p.justification {
    Justification::Rule { name, premises, .. } => {
      out.push(name.clone());
      premises.iter().for_each(|q| rule_names(q, out));
    }
    Justification::Closure { witness, steps, .. } => {
      witness.iter().for_each(|w| rule_names(w, out));
      steps.iter().for_each(|q| rule_names(q, out));
    }
    _ => {}
  }
}

#[test]
fn prp_spo2_chain_of_3() {
  let r = ttl(":P owl:propertyChainAxiom (:p1 :p2 :p3) . :a :p1 :b . :b :p2 :c . :c :p3 :d .");
  assert!(has(&r, "a", "P", iri("d")));
  assert!(has_name(&r, "prp-spo2:<http://example.org/P>"));
  let r = ttl(":P owl:propertyChainAxiom (:p1 :p2 :p3) . :a :p1 :b . :b :p2 :c .");
  assert!(!has(&r, "a", "P", iri("d")));
}

#[test]
fn prp_spo2_inverse_member() {
  let r = ttl(":P owl:propertyChainAxiom (:p1 [ owl:inverseOf :q ]) . :a :p1 :b . :c :q :b .");
  assert!(has(&r, "a", "P", iri("c")));
}

#[test]
fn intersection_both_ways_and_scm_int() {
  let r = ttl(":C owl:intersectionOf (:A :B) . :x a :A, :B . :y a :C .");
  assert!(has(&r, "x", RDF_TYPE, iri("C")));
  assert!(has(&r, "y", RDF_TYPE, iri("A")));
  assert!(has(&r, "y", RDF_TYPE, iri("B")));
  assert!(has(&r, "C", SUBCLASS, iri("A")));
  let anc = r.class_index().ancestors(&iri("C").into()).unwrap();
  for sup in ["A", "B"] {
    assert!(anc.contains(&iri(sup).into()), "{sup}: {anc:?}");
  }
}

#[test]
fn intersection_blank_via_equivalent_class() {
  let r = ttl(":C owl:equivalentClass [ owl:intersectionOf (:A :B) ] . :x a :A, :B .");
  assert!(has(&r, "x", RDF_TYPE, iri("C")));
}

#[test]
fn union_cls_uni_and_scm_uni() {
  let r = ttl(":C owl:unionOf (:A :B) . :x a :A . :y a :C .");
  assert!(has(&r, "x", RDF_TYPE, iri("C")));
  assert!(has(&r, "A", SUBCLASS, iri("C")));
  assert!(has(&r, "B", SUBCLASS, iri("C")));
  let anc = r.class_index().ancestors(&iri("B").into()).unwrap();
  assert!(anc.contains(&iri("C").into()), "{anc:?}");
  assert!(!has(&r, "y", RDF_TYPE, iri("A")));
}

#[test]
fn one_of() {
  let r = ttl(":C owl:oneOf (:a _:b) .");
  assert!(has(&r, "a", RDF_TYPE, iri("C")));
  let typed_blank = r.all_triples().into_iter().any(|q| {
    matches!(q.subject, NamedOrBlankNode::BlankNode(_))
      && q.predicate.as_str() == RDF_TYPE
      && q.object == Term::from(iri("C"))
  });
  assert!(typed_blank);
}

#[test]
fn has_key_two_keys_same_as() {
  let r = ttl(
    ":C owl:hasKey (:k1 :k2) . :x a :C ; :k1 :v ; :k2 \"7\" . :y a :C ; :k1 :v ; :k2 \"7\" . \
     :z a :C ; :k1 :v ; :k2 \"8\" .",
  );
  assert!(has(&r, "x", SAME_AS, iri("y")));
  assert!(!has(&r, "x", SAME_AS, iri("z")));
  assert!(has_name(&r, "prp-key:<http://example.org/C>"));
  assert!(!rule_kept(false, crate::rules::builtins::PRP_KEY));
}

#[test]
fn all_different_12_members() {
  let r = ttl(&format!("[] a owl:AllDifferent ; owl:members ({}) . :i3 owl:sameAs :i9 .", members(12, "i")));
  let i = r.inconsistencies();
  assert_eq!(i.len(), 1, "{i:?}");
  assert_eq!(i[0].rule, "eq-diff2");
  assert_eq!(i[0].terms, vec![Term::from(iri("i3")), Term::from(iri("i9"))]);
  let r = ttl(&format!("[] a owl:AllDifferent ; owl:distinctMembers ({}) . :i3 owl:sameAs :i9 .", members(12, "i")));
  let i = r.inconsistencies();
  assert_eq!(i.len(), 1, "{i:?}");
  assert_eq!(i[0].rule, "eq-diff3");
  // A duplicate member, no sameAs: no report.
  let r = ttl("[] a owl:AllDifferent ; owl:members (:a :b :a) .");
  assert!(r.inconsistencies().is_empty(), "{:?}", r.inconsistencies());
}

#[test]
fn all_disjoint_classes_12_members() {
  let r = ttl(&format!("[] a owl:AllDisjointClasses ; owl:members ({}) . :z a :C4, :C11 .", members(12, "C")));
  let i = r.inconsistencies();
  assert_eq!(i.len(), 1, "{i:?}");
  assert_eq!(i[0].rule, "cax-adc");
  assert_eq!(i[0].terms, vec![Term::from(iri("C4")), Term::from(iri("C11")), Term::from(iri("z"))]);
  assert_eq!(count_prefix(&r, "cax-adc:"), 66);
}

#[test]
fn all_disjoint_properties() {
  let r = ttl("[] a owl:AllDisjointProperties ; owl:members (:p1 :p2 :p3) . :u :p1 :w . :u :p3 :w .");
  let i = r.inconsistencies();
  assert_eq!(i.len(), 1, "{i:?}");
  assert_eq!(i[0].rule, "prp-adp");
  assert_eq!(i[0].terms.len(), 4);
}

#[test]
fn names_in_explain() {
  let mut r = ttl(&format!("[] a owl:AllDisjointClasses ; owl:members ({}) . :z a :C4, :C11 .", members(12, "C")));
  let node = r.inconsistencies()[0].node.clone();
  let t = Triple::new(node, NamedNode::new(inc::RULE).unwrap(), Literal::new_simple_literal("cax-adc"));
  let ps = r.explain(&t, |it| it.collect::<Vec<_>>()).unwrap();
  let Justification::Rule { name, .. } = &ps[0].justification else { panic!("{:?}", ps[0]) };
  assert!(name.starts_with("cax-adc:_:") && name.ends_with("#4-11"), "{name}");

  let mut r = ttl(":P owl:propertyChainAxiom (:p1 :p2) . :a :p1 :b . :b :p2 :d .");
  let t = Triple::new(iri("a"), iri("P"), iri("d"));
  let ps = r.explain(&t, |it| it.collect::<Vec<_>>()).unwrap();
  let mut ns = vec![];
  ps.iter().for_each(|p| rule_names(p, &mut ns));
  assert!(ns.contains(&"prp-spo2:<http://example.org/P>".to_string()), "{ns:?}");
}

const CHAIN_LIST: &str = "_:l rdf:first :p1 ; rdf:rest _:m . _:m rdf:first :p2 ; rdf:rest rdf:nil .";

#[test]
fn tbox_change_regenerates() {
  let mut r = ttl(":a :p1 :b . :b :p2 :c .");
  let start = r.rule_count();
  // The list, then the axiom.
  for q in parse(&format!("{CHAIN_LIST} :P owl:propertyChainAxiom _:l .")) {
    r.add_quad(q).unwrap();
  }
  assert!(r.is_materialized());
  assert!(has_name(&r, "prp-spo2:<http://example.org/P>"));
  assert!(has(&r, "a", "P", iri("c")));
  // Removing the axiom (asserted facts are the removable ones).
  r.clear_asserted();
  r.materialize().unwrap();
  assert!(!has(&r, "a", "P", iri("c")));
  assert_eq!(r.rule_count(), start);
}

#[test]
fn tbox_change_axiom_before_list() {
  let mut r = ttl(":a :p1 :b . :b :p2 :c .");
  for q in parse(&format!(":P owl:propertyChainAxiom _:l . {CHAIN_LIST}")) {
    r.add_quad(q).unwrap();
  }
  assert!(r.is_materialized());
  assert!(has(&r, "a", "P", iri("c")));
  assert!(r.owl_list_errors().is_empty(), "{:?}", r.owl_list_errors());
}

#[test]
fn malformed_lists_no_panic() {
  let cases = [
    ("_:l rdf:first :A .", "nonil"),
    ("_:l rdf:first :A, :B ; rdf:rest rdf:nil .", "branch"),
    ("_:l rdf:first :A ; rdf:rest _:m . _:m rdf:first :B ; rdf:rest _:l .", "cycle"),
  ];
  for (list, what) in cases {
    let r = ttl(&format!(":C owl:intersectionOf _:l . {list} :D owl:unionOf (:A :B) ."));
    let errs = r.owl_list_errors();
    assert_eq!(errs.len(), 3, "{what}: {errs:?}"); // cls-int1, cls-int2, scm-int
    assert!(
      errs.iter().all(|e| matches!(
        (what, &e.fault),
        ("nonil", ListFault::NoNil(_)) | ("branch", ListFault::Branching(_)) | ("cycle", ListFault::Cycle(_))
      )),
      "{what}: {errs:?}"
    );
    assert_eq!(count_prefix(&r, "cls-int1:<http://example.org/C>"), 0, "{what}");
    assert!(has_name(&r, "cls-uni:<http://example.org/D>#1"), "{what}");
  }
}

#[test]
fn two_lists_same_subject_distinct_names() {
  let r = ttl(":C owl:intersectionOf (:A :B) . :C owl:intersectionOf (:D :E) .");
  assert!(has_name(&r, "cls-int1:<http://example.org/C>"));
  assert!(has_name(&r, "cls-int1:<http://example.org/C>@2"));
  assert!(has_name(&r, "cls-int2:<http://example.org/C>@2#1"));
}

#[test]
fn stratify_tbox_sees_generated_rules() {
  // The NAF rule reads `a :C` and writes `a :A`; cls-int1 derives `:C` from `:A`.
  let naf = format!("{PREFIXES}{{ ?x :q ?y . ?_scope log:notIncludes {{ ?x a :C . }} . }} => {{ ?x a :A . }} .");
  let rules = crate::load_n3_rules_from_str(&naf).unwrap().0;
  let tbox = "@prefix : <http://example.org/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
    :C owl:intersectionOf (:A :B) .";
  assert!(matches!(
    crate::stratify_tbox(&rules, tbox, &RuleProfile::all(false, true)),
    Err(crate::StratifyTboxError::Stratify(_))
  ));
  assert!(crate::stratify_tbox(&rules, tbox, &RuleProfile::all(false, false)).is_ok());
}

#[test]
fn raw_add_rules_has_no_list_rules() {
  let mut r = ttl_raw(":C owl:intersectionOf (:A :B) . :x a :A, :B .");
  r.add_rules(builtin_rules(true, true, |_| true)).unwrap();
  r.materialize().unwrap();
  assert_eq!(count_prefix(&r, "cls-int1:"), 0);
  assert!(!has(&r, "x", RDF_TYPE, iri("C")));
}

#[test]
fn rematerialize_if_keeps_hierarchy_trigger() {
  let mut r = ttl(":x a :A .");
  r.add_quad(Quad::new(iri("A"), NamedNode::new(SUBCLASS).unwrap(), iri("B"), GraphName::DefaultGraph)).unwrap();
  assert!(r.is_materialized());
  assert!(has(&r, "x", RDF_TYPE, iri("B")));
}
