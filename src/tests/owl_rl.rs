//! OWL 2 RL group A (`owl_rl_rules`): one positive test per rule (named by its
//! W3C id), plus query-time indices, stratification and explain.

use oxrdf::{NamedNode, Triple};

use super::quantifier_test::{has, iri, reasoner};
use crate::{
  SAME_AS_RULES, VALUE_TYPING_RULES,
  engine::explain::Justification,
  model::dataset::Dataset,
  model::{
    dataset::InMemoryDataset,
    reasoning_dataset::{ReasoningDataset, ReasoningError},
  },
  rules::stratify::StratifyError,
};

const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const SAME_AS: &str = "http://www.w3.org/2002/07/owl#sameAs";
const SUBCLASS: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";
const DOMAIN: &str = "http://www.w3.org/2000/01/rdf-schema#domain";
const RANGE: &str = "http://www.w3.org/2000/01/rdf-schema#range";

/// Dataset over `n3` (facts and rules) plus `builtin_rules(true, true, keep)`.
fn rl_with(n3: &str, keep: impl Fn(&str) -> bool) -> ReasoningDataset<InMemoryDataset> {
  let mut r = reasoner(n3);
  r.add_builtin_profile(&crate::RuleProfile { rdfs: true, owl: true, keep: &keep }).unwrap();
  r
}

/// [`rl_with`] keeping every rule, materialized.
fn rl(n3: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut r = rl_with(n3, |_| true);
  r.materialize().unwrap();
  r
}

/// [`rl_with`] under SHACL validation (`rule_kept(false, ..)`), materialized.
fn rl_gate(n3: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut r = rl_with(n3, |n| crate::rule_kept(false, n));
  r.materialize().unwrap();
  r
}

/// Every proof of `t`.
fn proofs(
  r: &mut ReasoningDataset<InMemoryDataset>,
  t: &Triple,
) -> Vec<crate::engine::explain::Proof> {
  r.explain(t, |it| it.collect::<Vec<_>>()).unwrap()
}

fn rule_names(p: &crate::engine::explain::Proof, out: &mut Vec<String>) {
  match &p.justification {
    Justification::Rule { name, premises, .. } => {
      out.push(name.clone());
      premises.iter().for_each(|q| rule_names(q, out));
    }
    Justification::Closure { witness, steps, .. } => {
      witness.iter().for_each(|w| rule_names(w, out));
      steps.iter().for_each(|q| rule_names(q, out));
    }
    Justification::Path { steps, .. } => steps.iter().for_each(|q| rule_names(q, out)),
    _ => {}
  }
}

#[test]
fn prp_fp() {
  let n3 = ":fp a owl:FunctionalProperty . :x :fp :a , :b .";
  assert!(has(&rl(n3), "a", SAME_AS, iri("b")));
  // SHACL validation keeps both values: a merge would hide sh:maxCount.
  assert!(
    !has(&rl_gate(n3), "a", SAME_AS, iri("b")),
    "{} must be dropped",
    SAME_AS_RULES[0]
  );
}

#[test]
fn prp_ifp() {
  let r = rl(":ifp a owl:InverseFunctionalProperty . :a :ifp :k . :b :ifp :k .");
  assert!(has(&r, "a", SAME_AS, iri("b")));
}

#[test]
fn cls_svf1() {
  // A blank restriction: its subClassOf edge must reach the class index.
  let r = rl(
    "_:r owl:someValuesFrom :Dog ; owl:onProperty :owns . _:r rdfs:subClassOf :Owner .
              :u :owns :d . :d a :Dog .",
  );
  assert!(has(&r, "u", RDF_TYPE, iri("Owner")));
}

#[test]
fn cls_svf2() {
  let r = rl(":R owl:someValuesFrom owl:Thing ; owl:onProperty :owns . :u :owns :d .");
  assert!(has(&r, "u", RDF_TYPE, iri("R")));
}

#[test]
fn cls_avf() {
  let n3 = ":R owl:allValuesFrom :Dog ; owl:onProperty :owns . :u a :R ; :owns :d .";
  assert!(has(&rl(n3), "d", RDF_TYPE, iri("Dog")));
  assert!(
    !has(&rl_gate(n3), "d", RDF_TYPE, iri("Dog")),
    "{} must be dropped",
    VALUE_TYPING_RULES[0]
  );
}

#[test]
fn cls_hv1() {
  let n3 = ":R owl:hasValue :red ; owl:onProperty :color . :u a :R .";
  assert!(has(&rl(n3), "u", "color", iri("red")));
  assert!(
    !has(&rl_gate(n3), "u", "color", iri("red")),
    "{} must be dropped",
    VALUE_TYPING_RULES[1]
  );
}

#[test]
fn cls_hv2() {
  let r = rl(":R owl:hasValue :red ; owl:onProperty :color . :u :color :red .");
  assert!(has(&r, "u", RDF_TYPE, iri("R")));
}

#[test]
fn cls_maxc2() {
  let with = |n: &str| {
    rl(&format!(
      ":R owl:maxCardinality {n} ; owl:onProperty :p . :u a :R ; :p :a , :b ."
    ))
  };
  assert!(has(
    &with("\"1\"^^xsd:nonNegativeInteger"),
    "a",
    SAME_AS,
    iri("b")
  ));
  assert!(has(&with("1"), "a", SAME_AS, iri("b")));
  assert!(!has(&with("2"), "a", SAME_AS, iri("b")));
}

#[test]
fn cls_maxqc3() {
  let base = ":R owl:maxQualifiedCardinality \"1\"^^xsd:nonNegativeInteger ; owl:onProperty :p ; owl:onClass :C .
              :u a :R ; :p :a , :b . :a a :C .";
  assert!(!has(&rl(base), "a", SAME_AS, iri("b")), "b is not a :C");
  assert!(has(
    &rl(&format!("{base} :b a :C .")),
    "a",
    SAME_AS,
    iri("b")
  ));
}

#[test]
fn cls_maxqc4() {
  let r = rl(":R owl:maxQualifiedCardinality \"1\"^^xsd:nonNegativeInteger ; owl:onProperty :p ; owl:onClass owl:Thing .
              :u a :R ; :p :a , :b .");
  assert!(has(&r, "a", SAME_AS, iri("b")));
}

#[test]
fn scm_dom1() {
  assert!(has(
    &rl(":p rdfs:domain :A . :A rdfs:subClassOf :B ."),
    "p",
    DOMAIN,
    iri("B")
  ));
}

#[test]
fn scm_dom2() {
  assert!(has(
    &rl(":p2 rdfs:domain :A . :p1 rdfs:subPropertyOf :p2 ."),
    "p1",
    DOMAIN,
    iri("A")
  ));
}

#[test]
fn scm_rng1() {
  assert!(has(
    &rl(":p rdfs:range :A . :A rdfs:subClassOf :B ."),
    "p",
    RANGE,
    iri("B")
  ));
}

#[test]
fn scm_rng2() {
  assert!(has(
    &rl(":p2 rdfs:range :A . :p1 rdfs:subPropertyOf :p2 ."),
    "p1",
    RANGE,
    iri("A")
  ));
}

#[test]
fn scm_hv() {
  let r = rl(
    ":C1 owl:hasValue :i ; owl:onProperty :p1 . :C2 owl:hasValue :i ; owl:onProperty :p2 .
             :p1 rdfs:subPropertyOf :p2 .",
  );
  assert!(has(&r, "C1", SUBCLASS, iri("C2")));
}

#[test]
fn scm_svf1() {
  // Dog ⊑ Animal only through the closure: the rules see it (closure seeds).
  let r = rl(":C1 owl:someValuesFrom :Dog ; owl:onProperty :p . :C2 owl:someValuesFrom :Animal ; owl:onProperty :p .
             :Dog rdfs:subClassOf :Mammal . :Mammal rdfs:subClassOf :Animal .");
  assert!(has(&r, "C1", SUBCLASS, iri("C2")));
}

#[test]
fn scm_svf2() {
  let r = rl(":C1 owl:someValuesFrom :Y ; owl:onProperty :p1 . :C2 owl:someValuesFrom :Y ; owl:onProperty :p2 .
             :p1 rdfs:subPropertyOf :p2 .");
  assert!(has(&r, "C1", SUBCLASS, iri("C2")));
}

#[test]
fn scm_avf1() {
  let r = rl(":C1 owl:allValuesFrom :Dog ; owl:onProperty :p . :C2 owl:allValuesFrom :Animal ; owl:onProperty :p .
             :Dog rdfs:subClassOf :Animal .");
  assert!(has(&r, "C1", SUBCLASS, iri("C2")));
}

#[test]
fn scm_avf2() {
  // Reversed per W3C.
  let r = rl(":C1 owl:allValuesFrom :Y ; owl:onProperty :p1 . :C2 owl:allValuesFrom :Y ; owl:onProperty :p2 .
             :p1 rdfs:subPropertyOf :p2 .");
  assert!(has(&r, "C2", SUBCLASS, iri("C1")));
  assert!(!has(&r, "C1", SUBCLASS, iri("C2")));
}

#[test]
fn prp_fp_same_as_visible_at_query_time() {
  // `a q c` is stored nowhere: only Source 6 (sameAs) of `quads_matching` answers it.
  let n3 = ":fp a owl:FunctionalProperty . :x :fp :a , :b . :b :q :c .";
  let (a, q, c) = (iri("a"), iri("q"), iri("c"));
  let answers = |r: &ReasoningDataset<InMemoryDataset>| {
    r.quads_matching(
      Some(a.as_ref().into()),
      Some(q.as_ref()),
      Some(c.as_ref().into()),
      None,
    )
    .count()
  };
  assert!(answers(&rl(n3)) > 0);
  let mut lazy = rl_with(n3, |_| true);
  lazy.prepare_indices().unwrap();
  assert!(answers(&lazy) > 0);
}

#[test]
fn scm_svf1_subclass_drives_type_at_query_time() {
  // No :owns fact, so cls-svf1 cannot type :x: only R1 ⊑ R2 does.
  let r = rl(":R1 owl:someValuesFrom :Dog ; owl:onProperty :owns . :R2 owl:someValuesFrom :Animal ; owl:onProperty :owns .
             :Dog rdfs:subClassOf :Animal . :x a :R1 .");
  assert!(has(&r, "x", RDF_TYPE, iri("R2")));
  // Blank restrictions.
  let r = rl("_:r1 owl:someValuesFrom :Dog ; owl:onProperty :owns . _:r2 owl:someValuesFrom :Animal ; owl:onProperty :owns .
             :Dog rdfs:subClassOf :Animal . _:r2 rdfs:subClassOf :Big . :x a _:r1 .");
  assert!(has(&r, "x", RDF_TYPE, iri("Big")));
}

#[test]
fn owl_rl_rules_do_not_cycle_with_negation() {
  // Without the restriction schema, cls-svf1 reads and writes `Key::Any`: a
  // false negative cycle with any NAF rule.
  let mut rules = crate::builtin_rules(true, true, |n| crate::rule_kept(true, n));
  rules.extend(
    crate::load_n3_rules_from_str(
      "@prefix : <http://e/> .\n@prefix log: <http://www.w3.org/2000/10/swap/log#> .\n\
       { ?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c . } . } => { ?c a :Idle . } .\n",
    )
    .unwrap()
    .0,
  );
  let ttl = "@prefix : <http://e/> . @prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
    :fp a owl:FunctionalProperty .\n\
    _:r owl:someValuesFrom :Dog ; owl:onProperty :owns .";
  assert!(crate::stratify_tbox(&rules, ttl, &crate::RuleProfile::all(true, true)).is_ok());
}

/// Writes `:fp` from a stratum-1 rule.
const NAF_FP: &str =
  "{ ?x :q ?y . ?_scope log:notIncludes { ?x :blocked :yes . } . } => { ?x :fp ?y . } .";

#[test]
fn late_prp_fp_merge_is_refused() {
  let mut r = rl_with(
    &format!(":fp a owl:FunctionalProperty . :a :q :b , :c . {NAF_FP}"),
    |_| true,
  );
  let err = r.materialize().unwrap_err();
  assert!(
    matches!(
      err,
      ReasoningError::Stratify(StratifyError::LateSameAs { .. })
    ),
    "{err}"
  );
}

#[test]
fn stratum0_prp_fp_merge_with_negation_ok() {
  let mut r = rl_with(
    &format!(":fp a owl:FunctionalProperty . :a :fp :b , :c . :a :q :b . {NAF_FP}"),
    |_| true,
  );
  r.materialize().unwrap();
  assert!(has(&r, "b", SAME_AS, iri("c")));
}

/// The rules of the negative cycle materializing `n3` must hit.
fn negative_cycle(n3: &str) -> Vec<String> {
  let mut r = rl_with(n3, |_| true);
  match r.materialize() {
    Err(ReasoningError::Stratify(StratifyError::NegativeCycle(rules))) => rules,
    other => panic!("expected a negative cycle, got {other:?}"),
  }
}

#[test]
fn cls_svf1_negation_cycle_detected() {
  let rules = negative_cycle(
    ":R owl:someValuesFrom :C ; owl:onProperty :p . :v a :C . :x a :Seed .
     { ?x a :Seed . ?_scope log:notIncludes { ?x a :R . } . } => { ?x :p :v . } .",
  );
  assert!(rules.iter().any(|n| n == "cls-svf1"), "{rules:?}");
}

#[test]
fn blank_restriction_cycle_detected() {
  // The restriction is blank: only its subClassOf edge links it to :R.
  let rules = negative_cycle(
    "_:r owl:someValuesFrom :C ; owl:onProperty :p . _:r rdfs:subClassOf :R . :v a :C . :x a :Seed .
     { ?x a :Seed . ?_scope log:notIncludes { ?x a :R . } . } => { ?x :p :v . } .",
  );
  assert!(rules.iter().any(|n| n == "cls-svf1"), "{rules:?}");
}

#[test]
fn explain_names_owl_rl_rule() {
  let mut r = rl(":R owl:hasValue :red ; owl:onProperty :color . :u a :R .");
  let ps = proofs(&mut r, &Triple::new(iri("u"), iri("color"), iri("red")));
  assert!(
    ps.iter().any(|p| matches!(&p.justification, Justification::Rule { name, .. } if name == VALUE_TYPING_RULES[1])),
    "{ps:?}"
  );
}

#[test]
fn explain_closure_dependent_chain() {
  let mut r = rl(":R1 owl:someValuesFrom :Dog ; owl:onProperty :owns . :R2 owl:someValuesFrom :Animal ; owl:onProperty :owns .
                 :Dog rdfs:subClassOf :Mammal . :Mammal rdfs:subClassOf :Animal .");
  let ps = proofs(
    &mut r,
    &Triple::new(iri("R1"), NamedNode::new(SUBCLASS).unwrap(), iri("R2")),
  );
  let mut names = Vec::new();
  ps.iter().for_each(|p| rule_names(p, &mut names));
  assert!(names.iter().any(|n| n == "scm-svf1"), "{ps:?}");
  // The closure premise `Dog ⊑ Animal` is proved by the class-index closure
  // (a seed, not an entailed fact), never left unexplained.
  let dbg = format!("{ps:?}");
  assert!(!dbg.contains("Unexplained"), "{dbg}");
}

// -- owl:equivalentClass through the class index (OWL 2 RL step 2/4) ----------

/// `s p o` in the default graph, `p` a full IRI.
fn quad(s: &str, p: &str, o: &str) -> oxrdf::Quad {
  oxrdf::Quad::new(iri(s), NamedNode::new(p).unwrap(), iri(o), oxrdf::GraphName::DefaultGraph)
}

#[test]
fn untyped_individual_on_equivalence_terminates() {
  // The hierarchy witnesses of `z a C` must not re-expand `z a D` (C ≡ D),
  // or the type check recurses until the stack overflows.
  let r = rl(":C owl:equivalentClass :D . :z :p :q .");
  assert!(!has(&r, "z", RDF_TYPE, iri("C")));
  assert!(!has(&r, "z", RDF_TYPE, iri("D")));
  let r = rl(":A owl:equivalentClass :B . :B owl:equivalentClass :C . :z :p :q .");
  assert!(!has(&r, "z", RDF_TYPE, iri("A")));
  assert!(!has(&r, "z", SUBCLASS, iri("C")));
  let r = rl(":C rdfs:subClassOf :D . :C owl:equivalentClass :D . :z :p :q .");
  assert!(!has(&r, "z", RDF_TYPE, iri("C")));
}

#[test]
fn eqc_types_both_ways() {
  let r = rl(":C owl:equivalentClass :D . :x a :C . :y a :D .");
  assert!(has(&r, "x", RDF_TYPE, iri("D")));
  assert!(has(&r, "y", RDF_TYPE, iri("C")));
}

#[test]
fn eqc_chain() {
  let r = rl(":A owl:equivalentClass :B . :B rdfs:subClassOf :C . :x a :A .");
  assert!(has(&r, "x", RDF_TYPE, iri("B")));
  assert!(has(&r, "x", RDF_TYPE, iri("C")));
  assert!(!has(&r, "y", RDF_TYPE, iri("A")));
  // No scm-eqc1: an equivalence alone materializes no `A rdfs:subClassOf B`.
  assert!(!has(&r, "A", SUBCLASS, iri("B")));
}

#[test]
fn eqc_feeds_rules() {
  let r = rl(":C owl:equivalentClass :D . :x a :C . { ?a a :D } => { ?a :flag :yes } .");
  assert!(has(&r, "x", "flag", iri("yes")));
}

#[test]
fn derived_eqc_takes_effect() {
  let rule = "{ ?c :alias ?d } => { ?c owl:equivalentClass ?d } .";
  let r = rl(&format!(":C :alias :D . :x a :C . {rule}"));
  assert!(has(&r, "x", RDF_TYPE, iri("D")));

  let mut r = rl_with(&format!(":C :alias :D . :x a :C . {rule}"), |_| true);
  r.prepare_indices().unwrap();
  assert!(has(&r, "x", RDF_TYPE, iri("D")));

  // Incremental: the derived equivalence re-materializes.
  let mut r = rl(&format!(":x a :C . {rule}"));
  assert!(!has(&r, "x", RDF_TYPE, iri("D")));
  r.add_quad(quad("C", iri("alias").as_str(), "D")).unwrap();
  assert!(has(&r, "x", RDF_TYPE, iri("D")));
}

#[test]
fn asserted_eqc_incremental() {
  let mut r = rl(":x a :C .");
  r.add_quad(quad("C", crate::owl::EQUIVALENT_CLASS, "D")).unwrap();
  assert!(has(&r, "x", RDF_TYPE, iri("D")));
}

#[test]
fn eqc_blank_object_indexed() {
  // A blank class expression (the N3 loader takes no `[ ]` nor fact lists,
  // so a named blank stands for `[ owl:intersectionOf ( :A :B ) ]`): indexed
  // since OWL RL step 4, so `C ⊑ _:i ⊑ A`.
  let r = rl(":C owl:equivalentClass _:i . _:i rdfs:subClassOf :A . :x a :C .");
  assert!(has(&r, "x", RDF_TYPE, iri("A")));
  let r = rl("_:e owl:equivalentClass :D . :x a :D .");
  assert!(has(&r, "x", RDF_TYPE, iri("D")));
}

/// Whether some closure of `ps` has an `owl:equivalentClass` step justified as `step`.
fn has_eqc_step(ps: &[crate::engine::explain::Proof], step: fn(&Justification) -> bool) -> bool {
  ps.iter().any(|p| {
    matches!(&p.justification, Justification::Closure { steps, .. }
      if steps.iter().any(|q| q.fact.as_ref().is_some_and(|f| f.predicate.as_str() == crate::owl::EQUIVALENT_CLASS)
        && step(&q.justification)))
  })
}

#[test]
fn explain_eqc_step() {
  use crate::{engine::origin::Origin, model::prefix_map::PrefixMap};
  let mut r = rl(":C owl:equivalentClass :D . :x a :C . :y a :D .");
  // `y a C` uses the stored triple backwards (D ⊑ C).
  for (s, o) in [("x", "D"), ("y", "C")] {
    let ps = proofs(&mut r, &Triple::new(iri(s), NamedNode::new(RDF_TYPE).unwrap(), iri(o)));
    assert!(!format!("{ps:?}").contains("Unexplained"), "{ps:?}");
    assert!(has_eqc_step(&ps, |j| matches!(j, Justification::Fact { .. })), "{ps:?}");
    let out = crate::render_proof(&ps[0], &PrefixMap::new(), &Origin::fallback);
    assert!(out.contains("owl:equivalentClass"), "{out}");
  }
  // A rule-derived equivalence: the step is proved by its rule.
  let mut r = rl(":C :alias :D . :x a :C . { ?c :alias ?d } => { ?c owl:equivalentClass ?d } .");
  let ps = proofs(&mut r, &Triple::new(iri("x"), NamedNode::new(RDF_TYPE).unwrap(), iri("D")));
  assert!(has_eqc_step(&ps, |j| matches!(j, Justification::Rule { .. })), "{ps:?}");
}
