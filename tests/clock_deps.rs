//! Clock-dependent rules (`time:currentTime`, directly or through a rule they
//! read): static flag, dataset API with schema / presets, `explain` output.

use oxrdf::{GraphName, NamedNode, Term, Triple};
use retox::model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset};
use retox::{
  CLOCK_TAG, Justification, Origin, PrefixMap, Proof, Rule, RuleKey, clock_dependent,
  load_n3_rules_from_str, rdfs_rules, render_proof,
};

const PFX: &str = "@prefix : <http://ex/> .\n\
  @prefix math: <http://www.w3.org/2000/10/swap/math#> .\n\
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .\n\
  @prefix list: <http://www.w3.org/2000/10/swap/list#> .\n\
  @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
  @prefix time: <http://www.w3.org/2000/10/swap/time#> .\n";
/// Clock rule A: writes `?p a :Adult`.
const A: &str =
  "{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . } => { ?p a :Adult } .\n";
const BIRTH: &str = ":p :birth \"2000-01-01T00:00:00Z\"^^xsd:dateTime .\n";
const CT: &str = "http://www.w3.org/2000/10/swap/time#currentTime";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

fn load(body: &str) -> (Vec<Rule>, Vec<Triple>) {
  load_n3_rules_from_str(&format!("{PFX}{body}")).unwrap()
}
fn rules(body: &str) -> Vec<Rule> {
  load(body).0
}
fn nn(s: &str) -> NamedNode {
  NamedNode::new(format!("http://ex/{s}")).unwrap()
}
fn t(s: &str) -> Term {
  nn(s).into()
}

/// Dataset over the N3 facts and rules, optionally with the RDFS presets.
fn dataset(body: &str, presets: bool) -> ReasoningDataset<InMemoryDataset> {
  let (rs, facts) = load(body);
  let mut data = InMemoryDataset::new();
  data.insert_many(
    facts
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
  );
  let mut ds = ReasoningDataset::new(data).unwrap();
  if presets {
    ds.add_rules(rdfs_rules()).unwrap();
  }
  ds.add_rules(rs).unwrap();
  ds
}

#[test]
fn direct_use_flagged() {
  let r = rules(A);
  assert!(r[0].uses_clock());
  assert!(clock_dependent(&r).names.contains("n3_rule_1"));
}

#[test]
fn transitive_and_chain() {
  let r = rules(&format!(
    "{A}{{ ?x a :Adult }} => {{ ?x a :Voter }} .\n{{ ?x a :Voter }} => {{ ?x :mayVote :yes }} .\n"
  ));
  let d = clock_dependent(&r);
  for n in ["n3_rule_1", "n3_rule_2", "n3_rule_3"] {
    assert!(d.names.contains(n), "{n}");
  }
  assert!(!r[1].uses_clock() && !r[2].uses_clock());
  assert!(d.keys.contains(&RuleKey::Class(t("Adult"))));
  assert!(d.keys.contains(&RuleKey::Class(t("Voter"))));
  assert!(d.keys.contains(&RuleKey::Prop(t("mayVote"))));
  assert!(
    !d.keys
      .contains(&RuleKey::Prop(NamedNode::new(CT).unwrap().into()))
  );
}

#[test]
fn unrelated_unflagged() {
  let r = rules(&format!(
    "{A}{{ ?x :knows ?y }} => {{ ?x :acquainted ?y }} .\n"
  ));
  assert!(!r[1].uses_clock());
  assert!(!clock_dependent(&r).names.contains("n3_rule_2"));
}

#[test]
fn inside_formula_flagged() {
  let r = rules(
    "{ ?s :v ?x . ?_s log:notIncludes { \"\" time:currentTime ?t . ?t math:lessThan ?x } } => { ?s :ok :yes } .\n\
     { ?c a :Customer . ( ?r { ?r :customer ?c . \"\" time:currentTime ?t . } ?_v1 ) log:collectAllIn ?_scope . \
       ?_v1 list:length ?_v2 . ?_v2 math:greaterThan 1 . } => { ?c a :Busy } .\n",
  );
  assert_eq!(r.len(), 2);
  assert!(r[0].uses_clock(), "notIncludes");
  assert!(r[1].uses_clock(), "aggregate");
  let d = clock_dependent(&r);
  assert!(d.names.contains("n3_rule_1") && d.names.contains("n3_rule_2"));
}

#[test]
fn different_class_not_flagged() {
  let r = rules(&format!("{A}{{ ?x a :Child }} => {{ ?x a :Minor }} .\n"));
  assert!(!clock_dependent(&r).names.contains("n3_rule_2"));
}

#[test]
fn cycle_terminates() {
  let r = rules(
    "{ ?x :b ?b . \"\" time:currentTime ?n . ?b math:lessThan ?n } => { ?x :p ?b } .\n\
     { ?x :p ?y . ?y :p ?z } => { ?x :p ?z } .\n\
     { ?x :q ?y . ?y :q ?z } => { ?x :q ?z } .\n",
  );
  let d = clock_dependent(&r);
  assert!(d.names.contains("n3_rule_2"));
  assert!(!d.names.contains("n3_rule_3"));
}

#[test]
fn subclass_via_dataset() {
  let body = format!(
    "{BIRTH}:Adult rdfs:subClassOf :Person .\n{A}{{ ?x a :Person }} => {{ ?x a :Counted }} .\n"
  );
  // Schema-less, hierarchy-less: `:Adult` does not feed a `:Person` reader.
  assert!(!clock_dependent(&rules(&body)).names.contains("n3_rule_2"));
  let mut ds = dataset(&body, false);
  ds.materialize().unwrap();
  assert!(
    ds.clock_dependent_rules()
      .unwrap()
      .names
      .contains("n3_rule_2")
  );
}

#[test]
fn presets_become_dependent() {
  let mut ds = dataset(
    ":eligible rdfs:domain :Citizen .\n:other rdfs:domain :Thing .\n:a :knows :b .\n\
     { ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . } => { ?p :eligible :yes } .\n\
     { ?x :knows ?y } => { ?x :acquainted ?y } .\n",
    true,
  );
  ds.materialize().unwrap();
  let d = ds.clock_dependent_rules().unwrap();
  assert!(d.names.contains("rdfs2-domain"), "{:?}", d.names);
  assert!(d.keys.contains(&RuleKey::Class(t("Citizen"))));
  assert!(!d.keys.contains(&RuleKey::Class(t("Thing"))));
  // No `Key::Any` cascade once a schema is given.
  assert!(!d.names.contains("n3_rule_2"), "{:?}", d.names);
}

#[test]
fn derived_schema_limit() {
  let body = ":eligible :dom :Citizen .\n\
     { ?p :dom ?c } => { ?p rdfs:domain ?c } .\n\
     { ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . } => { ?p :eligible :yes } .\n";
  let mut ds = dataset(body, true);
  ds.materialize().unwrap();
  let d = ds.clock_dependent_rules().unwrap();
  assert!(d.names.contains("rdfs2-domain"), "{:?}", d.names);
  assert!(d.keys.contains(&RuleKey::Class(t("Citizen"))));

  // Documented under-flag, not a goal: `entailed` is what the last
  // `materialize*` stored, and `prepare_indices` stores no derived facts, so
  // the derived `:eligible rdfs:domain :Citizen` is unseen here.
  let mut ds = dataset(body, true);
  ds.prepare_indices().unwrap();
  let d = ds.clock_dependent_rules().unwrap();
  assert!(!d.names.contains("rdfs2-domain"), "{:?}", d.names);
  assert!(!d.keys.contains(&RuleKey::Class(t("Citizen"))));
}

fn rule_named<'p>(p: &'p Proof, name: &str) -> Option<&'p Proof> {
  match &p.justification {
    Justification::Rule { name: n, .. } if n == name => Some(p),
    Justification::Rule { premises, .. } => premises.iter().find_map(|k| rule_named(k, name)),
    _ => None,
  }
}
fn clock_flag(p: &Proof) -> bool {
  matches!(
    p.justification,
    Justification::Rule {
      clock_dependent: true,
      ..
    }
  )
}

#[test]
fn explain_shows_clock() {
  let mut ds = dataset(
    &format!(
      "{BIRTH}:a :knows :b .\n{A}{{ ?x a :Adult }} => {{ ?x a :Voter }} .\n\
       {{ ?x :knows ?y }} => {{ ?x :acquainted ?y }} .\n"
    ),
    false,
  );
  ds.pin_clock(Some(
    "2026-06-15T12:00:00Z"
      .parse::<oxsdatatypes::DateTime>()
      .unwrap(),
  ));
  let px = PrefixMap::new();

  let voter = Triple::new(nn("p"), NamedNode::new(RDF_TYPE).unwrap(), nn("Voter"));
  let p = ds
    .explain(&voter, |it| it.next())
    .unwrap()
    .expect("derived");
  assert!(matches!(&p.justification, Justification::Rule { name, .. } if name == "n3_rule_2"));
  assert!(clock_flag(&p));
  assert!(clock_flag(
    rule_named(&p, "n3_rule_1").expect("premise rule A")
  ));
  assert!(
    serde_json::to_string(&p)
      .unwrap()
      .contains("\"clock_dependent\":true")
  );
  let text = render_proof(&p, &px, &Origin::fallback);
  assert_eq!(
    text.lines().filter(|l| l.ends_with(CLOCK_TAG)).count(),
    2,
    "{text}"
  );

  let acq = Triple::new(nn("a"), nn("acquainted"), nn("b"));
  let p = ds.explain(&acq, |it| it.next()).unwrap().expect("derived");
  assert!(!clock_flag(&p));
  assert!(
    !serde_json::to_string(&p)
      .unwrap()
      .contains("clock_dependent")
  );
  assert!(!render_proof(&p, &px, &Origin::fallback).contains(CLOCK_TAG));
}
