//! Clock-free materialization + per-request clock overlay (`ClockFree`):
//! base + overlay at T equals a fresh materialize pinned at T.

use std::collections::BTreeSet;

use oxrdf::{GraphName, NamedNode, Quad, Triple};
use retox::model::reasoning_dataset::ReasoningError;
use retox::model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset};
use retox::{
  ClockFree, ClockFreeError, ClockSplit, EngineError, Justification, Proof, Rule, RuleProfile, load_n3_rules_from_str,
  rdfs_rules,
};

const PFX: &str = "@prefix : <http://ex/> .\n\
  @prefix math: <http://www.w3.org/2000/10/swap/math#> .\n\
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .\n\
  @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n\
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
  @prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
  @prefix time: <http://www.w3.org/2000/10/swap/time#> .\n";
/// Clock rule A: writes `?p a :Adult`.
const A: &str = "{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . } => { ?p a :Adult } .\n";
const BIRTH: &str = ":p :birth \"2000-01-01T00:00:00Z\"^^xsd:dateTime .\n";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

/// n3_rule_2 reads A's output; 3 and 4 are clock-free (4 also derives
/// `:Voter`, a fact both ways); 5 is a negation on a tainted key; 6 reads a
/// clock-free derived fact and a tainted one.
const BODY_EXTRA: &str = "\
{ ?x a :Adult } => { ?x a :Voter } .\n\
{ ?x :knows ?y } => { ?x :acquainted ?y } .\n\
{ ?x :knows ?y } => { ?x a :Voter } .\n\
{ ?p :birth ?b . ?_s log:notIncludes { ?p a :Adult } } => { ?p a :Minor } .\n\
{ ?x :acquainted ?y . ?x a :Adult } => { ?x :adultFriend ?y } .\n\
:p1 :birth \"1990-01-01T00:00:00Z\"^^xsd:dateTime . :p2 :birth \"2005-01-01T00:00:00Z\"^^xsd:dateTime .\n\
:p3 :birth \"2020-01-01T00:00:00Z\"^^xsd:dateTime . :p1 :knows :b . :c :knows :d .\n";
/// Before every birth, between them, after every birth.
const TS: [&str; 3] = ["1980-01-01T00:00:00Z", "2010-06-01T00:00:00Z", "2030-01-01T00:00:00Z"];

fn body() -> String {
  format!("{A}{BODY_EXTRA}")
}
fn dt(s: &str) -> oxsdatatypes::DateTime {
  s.parse().unwrap()
}
fn nn(s: &str) -> NamedNode {
  NamedNode::new(format!("http://ex/{s}")).unwrap()
}

/// Rules (RDFS presets first when `presets`) and default-graph facts of `body`.
fn parts(body: &str, presets: bool) -> (Vec<Rule>, Vec<Quad>) {
  let (rs, facts) = load_n3_rules_from_str(&format!("{PFX}{body}")).unwrap();
  let rules = if presets { rdfs_rules().into_iter().chain(rs).collect() } else { rs };
  (rules, facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)).collect())
}

/// Dataset over the N3 facts and rules, optionally with the RDFS presets.
fn dataset(body: &str, presets: bool) -> ReasoningDataset<InMemoryDataset> {
  let (rules, facts) = parts(body, presets);
  let mut ds = ReasoningDataset::new(InMemoryDataset::from_quads(facts)).unwrap();
  ds.add_rules(rules).unwrap();
  ds
}

fn split(body: &str, presets: bool) -> ClockFree<InMemoryDataset> {
  ClockFree::new(dataset(body, presets)).unwrap()
}

fn set<'a>(it: impl IntoIterator<Item = &'a Quad>) -> BTreeSet<String> {
  it.into_iter().map(|q| q.to_string()).collect()
}
fn owned(v: Vec<Quad>) -> BTreeSet<String> {
  set(&v)
}

/// Fresh dataset pinned at `t`, materialized: (inferred, all triples).
fn fresh(b: &str, presets: bool, t: &str) -> (BTreeSet<String>, BTreeSet<String>) {
  let mut ds = dataset(b, presets);
  ds.pin_clock(Some(dt(t)));
  ds.materialize().unwrap();
  (set(ds.inferred_triples()), owned(ds.all_triples()))
}

/// `subj pred obj` among `s` (local names; `type` is `rdf:type`).
fn has(s: &BTreeSet<String>, subj: &str, pred: &str, obj: &str) -> bool {
  let p = if pred == "type" { NamedNode::new(RDF_TYPE).unwrap() } else { nn(pred) };
  s.contains(&Triple::new(nn(subj), p, nn(obj)).in_graph(GraphName::DefaultGraph).to_string())
}

fn assert_matches_fresh(cf: &ClockFree<InMemoryDataset>, b: &str, presets: bool, t: &str) -> BTreeSet<String> {
  let o = cf.at(dt(t)).unwrap();
  let (want, want_all) = fresh(b, presets, t);
  let got = set(o.inferred_triples());
  assert_eq!(got, want, "inferred at T={t}");
  assert_eq!(owned(o.all_triples()), want_all, "all triples at T={t}");
  assert_eq!(o.inferred_triples().len(), got.len(), "base and overlay disjoint at T={t}");
  got
}

const _: fn() = || {
  fn send_sync<T: Send + Sync>() {}
  send_sync::<ClockFree<InMemoryDataset>>();
  send_sync::<ClockSplit>();
};

#[test]
fn overlay_matches_full_materialize() {
  let b = body();
  let cf = split(&b, false);
  let base = set(cf.base().inferred_triples());
  assert!(has(&base, "p1", "type", "Voter"), "clock-free path stays in the base");
  assert!(!has(&base, "p1", "type", "Adult"));
  for t in TS {
    let s = assert_matches_fresh(&cf, &b, false, t);
    assert!(has(&s, "p1", "type", "Voter"));
  }
  let mid = set(cf.at(dt(TS[1])).unwrap().inferred_triples());
  assert!(has(&mid, "p3", "type", "Minor") && !has(&mid, "p2", "type", "Minor"));
  assert!(has(&mid, "p1", "adultFriend", "b"));
  assert!(has(&mid, "p2", "type", "Voter"));
  let late = set(cf.at(dt(TS[2])).unwrap().inferred_triples());
  assert!(!has(&late, "p3", "type", "Minor"));
  let early = set(cf.at(dt(TS[0])).unwrap().inferred_triples());
  assert!(!has(&early, "p1", "type", "Adult") && has(&early, "p1", "type", "Minor"));
}

/// A run setting reaches the layer (`copy_run_settings_to`): a report whose
/// rule reads `:Adult` is derived in the overlay and hidden from SPARQL there.
/// The derived cap is checked by failure in `clock_overlay_cap_exact`.
#[cfg(feature = "sparql")]
#[test]
fn overlay_keeps_hide_reports() {
  let ns = retox::inconsistency::NS;
  let b = format!("{A}{BIRTH}:p :banned :yes .\n{{ ?p a :Adult . ?p :banned :yes }} => {{ ?p <{ns}rule> \"x\" }} .\n");
  let q = format!("SELECT ?s WHERE {{ ?s <{ns}rule> ?o }}");
  for hide in [false, true] {
    let mut ds = dataset(&b, false);
    ds.set_hide_reports(hide);
    let cf = ClockFree::new(ds).unwrap();
    assert!(cf.overlay_rule_names().contains("n3_rule_2"));
    let o = cf.at(dt(TS[2])).unwrap();
    let rows = match o.sparql_query(&q).unwrap() {
      oxigraph::sparql::QueryResults::Solutions(s) => s.count(),
      _ => unreachable!(),
    };
    assert_eq!(rows, usize::from(!hide), "hide_reports={hide}");
  }
}

/// `presets_become_dependent` plus a `:Thing` reader: `rdfs2-domain` is
/// tainted, yet its clock-free firings and their readers hold at every T.
#[test]
fn overlay_matches_with_rdfs_presets() {
  let b = format!(
    "{BIRTH}:eligible rdfs:domain :Citizen .\n:other rdfs:domain :Thing .\n:a :knows :b .\n\
     {{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . }} => {{ ?p :eligible :yes }} .\n\
     {{ ?x :knows ?y }} => {{ ?x :acquainted ?y }} .\n\
     :q :other :z .\n:c :eligible :yes .\n{{ ?x a :Thing }} => {{ ?x :thingy :yes }} .\n"
  );
  let cf = split(&b, true);
  let names = cf.overlay_rule_names();
  assert!(names.contains("rdfs2-domain") && names.contains("n3_rule_3"), "{names:?}");
  assert!(!names.contains("n3_rule_2"), "{names:?}");
  for t in TS {
    let s = assert_matches_fresh(&cf, &b, true, t);
    assert!(has(&s, "c", "type", "Citizen"), "T={t}");
    assert!(has(&s, "q", "thingy", "yes"), "T={t}");
  }
}

/// `rdfs3-range` joins the overlay through a downstream instance only.
#[test]
fn rdfs_downstream_instance_in_overlay() {
  let b = format!(
    "{BIRTH}:thingy rdfs:range :X .\n:knows rdfs:range :Person .\n:a :knows :b .\n\
     {{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . }} => {{ ?p :thingy :t }} .\n\
     {{ ?y a :Person }} => {{ ?y :seen :yes }} .\n"
  );
  let cf = split(&b, true);
  let names = cf.overlay_rule_names();
  assert!(names.contains("rdfs3-range") && names.contains("n3_rule_2"), "{names:?}");
  for t in TS {
    let s = assert_matches_fresh(&cf, &b, true, t);
    assert!(has(&s, "b", "type", "Person") && has(&s, "b", "seen", "yes"), "T={t}");
  }
}

/// O bodies read through `rdfs:subClassOf` (Adult ⊑ Person), `rdfs:subPropertyOf`
/// (hasKid ⊑ hasChild) and two `owl:inverseOf` pairs, so the layer's filtered
/// seeding must keep the facts stated under the sub-class, sub-property or
/// other inverse member. In both pairs the data fact uses the non-reference
/// member (members are sorted: `childOf` / `childOf2` are the references).
/// With presets the base's rdfs9 / rdfs7 already entail `:p a :Person` and
/// `:p :hasChild :c`, seeded anyway: only `presets = false` catches a missing
/// descendant or sub-property.
#[test]
fn overlay_reads_through_hierarchy() {
  let b = format!(
    "{BIRTH}\
     :p a :Adult .\n\
     :Adult rdfs:subClassOf :Person .\n\
     :hasKid rdfs:subPropertyOf :hasChild .\n\
     :p :hasKid :c .\n\
     :parentOf owl:inverseOf :childOf .\n\
     :p :parentOf :e .\n\
     :parentOf2 owl:inverseOf :childOf2 .\n\
     :q :parentOf2 :f .\n\
     :f :birth \"2000-01-01T00:00:00Z\"^^xsd:dateTime .\n\
     :z a :Other . :z :unrelated :y .\n\
     {{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . }} => {{ ?p :grown :yes }} .\n\
     {{ ?x a :Person . ?x :grown :yes }} => {{ ?x :adultPerson :yes }} .\n\
     {{ ?x :hasChild ?y . ?x :grown :yes }} => {{ ?x :parentAdult ?y }} .\n\
     {{ ?x :parentOf ?y . ?x :grown :yes }} => {{ ?x :invParent ?y }} .\n\
     {{ ?x :childOf2 ?y . ?x :grown :yes }} => {{ ?x :invParent2 ?y }} .\n"
  );
  let readers =
    [("p", "adultPerson", "yes"), ("p", "parentAdult", "c"), ("p", "invParent", "e"), ("f", "invParent2", "q")];
  for presets in [false, true] {
    let cf = split(&b, presets);
    let names = cf.overlay_rule_names();
    assert!((1..=5).all(|i| names.contains(&format!("n3_rule_{i}"))), "clock rule + four readers: {names:?}");
    for t in TS {
      assert_matches_fresh(&cf, &b, presets, t);
    }
    for t in [TS[1], TS[2]] {
      let s = set(cf.at(dt(t)).unwrap().inferred_triples());
      for (subj, pred, obj) in readers {
        assert!(has(&s, subj, pred, obj), "{subj} {pred} {obj}, presets={presets}, t={t}");
      }
    }
    let early = set(cf.at(dt(TS[0])).unwrap().inferred_triples());
    for (subj, pred, obj) in readers {
      assert!(!has(&early, subj, pred, obj), "{subj} {pred} {obj} must not hold before every birth");
    }
  }
}

#[test]
fn base_built_once_and_clock_free_only() {
  let b = body();
  let cf = split(&b, false);
  let before = set(cf.base().inferred_triples());
  let base_fired = cf.base().stats().rules_fired;
  let base_names: BTreeSet<String> = cf.base().rules().map(|r| r.name.clone()).collect();
  assert!(cf.overlay_rule_names().is_disjoint(&base_names));
  assert!(cf.overlay_rule_names().is_superset(&cf.clock_deps().names));
  let mut fired = Vec::new();
  for t in TS.iter().chain(&TS) {
    let o = cf.at(dt(t)).unwrap();
    let names: BTreeSet<String> = o.rule_names().into_iter().map(String::from).collect();
    assert_eq!(&names, cf.overlay_rule_names(), "no base rule runs in a layer");
    fired.push(o.stats().unwrap().rules_fired);
  }
  assert_eq!(fired[..3], fired[3..], "same T, same overlay work: {fired:?}");

  // Control: the same dataset without the overlay rules, materialized once.
  let (rules, facts) = parts(&b, false);
  let mut control = ReasoningDataset::new(InMemoryDataset::from_quads(facts)).unwrap();
  control.add_rules(rules.into_iter().filter(|r| !cf.overlay_rule_names().contains(&r.name))).unwrap();
  control.materialize().unwrap();
  assert_eq!(cf.base().stats().rules_fired, control.stats().rules_fired);
  assert_eq!(set(control.inferred_triples()), before);

  assert_eq!(cf.base().stats().rules_fired, base_fired, "base not re-run by overlays");
  assert_eq!(set(cf.base().inferred_triples()), before, "base unchanged by overlays");
}

#[test]
fn overlays_do_not_leak() {
  let b = body();
  let cf = split(&b, false);
  let (o1, o3) = (cf.at(dt(TS[0])).unwrap(), cf.at(dt(TS[2])).unwrap());
  assert_eq!(set(o1.inferred_triples()), fresh(&b, false, TS[0]).0);
  assert_eq!(set(o3.inferred_triples()), fresh(&b, false, TS[2]).0);
  drop((o1, o3));
  std::thread::scope(|s| {
    for t in [TS[0], TS[2], TS[1]] {
      let (cf, b) = (&cf, &b);
      s.spawn(move || assert_eq!(set(cf.at(dt(t)).unwrap().inferred_triples()), fresh(b, false, t).0, "T={t}"));
    }
  });
}

#[test]
fn no_clock_rules_share_base() {
  let b = "{ ?x :knows ?y } => { ?x :acquainted ?y } .\n:a :knows :b .\n";
  let cf = split(b, false);
  assert!(cf.overlay_rule_names().is_empty());
  let o = cf.at(dt(TS[1])).unwrap();
  assert!(o.stats().is_none(), "no layer built");
  assert_eq!(set(o.inferred_triples()), fresh(b, false, TS[1]).0);
}

#[test]
fn unsplittable_returns_dataset() {
  for head in ["?p rdfs:subClassOf :Old", "?p owl:equivalentProperty :q", "?p ?b :x"] {
    let b =
      format!("{{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . }} => {{ {head} }} .\n{BIRTH}");
    match ClockFree::new(dataset(&b, false)) {
      Err(ClockFreeError::Unsplittable { mut dataset, reason }) => {
        assert!(dataset.is_materialized(), "{reason}");
        dataset.materialize().unwrap();
      }
      other => panic!("expected Unsplittable for {head}: {:?}", other.err()),
    }
  }
}

fn rule_named<'p>(p: &'p Proof, name: &str) -> Option<&'p Proof> {
  match &p.justification {
    Justification::Rule { name: n, .. } if n == name => Some(p),
    Justification::Rule { premises, .. } => premises.iter().find_map(|k| rule_named(k, name)),
    _ => None,
  }
}
fn clock_flag(p: &Proof) -> bool {
  matches!(p.justification, Justification::Rule { clock_dependent: true, .. })
}

#[test]
fn overlay_explain_keeps_flags() {
  let cf = split(&body(), false);
  let before = set(cf.base().inferred_triples());
  let o = cf.at(dt(TS[1])).unwrap();
  let rdf_type = NamedNode::new(RDF_TYPE).unwrap();

  let voter = Triple::new(nn("p2"), rdf_type.clone(), nn("Voter"));
  let p = o.explain(&voter, |it| it.next()).unwrap().expect("p2 voter derived");
  assert!(clock_flag(&p), "{p:?}");
  assert!(clock_flag(rule_named(&p, "n3_rule_1").expect("premise rule A")));

  let voter1 = Triple::new(nn("p1"), rdf_type, nn("Voter"));
  assert!(o.explain(&voter1, |it| it.next()).unwrap().is_some());

  let friend = Triple::new(nn("p1"), nn("adultFriend"), nn("b"));
  let p = o.explain(&friend, |it| it.next()).unwrap().expect("adultFriend derived");
  assert!(clock_flag(&p));
  assert!(rule_named(&p, "n3_rule_3").is_some(), "base-entailed premise rebuilt by its rule: {p:?}");

  let acq = Triple::new(nn("c"), nn("acquainted"), nn("d"));
  let p = o.explain(&acq, |it| it.next()).unwrap().expect("acquainted derived");
  assert!(!clock_flag(&p));

  assert_eq!(set(cf.base().inferred_triples()), before);
}

/// Cost of the split on a class tree (`big_ontology()` is a splash-web
/// fixture, not reachable from retox): full pinned materialize vs
/// `ClockFree::new` vs `at(T)`, with the full body, then without the
/// `notIncludes` rule (a stratum rule in O whose solving dominates both runs).
/// Run with `--ignored --nocapture`; figures in `clock_overlay.rs`'s module doc.
#[cfg(feature = "sparql")]
#[test]
#[ignore]
fn at_cost_big_ontology() {
  const NEGATION: &str = "{ ?p :birth ?b . ?_s log:notIncludes { ?p a :Adult } } => { ?p a :Minor } .\n";
  assert!(body().contains(NEGATION));
  at_cost("with negation", body());
  at_cost("without negation", body().replace(NEGATION, ""));
}

#[cfg(feature = "sparql")]
fn at_cost(label: &str, mut b: String) {
  use retox::model::oxigraph_dataset::OxigraphDataset;
  use std::time::Instant;
  const CLASSES: usize = 1500;
  const PERSONS: usize = 4000;
  for c in 1..CLASSES {
    b.push_str(&format!(":C{c} rdfs:subClassOf :C{} .\n", c / 2));
  }
  b.push_str(":birth rdfs:domain :C0 .\n:knows rdfs:range :C1 .\n");
  for i in 0..PERSONS {
    let year = 1950 + i % 80;
    b.push_str(&format!(
      ":x{i} a :C{} ; :birth \"{year}-01-01T00:00:00Z\"^^xsd:dateTime ; :knows :x{} .\n",
      i % CLASSES,
      (i * 7) % PERSONS
    ));
  }
  let ox = |pin: bool| {
    let (rules, facts) = parts(&b, true);
    let data = OxigraphDataset::new_in_memory().unwrap();
    data.store().extend(facts).unwrap();
    let mut ds = ReasoningDataset::new(data).unwrap();
    ds.add_rules(rules).unwrap();
    if pin {
      ds.pin_clock(Some(dt(TS[1])));
    }
    ds
  };
  let t = TS[1];
  let start = Instant::now();
  let mut fresh_ds = ox(true);
  fresh_ds.materialize().unwrap();
  let full_t = start.elapsed();
  let full = set(fresh_ds.inferred_triples());
  let start = Instant::now();
  let cf = ClockFree::new(ox(false)).unwrap();
  let new_t = start.elapsed();
  let mut ats = Vec::new();
  for _ in 0..3 {
    let start = Instant::now();
    let o = cf.at(dt(t)).unwrap();
    ats.push(start.elapsed());
    assert_eq!(set(o.inferred_triples()), full);
  }
  ats.sort();
  println!(
    "MEASURE {label}: quads={} inferred={} overlay_rules={} full={full_t:?} new={new_t:?} at_median={:?} ratio_at_full={:.2}",
    cf.base().all_triples().len(),
    full.len(),
    cf.overlay_rule_names().len(),
    ats[1],
    ats[1].as_secs_f64() / full_t.as_secs_f64()
  );
}

// -- ClockSplit ---------------------------------------------------------------

/// Clock rule writing `?p :dom2 :v` once `:birth` is past.
const DOM2: &str = "{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . } => { ?p :dom2 :v } .\n";

/// [`dataset`] over an in-memory Oxigraph store (named graphs writable).
#[cfg(feature = "sparql")]
fn ox_dataset(body: &str, presets: bool) -> ReasoningDataset<retox::model::oxigraph_dataset::OxigraphDataset> {
  let (rules, facts) = parts(body, presets);
  let data = retox::model::oxigraph_dataset::OxigraphDataset::new_in_memory().unwrap();
  data.store().extend(facts).unwrap();
  let mut ds = ReasoningDataset::new(data).unwrap();
  ds.add_rules(rules).unwrap();
  ds
}

/// Sorted rows (bindings sorted per row) of a SELECT.
#[cfg(feature = "sparql")]
fn rows(r: oxigraph::sparql::QueryResults<'_>) -> Vec<String> {
  let oxigraph::sparql::QueryResults::Solutions(s) = r else { panic!("not a SELECT") };
  let mut out: Vec<String> = s
    .map(|sol| {
      let mut v: Vec<String> = sol.unwrap().iter().map(|(k, t)| format!("{k}={t}")).collect();
      v.sort();
      v.join(" ")
    })
    .collect();
  out.sort();
  out
}

#[test]
fn clock_split_at_equals_clockfree_at() {
  let b = body();
  let cf = split(&b, false);
  let want: Vec<_> = TS
    .iter()
    .map(|t| {
      let o = cf.at(dt(t)).unwrap();
      (set(o.inferred_triples()), owned(o.all_triples()))
    })
    .collect();
  let (base, sp) = cf.into_parts();
  assert!(!sp.is_empty());
  assert_eq!(sp.clone().overlay_rule_names(), sp.overlay_rule_names());
  for (t, (inf, all)) in TS.iter().zip(want) {
    let o = sp.at(&base, dt(t), None).unwrap();
    assert_eq!(set(o.inferred_triples()), inf, "T={t}");
    assert_eq!(owned(o.all_triples()), all, "T={t}");
  }
}

/// A dataset already `Current` goes through the fixpoint all the same.
#[test]
fn clock_new_on_materialized_dataset() {
  let b = body();
  let mut ds = dataset(&b, false);
  ds.materialize().unwrap();
  let cf = ClockFree::new(ds).unwrap();
  assert!(cf.base().entailed_count() > 0);
  for t in TS {
    assert_matches_fresh(&cf, &b, false, t);
  }
  let free = "{ ?x :knows ?y } => { ?x :acquainted ?y } .\n:a :knows :b .\n";
  let mut ds = dataset(free, false);
  ds.materialize().unwrap();
  let cf = ClockFree::new(ds).unwrap();
  assert!(cf.split().is_empty());
  assert!(has(&set(cf.base().inferred_triples()), "a", "acquainted", "b"));
}

/// A fact asserted with `add_quad` (minted asserted graph) is a premise of
/// both base and layer, as in a full materialize.
#[test]
fn clock_split_seeds_add_quad_facts() {
  let b = format!(
    "{A}{BIRTH}{{ ?x :knows ?y }} => {{ ?x :acquainted ?y }} .\n\
     {{ ?x :acquainted ?y . ?x a :Adult }} => {{ ?x :adultFriend ?y }} .\n"
  );
  let fact = Triple::new(nn("p"), nn("knows"), nn("z")).in_graph(GraphName::DefaultGraph);
  let build = || {
    let mut ds = dataset(&b, false);
    ds.add_quad(fact.clone()).unwrap();
    ds
  };
  let cf = ClockFree::new(build()).unwrap();
  for t in TS {
    let o = cf.at(dt(t)).unwrap();
    let mut full = build();
    full.pin_clock(Some(dt(t)));
    full.materialize().unwrap();
    assert_eq!(set(o.inferred_triples()), set(full.inferred_triples()), "T={t}");
    assert_eq!(owned(o.all_triples()), owned(full.all_triples()), "T={t}");
  }
  assert!(has(&set(cf.at(dt(TS[2])).unwrap().inferred_triples()), "p", "adultFriend", "z"));
}

/// Stored leaves of a proof: `fact @ graph`.
fn leaves(p: &Proof, out: &mut BTreeSet<String>) {
  match &p.justification {
    Justification::Fact { graph } => {
      out.insert(format!("{} @ {graph}", p.fact.as_ref().unwrap()));
    }
    Justification::Rule { premises, .. } => premises.iter().for_each(|k| leaves(k, out)),
    Justification::Closure { witness, .. } => witness.iter().for_each(|k| leaves(k, out)),
    _ => {}
  }
}

/// An `owl:inverseOf` witness stored only in a minted asserted graph is a
/// proof leaf through the overlay as through a full materialize.
#[test]
fn clock_overlay_explain_named_witness() {
  let b = format!(
    "{A}{BIRTH}:knows owl:inverseOf :knownBy .\n\
     {{ ?x :knownBy ?y . ?x a :Adult }} => {{ ?x :adultFriend ?y }} .\n"
  );
  let fact = Triple::new(nn("z"), nn("knows"), nn("p")).in_graph(GraphName::DefaultGraph);
  let build = || {
    let mut ds = dataset(&b, false);
    ds.add_quad(fact.clone()).unwrap();
    ds
  };
  let friend = Triple::new(nn("p"), nn("adultFriend"), nn("z"));
  let cf = ClockFree::new(build()).unwrap();
  let o = cf.at(dt(TS[2])).unwrap();
  let mut got = BTreeSet::new();
  leaves(&o.explain(&friend, |it| it.next()).unwrap().expect("derived through the overlay"), &mut got);
  let mut full = build();
  full.pin_clock(Some(dt(TS[2])));
  full.materialize().unwrap();
  let mut want = BTreeSet::new();
  leaves(&full.explain(&friend, |it| it.next()).unwrap().expect("derived"), &mut want);
  assert_eq!(got, want);
  assert!(got.iter().any(|l| l.contains("knows") && l.contains("asserted")), "{got:?}");
}

/// Named copies + mirror graph written as splash-reasoning does (after
/// materialize): SPARQL over the overlay equals SPARQL over a full store with
/// the same layout, and the layer is not seeded from either graph.
#[cfg(feature = "sparql")]
#[test]
fn clock_overlay_mirror_graph() {
  use oxrdf::QuadRef;
  use retox::model::dataset::Dataset;
  let b = format!("{}:adultFriend owl:inverseOf :friendOfAdult .\n", body());
  let (_, stated) = parts(&b, false);
  let (g1, inferred_g) = (nn("g1"), nn("inferred"));
  let layout = |store: &oxigraph::store::Store, inferred: Vec<&Quad>| {
    for q in &stated {
      store.insert(&Triple::from(q.clone()).in_graph(g1.clone())).unwrap();
    }
    for q in inferred {
      store.insert(&Triple::from(q.clone()).in_graph(inferred_g.clone())).unwrap();
    }
  };
  let (base, sp) = ClockFree::new(ox_dataset(&b, false)).unwrap().into_parts();
  let (fired0, inf0) = {
    let o = sp.at(&base, dt(TS[1]), None).unwrap();
    let st = o.stats().unwrap();
    ((st.triples_processed, st.rules_fired), set(o.inferred_triples()))
  };
  layout(base.base().store(), base.inferred_triples());
  let o = sp.at(&base, dt(TS[1]), Some(inferred_g.clone())).unwrap();

  let mut full = ox_dataset(&b, false);
  full.pin_clock(Some(dt(TS[1])));
  full.materialize().unwrap();
  layout(full.base().store(), full.inferred_triples());

  for q in [
    "SELECT ?s ?p ?o { ?s ?p ?o }",
    "SELECT ?g ?s ?p ?o { GRAPH ?g { ?s ?p ?o } }",
    "SELECT ?s ?p ?o { GRAPH <http://ex/inferred> { ?s ?p ?o } }",
    "SELECT ?s ?p ?o { GRAPH <http://ex/g1> { ?s ?p ?o } }",
  ] {
    let got = rows(o.sparql_query(q).unwrap());
    assert_eq!(got, rows(full.sparql_query(q).unwrap()), "{q}");
    assert!(!got.is_empty(), "{q}");
  }
  let in_mirror =
    rows(o.sparql_query("SELECT ?s ?o { GRAPH <http://ex/inferred> { ?s <http://ex/friendOfAdult> ?o } }").unwrap());
  assert!(!in_mirror.is_empty(), "layer-inferred, inverse form, in the mirror");
  let adult = Triple::new(nn("p1"), NamedNode::new(RDF_TYPE).unwrap(), nn("Adult")).in_graph(inferred_g.clone());
  assert!(o.contains(QuadRef::from(&adult)).unwrap());
  assert!(!o.contains(QuadRef::from(&Triple::from(adult.clone()).in_graph(g1.clone()))).unwrap());

  // Not seeded from the named copies nor the mirror.
  let st = o.stats().unwrap();
  assert_eq!((st.triples_processed, st.rules_fired), fired0);
  assert_eq!(set(o.inferred_triples()), inf0);
  assert_eq!(o.inferred_triples().len(), inf0.len());
}

#[test]
fn clock_overlay_inconsistencies() {
  let b = format!("{A}{BIRTH}:Adult owl:disjointWith :Minor .\n:p a :Minor .\n");
  let build = || {
    let mut ds = dataset(&b, false);
    ds.add_builtin_profile(&RuleProfile { rdfs: false, owl: true, keep: &|n: &str| n == "cax-dw" }).unwrap();
    ds
  };
  let cax = |v: &[retox::Inconsistency]| v.iter().any(|i| i.rule == "cax-dw");
  let cf = ClockFree::new(build()).expect("splittable");
  assert!(!cax(&cf.base().inconsistencies()), "the clock-derived type triggers it");
  for t in TS {
    let mut full = build();
    full.pin_clock(Some(dt(t)));
    full.materialize().unwrap();
    let (got, want) = (cf.at(dt(t)).unwrap().inconsistencies(), full.inconsistencies());
    assert_eq!(got, want, "T={t}");
    assert_eq!(format!("{got:?}"), format!("{want:?}"), "T={t}");
  }
  assert!(cax(&cf.at(dt(TS[2])).unwrap().inconsistencies()));
  assert!(!cax(&cf.at(dt(TS[0])).unwrap().inconsistencies()));
}

/// A-box edits on the split-off base (store first, then maintain): the overlay
/// equals a fresh materialize of the edited data.
#[cfg(feature = "sparql")]
#[test]
fn clock_split_after_abox_delta() {
  use retox::model::reasoning_dataset::Maintained;
  let (mut base, sp) = ClockFree::new(ox_dataset(&body(), false)).unwrap().into_parts();
  let birth = "\"1995-01-01T00:00:00Z\"^^<http://www.w3.org/2001/XMLSchema#dateTime>";
  let added = Triple::new(
    nn("p4"),
    nn("birth"),
    oxrdf::Literal::new_typed_literal("1995-01-01T00:00:00Z", oxrdf::vocab::xsd::DATE_TIME),
  );
  base.base().store().insert(&added.clone().in_graph(GraphName::DefaultGraph)).unwrap();
  assert_eq!(base.assert_base_triple(&added).unwrap(), Maintained::Incremental);
  let removed = Triple::new(nn("p1"), nn("knows"), nn("b"));
  base.base().store().remove(&removed.clone().in_graph(GraphName::DefaultGraph)).unwrap();
  assert_eq!(base.retract_base_triple(&removed).unwrap(), Maintained::Incremental);

  let edited = format!("{}:p4 :birth {birth} .\n", body().replace(" :p1 :knows :b .", ""));
  for t in TS {
    let o = sp.at(&base, dt(t), None).unwrap();
    let (want, want_all) = fresh(&edited, false, t);
    assert_eq!(set(o.inferred_triples()), want, "T={t}");
    assert_eq!(owned(o.all_triples()), want_all, "T={t}");
  }
  let mid = set(sp.at(&base, dt(TS[1]), None).unwrap().inferred_triples());
  assert!(has(&mid, "p4", "type", "Adult") && !has(&mid, "p1", "adultFriend", "b"));
}

#[test]
fn clock_overlay_cap_exact() {
  let cf = split(&body(), false);
  let b = cf.base().entailed_count();
  let l = cf.at(dt(TS[2])).unwrap().entailed_count() - b;
  assert!(b > 0 && l > 0);
  let capped = |cap: usize| {
    let mut ds = dataset(&body(), false);
    ds.set_max_derived(cap);
    ds
  };
  let too_many = |e: ReasoningError<std::convert::Infallible>, cap: usize| {
    assert!(matches!(e, ReasoningError::Engine(EngineError::TooManyFacts { limit }) if limit == cap), "{e:?}");
  };
  let cap = b + l - 1;
  let cf = ClockFree::new(capped(cap)).expect("the base fits");
  match cf.at(dt(TS[2])) {
    Err(e) => too_many(e, cap),
    Ok(_) => panic!("base + layer pass the cap"),
  }
  let mut full = capped(cap);
  full.pin_clock(Some(dt(TS[2])));
  too_many(full.materialize().unwrap_err(), cap);

  let cap = b + l;
  assert!(ClockFree::new(capped(cap)).unwrap().at(dt(TS[2])).is_ok());
  let mut full = capped(cap);
  full.pin_clock(Some(dt(TS[2])));
  full.materialize().unwrap();
}

#[test]
fn clock_unsplittable_returns_dataset() {
  for head in ["?p rdfs:subClassOf :Old", "?p owl:equivalentProperty :q", "?p ?b :x"] {
    let b =
      format!("{{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . }} => {{ {head} }} .\n{BIRTH}");
    let mut ds = dataset(&b, false);
    ds.pin_clock(Some(dt(TS[2])));
    let n = ds.rule_count();
    match ClockFree::new(ds) {
      Err(ClockFreeError::Unsplittable { dataset, reason }) => {
        assert!(dataset.is_materialized(), "{reason}");
        assert_eq!(dataset.rule_count(), n, "rules restored: {reason}");
        assert_eq!(set(dataset.inferred_triples()), fresh(&b, false, TS[2]).0, "full rules at the pin: {reason}");
      }
      other => panic!("expected Unsplittable for {head}: {:?}", other.err()),
    }
  }
  let free = "{ ?x :knows ?y } => { ?x :acquainted ?y } .\n:a :knows :b .\n";
  let cf = split(free, false);
  assert!(cf.split().is_empty() && cf.base().is_materialized());
  let mut control = dataset(free, false);
  control.materialize().unwrap();
  assert_eq!(cf.base().stats().rules_fired, control.stats().rules_fired);
}

#[test]
fn clock_taint_is_now_independent() {
  // `:dom2 rdfs:domain :X` is derived clock-free, so `rdfs2-domain` reads
  // `:dom2`, a clock output, only once the base is materialized: the taint
  // grows at the second analysis step.
  let b = format!("{BIRTH}{DOM2}{{ ?x :hasDom ?c }} => {{ ?x rdfs:domain ?c }} .\n:dom2 :hasDom :X .\n");
  let mut seen = Vec::new();
  for pin in [Some(TS[0]), Some(TS[2]), None] {
    let mut ds = dataset(&b, true);
    ds.pin_clock(pin.map(dt));
    let cf = ClockFree::new(ds).unwrap();
    assert!(cf.overlay_rule_names().contains("rdfs2-domain"), "{:?}", cf.overlay_rule_names());
    seen.push((cf.overlay_rule_names().clone(), cf.clock_deps().names.clone(), set(cf.base().inferred_triples())));
    for t in TS {
      let s = assert_matches_fresh(&cf, &b, true, t);
      assert_eq!(has(&s, "p", "type", "X"), t != TS[0], "T={t}");
    }
  }
  assert!(seen.windows(2).all(|w| w[0] == w[1]), "split independent of the clock");

  // A clock rule deriving a schema fact: refused at every clock, same reason.
  let b = format!(
    "{BIRTH}{{ ?p :birth ?b . \"\" time:currentTime ?now . ?b math:lessThan ?now . }} => {{ ?p rdfs:domain :Adult }} .\n"
  );
  let reasons: Vec<String> = [TS[0], TS[2]]
    .into_iter()
    .map(|t| {
      let mut ds = dataset(&b, true);
      ds.pin_clock(Some(dt(t)));
      match ClockFree::new(ds) {
        Err(ClockFreeError::Unsplittable { reason, .. }) => reason,
        other => panic!("expected Unsplittable at {t}: {:?}", other.err()),
      }
    })
    .collect();
  assert_eq!(reasons[0], reasons[1]);
}
