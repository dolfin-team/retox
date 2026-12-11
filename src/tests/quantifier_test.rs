//! End-to-end tests for quantified rules: N3 text through `load_n3_rules_from_str` into a `ReasoningDataset`.

use oxrdf::{GraphName, GraphNameRef, Literal, NamedNode, Quad, Term};

use crate::{
  load_n3_rules_from_str,
  model::{
    dataset::{Dataset, InMemoryDataset},
    reasoning_dataset::{ReasoningDataset, ReasoningError},
  },
  rules::stratify::StratifyError,
};

pub(crate) const EX: &str = "http://example.org/";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

pub(crate) const PREFIXES: &str = "@prefix : <http://example.org/> .
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
  @prefix owl: <http://www.w3.org/2002/07/owl#> .
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .
  @prefix list: <http://www.w3.org/2000/10/swap/list#> .
  @prefix math: <http://www.w3.org/2000/10/swap/math#> .
  @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
";

/// Customers `:alice` (two rentals), `:bob` (none), `:carol` (one).
const RENTALS: &str = "
  :alice a :Customer . :bob a :Customer . :carol a :Customer .
  :r1 :customer :alice . :r2 :customer :alice . :r3 :customer :carol .
";

const IDLE: &str = "{ ?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c . } . } \
                    => { ?c a :Idle . } .";

pub(crate) fn iri(local: &str) -> NamedNode {
  NamedNode::new(format!("{EX}{local}")).unwrap()
}

/// Dataset over the facts in `n3`, with the rules in `n3` loaded.
pub(crate) fn reasoner(n3: &str) -> ReasoningDataset<InMemoryDataset> {
  let (rules, facts) = load_n3_rules_from_str(&format!("{PREFIXES}{n3}")).unwrap();
  let mut dataset = InMemoryDataset::new();
  dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
  let mut reasoner = ReasoningDataset::new(dataset).unwrap();
  reasoner.add_rules(rules).unwrap();
  reasoner
}

/// [`reasoner`] plus the built-in RDFS rules (`rdfs2-domain`, …).
fn reasoner_rdfs(n3: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut reasoner = reasoner(n3);
  reasoner.add_rules(crate::rdfs_rules()).unwrap();
  reasoner
}

pub(crate) fn has<D: Dataset>(r: &ReasoningDataset<D>, s: &str, p: &str, o: impl Into<Term>) -> bool {
  let p = NamedNode::new(p).unwrap_or_else(|_| iri(p));
  r.contains(Quad::new(iri(s), p, o, GraphName::DefaultGraph).as_ref()).unwrap()
}

fn materialized(n3: &str) -> ReasoningDataset<InMemoryDataset> {
  let mut r = reasoner(n3);
  r.materialize().unwrap();
  r
}

/// Instances of `class` among `candidates`, as local names.
fn instances<D: Dataset>(r: &ReasoningDataset<D>, class: &str, candidates: &[&str]) -> Vec<String> {
  candidates
    .iter()
    .filter(|c| {
      let q = Quad::new(
        iri(c),
        NamedNode::new(RDF_TYPE).unwrap(),
        iri(class),
        GraphName::DefaultGraph,
      );
      r.contains(q.as_ref()).unwrap()
    })
    .map(|c| c.to_string())
    .collect()
}

const PEOPLE: &[&str] = &["alice", "bob", "carol"];

#[test]
fn not_includes() {
  let r = materialized(&format!("{RENTALS}{IDLE}"));
  assert_eq!(instances(&r, "Idle", PEOPLE), ["bob"]);
}

#[test]
fn collect_all_in_count_comparisons() {
  let count = |cmp: &str, class: &str| {
    format!(
      "{{ ?c a :Customer . ( ?r {{ ?r :customer ?c . }} ?_v1 ) log:collectAllIn ?_scope . \
       ?_v1 list:length ?_v2 . ?_v2 {cmp} . }} => {{ ?c a :{class} . }} .\n"
    )
  };
  let r = materialized(&format!(
    "{RENTALS}{}{}{}",
    count("math:notLessThan 2", "AtLeast2"),
    count("math:notGreaterThan 1", "AtMost1"),
    count("math:equalTo 1", "Exactly1"),
  ));
  assert_eq!(instances(&r, "AtLeast2", PEOPLE), ["alice"]);
  assert_eq!(instances(&r, "AtMost1", PEOPLE), ["bob", "carol"]);
  assert_eq!(instances(&r, "Exactly1", PEOPLE), ["carol"]);
}

#[test]
fn for_all_in() {
  // alice: both rentals long; carol: her one rental short; bob: vacuously true.
  let r = materialized(&format!(
    "{RENTALS}
     :r1 :distance 12 . :r2 :distance 20 . :r3 :distance 3 .
     {{ ?c a :Customer . ( {{ ?r :customer ?c . }} {{ ?r :distance ?_d . ?_d math:greaterThan 10 . }} ) \
        log:forAllIn ?_scope . }} => {{ ?c a :AllLong . }} ."
  ));
  assert_eq!(instances(&r, "AllLong", PEOPLE), ["alice", "bob"]);
}

#[test]
fn subclass_aware_view() {
  // `?c a :Customer` must see `:dan a :Student` through Student ⊑ Customer.
  let r = materialized(&format!(
    "{RENTALS}
     :Student rdfs:subClassOf :Customer .
     :dan a :Student .
     {IDLE}"
  ));
  assert_eq!(instances(&r, "Idle", &["alice", "bob", "carol", "dan"]), ["bob", "dan"]);
}

#[test]
fn stratum_1_head_feeds_monotonic_rule() {
  let r = materialized(&format!(
    "{RENTALS}{IDLE}
     {{ ?c a :Idle . }} => {{ ?c a :Dormant . }} .
     {{ ?c a :Dormant . }} => {{ ?c :status :asleep . }} ."
  ));
  assert_eq!(instances(&r, "Dormant", PEOPLE), ["bob"]);
  let q = Quad::new(iri("bob"), iri("status"), iri("asleep"), GraphName::DefaultGraph);
  assert!(r.contains(q.as_ref()).unwrap());
}

#[test]
fn two_chained_negations() {
  // Stratum 1: Idle. Stratum 2: customers that are not Idle are Active.
  let r = materialized(&format!(
    "{RENTALS}{IDLE}
     {{ ?c a :Customer . ?_scope log:notIncludes {{ ?c a :Idle . }} . }} => {{ ?c a :Active . }} ."
  ));
  assert_eq!(instances(&r, "Idle", PEOPLE), ["bob"]);
  assert_eq!(instances(&r, "Active", PEOPLE), ["alice", "carol"]);
}

#[test]
fn negative_cycle_is_a_materialize_error() {
  let mut r = reasoner(&format!(
    "{RENTALS}{IDLE}
     {{ ?c a :Idle . ?c :had ?r . }} => {{ ?r :customer ?c . }} ."
  ));
  let err = r.materialize().unwrap_err();
  assert!(
    matches!(err, ReasoningError::Stratify(StratifyError::NegativeCycle(_))),
    "{err}"
  );
}

#[test]
fn schema_head_in_upper_stratum_is_a_materialize_error() {
  let mut r = reasoner(&format!(
    "{RENTALS}
     {{ ?c a :Customer . ?_scope log:notIncludes {{ ?r :customer ?c . }} . }} \
       => {{ ?c rdfs:subClassOf :Idle . }} ."
  ));
  let err = r.materialize().unwrap_err();
  assert!(
    matches!(err, ReasoningError::Stratify(StratifyError::SchemaHead { .. })),
    "{err}"
  );
}

#[test]
fn add_quad_retracts_idle() {
  let mut r = materialized(&format!("{RENTALS}{IDLE}"));
  assert_eq!(instances(&r, "Idle", PEOPLE), ["bob"]);
  r.add_quad(Quad::new(iri("r4"), iri("customer"), iri("bob"), GraphName::DefaultGraph))
    .unwrap();
  assert!(instances(&r, "Idle", PEOPLE).is_empty());
}

/// `add_quad` of facts that only feed positive reads takes the incremental
/// path; whichever path it takes, the result must match a fresh materialize.
#[test]
fn add_quad_matches_fresh_materialize() {
  let rules = format!(
    "{IDLE}
     {{ ?c a :Idle . }} => {{ ?c a :Dormant . }} .
     {{ ?c a :Customer . ?_scope log:notIncludes {{ ?c a :Idle . }} . }} => {{ ?c a :Active . }} ."
  );
  let who = &["alice", "bob", "carol", "dave", "erin"];
  let added = [
    ("dave", RDF_TYPE, "Customer"), // positive read only
    ("r5", "customer", "erin"),     // strict read: re-materialize
    ("erin", RDF_TYPE, "Customer"),
    ("r6", "customer", "dave"), // retracts dave's Idle
  ];
  let mut r = materialized(&format!("{RENTALS}{rules}"));
  let mut facts = RENTALS.to_string();
  for (s, p, o) in added {
    let p = if p == RDF_TYPE { NamedNode::new(p).unwrap() } else { iri(p) };
    r.add_quad(Quad::new(iri(s), p.clone(), iri(o), GraphName::DefaultGraph))
      .unwrap();
    facts.push_str(&format!("<{EX}{s}> <{}> <{EX}{o}> .\n", p.as_str()));
    let fresh = materialized(&format!("{facts}{rules}"));
    for class in ["Idle", "Dormant", "Active"] {
      assert_eq!(instances(&r, class, who), instances(&fresh, class, who), "{class} after {s}");
    }
  }
}

#[test]
fn lazy_mode_matches_materialize() {
  let n3 = format!(
    "{RENTALS}{IDLE}
     {{ ?c a :Idle . }} => {{ ?c a :Dormant . }} ."
  );
  let eager = materialized(&n3);
  let mut lazy = reasoner(&n3);
  lazy.prepare_indices().unwrap();
  for class in ["Idle", "Dormant", "Customer"] {
    assert_eq!(instances(&lazy, class, PEOPLE), instances(&eager, class, PEOPLE), "{class}");
  }
}

#[test]
fn materialize_graph_rejects_quantified_rules() {
  let mut r = reasoner(&format!("{RENTALS}{IDLE}"));
  let err = r.materialize_graph(GraphNameRef::DefaultGraph).unwrap_err();
  assert!(err.to_string().contains("materialize_graph"), "{err}");
}

/// The quantified rules irukame emits in Turtle mode (irukame's
/// `tests/turtle_rule_quantifier.rs`),
/// as emitted (`a:` prefix, `?_scope`/`?_vN` names), with one head per rule.
#[test]
fn irukame_emitted_rules() {
  let r = materialized(&format!(
    "@prefix a: <http://example.org/> .
     {RENTALS}
     :r1 a :Rental . :r2 a :Rental .
     :r1 :distance 12.5 . :r2 :distance 20 . :r3 :distance 3.
     # frequent_rider: at least 2 ?r
     {{ ?c a a:Customer . ( ?r {{ ?r a:customer ?c . }} ?_v1 ) log:collectAllIn ?_scope . \
        ?_v1 list:length ?_v2 . ?_v2 math:notLessThan 2 . }} => {{ ?c a a:FrequentRider . }} .
     # idle: none ?r
     {{ ?c a a:Customer . ?_scope log:notIncludes {{ ?r a:customer ?c . }} . }} => {{ ?c a a:Idle . }} .
     # some_rentals: between 1, 3 ?r [ a Rental ]
     {{ ?c a a:Customer . ( ?r {{ ?r a a:Rental . ?r a:customer ?c . }} ?_v1 ) log:collectAllIn ?_scope . \
        ?_v1 list:length ?_v2 . ?_v2 math:notLessThan 1 . ?_v2 math:notGreaterThan 3 . }} \
        => {{ ?c a a:SomeRentals . }} .
     # all_long: all ?r [ customer ?c ]: ?r distance [ > 10.0 ]
     {{ ?c a a:Customer . ( {{ ?r a:customer ?c . }} {{ ?r a:distance ?_v3 . ?_v3 math:greaterThan 10.0 . }} ) \
        log:forAllIn ?_scope . }} => {{ ?c a a:AllLong . }} .
     # tag_rental (monotonic)
     {{ ?r a a:Rental . }} => {{ ?r a a:Rental . }} ."
  ));
  assert_eq!(instances(&r, "FrequentRider", PEOPLE), ["alice"]);
  assert_eq!(instances(&r, "Idle", PEOPLE), ["bob"]);
  // carol's rental is not typed Rental.
  assert_eq!(instances(&r, "SomeRentals", PEOPLE), ["alice"]);
  assert_eq!(instances(&r, "AllLong", PEOPLE), ["alice", "bob"]);
}


const OWL_SAME_AS: &str = "http://www.w3.org/2002/07/owl#sameAs";
const WOLF_KEY: &str = "{ ?a a :Wolf . ?a :tag ?k . ?b a :Wolf . ?b :tag ?k . ?a log:notEqualTo ?b . } \
                        => { ?a owl:sameAs ?b . } .";

/// An aggregate head whose property has a keyed domain puts `rdfs2-domain`
/// and the key rule in stratum 1. Every merge is already made in stratum 0,
/// so materialize succeeds.
#[test]
fn key_same_as_behind_aggregate_materializes() {
  let mut r = reasoner_rdfs(&format!(
    ":lowest rdfs:domain :Wolf .
     :w1 a :Wolf ; :tag \"A\" . :w2 a :Wolf ; :tag \"A\" . :w3 a :Wolf ; :tag \"B\" .
     :f1 :collar :w1 ; :elev 5 . :f2 :collar :w2 ; :elev 3 . :f3 :collar :w3 ; :elev 7 .
     {{ ?w a :Wolf . ( ?e {{ ?f :collar ?w . ?f :elev ?e . }} ?l ) log:collectAllIn ?_s . ?l math:min ?m . }} \
       => {{ ?w :lowest ?m . }} .
     {WOLF_KEY}"
  ));
  r.materialize().unwrap();
  assert!(has(&r, "w1", OWL_SAME_AS, iri("w2")));
  assert!(!has(&r, "w1", OWL_SAME_AS, iri("w3")));
  let int = |n: i64| Literal::from(n);
  assert!(has(&r, "w3", "lowest", int(7)));
  // Rules do not act on sameAs (mountain-ultra README): the oracle does
  // not expand `?f :collar ?w` through the merge, so each wolf keeps its own min.
  assert!(has(&r, "w1", "lowest", int(5)) && !has(&r, "w1", "lowest", int(3)));
  assert!(has(&r, "w2", "lowest", int(3)) && !has(&r, "w2", "lowest", int(5)));
}

/// `w4` is typed `Wolf` only through `lowest`'s domain, in stratum 1, so the
/// key rule merges it with `w3` late: refused.
#[test]
fn late_key_merge_is_refused() {
  let mut r = reasoner_rdfs(&format!(
    ":lowest rdfs:domain :Wolf .
     :w3 a :Wolf ; :tag \"B\" . :w4 :tag \"B\" .
     :f3 :collar :w3 ; :elev 7 . :f4 :collar :w4 ; :elev 9 .
     {{ ?f0 :collar ?w . ( ?e {{ ?f :collar ?w . ?f :elev ?e . }} ?l ) log:collectAllIn ?_s . ?l math:min ?m . }} \
       => {{ ?w :lowest ?m . }} .
     {WOLF_KEY}"
  ));
  let err = r.materialize().unwrap_err();
  assert!(
    matches!(err, ReasoningError::Stratify(StratifyError::LateSameAs { .. })),
    "{err}"
  );
}
