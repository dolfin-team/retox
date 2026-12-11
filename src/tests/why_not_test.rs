//! why_not: lazily expandable failure trees. `reasoner`, `PREFIXES`, `iri`,
//! `RENTALS`, `IDLE` as in quantifier_test.rs.

use oxrdf::{GraphName, Literal, NamedNode, Term, Triple};

use crate::engine::explain::Justification;
use crate::engine::explain::why_not::{DEFAULT_EXAMPLES, nodes_built, types::*};
use crate::engine::origin::Origin;
use crate::load_n3_rules_from_str;
use crate::model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset};

const EX: &str = "http://example.org/";
const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

const PREFIXES: &str = "@prefix : <http://example.org/> .
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .
  @prefix list: <http://www.w3.org/2000/10/swap/list#> .
  @prefix math: <http://www.w3.org/2000/10/swap/math#> .
";

/// Customers `:alice` (two rentals), `:bob` (none), `:carol` (one).
const RENTALS: &str = "
  :alice a :Customer . :bob a :Customer . :carol a :Customer .
  :r1 :customer :alice . :r2 :customer :alice . :r3 :customer :carol .
";

const IDLE: &str = "{ ?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c . } . } \
                    => { ?c a :Idle . } .";

type R = ReasoningDataset<InMemoryDataset>;

fn iri(local: &str) -> NamedNode {
  NamedNode::new(format!("{EX}{local}")).unwrap()
}

/// Facts and rules of `n3`, indices prepared (`Current` with quantified rules).
fn prepared(n3: &str) -> R {
  let (rules, facts) = load_n3_rules_from_str(&format!("{PREFIXES}{n3}")).unwrap();
  let mut dataset = InMemoryDataset::new();
  dataset.insert_many(
    facts
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
  );
  let mut r = ReasoningDataset::new(dataset).unwrap();
  r.add_rules(rules).unwrap();
  r.prepare_indices().unwrap();
  r
}

fn tr(s: &str, p: &str, o: &str) -> Triple {
  Triple::new(iri(s), iri(p), iri(o))
}

fn typed(s: &str, class: &str) -> Triple {
  Triple::new(iri(s), NamedNode::new(RDF_TYPE).unwrap(), iri(class))
}

fn root(r: &R, t: &Triple) -> FailNode {
  match r.why_not(t).unwrap() {
    WhyNot::NotDerivable(n) => n,
    w => panic!("{w:?}"),
  }
}

fn kid(r: &R, t: &Triple, path: &[Step]) -> FailNode {
  r.why_not_expand(
    &WhyNotQuery::Triple(t.clone()),
    path,
    &WhyNotOptions::default(),
  )
  .unwrap()
}

/// The path to the first node (depth first, through `why_not_expand`) where `pred` holds.
fn find_path(r: &R, t: &Triple, pred: impl Fn(&FailKind) -> bool) -> Vec<Step> {
  fn go(
    r: &R,
    t: &Triple,
    path: Vec<Step>,
    pred: &dyn Fn(&FailKind) -> bool,
    depth: usize,
  ) -> Option<Vec<Step>> {
    let n = kid(r, t, &path);
    if pred(&n.kind) {
      return Some(path);
    }
    if depth == 0 {
      return None;
    }
    for (i, c) in n.children.iter().enumerate() {
      if !c.expandable {
        continue;
      }
      let mut p = path.clone();
      p.push(Step::Child(i));
      if let Some(f) = go(r, t, p, pred, depth - 1) {
        return Some(f);
      }
    }
    None
  }
  go(r, t, vec![], &pred, 8).expect("node not found")
}

fn find(r: &R, t: &Triple, pred: impl Fn(&FailKind) -> bool) -> FailNode {
  kid(r, t, &find_path(r, t, pred))
}

#[test]
fn why_not_builtin_false() {
  let r = prepared("{ ?p :age ?a . ?a math:greaterThan 18 } => { ?p a :Adult } . :tom :age 15 .");
  let t = typed("tom", "Adult");
  assert!(matches!(
    find(&r, &t, |k| matches!(k, FailKind::RuleFailed { .. })).kind,
    FailKind::RuleFailed { .. }
  ));
  let n = find(&r, &t, |k| matches!(k, FailKind::BuiltinFalse { .. }));
  let FailKind::BuiltinFalse {
    args, output, text, ..
  } = n.kind
  else {
    unreachable!()
  };
  assert!(args.iter().any(|a| a.contains("15")));
  assert!(output.contains("18"));
  assert_eq!(text, "15 > 18");
}

/// Why-not replays the `xsd:duration` sum through `compute_builtin_value`, as
/// forward chaining does: the failing `lessThan` sees `2000-01-01 + P18Y`.
#[test]
fn why_not_duration_sum_replayed() {
  let r = prepared(
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
     { ?p :birth ?b . ( ?b \"P18Y\"^^xsd:duration ) math:sum ?d . ?d math:lessThan \"2010-01-01\"^^xsd:date }
     => { ?p a :Adult } . :tom :birth \"2000-01-01\"^^xsd:date .",
  );
  let t = typed("tom", "Adult");
  let n = find(&r, &t, |k| matches!(k, FailKind::BuiltinFalse { .. }));
  let FailKind::BuiltinFalse { args, output, text, .. } = n.kind else { unreachable!() };
  assert!(args.iter().any(|a| a.contains("2018-01-01")), "args: {args:?}");
  // The lessThan node, not some other BuiltinFalse.
  assert!(output.contains("2010-01-01") && text.contains('<'), "text: {text}");
}

#[test]
fn why_not_no_fact_no_rule_near_misses() {
  let r = prepared(":alice :hasAge 15 . :alice :knows :bob .");
  // Typo'd predicate: same subject and object.
  let t = Triple::new(iri("alice"), iri("hasage"), Literal::from(15));
  let FailKind::NoFact { near_misses, .. } =
    find(&r, &t, |k| matches!(k, FailKind::NoFact { .. })).kind
  else {
    unreachable!()
  };
  let m = near_misses
    .iter()
    .find(|m| m.matched == [true, false, true])
    .expect("s+o near miss");
  assert!(m.triple.contains("hasAge"));
  assert_eq!(m.origin, Origin::fallback(&GraphName::DefaultGraph));
  find(&r, &t, |k| matches!(k, FailKind::NoRule { .. }));
  // Wrong object: same subject and predicate.
  let t = tr("alice", "knows", "bobb");
  let FailKind::NoFact { near_misses, .. } =
    find(&r, &t, |k| matches!(k, FailKind::NoFact { .. })).kind
  else {
    unreachable!()
  };
  assert!(
    near_misses
      .iter()
      .any(|m| m.matched == [true, true, false] && m.triple.contains("/bob>"))
  );
}

#[test]
fn why_not_near_miss_ignores_derived() {
  // `:s :b :o` is derived, not stored: never offered as a near miss.
  let r = prepared("{ ?x :a ?y } => { ?x :b ?y } . :s :a :o .");
  let FailKind::NoFact { near_misses, .. } = find(&r, &tr("s", "b", "other"), |k| {
    matches!(k, FailKind::NoFact { .. })
  })
  .kind
  else {
    unreachable!()
  };
  assert!(
    near_misses.iter().all(|m| !m.triple.contains("/b>")),
    "{near_misses:?}"
  );
}

const GRANDPARENT: &str = "{ ?x :parentOf ?y . ?y :parentOf ?z } => { ?x :grandparentOf ?z } . \
                           :a :parentOf :b, :c, :d, :e, :f .";

#[test]
fn why_not_grandparent_groups() {
  let r = prepared(GRANDPARENT);
  let t = tr("a", "grandparentOf", "g");
  let path = find_path(&r, &t, |k| matches!(k, FailKind::RuleFailed { .. }));
  let n = kid(&r, &t, &path);
  let FailKind::RuleFailed { groups, .. } = &n.kind else {
    unreachable!()
  };
  assert_eq!(groups.len(), 1);
  assert_eq!(groups[0].conjunct, 1);
  assert_eq!(groups[0].vars, ["?y"]);
  assert_eq!(groups[0].examples.len(), DEFAULT_EXAMPLES);
  assert_eq!(groups[0].more, 2);
  assert!(n.summary.contains("conjunct 2"), "{}", n.summary);
  assert!(
    n.summary.contains("for all 5 values of ?y"),
    "{}",
    n.summary
  );
  assert!(n.summary.contains("+2 more"), "{}", n.summary);
  assert_eq!(n.children.len(), DEFAULT_EXAMPLES + 1);
  // An example is the dead subgoal; "+2 more" lists all five.
  let mut p = path.clone();
  p.push(Step::Child(0));
  assert!(matches!(kid(&r, &t, &p).kind, FailKind::Goal { goal } if goal.contains("/b>")));
  let mut p = path;
  p.push(Step::Child(DEFAULT_EXAMPLES));
  let all = kid(&r, &t, &p);
  let FailKind::Group(g) = &all.kind else {
    panic!("{all:?}")
  };
  assert_eq!((g.examples.len(), g.more), (5, 0));
  assert_eq!(all.children.len(), 5);
}

#[test]
fn why_not_negation_blocked() {
  let r = prepared(&format!("{RENTALS} {IDLE}"));
  let FailKind::NegationBlocked {
    proofs, solution, ..
  } = find(&r, &typed("alice", "Idle"), |k| {
    matches!(k, FailKind::NegationBlocked { .. })
  })
  .kind
  else {
    unreachable!()
  };
  assert!(
    solution
      .iter()
      .any(|(k, v)| k == "?r" && v.contains("/r1>")),
    "{solution:?}"
  );
  assert_eq!(proofs[0].fact, Some(tr("r1", "customer", "alice")));
  assert!(matches!(
    proofs[0].justification,
    Justification::Fact { .. }
  ));
}

/// `:bob a :Idle` comes from the quantified IDLE rule: the blocked formula's
/// witness is that rule's proof, not an Unexplained leaf.
#[test]
fn why_not_negation_blocked_by_quantified_fact() {
  let active = "{ ?c a :Customer . ?_scope log:notIncludes { ?c :tier ?t . ?c a :Idle . } . } \
                => { ?c a :Active . } .";
  let r = prepared(&format!("{RENTALS} :bob :tier :gold . {IDLE} {active}"));
  let FailKind::NegationBlocked { proofs, .. } = find(&r, &typed("bob", "Active"), |k| {
    matches!(k, FailKind::NegationBlocked { .. })
  })
  .kind
  else {
    unreachable!()
  };
  assert_eq!(proofs.len(), 2, "{proofs:?}");
  assert_eq!(proofs[0].fact, Some(tr("bob", "tier", "gold")));
  assert!(matches!(proofs[0].justification, Justification::Fact { .. }));
  assert_eq!(proofs[1].fact, Some(typed("bob", "Idle")));
  // Before the fix: Justification::Unexplained.
  let Justification::Rule { premises, .. } = &proofs[1].justification else {
    panic!("expected Rule, got {:?}", proofs[1].justification);
  };
  // Pins the quantified leaf (the "Negation" child of explain_fact).
  assert!(
    premises
      .iter()
      .any(|p| matches!(p.justification, Justification::NotIncludes { .. })),
    "{premises:?}"
  );
}

const FREQUENT: &str = "{ ?c a :Customer . ( ?r { ?r :customer ?c . } ?_v1 ) log:collectAllIn ?_scope . \
                        ?_v1 list:length ?_v2 . ?_v2 math:notLessThan 3 . } => { ?c a :Frequent . } .";

#[test]
fn why_not_aggregate_count() {
  let r = prepared(&format!("{RENTALS} {FREQUENT}"));
  let n = find(&r, &typed("alice", "Frequent"), |k| {
    matches!(k, FailKind::AggregateFailed { .. })
  });
  let FailKind::AggregateFailed {
    value,
    set_size,
    requirement,
    ..
  } = n.kind
  else {
    unreachable!()
  };
  assert_eq!(value.as_deref(), Some("2"));
  assert_eq!(set_size, 2);
  assert!(requirement.contains('3'), "{requirement}");
}

#[test]
fn why_not_aggregate_reasons() {
  let agg = |reader: &str, out: &str| {
    format!(
      "{{ ?p a :Person . ( ?a {{ ?l :borrower ?p . ?l :amount ?a }} ?L ) log:collectAllIn ?_s . \
         ?L {reader} ?x . }} => {{ ?p :{out} ?x }} .\n"
    )
  };
  let reason =
    |r: &R, t: &Triple| match find(r, t, |k| matches!(k, FailKind::AggregateFailed { .. })).kind {
      FailKind::AggregateFailed { reason, .. } => reason,
      _ => unreachable!(),
    };
  let r = prepared(&format!(
    ":ann a :Person . :l1 :borrower :ann ; :amount \"abc\" .\n{}",
    agg("math:sum", "total")
  ));
  let t = Triple::new(iri("ann"), iri("total"), Literal::from(0));
  assert!(reason(&r, &t).contains("non-numeric"));
  let r = prepared(&format!(":ann a :Person .\n{}", agg("math:min", "least")));
  let t = Triple::new(iri("ann"), iri("least"), Literal::from(0));
  assert!(reason(&r, &t).contains("empty"));
}

#[test]
fn why_not_circular_terminates() {
  let r = prepared("{ ?x :p ?y } => { ?x :q ?y } . { ?x :q ?y } => { ?x :p ?y } .");
  let n = find(&r, &tr("a", "p", "b"), |k| {
    matches!(k, FailKind::Circular { .. })
  });
  assert!(n.children.is_empty());
}

#[test]
fn why_not_closure_missing() {
  let r = prepared(":alice a :Robot . :Robot rdfs:subClassOf :Machine .");
  let FailKind::ClosureMissing {
    start,
    reached,
    target,
    ..
  } = find(&r, &typed("alice", "Animal"), |k| {
    matches!(k, FailKind::ClosureMissing { .. })
  })
  .kind
  else {
    unreachable!()
  };
  assert_eq!(start, [format!("<{EX}Robot>")]);
  assert_eq!(reached, [format!("<{EX}Machine>")]);
  assert!(target.contains("Animal"));
}

#[test]
fn why_not_all_failing_mode() {
  let r = prepared("{ ?p :age ?a . ?p :member :club } => { ?p :vip :yes } .");
  let t = tr("tom", "vip", "yes");
  let rule = find_path(&r, &t, |k| matches!(k, FailKind::RuleFailed { .. }));
  let FailKind::RuleFailed { groups, mode, .. } = kid(&r, &t, &rule).kind else {
    panic!()
  };
  assert_eq!(mode, BlameMode::FirstFailing);
  assert_eq!(groups.iter().map(|g| g.conjunct).collect::<Vec<_>>(), [0]);
  let mut p = rule.clone();
  p.push(Step::AllFailing);
  let FailKind::RuleFailed { groups, mode, .. } = kid(&r, &t, &p).kind else {
    panic!()
  };
  assert_eq!(mode, BlameMode::AllFailing);
  assert_eq!(
    groups.iter().map(|g| g.conjunct).collect::<Vec<_>>(),
    [0, 1]
  );

  // A builtin on `?a`, bound only by conjunct 1: untestable alone.
  let r =
    prepared("{ ?p :age ?a . ?a math:greaterThan 18 . ?p :member :club } => { ?p :vip :yes } .");
  let mut p = find_path(&r, &t, |k| matches!(k, FailKind::RuleFailed { .. }));
  p.push(Step::AllFailing);
  let node = kid(&r, &t, &p);
  let untestable = (0..node.children.len()).any(|i| {
    let mut q = p.clone();
    q.push(Step::Child(i));
    matches!(kid(&r, &t, &q).kind, FailKind::Untestable { conjunct: 1, ref needs } if needs == &["?a"])
  });
  assert!(untestable, "{node:?}");
}

#[test]
fn why_not_inapplicable_collapsed() {
  let r = prepared(
    "{ ?x :a ?y } => { ?x :k :c1 } . { ?x :a ?y } => { ?x :k :c2 } . { ?x :a ?y } => { ?x :k ?y } .",
  );
  let t = tr("s", "k", "c3");
  let n = root(&r, &t);
  let rules = n
    .children
    .iter()
    .filter(|c| c.label.starts_with("rule "))
    .count();
  assert_eq!(rules, 1);
  let i = n
    .children
    .iter()
    .position(|c| c.label == "2 rules not applicable")
    .expect("count line");
  let FailKind::Inapplicable { rules } = kid(&r, &t, &[Step::Child(i)]).kind else {
    panic!()
  };
  assert_eq!(rules.len(), 2);
}

#[test]
fn why_not_lazy() {
  // 50-step chain :p0 => :p1 => … => :p50, no base fact.
  let mut n3 = String::new();
  for i in 0..50 {
    n3 += &format!("{{ ?x :p{i} ?y }} => {{ ?x :p{} ?y }} .\n", i + 1);
  }
  let r = prepared(&n3);
  let t = tr("a", "p50", "b");
  let n = root(&r, &t);
  assert_eq!(nodes_built(), 1);
  assert!(n.children.iter().all(|c| c.expandable));
  let rule = kid(&r, &t, &[Step::Child(1)]);
  assert!(matches!(rule.kind, FailKind::RuleFailed { .. }), "{rule:?}");
  assert_eq!(nodes_built(), 1, "the target only, no grandchildren");
}

#[test]
fn why_not_derivable_points_to_explain() {
  let r = prepared(":a :p :b . { ?x :p ?y } => { ?x :q ?y } .");
  assert!(matches!(
    r.why_not(&tr("a", "p", "b")).unwrap(),
    WhyNot::Derivable { .. }
  ));
  assert!(matches!(
    r.why_not(&tr("a", "q", "b")).unwrap(),
    WhyNot::Derivable { .. }
  ));
  // A root asked through `why_not_expand` for a derivable triple is an error.
  let q = WhyNotQuery::Triple(tr("a", "q", "b"));
  assert!(
    r.why_not_expand(&q, &[], &WhyNotOptions::default())
      .is_err()
  );
}

#[test]
fn why_not_needs_prepared_indices() {
  let (rules, _) =
    load_n3_rules_from_str(&format!("{PREFIXES}{{ ?x :p ?y }} => {{ ?x :q ?y }} .")).unwrap();
  let mut r = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
  r.add_rules(rules).unwrap();
  assert!(r.why_not(&tr("a", "q", "b")).is_err());
}

#[test]
fn why_not_serde_round_trip() {
  let check = |n: &FailNode| {
    let s = serde_json::to_string(n).unwrap();
    assert_eq!(&serde_json::from_str::<FailNode>(&s).unwrap(), n);
    assert!(!n.summary.to_lowercase().contains("false"), "{}", n.summary);
  };
  let r = prepared(GRANDPARENT);
  let t = tr("a", "grandparentOf", "g");
  check(&root(&r, &t));
  check(&find(&r, &t, |k| matches!(k, FailKind::RuleFailed { .. })));
  let w = r.why_not(&tr("a", "parentOf", "b")).unwrap();
  assert_eq!(
    serde_json::from_str::<WhyNot>(&serde_json::to_string(&w).unwrap()).unwrap(),
    w
  );

  let r = prepared(&format!("{RENTALS} {IDLE}"));
  let t = typed("alice", "Idle");
  check(&root(&r, &t));
  let blocked = find(&r, &t, |k| matches!(k, FailKind::NegationBlocked { .. }));
  check(&blocked);
  let FailKind::NegationBlocked { proofs, .. } = &blocked.kind else {
    unreachable!()
  };
  assert!(proofs.iter().all(|p| {
    p.fact
      .as_ref()
      .is_some_and(|f| f.object == Term::from(iri("alice")))
  }));
}

#[test]
fn why_not_forall_row_fails() {
  // carol's one rental is short: the domain row ?r = :r3 has no body solution.
  let r = prepared(&format!(
    "{RENTALS}
     :r1 :distance 12 . :r2 :distance 20 . :r3 :distance 3 .
     {{ ?c a :Customer . ( {{ ?r :customer ?c . }} {{ ?r :distance ?_d . ?_d math:greaterThan 10 . }} ) \
        log:forAllIn ?_scope . }} => {{ ?c a :AllLong . }} ."
  ));
  let FailKind::QuantifierFailed { text } =
    find(&r, &typed("carol", "AllLong"), |k| matches!(k, FailKind::QuantifierFailed { .. })).kind
  else {
    unreachable!()
  };
  assert!(text.contains("domain row"), "{text}");
  assert!(text.contains("/r3>"), "{text}");
}

#[test]
fn why_not_path_unreached() {
  let r = prepared("{ ?x a :Start . ?x :p+ :goal } => { ?x a :Reaches } . :a a :Start . :a :p :b .");
  let n = find(&r, &typed("a", "Reaches"), |k| matches!(k, FailKind::PathFailed { .. }));
  let FailKind::PathFailed { subject, path, object } = n.kind.clone() else {
    unreachable!()
  };
  assert_eq!(subject, format!("<{EX}a>"));
  assert_eq!(object, format!("<{EX}goal>"));
  assert_eq!(path, format!("<{EX}p>+"));
  assert_eq!(n.summary, format!("no <{EX}p>+ path from <{EX}a> to <{EX}goal>"));
}

const MOTHER: &str = ":alice a :Person . { ?p a :Person } => { ?p :mother _:m . _:m a :Woman } .";

#[test]
fn why_not_existential_rule_skipped() {
  let r = prepared(MOTHER);
  let goal = Triple::new(iri("alice"), iri("mother"), oxrdf::BlankNode::default());
  let n = root(&r, &goal);
  assert!(
    n.children.iter().any(|c| {
      c.label.contains("skipped: existential head not supported by why-not") && !c.expandable
    }),
    "{n:?}"
  );
  assert!(n.children.iter().all(|c| !c.label.contains("no rule concludes")));
}

#[test]
fn why_not_existential_derivable() {
  use crate::model::dataset::Dataset;
  let r = prepared(MOTHER);
  // The real Skolem bnode, from the backward-derived data.
  let q = r
    .quads_matching(Some(iri("alice").as_ref().into()), Some(iri("mother").as_ref()), None, None)
    .next()
    .unwrap()
    .unwrap();
  let goal = Triple::new(q.subject, q.predicate, q.object);
  assert!(matches!(r.why_not(&goal).unwrap(), WhyNot::Derivable { .. }));
}

// -- rdfs7 lift of rule-derived triples ---------------------------

#[test]
fn why_not_subproperty_lift_derivable() {
  let goal = tr("TH", "meeting", "Znd");
  let mut r = prepared(crate::tests::explain::ACTORS);
  assert!(matches!(r.why_not(&goal).unwrap(), WhyNot::Derivable { .. }), "IndicesReady");
  r.materialize().unwrap();
  assert!(matches!(r.why_not(&goal).unwrap(), WhyNot::Derivable { .. }), "Current");
}

#[test]
fn why_not_subproperty_lift_not_derivable() {
  let r = prepared(&crate::tests::explain::ACTORS.replace(" :spiderman :actor :Znd .", ""));
  let n = root(&r, &tr("TH", "meeting", "Znd"));
  assert!(n.summary.contains(crate::engine::explain::why_not::NOT_DERIVABLE), "{}", n.summary);
}
