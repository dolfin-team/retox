//! `ReasoningDataset::remove_quad`: incremental retraction by counting, and
//! the full re-materialization fallback. The key property: after any sequence
//! of `add_quad` / `remove_quad`, the dataset equals a fresh `materialize` of
//! the same base and asserted facts (entailed set, every quad, Rete memories).
use std::collections::HashSet;

use oxrdf::{GraphName, NamedNode, Quad, Triple, vocab::{rdf, rdfs}};

use super::parity::{all_quads, parity_fixtures};
use crate::model::dataset::{Dataset, InMemoryDataset};
use crate::model::reasoning_dataset::{
  Maintained, ReasoningDataset, ReasoningError, RuleProfile,
  retract::{FallbackReason, Removal},
};
use crate::{Justification, Proof, Rule, WhyNot};

type R = ReasoningDataset<InMemoryDataset>;

const EX: &str = "http://example.org/";
const PREFIXES: &str = "@prefix : <http://example.org/> .
  @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
  @prefix owl: <http://www.w3.org/2002/07/owl#> .
  @prefix log: <http://www.w3.org/2000/10/swap/log#> .
  @prefix math: <http://www.w3.org/2000/10/swap/math#> .
  @prefix list: <http://www.w3.org/2000/10/swap/list#> .
";

/// Stratum 1: a customer with no rental.
const IDLE: &str = "{ ?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c } } => { ?c a :Idle } .";
/// Stratum 2 (strict read of the stratum-1 `Idle`): a flagged node that is not idle.
const BUSY: &str = "{ ?c :flag :on . ?_scope log:notIncludes { ?c a :Idle } } => { ?c a :Busy } .";

#[derive(Clone, Copy)]
enum Presets {
  None,
  /// `rdfs_rules` + `owl_simple_rules`, as the parity harnesses.
  Both,
  /// The full built-in RDFS + OWL 2 RL profile, list axioms included.
  Owl,
}

/// A base (rules + facts, loaded in `graph`), plus the pool of facts the
/// random walk asserts and retracts.
struct Fx {
  name: &'static str,
  presets: Presets,
  rules: Vec<Rule>,
  base: Vec<Triple>,
  pool: Vec<Triple>,
}

fn n3(text: &str) -> (Vec<Rule>, Vec<Triple>) {
  crate::load_n3_rules_from_str(&format!("{PREFIXES}{text}")).unwrap()
}

fn fx(name: &'static str, presets: Presets, base: &str, pool: &str) -> Fx {
  let (rules, base) = n3(base);
  Fx { name, presets, rules, base, pool: n3(pool).1 }
}

fn node(s: &str) -> NamedNode {
  NamedNode::new(format!("{EX}{s}")).unwrap()
}

fn t(s: &str, p: &str, o: &str) -> Triple {
  Triple::new(node(s), node(p), node(o))
}

fn ty(s: &str, c: &str) -> Triple {
  Triple::new(node(s), rdf::TYPE, node(c))
}

fn q(t: &Triple) -> Quad {
  t.clone().in_graph(GraphName::DefaultGraph)
}

/// Whether `r` answers `t` in any graph (asserted facts live in their own).
fn holds(r: &R, t: &Triple) -> bool {
  all_quads(r).iter().any(|x| x.subject == t.subject && x.predicate == t.predicate && x.object == t.object)
}

/// The fixture's dataset, nothing asserted, not materialized, clock pinned.
fn setup_in(f: &Fx, graph: GraphName) -> R {
  let mut ds = InMemoryDataset::new();
  ds.insert_many(f.base.iter().map(|t| t.clone().in_graph(graph.clone())));
  let mut r = ReasoningDataset::new(ds).unwrap();
  match f.presets {
    Presets::None => {}
    Presets::Both => {
      r.add_rules(crate::rdfs_rules()).unwrap();
      r.add_rules(crate::owl_simple_rules()).unwrap();
    }
    Presets::Owl => r.add_builtin_profile(&RuleProfile::all(true, true)).unwrap(),
  }
  r.add_rules(f.rules.clone()).unwrap();
  r.pin_clock(Some("2026-01-01T00:00:00Z".parse().unwrap()));
  r
}

fn setup(f: &Fx) -> R {
  setup_in(f, GraphName::DefaultGraph)
}

/// A fresh materialization of the base plus `asserted` (added before the
/// first `materialize`, so buffered).
fn fresh(f: &Fx, asserted: &[Triple]) -> R {
  let mut r = setup(f);
  for a in asserted {
    r.add_quad(q(a)).unwrap();
  }
  r.materialize().unwrap();
  r
}

fn assert_parity(a: &R, b: &R, ctx: &str) {
  let inferred = |r: &R| r.inferred_triples().into_iter().cloned().collect::<HashSet<Quad>>();
  assert_eq!(inferred(a), inferred(b), "{ctx}: entailed");
  assert_eq!(all_quads(a), all_quads(b), "{ctx}: all quads");
  assert_eq!(a.engine().token_totals(), b.engine().token_totals(), "{ctx}: Rete memories");
  // Stratum heads enter `entailed` without a Rete derivation count.
  if !a.has_strata_rules() {
    for e in a.inferred_triples() {
      let tr = Triple::new(e.subject.clone(), e.predicate.clone(), e.object.clone());
      assert!(a.engine().derivations(&tr) > 0, "{ctx}: {e} entailed but not derived");
    }
  }
}

/// Seeded xorshift: deterministic, no new dependency.
struct Rng(u64);
impl Rng {
  fn below(&mut self, n: usize) -> usize {
    self.0 ^= self.0 << 13;
    self.0 ^= self.0 >> 7;
    self.0 ^= self.0 << 17;
    (self.0 % n as u64) as usize
  }
}

/// Toggle random pool facts `steps` times, checking parity after each step;
/// returns the removal paths taken.
fn random_walk(f: &Fx, seed: u64, steps: usize) -> HashSet<Removal> {
  let mut rng = Rng(seed);
  let mut r = fresh(f, &[]);
  let mut asserted: Vec<Triple> = Vec::new();
  let mut seen = HashSet::new();
  for step in 0..steps {
    let pick = f.pool[rng.below(f.pool.len())].clone();
    let ctx = format!("[{}] step {step}", f.name);
    if let Some(i) = asserted.iter().position(|a| *a == pick) {
      asserted.remove(i);
      r.remove_quad(q(&pick)).unwrap_or_else(|e| panic!("{ctx}: remove {pick}: {e}"));
      seen.insert(r.last_removal().unwrap());
      assert_parity(&r, &fresh(f, &asserted), &format!("{ctx} remove {pick} ({:?})", r.last_removal()));
    } else {
      asserted.push(pick.clone());
      r.add_quad(q(&pick)).unwrap_or_else(|e| panic!("{ctx}: add {pick}: {e}"));
      assert_parity(&r, &fresh(f, &asserted), &format!("{ctx} add {pick}"));
    }
  }
  seen
}

/// The random-walk fixtures: the parity fixtures (T-box in the base, every
/// fact in the pool) plus package-style rule sets, together covering every
/// fallback trigger.
fn walk_fixtures() -> Vec<Fx> {
  let mut out: Vec<Fx> = parity_fixtures()
    .into_iter()
    .map(|p| Fx {
      name: p.name,
      presets: Presets::Both,
      rules: Vec::new(),
      base: p.facts.iter().filter(|f| crate::rules::stratify::is_tbox_quad(&q(f))).cloned().collect(),
      pool: p.facts,
    })
    .collect();
  out.extend([
    fx(
      "chain",
      Presets::None,
      "{ ?x a :A } => { ?x a :B } . { ?x a :B } => { ?x a :C } . { ?x a :C . ?x :p ?y } => { ?y a :D } .",
      ":x a :A . :y a :A . :x a :B . :x :p :z . :y :p :z . :z a :D .",
    ),
    fx(
      "domain-range-package",
      Presets::Both,
      ":worksFor rdfs:domain :Person ; rdfs:range :Company . :Employee rdfs:subClassOf :Person .
       { ?x :worksFor ?o . ?o a :Company . ?x a :Person } => { ?x a :Employee } .
       { ?x a :Employee . ?x :salary ?s } => { ?x :paid :yes } .",
      ":alice :worksFor :acme . :bob :worksFor :acme . :acme a :Company . :alice a :Person .
       :alice :salary 10 . :bob :salary 20 . :hasEmployee owl:inverseOf :worksFor .
       :acme :hasEmployee :carol . :Manager rdfs:subClassOf :Employee . :carol a :Manager .",
    ),
    fx(
      "math-sum",
      Presets::None,
      "{ ?x :v ?a . ?x :w ?b . ( ?a ?b ) math:sum ?s } => { ?x :total ?s } .
       { ?x :total ?s . ?s math:greaterThan 4 } => { ?x a :Big } .",
      ":a :v 2 . :a :w 3 . :a :v 1 . :a :w 4 . :b :v 1 . :b :w 1 .",
    ),
    fx(
      "existential",
      Presets::None,
      "{ ?x :p ?y } => { ?x :q _:b . _:b a :Node } . { ?n a :Node } => { ?n :seen :yes } .",
      ":a :p :b . :a :p :c . :d :p :b .",
    ),
    fx(
      "subclass-tree",
      Presets::Both,
      ":Dog rdfs:subClassOf :Mammal . :Mammal rdfs:subClassOf :Animal . :p1 rdfs:subPropertyOf :p .
       { ?x a :Animal } => { ?x :alive :yes } . { ?x a :Mammal . ?x :owner ?o } => { ?o a :PetOwner } .
       { ?x :p ?y } => { ?x :linked ?y } .",
      ":x a :Dog . :x a :Cat . :y a :Dog . :x :owner :o . :x a :Animal . :Cat rdfs:subClassOf :Mammal .
       :x :p1 :y . :x :p :y .",
    ),
    fx(
      "owl-profile-list",
      Presets::Owl,
      ":C owl:intersectionOf :l1 . :l1 rdf:first :A ; rdf:rest :l2 . :l2 rdf:first :B ; rdf:rest rdf:nil .
       { ?x a :C } => { ?x :both :yes } .",
      ":x a :A . :x a :B . :y a :C . :l1 rdf:first :A .",
    ),
    fx("strata", Presets::None, IDLE, ":a a :Customer . :b a :Customer . :o :customer :a ."),
    fx(
      "strata-count",
      Presets::None,
      "{ ?c a :Shop . ( ?o { ?o :shop ?c } ?l ) log:collectAllIn ?_s . ?l list:length ?n } => { ?c :orders ?n } .",
      ":s a :Shop . :o1 :shop :s . :o2 :shop :s .",
    ),
    fx(
      "strata-path",
      Presets::None,
      "{ ?x :parentsOf+ ?y } => { ?x :anc ?y } .",
      ":a :parentsOf :b . :b :parentsOf :c . :c :parentsOf :d . :a :parentsOf :c .",
    ),
    fx("transitive", Presets::Both, ":anc a owl:TransitiveProperty .", ":a :anc :b . :b :anc :c . :c :anc :d ."),
    fx(
      "strata-mix",
      Presets::Both,
      ":anc a owl:TransitiveProperty .
       { ?x a :P . ?_s log:notIncludes { ?y :anc ?x } } => { ?x a :Root } .
       { ?x a :P . ( ?o { ?x :anc ?o } ?l ) log:collectAllIn ?_s . ?l list:length ?n } => { ?x :kids ?n } .
       { ?x a :Root } => { ?x :top :yes } .",
      ":a a :P . :b a :P . :a :anc :b . :b :anc :c . :c :anc :a .",
    ),
    fx(
      "strata-head-scc",
      Presets::Both,
      ":anc a owl:TransitiveProperty . { ?x :parentsOf+ ?y } => { ?x :anc ?y } .",
      ":a :parentsOf :b . :b :parentsOf :c . :a :anc :b . :b :anc :c . :c :parentsOf :d .",
    ),
    fx(
      "strata-two",
      Presets::None,
      &format!("{IDLE} {BUSY}"),
      ":a a :Customer . :o :customer :a . :a :flag :on . :b :flag :on . :b a :Customer .",
    ),
    fx(
      "derived-edge",
      Presets::None,
      "{ ?x :sub ?y } => { ?x rdfs:subClassOf ?y } . { ?x a :B } => { ?x :inB :yes } .",
      ":A :sub :B . :x a :A . :y a :B .",
    ),
  ]);
  out
}

#[test]
fn remove_quad_parity_random() {
  let mut seen = HashSet::new();
  for (i, f) in walk_fixtures().iter().enumerate() {
    seen.extend(random_walk(f, 0x9E37_79B9_7F4A_7C15 ^ i as u64, 200));
  }
  use FallbackReason::*;
  for want in [
    Removal::Counting,
    Removal::Fallback(Hierarchy),
    Removal::Fallback(TBox),
    Removal::Fallback(Identity),
    Removal::Fallback(ListAxiom),
    Removal::Fallback(Cascade),
  ] {
    assert!(seen.contains(&want), "no step took {want:?}: {seen:?}");
  }
  assert!(seen.iter().any(|r| matches!(r, Removal::Recompute { cut: Some(_), .. })), "no cut: {seen:?}");
  assert!(seen.iter().any(|r| matches!(r, Removal::Recompute { scc: true, .. })), "no scc: {seen:?}");
}

#[test]
fn asserted_and_derived_survives_either() {
  let f = fx("ab", Presets::None, "{ ?x a :A } => { ?x a :B } .", "");
  for first in [ty("x", "A"), ty("x", "B")] {
    let mut r = fresh(&f, &[ty("x", "A"), ty("x", "B")]);
    r.remove_quad(q(&first)).unwrap();
    assert_eq!(r.last_removal(), Some(Removal::Counting));
    assert!(holds(&r, &ty("x", "B")), "x a B survives removing {first}");
    let other = if first == ty("x", "A") { ty("x", "B") } else { ty("x", "A") };
    r.remove_quad(q(&other)).unwrap();
    assert!(!holds(&r, &ty("x", "B")), "x a B gone once both are");
    assert_parity(&r, &fresh(&f, &[]), "both removed");
  }
}

#[test]
fn chain_retracts_completely() {
  let f = fx("abc", Presets::None, "{ ?x a :A } => { ?x a :B } . { ?x a :B } => { ?x a :C } .", "");
  let mut r = fresh(&f, &[ty("x", "A")]);
  assert_eq!(r.inferred_triples().len(), 2);
  r.remove_quad(q(&ty("x", "A"))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert!(r.inferred_triples().is_empty());
  assert_eq!(r.engine().token_totals(), (0, 0, 0), "no leftover tokens");
  assert_parity(&r, &fresh(&f, &[]), "chain");
}

/// Rebuild the base: InMemoryDataset has no remove.
fn edit_base(r: &mut R, add: &[Quad], del: &[Quad]) {
  let mut keep: Vec<Quad> = r
    .base()
    .quads_matching(None, None, None, None)
    .map(Result::unwrap)
    .filter(|x| !del.contains(x))
    .collect();
  keep.extend(add.iter().cloned());
  *r.base_mut() = InMemoryDataset::from_quads(keep);
}

fn entails(r: &R, x: &Quad) -> bool {
  r.inferred_triples().iter().any(|e| *e == x)
}

#[test]
fn base_retract_chain_ignores_named_copy() {
  let f = fx("abc_base", Presets::None, "{ ?x a :A } => { ?x a :B } . { ?x a :B } => { ?x a :C } . :x a :A .", "");
  let mut r = setup(&f);
  r.materialize().unwrap();
  assert_eq!(r.inferred_triples().len(), 2);
  // Named copy added AFTER materialize, as from_quads does: never seeded.
  edit_base(&mut r, &[ty("x", "B").in_graph(node("g"))], &[q(&ty("x", "A"))]);
  assert_eq!(r.retract_base_triple(&ty("x", "A")).unwrap(), Maintained::Incremental);
  assert!(r.inferred_triples().is_empty(), "B and C must be gone");
  assert_eq!(r.engine().derivations(&ty("x", "C")), 0);
  assert!(r.is_materialized());
}

#[test]
fn base_retract_keeps_derived_copy() {
  let f = fx("derived_copy", Presets::None, "{ ?x a :A } => { ?x a :B } . :x a :A . :x a :B .", "");
  let mut r = setup(&f);
  r.materialize().unwrap();
  let bq = q(&ty("x", "B"));
  assert!(!entails(&r, &bq), "B is base at start");
  edit_base(&mut r, &[], &[bq.clone()]);
  assert_eq!(r.retract_base_triple(&ty("x", "B")).unwrap(), Maintained::Incremental);
  assert!(entails(&r, &bq), "B re-enters entailed");
  let oracle = fx("derived_copy_final", Presets::None, "{ ?x a :A } => { ?x a :B } . :x a :A .", "");
  assert_parity(&r, &fresh(&oracle, &[]), "derived copy");
}

/// A class reached through `subClassOf` read by a stratum rule.
/// `Presets::Both` matches splash-reasoning's `RuleSet::RDFS` (the subclass
/// typing is the native index lift).
const STAFF_IDLE: &str = ":Lead rdfs:subClassOf :Staff .
  { ?x :role :Lead } => { ?x a :Lead } .
  { ?x a :Staff . ?_scope log:notIncludes { ?x :worksFor ?d } } => { ?x a :Idle } .";

fn inferred_set(r: &R) -> HashSet<Quad> {
  r.inferred_triples().into_iter().cloned().collect()
}

/// A stale named-graph copy of the inferred set (splash-reasoning's mirror,
/// rewritten only after the base edits) must not feed the stratum re-solve.
#[test]
fn base_retract_strata_ignores_named_copy() {
  for mirror in [false, true] {
    let f = fx("staff_idle", Presets::Both, &format!("{STAFF_IDLE} :z :role :Lead ."), "");
    let mut r = setup(&f);
    r.materialize().unwrap();
    assert!(entails(&r, &q(&ty("z", "Idle"))), "mirror={mirror}: Idle at start");
    assert!(entails(&r, &q(&ty("z", "Lead"))), "mirror={mirror}: Lead at start");
    let extra: Vec<Quad> = if mirror {
      r.inferred_triples().into_iter().map(|e| Triple::from(e.clone()).in_graph(node("inferred"))).collect()
    } else {
      Vec::new()
    };
    edit_base(&mut r, &extra, &[q(&t("z", "role", "Lead"))]);
    assert_eq!(r.retract_base_triple(&t("z", "role", "Lead")).unwrap(), Maintained::Incremental);
    assert!(!entails(&r, &q(&ty("z", "Idle"))), "mirror={mirror}: z a Idle must go");
    // Not assert_parity: all_quads differ by the mirror quads left in base.
    let oracle = fresh(&fx("staff_idle_final", Presets::Both, STAFF_IDLE, ""), &[]);
    assert_eq!(inferred_set(&r), inferred_set(&oracle), "mirror={mirror}");
  }
}

/// Assert path: a stale mirror `y a Lead` must not type `y` Staff/Idle in
/// the delta re-solve.
#[test]
fn base_assert_strata_ignores_named_copy() {
  let f = fx("staff_idle_assert", Presets::Both, STAFF_IDLE, "");
  let mut r = setup(&f);
  r.materialize().unwrap();
  edit_base(&mut r, &[ty("y", "Lead").in_graph(node("inferred")), q(&ty("k", "Staff"))], &[]);
  assert_eq!(r.assert_base_triple(&ty("k", "Staff")).unwrap(), Maintained::Incremental);
  assert!(entails(&r, &q(&ty("k", "Idle"))), "k a Idle");
  assert!(!entails(&r, &q(&ty("y", "Idle"))), "y a Idle must not come from the mirror");
  let oracle = fresh(&fx("staff_idle_assert_final", Presets::Both, &format!("{STAFF_IDLE} :k a :Staff ."), ""), &[]);
  assert_eq!(inferred_set(&r), inferred_set(&oracle));
}

/// Guard: `remove_quad` shares `retract_maintained` but reads every graph,
/// as `materialize` seeds.
#[test]
fn remove_quad_strata_subclass() {
  let f = fx("staff_idle_rq", Presets::Both, STAFF_IDLE, "");
  let mut r = fresh(&f, &[t("z", "role", "Lead")]);
  assert!(entails(&r, &q(&ty("z", "Idle"))));
  r.remove_quad(q(&t("z", "role", "Lead"))).unwrap();
  assert!(matches!(r.last_removal(), Some(Removal::Recompute { cut: Some(1), .. })), "{:?}", r.last_removal());
  assert_parity(&r, &fresh(&f, &[]), "staff idle");
}

#[test]
fn base_assert_incremental_and_tbox_stale() {
  let f = fx("assert_base", Presets::None, "{ ?x a :A } => { ?x a :B } . :y a :A .", "");
  let mut r = setup(&f);
  r.materialize().unwrap();

  edit_base(&mut r, &[q(&ty("x", "A"))], &[]);
  assert_eq!(r.assert_base_triple(&ty("x", "A")).unwrap(), Maintained::Incremental);
  assert!(entails(&r, &q(&ty("x", "B"))));
  let f1 = fx("assert_base_f1", Presets::None, "{ ?x a :A } => { ?x a :B } . :y a :A . :x a :A .", "");
  assert_parity(&r, &fresh(&f1, &[]), "assert incr");

  // A T-box edge: NeedsMaterialize, Stale, nothing materialized.
  let e = Triple::new(node("A"), rdfs::SUB_CLASS_OF, node("Z"));
  edit_base(&mut r, &[q(&e)], &[]);
  assert_eq!(r.assert_base_triple(&e).unwrap(), Maintained::NeedsMaterialize);
  assert!(r.is_stale());
  r.materialize().unwrap();
  let f2 = fx(
    "assert_base_f2",
    Presets::None,
    "{ ?x a :A } => { ?x a :B } . :y a :A . :x a :A . :A rdfs:subClassOf :Z .",
    "",
  );
  assert_parity(&r, &fresh(&f2, &[]), "assert tbox");
}

const SCC: Option<Removal> = Some(Removal::Recompute { cut: None, scc: true });

#[test]
fn transitive_scc_recompute() {
  let f = fx("trans", Presets::Both, ":anc a owl:TransitiveProperty .", "");
  let facts = [t("a", "anc", "b"), t("b", "anc", "c"), t("c", "anc", "a")];
  let mut r = fresh(&f, &facts);
  r.remove_quad(q(&facts[0])).unwrap();
  assert_eq!(r.last_removal(), SCC);
  assert_parity(&r, &fresh(&f, &facts[1..]), "transitive cycle");
  r.remove_quad(q(&facts[2])).unwrap();
  assert_parity(&r, &fresh(&f, &facts[1..2]), "transitive");
}

#[test]
fn echo_pair_scc_recompute() {
  let f = fx("echo", Presets::None, "{ ?x a :C } => { ?x a :D } . { ?x a :D } => { ?x a :C } .", "");
  let mut r = fresh(&f, &[ty("x", "C")]);
  r.remove_quad(q(&ty("x", "C"))).unwrap();
  assert_eq!(r.last_removal(), SCC);
  assert!(r.inferred_triples().is_empty(), "the cycle must not keep x a D alive");
  assert_parity(&r, &fresh(&f, &[]), "echo");
}

/// `a anc c` is a path head AND derived by the transitive rule: a removal that
/// only reaches the transitive SCC must keep it (its head tag is its support).
#[test]
fn head_survives_scc_only_removal() {
  let f = fx("hs", Presets::Both, ":anc a owl:TransitiveProperty . { ?x :parentsOf+ ?y } => { ?x :anc ?y } .", "");
  let facts = [t("a", "parentsOf", "b"), t("b", "parentsOf", "c"), t("a", "anc", "c"), t("c", "anc", "d")];
  let head = q(&t("a", "anc", "c"));
  let mut r = fresh(&f, &facts);
  r.remove_quad(q(&facts[3])).unwrap();
  assert_eq!(r.last_removal(), SCC);
  assert!(entails(&r, &head), "head stays entailed");
  assert_parity(&r, &fresh(&f, &facts[..3]), "scc-only");
  r.add_quad(q(&t("c", "anc", "e"))).unwrap();
  assert!(holds(&r, &t("a", "anc", "e")), "head still fed to the Rete");
  // The asserted copy goes; the head (Rete count now from a anc b, b anc c) stays.
  let mut r = fresh(&f, &facts);
  r.remove_quad(q(&facts[2])).unwrap();
  assert!(entails(&r, &head), "head still derivable by the path rule");
  assert_parity(&r, &fresh(&f, &[facts[0].clone(), facts[1].clone(), facts[3].clone()]), "asserted copy");
}

/// A change only the stratum-2 rule reads re-solves stratum 2, never stratum 1.
#[test]
fn stratum_cut_top_only() {
  let f = fx("two", Presets::None, &format!("{IDLE} {BUSY}"), "");
  let base = [ty("a", "Customer"), ty("b", "Customer"), t("o", "customer", "b")];
  let flag = t("b", "flag", "on");
  let with = |extra: &[Triple]| [&base[..], extra].concat();
  let mut r = fresh(&f, &base);
  let s0 = r.strata_runs().to_vec();
  assert_eq!(s0.len(), 3, "two strata");
  r.add_quad(q(&flag)).unwrap();
  assert!(holds(&r, &ty("b", "Busy")));
  assert_eq!(r.strata_runs()[1], s0[1], "stratum 1 not re-run on add");
  assert!(r.strata_runs()[2] > s0[2], "stratum 2 re-run on add");
  assert_parity(&r, &fresh(&f, &with(&[flag.clone()])), "add flag");
  let s1 = r.strata_runs().to_vec();
  r.remove_quad(q(&flag)).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Recompute { cut: Some(2), scc: false }));
  assert_eq!(r.strata_runs()[1], s1[1], "stratum 1 not re-run on remove");
  assert!(r.strata_runs()[2] > s1[2], "stratum 2 re-run on remove");
  assert_parity(&r, &fresh(&f, &base), "remove flag");
  // A non-strict stratum-1 read only grows: stratum 1 re-solved, nothing cut.
  let s2 = r.strata_runs().to_vec();
  r.add_quad(q(&ty("c", "Customer"))).unwrap();
  assert!(r.strata_runs()[1] > s2[1]);
  assert_parity(&r, &fresh(&f, &with(&[ty("c", "Customer")])), "growth");
}

#[test]
fn asserted_and_derived_survives_cut() {
  let f = fx("ad", Presets::None, IDLE, "");
  let mut r = fresh(&f, &[ty("x", "Customer"), ty("x", "Idle")]);
  r.add_quad(q(&t("o", "customer", "x"))).unwrap();
  assert!(holds(&r, &ty("x", "Idle")), "the asserted copy survives the cut");
  assert_parity(&r, &fresh(&f, &[ty("x", "Customer"), ty("x", "Idle"), t("o", "customer", "x")]), "cut");
  r.remove_quad(q(&ty("x", "Idle"))).unwrap();
  assert!(!holds(&r, &ty("x", "Idle")));
  assert_parity(&r, &fresh(&f, &[ty("x", "Customer"), t("o", "customer", "x")]), "asserted gone");
}

#[test]
fn tbox_sameas_inverse_list_fall_back() {
  let f = fx("kinds", Presets::Owl, ":C owl:intersectionOf :l1 . :l1 rdf:first :A ; rdf:rest rdf:nil .", "");
  let owl = |l: &str| NamedNode::new(format!("http://www.w3.org/2002/07/owl#{l}")).unwrap();
  let rdfs = |l: &str| NamedNode::new(format!("http://www.w3.org/2000/01/rdf-schema#{l}")).unwrap();
  let cases = [
    (Triple::new(node("p"), rdfs("domain"), node("D")), FallbackReason::TBox),
    (Triple::new(node("A"), rdfs("subClassOf"), node("D")), FallbackReason::Hierarchy),
    (Triple::new(node("a"), owl("sameAs"), node("b")), FallbackReason::Identity),
    (Triple::new(node("p"), owl("inverseOf"), node("q")), FallbackReason::Identity),
    (Triple::new(node("l1"), rdf::FIRST, node("A")), FallbackReason::ListAxiom),
  ];
  // The same triggers with a quantified rule loaded.
  let tbox = ":C owl:intersectionOf :l1 . :l1 rdf:first :A ; rdf:rest rdf:nil .";
  let g = fx("kinds-idle", Presets::Owl, &format!("{IDLE} {tbox}"), "");
  for f in [&f, &g] {
    for (fact, reason) in cases.clone() {
      let mut r = fresh(f, &[fact.clone(), ty("a", "Customer")]);
      r.remove_quad(q(&fact)).unwrap();
      assert_eq!(r.last_removal(), Some(Removal::Fallback(reason)), "[{}] {fact}", f.name);
      assert_parity(&r, &fresh(f, &[ty("a", "Customer")]), &format!("[{}] {fact}", f.name));
    }
  }
}

#[test]
fn declaration_removed_only_by_fallback() {
  let f = fx("decl", Presets::Both, "", "");
  let inv = Triple::new(node("q"), NamedNode::new(crate::owl::INVERSE_OF).unwrap(), node("p"));
  let mut r = fresh(&f, &[inv.clone(), t("a", "p", "b")]);
  r.remove_quad(q(&inv)).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Fallback(FallbackReason::Identity)));
  assert_parity(&r, &fresh(&f, &[t("a", "p", "b")]), "declaration");
}

#[test]
fn derived_hierarchy_edge_falls_back_through_cascade() {
  let f =
    fx("edge", Presets::None, "{ ?x :sub ?y } => { ?x rdfs:subClassOf ?y } . { ?x a :B } => { ?x :inB :yes } .", "");
  let facts = [t("A", "sub", "B"), ty("x", "A")];
  let mut r = fresh(&f, &facts);
  assert!(all_quads(&r).contains(&q(&t("x", "inB", "yes"))), "seed x a B through the derived edge");
  // Removing the instance: the seed `x a B` and its head go by counting.
  r.remove_quad(q(&facts[1])).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert_parity(&r, &fresh(&f, &facts[..1]), "instance");
  // Removing the premise of the derived edge reaches the edge itself.
  r.add_quad(q(&facts[1])).unwrap();
  r.remove_quad(q(&facts[0])).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Fallback(FallbackReason::Cascade)));
  assert_parity(&r, &fresh(&f, &facts[1..]), "edge premise");
}

#[test]
fn function_builtin_counts() {
  let f = fx("sum", Presets::None, "{ ?x :v ?a . ?x :w ?b . ( ?a ?b ) math:sum ?s } => { ?x :total ?s } .", "");
  let v = |p: &str, n: i64| Triple::new(node("a"), node(p), oxrdf::Literal::from(n));
  let total = |n: i64| q(&v("total", n));
  // 2+3 = 1+4 = 5: two instances, one head (many-to-one is what counts handle;
  // every Rete function builtin is single-valued, so none is one-to-many).
  let facts = [v("v", 2), v("w", 3), v("v", 1), v("w", 4)];
  let mut r = fresh(&f, &facts);
  assert_eq!(r.engine().derivations(&v("total", 5)), 2);
  r.remove_quad(q(&v("v", 2))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert!(all_quads(&r).contains(&total(5)) && !all_quads(&r).contains(&total(6)));
  r.remove_quad(q(&v("w", 4))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert!(!all_quads(&r).contains(&total(5)) && all_quads(&r).contains(&total(4)));
  assert_parity(&r, &fresh(&f, &[v("w", 3), v("v", 1)]), "sum");
}

#[test]
fn existential_shared_frontier_counts() {
  let f = fx("ex", Presets::None, "{ ?x :p ?y } => { ?x :q _:b } .", "");
  let facts = [t("a", "p", "b"), t("a", "p", "c")];
  let mut r = fresh(&f, &facts);
  assert_eq!(r.inferred_triples().len(), 1, "one Skolem head per frontier");
  r.remove_quad(q(&facts[0])).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert_eq!(r.inferred_triples().len(), 1, "still derived by the other instance");
  r.remove_quad(q(&facts[1])).unwrap();
  assert!(r.inferred_triples().is_empty());
  assert_parity(&r, &fresh(&f, &[]), "existential");
}

#[test]
fn supertype_seed_kept_by_other_type() {
  let f = fx(
    "seed",
    Presets::None,
    ":Dog rdfs:subClassOf :Animal . :Cat rdfs:subClassOf :Animal . { ?x a :Animal } => { ?x :alive :yes } .",
    "",
  );
  let alive = q(&t("x", "alive", "yes"));
  let mut r = fresh(&f, &[ty("x", "Dog"), ty("x", "Cat")]);
  r.remove_quad(q(&ty("x", "Dog"))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert!(all_quads(&r).contains(&alive), "x a Animal still seeded by x a Cat");
  assert_parity(&r, &fresh(&f, &[ty("x", "Cat")]), "dog");
  r.remove_quad(q(&ty("x", "Cat"))).unwrap();
  assert!(!all_quads(&r).contains(&alive));
  assert_parity(&r, &fresh(&f, &[]), "cat");
}

#[test]
fn property_seed_kept_by_other_subproperty() {
  let f = fx(
    "lift",
    Presets::None,
    ":p1 rdfs:subPropertyOf :p . :p2 rdfs:subPropertyOf :p . { ?x :p ?y } => { ?x :linked ?y } .",
    "",
  );
  let linked = q(&t("x", "linked", "y"));
  let mut r = fresh(&f, &[t("x", "p1", "y"), t("x", "p2", "y")]);
  r.remove_quad(q(&t("x", "p1", "y"))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert!(all_quads(&r).contains(&linked));
  r.remove_quad(q(&t("x", "p2", "y"))).unwrap();
  assert!(!all_quads(&r).contains(&linked));
  assert_parity(&r, &fresh(&f, &[]), "lift");
}

#[test]
fn add_remove_add() {
  let f = fx("ab", Presets::None, "{ ?x a :A } => { ?x a :B } .", "");
  let mut r = fresh(&f, &[]);
  for _ in 0..2 {
    r.add_quad(q(&ty("x", "A"))).unwrap();
    assert_parity(&r, &fresh(&f, &[ty("x", "A")]), "add");
    r.remove_quad(q(&ty("x", "A"))).unwrap();
    assert_parity(&r, &fresh(&f, &[]), "remove");
  }
  r.add_quad(q(&ty("x", "A"))).unwrap();
  assert!(all_quads(&r).contains(&q(&ty("x", "B"))), "re-add after a retraction fires again");
}

#[test]
fn remove_then_materialize() {
  let f = fx("ab", Presets::None, "{ ?x a :A } => { ?x a :B } .", "");
  let mut r = fresh(&f, &[ty("x", "A"), ty("y", "A")]);
  r.remove_quad(q(&ty("x", "A"))).unwrap();
  r.materialize().unwrap();
  assert_parity(&r, &fresh(&f, &[ty("y", "A")]), "after materialize");
}

#[test]
fn base_only_is_error() {
  let f = fx("ab", Presets::None, "{ ?x a :A } => { ?x a :B } . :x a :A .", "");
  let mut r = fresh(&f, &[]);
  let before = all_quads(&r);
  assert!(matches!(r.remove_quad(q(&ty("x", "A"))), Err(ReasoningError::NotAsserted(_))));
  assert_eq!(all_quads(&r), before, "nothing changed");
  assert!(r.is_materialized());
}

#[test]
fn not_current_is_deferred() {
  let f = fx("ab", Presets::None, "{ ?x a :A } => { ?x a :B } .", "");
  let mut r = setup(&f);
  r.add_quad(q(&ty("x", "A"))).unwrap();
  r.add_quad(q(&ty("y", "A"))).unwrap();
  r.remove_quad(q(&ty("x", "A"))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Deferred));
  r.materialize().unwrap();
  assert_parity(&r, &fresh(&f, &[ty("y", "A")]), "deferred");
}

#[test]
fn scoped_remove() {
  let f = fx("ab", Presets::None, "{ ?x a :A . ?x :p ?y } => { ?x a :B } . :x :p :z .", "");
  let g = node("g");
  let mut r = setup_in(&f, GraphName::NamedNode(g.clone()));
  r.materialize_graph(g.as_ref().into()).unwrap();
  r.add_quad(q(&ty("x", "A"))).unwrap();
  assert!(all_quads(&r).contains(&q(&ty("x", "B"))));
  let minted = NamedNode::new(format!("{EX}g/asserted")).unwrap();
  assert!(r.asserted_quads().any(|a| a.subject == minted.clone().into()), "provenance link");
  r.remove_quad(q(&ty("x", "A"))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert_eq!(r.asserted_quads().count(), 0, "fact and its link are gone");
  assert!(!all_quads(&r).contains(&q(&ty("x", "B"))));
  assert!(r.inferred_triples().is_empty());
}

fn proof_facts(p: &Proof, out: &mut Vec<Triple>) {
  if let (Some(f), Justification::Fact { .. }) = (&p.fact, &p.justification) {
    out.push(f.clone());
  }
  match &p.justification {
    Justification::Rule { premises, .. } => premises.iter().for_each(|c| proof_facts(c, out)),
    Justification::Closure { witness, steps, .. } => {
      witness.iter().for_each(|w| proof_facts(w, out));
      steps.iter().for_each(|c| proof_facts(c, out));
    }
    _ => {}
  }
}

#[test]
fn why_not_and_explain_after_remove() {
  let f = fx("pt", Presets::None, "{ ?x :p ?y } => { ?x a :T } . :x :p :c .", "");
  let mut r = fresh(&f, &[t("x", "p", "b"), t("y", "p", "b")]);
  r.remove_quad(q(&t("y", "p", "b"))).unwrap();
  assert_eq!(r.last_removal(), Some(Removal::Counting));
  assert!(matches!(r.why_not(&ty("y", "T")).unwrap(), WhyNot::NotDerivable(_)), "retracted head");
  assert!(matches!(r.why_not(&ty("x", "T")).unwrap(), WhyNot::Derivable { .. }));
  r.remove_quad(q(&t("x", "p", "b"))).unwrap();
  let facts = r
    .explain(&ty("x", "T"), |it| {
      let mut out = Vec::new();
      it.for_each(|p| proof_facts(&p, &mut out));
      out
    })
    .unwrap();
  assert!(facts.contains(&t("x", "p", "c")), "explained by the remaining instance");
  assert!(!facts.contains(&t("x", "p", "b")), "never by the removed fact");
}

#[test]
fn why_not_and_explain_after_cut() {
  let f = fx("strata", Presets::None, IDLE, "");
  let facts = [ty("a", "Customer"), ty("b", "Customer")];
  let mut r = fresh(&f, &facts);
  r.add_quad(q(&t("o", "customer", "a"))).unwrap();
  r.remove_quad(q(&t("o", "customer", "a"))).unwrap();
  r.add_quad(q(&t("o", "customer", "b"))).unwrap();
  // Parity first: explain may re-prepare the indices.
  assert_parity(&r, &fresh(&f, &[facts[0].clone(), facts[1].clone(), t("o", "customer", "b")]), "after cut");
  assert!(matches!(r.why_not(&ty("b", "Idle")).unwrap(), WhyNot::NotDerivable(_)), "cut head");
  let premises = r
    .explain(&ty("a", "Idle"), |it| {
      let mut out = Vec::new();
      it.for_each(|p| proof_facts(&p, &mut out));
      out
    })
    .unwrap();
  assert!(premises.contains(&ty("a", "Customer")), "explained after the cut: {premises:?}");
  assert!(!premises.contains(&t("o", "customer", "a")), "never by the removed fact");
}

// -- Retraction work does not scale with the store ----------------

use crate::engine::rete::{beta::WorkStats, network::ReteNetwork};

/// Schema: a binary `subClassOf` tree over 60 classes and 10 properties with
/// domain / range; `n` instances `:iK a :C<leaf>` and `n` links `:iK :pJ :iM`.
fn scaled(n: usize) -> Fx {
  const CLASSES: usize = 60;
  let leaves = CLASSES / 2;
  let mut s = String::new();
  for c in 1..CLASSES {
    s += &format!(":C{c} rdfs:subClassOf :C{} .\n", (c - 1) / 2);
  }
  for p in 0..10 {
    s += &format!(":p{p} rdfs:domain :C{p} ; rdfs:range :C{} .\n", p + 1);
  }
  for k in 0..n {
    s += &format!(":i{k} a :C{} .\n", leaves + k % leaves);
    s += &format!(":i{k} :p{} :i{} .\n", k % 10, (k * 7 + 1) % n);
  }
  fx("scaled", Presets::Both, &s, "")
}

/// Remove `t` from the base and retract it; returns the Rete work it took.
fn retract_measured(r: &mut R, t: &Triple) -> WorkStats {
  edit_base(r, &[], &[q(t)]);
  let w0 = ReteNetwork::work();
  assert_eq!(r.retract_base_triple(t).unwrap(), Maintained::Incremental);
  ReteNetwork::work() - w0
}

/// Work of one base-triple retraction on `scaled(n)`, after a warm-up
/// retract + re-assert of each `warm` fact, so the one-time O(memory) builds
/// (join index sync, memory position maps) are paid before.
fn retract_work(n: usize, victim: &Triple, warm: &[Triple]) -> (WorkStats, R) {
  let mut r = setup(&scaled(n));
  r.materialize().unwrap();
  for w in warm {
    retract_measured(&mut r, w);
    edit_base(&mut r, &[q(w)], &[]);
    assert_eq!(r.assert_base_triple(w).unwrap(), Maintained::Incremental);
  }
  let w = retract_measured(&mut r, victim);
  (w, r)
}

#[test]
fn base_retract_rdf_type_work_independent_of_store_size() {
  let victims: [(&str, fn(usize) -> Triple); 2] =
    [("rdf:type", |_| ty("i0", "C30")), ("link", |n| t("i0", "p0", &format!("i{}", 1 % n)))];
  // Same class / property as the victims, other instances.
  let warm = [ty("i3", "C33"), t("i10", "p0", "i71")];
  for (label, victim_of) in victims {
    let (w1, r1) = retract_work(500, &victim_of(500), &warm);
    let (w4, _) = retract_work(2000, &victim_of(2000), &warm);
    let tot = |w: &WorkStats| w.visits + w.sync;
    assert!(tot(&w4) < 2 * tot(&w1).max(1), "{label}: n=500 {w1:?} vs n=2000 {w4:?} (4x store must be <2x work)");
    assert_eq!((w1.compactions, w4.compactions), (0, 0), "{label}: a single removal must not compact");
    let mut f = scaled(500);
    let v = victim_of(500);
    f.base.retain(|b| *b != v);
    assert_parity(&r1, &fresh(&f, &[]), label);
  }
}

/// Many instances of one class share join buckets: removing them one by one
/// must not leave dead positions there that later removals wade through.
#[test]
fn base_retract_hot_bucket_no_tombstone_walk() {
  let mut r = setup(&scaled(1000));
  r.materialize().unwrap();
  let cost: Vec<usize> = (0..1000)
    .filter(|k| k % 30 == 29)
    .take(26)
    .map(|k| {
      let w = retract_measured(&mut r, &ty(&format!("i{k}"), "C59"));
      w.visits + w.sync
    })
    .collect();
  assert!(cost[cost.len() - 1] <= 2 * cost[2].max(1) + 8, "per-removal work grew: {cost:?}");
}
