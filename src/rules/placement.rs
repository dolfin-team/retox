//! Rule placement: per form slice, whether a rule is **client** (the browser
//! may run it over the form's draft and get exactly the server's facts about
//! the form's own node) or **server** (only a server dry-run evaluates it).
//! Static, per rule set; built on stratify's rule graph (per-instance
//! vertices, as `clock.rs`), so keys and edges are the ones stratification
//! uses.
//!
//! Inputs, as [`Key`] sets:
//! - `stored`: every key that may hold stored triples (one set per deploy).
//!   A key outside it is head-only derived.
//! - `loaded`: per form, the keys whose stored triples the form holds for its
//!   node.
//!
//! The support cone of a rule = its body reads plus, transitively, the reads
//! of every rule that writes a key it reads. A read key is fine when it is
//! T-box (`is_schema_key`: the client is assumed to hold the deployment
//! T-box), a loaded `Class` (the form asserts its own type, so derived copies
//! add nothing and are not walked), or when every stored key feeding it is
//! loaded. Its writers are then walked. A stored, unloaded feeder makes the
//! rule `OutOfSlice`.
//!
//! Always server, checked per cone rule in this order: aggregate (also
//! nested), negation / `forAllIn`, property path, clock, `owl:sameAs` in play,
//! a `Key::Any` head, a T-box head, and a non-star rule (`Join`: every data
//! body pattern and every head must share one subject, else the rule reads
//! or writes facts about another node).
//!
//! Limits, all on the server side unless stated:
//! - **No schema** = variable predicates are `Key::Any`, so nearly everything
//!   is server. Pass a schema ([`ReasoningDataset::placements_for_slices`]
//!   does).
//! - **Subclass / subproperty** only through `hierarchy`, with stratify's
//!   `feeds`: only edges already in the indices count. Call after
//!   `materialize`.
//! - **Paths are always server**: a key set cannot bound the BFS depth, and a
//!   multi-hop path reaches other nodes. Upgrade when forms carry depth.
//! - **Keys do not separate nodes**: a loaded key counts as loaded for the
//!   form's node only; the star guard keeps client rules on that node.
//! - `time:currentTime` is not a key (`reads` skips builtins): clock rules
//!   come from [`clock_dependent_with`].
//!
//! [`ReasoningDataset::placements_for_slices`]: crate::model::reasoning_dataset::ReasoningDataset::placements_for_slices

use std::collections::{BTreeMap, HashMap, HashSet};

use oxrdf::{NamedNode, Term};
use rdfs_hierarchy::SubsumptionIndex;

use crate::engine::rete::builtin_filter::is_builtin_predicate;
use crate::model::vocab::owl;
use crate::rules::clock::clock_dependent_with;
use crate::rules::stratify::{GraphEdges, Key, Schema, feeds, is_schema_key, pattern_keys, rule_graph};
use crate::{Condition, Rule, TriplePattern};

/// Label of the empty subsumption index used when no hierarchy is given.
const PLACEMENT_INDEX_NAME: &str = "placement";

/// Why a rule may only run on the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerReason {
  Aggregate,
  /// `log:notIncludes` or `log:forAllIn`.
  Negation,
  Path,
  Clock,
  /// `owl:sameAs` may be stored or derived: merges change what is "about" a node.
  SameAs,
  /// A `Key::Any` read or write (variable position the schema cannot bound).
  Unbounded,
  /// Writes T-box facts.
  Schema,
  /// Reads or writes facts about another node than the body's subject.
  Join,
  /// This stored key feeds the cone but the form does not load it.
  OutOfSlice(Key),
}

impl ServerReason {
  /// IRI of the offending key for `OutOfSlice` when it is a named node.
  pub fn key_iri(&self) -> Option<String> {
    match self {
      ServerReason::OutOfSlice(Key::Prop(Term::NamedNode(n)) | Key::Class(Term::NamedNode(n))) => {
        Some(n.as_str().to_owned())
      }
      ServerReason::OutOfSlice(_)
      | ServerReason::Aggregate
      | ServerReason::Negation
      | ServerReason::Path
      | ServerReason::Clock
      | ServerReason::SameAs
      | ServerReason::Unbounded
      | ServerReason::Schema
      | ServerReason::Join => None,
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placed {
  Client,
  Server(ServerReason),
}

/// Result of [`rule_placement`] for one form.
#[derive(Debug, Clone, Default)]
pub struct Placement {
  /// By `Rule::name` (as `ClockDeps::names`); instances reduce worst case first.
  pub rules: BTreeMap<String, Placed>,
}

/// One [`Placement`] per `loaded` entry, in order. The graph is built once.
/// `schema` instantiates variable positions (else `Key::Any`); `hierarchy`
/// is `(classes, props)` (else exact match).
pub fn rule_placement(
  rules: &[Rule],
  stored: &HashSet<Key>,
  loaded: &[HashSet<Key>],
  schema: Option<&Schema>,
  hierarchy: Option<(&SubsumptionIndex, &SubsumptionIndex)>,
) -> Vec<Placement> {
  if loaded.is_empty() {
    return Vec::new();
  }
  let empty = SubsumptionIndex::new(PLACEMENT_INDEX_NAME);
  let (classes, props) = hierarchy.unwrap_or((&empty, &empty));
  let g = rule_graph(rules, schema, classes, props, false, GraphEdges::Data);
  let clock = clock_dependent_with(rules, schema, hierarchy).names;
  let n = g.rule_of.len();
  let mut preds = vec![Vec::new(); n];
  for (i, succ) in g.adj.iter().enumerate() {
    for &j in succ {
      preds[j].push(i);
    }
  }
  // `adj` comes from a HashMap: sort so the reported reason is deterministic.
  for p in &mut preds {
    p.sort_unstable();
  }
  let same_as_key = Key::Prop(NamedNode::new_unchecked(owl::SAME_AS).into());
  // ponytail: same_as is all-or-nothing; restrict to rules whose subject can
  // carry a keyed class if keys get common.
  let same_as = stored.contains(&same_as_key) || g.writes.iter().flatten().any(|k| *k == same_as_key);
  let local: Vec<Option<ServerReason>> = (0..n)
    .map(|v| {
      let r = &rules[g.rule_of[v]];
      let w = &g.writes[v];
      if has_aggregate(&r.conditions) {
        Some(ServerReason::Aggregate)
      } else if r.is_non_monotonic() {
        Some(ServerReason::Negation)
      } else if r.conditions.iter().any(|c| matches!(c, Condition::Path { .. })) {
        Some(ServerReason::Path)
      } else if clock.contains(&r.name) {
        Some(ServerReason::Clock)
      } else if same_as {
        Some(ServerReason::SameAs)
      } else if w.contains(&Key::Any) {
        Some(ServerReason::Unbounded)
      } else if w.iter().any(is_schema_key) {
        Some(ServerReason::Schema)
      } else if !is_star(r) {
        Some(ServerReason::Join)
      } else {
        None
      }
    })
    .collect();

  // Form-independent, memoized per read key: the stored keys feeding it, in
  // `stored.iter()` order (the first unloaded one is the reported key).
  let mut feeders: HashMap<&Key, Vec<&Key>> = HashMap::new();
  // One `seen` buffer for every cone, reset through `touched`.
  let mut seen = vec![false; n];
  let mut touched: Vec<usize> = Vec::new();
  let mut cone_reason = |v: usize, loaded: &HashSet<Key>| -> Option<ServerReason> {
    for t in touched.drain(..) {
      seen[t] = false;
    }
    seen[v] = true;
    touched.push(v);
    let mut work = vec![v];
    while let Some(u) = work.pop() {
      if let Some(r) = &local[u] {
        return Some(r.clone());
      }
      for (k, _) in &g.reads[u] {
        if is_schema_key(k) || matches!(k, Key::Class(_)) && loaded.contains(k) {
          continue;
        }
        if *k == Key::Any {
          return Some(ServerReason::Unbounded);
        }
        // Exact key first, so the reported key is the one read when it is stored.
        if stored.contains(k) && !loaded.contains(k) {
          return Some(ServerReason::OutOfSlice(k.clone()));
        }
        let fed = feeders
          .entry(k)
          .or_insert_with(|| stored.iter().filter(|s| feeds(s, k, classes, props)).collect());
        if let Some(s) = fed.iter().find(|s| !loaded.contains(**s)) {
          return Some(ServerReason::OutOfSlice((*s).clone()));
        }
        for &w in &preds[u] {
          if !seen[w] && g.writes[w].iter().any(|wk| feeds(wk, k, classes, props)) {
            seen[w] = true;
            touched.push(w);
            work.push(w);
          }
        }
      }
    }
    None
  };

  // Instances of one rule name reduce worst case first: once a name is
  // server, its later instances cannot change it, so their cones are skipped
  // (CCO has ~13k instances per domain / range rule).
  let mut name_ids: HashMap<&str, usize> = HashMap::new();
  let name_of: Vec<usize> = g
    .rule_of
    .iter()
    .map(|&r| {
      let next = name_ids.len();
      *name_ids.entry(rules[r].name.as_str()).or_insert(next)
    })
    .collect();
  let names: Vec<&str> = {
    let mut v = vec![""; name_ids.len()];
    for (name, &id) in &name_ids {
      v[id] = name;
    }
    v
  };
  loaded
    .iter()
    .map(|form| {
      let mut placed: Vec<Option<Placed>> = vec![None; names.len()];
      for v in 0..n {
        if matches!(placed[name_of[v]], Some(Placed::Server(_))) {
          continue;
        }
        placed[name_of[v]] = Some(cone_reason(v, form).map_or(Placed::Client, Placed::Server));
      }
      let rules = names.iter().zip(placed).filter_map(|(n, p)| Some(((*n).to_owned(), p?))).collect();
      Placement { rules }
    })
    .collect()
}

fn has_aggregate(cs: &[Condition]) -> bool {
  cs.iter()
    .any(|c| matches!(c, Condition::Aggregate { .. }) || c.sub_formulas().any(has_aggregate))
}

/// A pattern over T-box keys only (`?p rdfs:domain ?c`, `?p a owl:SymmetricProperty`).
fn is_schema_pattern(p: &TriplePattern) -> bool {
  let mut keys = Vec::new();
  pattern_keys(p, &HashMap::new(), &mut keys);
  !keys.is_empty() && keys.iter().all(is_schema_key)
}

/// Every top-level data pattern and every head share one subject. Quantified,
/// aggregate and path rules are rejected before this is asked.
fn is_star(rule: &Rule) -> bool {
  let mut subjects = rule
    .conditions
    .iter()
    .filter_map(|c| match c {
      Condition::Pattern(p) if is_builtin_predicate(p).is_none() && !is_schema_pattern(p) => Some(&p.subject),
      _ => None,
    })
    .chain(rule.conclusions.iter().map(|h| &h.subject));
  let Some(first) = subjects.next() else { return true };
  subjects.all(|s| s == first)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::load_n3_rules_from_str;

  const PFX: &str = "@prefix : <http://ex/> .\n\
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
    @prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
    @prefix log: <http://www.w3.org/2000/10/swap/log#> .\n\
    @prefix list: <http://www.w3.org/2000/10/swap/list#> .\n\
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .\n\
    @prefix time: <http://www.w3.org/2000/10/swap/time#> .\n";

  fn iri(local: &str) -> Term {
    NamedNode::new(format!("http://ex/{}", local.trim_start_matches(':'))).unwrap().into()
  }
  fn k(local: &str) -> Key {
    Key::Prop(iri(local))
  }
  fn c(local: &str) -> Key {
    Key::Class(iri(local))
  }
  fn load(body: &str) -> Vec<Rule> {
    load_n3_rules_from_str(&format!("{PFX}{body}")).unwrap().0
  }
  fn place_rules(rules: &[Rule], loaded: &[Key], stored: &[Key]) -> BTreeMap<String, Placed> {
    let stored = stored.iter().cloned().collect();
    let loaded = [loaded.iter().cloned().collect()];
    rule_placement(rules, &stored, &loaded, None, None).remove(0).rules
  }
  fn place(body: &str, loaded: &[Key], stored: &[Key]) -> BTreeMap<String, Placed> {
    place_rules(&load(body), loaded, stored)
  }
  fn server(r: ServerReason) -> Placed {
    Placed::Server(r)
  }

  const COPY: &str = "{ ?x :b ?y } => { ?x :c ?y } .\n";
  const CHAIN: &str = "{ ?x :raw ?y } => { ?x :mid ?y } .\n{ ?x :mid ?y } => { ?x :top ?y } .\n";
  const AGG: &str = "{ ?x a :W . ( ?e { ?x :b ?e } ?l ) log:collectAllIn ?_s . ?l list:length ?n } => { ?x :n ?n } .\n";

  #[test]
  fn placement_in_slice_reads_client() {
    assert_eq!(place(COPY, &[k("b")], &[k("b")])["n3_rule_1"], Placed::Client);
  }

  #[test]
  fn placement_out_of_slice_read_server() {
    assert_eq!(place(COPY, &[], &[k("b")])["n3_rule_1"], server(ServerReason::OutOfSlice(k("b"))));
  }

  #[test]
  fn placement_aggregate_server() {
    let all = [c("W"), k("b"), k("n")];
    assert_eq!(place(AGG, &all, &all)["n3_rule_1"], server(ServerReason::Aggregate));
  }

  #[test]
  fn placement_nested_aggregate_server() {
    let mut rules = load(AGG);
    let i = rules[0].conditions.iter().position(|c| matches!(c, Condition::Aggregate { .. })).unwrap();
    let agg = rules[0].conditions.remove(i);
    rules[0].conditions.push(Condition::NotIncludes { formula: vec![agg] });
    let all = [c("W"), k("b"), k("n")];
    assert_eq!(place_rules(&rules, &all, &all)["n3_rule_1"], server(ServerReason::Aggregate));
  }

  #[test]
  fn placement_negation_and_forall_server() {
    let p = place(
      "{ ?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c } } => { ?c a :Idle } .\n\
       { ?c a :Customer . ( { ?r :customer ?c } { ?r :type :Late } ) log:forAllIn ?_s } => { ?c a :Bad } .\n",
      &[c("Customer"), k("customer"), k("type")],
      &[c("Customer"), k("customer"), k("type")],
    );
    assert_eq!(p["n3_rule_1"], server(ServerReason::Negation));
    assert_eq!(p["n3_rule_2"], server(ServerReason::Negation));
  }

  #[test]
  fn placement_cone_out_of_slice_server() {
    let p = place(CHAIN, &[k("mid"), k("top")], &[k("raw"), k("mid")]);
    assert_eq!(p["n3_rule_1"], server(ServerReason::OutOfSlice(k("raw"))));
    assert_eq!(p["n3_rule_2"], server(ServerReason::OutOfSlice(k("raw"))));
  }

  #[test]
  fn placement_head_only_derived_key_client() {
    let p = place(CHAIN, &[k("raw")], &[k("raw")]);
    assert_eq!(p["n3_rule_1"], Placed::Client);
    assert_eq!(p["n3_rule_2"], Placed::Client);
  }

  #[test]
  fn placement_clock_server() {
    let p = place("{ ?x :b ?y . \"\" time:currentTime ?n } => { ?x :c ?n } .\n", &[k("b")], &[k("b")]);
    assert_eq!(p["n3_rule_1"], server(ServerReason::Clock));
  }

  #[test]
  fn placement_self_recursive_terminates() {
    let p = place("{ ?x :p ?y } => { ?x :p ?y } .\n", &[k("p")], &[k("p")]);
    assert_eq!(p["n3_rule_1"], Placed::Client);
  }

  /// Rule 2 writes `?x :p :k`: with `?x :p ?y` it would only echo rule 1's
  /// premise and the cycle's edges would be dropped.
  #[test]
  fn placement_mutual_cycle_terminates() {
    let p = place(
      "{ ?x :p ?y } => { ?x :q ?y } .\n{ ?x :q ?y } => { ?x :p :k } .\n{ ?x :raw ?y } => { ?x :p ?y } .\n",
      &[k("p"), k("q")],
      &[k("raw"), k("p"), k("q")],
    );
    for r in ["n3_rule_1", "n3_rule_2", "n3_rule_3"] {
      assert_eq!(p[r], server(ServerReason::OutOfSlice(k("raw"))), "{r}");
    }
  }

  #[test]
  fn placement_var_predicate_no_schema_server() {
    let p = place(
      "{ ?s ?p ?o } => { ?s :seen :yes } .\n{ ?s :seen ?v } => { ?s :c ?v } .\n",
      &[k("seen")],
      &[k("seen")],
    );
    assert_eq!(p["n3_rule_1"], server(ServerReason::Unbounded));
    assert_eq!(p["n3_rule_2"], server(ServerReason::Unbounded));
  }

  #[test]
  fn placement_join_server() {
    let all = [k("knows"), k("b"), k("c"), k("r"), k("s")];
    let p = place("{ ?x :knows ?y . ?y :b ?z } => { ?x :c ?z } .\n{ ?x :r ?y } => { ?y :s ?x } .\n", &all, &all);
    assert_eq!(p["n3_rule_1"], server(ServerReason::Join));
    assert_eq!(p["n3_rule_2"], server(ServerReason::Join));
  }

  #[test]
  fn placement_loaded_class_not_walked() {
    let p = place(
      "{ ?x :r ?y } => { ?y a :P } .\n{ ?p a :P . ?p :b ?v } => { ?p :c ?v } .\n",
      &[c("P"), k("b")],
      &[k("r"), k("b"), c("P")],
    );
    assert_eq!(p["n3_rule_1"], server(ServerReason::Join));
    assert_eq!(p["n3_rule_2"], Placed::Client);
  }

  #[test]
  fn placement_same_as_stored_server() {
    let same_as = Key::Prop(NamedNode::new_unchecked(owl::SAME_AS).into());
    let p = place(COPY, &[k("b")], &[k("b"), same_as]);
    assert_eq!(p["n3_rule_1"], server(ServerReason::SameAs));
  }

  #[test]
  fn placement_two_forms_independent() {
    let stored = [k("b")].into_iter().collect();
    let loaded = [[k("b")].into_iter().collect(), HashSet::new()];
    let v = rule_placement(&load(COPY), &stored, &loaded, None, None);
    assert_eq!(v.len(), 2);
    assert_eq!(v[0].rules["n3_rule_1"], Placed::Client);
    assert_eq!(v[1].rules["n3_rule_1"], server(ServerReason::OutOfSlice(k("b"))));
  }

  #[test]
  fn placement_schema_head_server() {
    let p = place("{ ?x :b ?y } => { ?x rdfs:domain ?y } .\n", &[k("b")], &[k("b")]);
    assert_eq!(p["n3_rule_1"], server(ServerReason::Schema));
  }

  #[test]
  fn placement_zero_forms_returns_empty() {
    assert!(rule_placement(&load(COPY), &HashSet::new(), &[], None, None).is_empty());
  }

  #[test]
  fn placement_key_iri_only_for_out_of_slice() {
    assert_eq!(ServerReason::Aggregate.key_iri(), None);
    assert_eq!(ServerReason::OutOfSlice(k("b")).key_iri().as_deref(), Some("http://ex/b"));
  }

  /// The pre-1765 algorithm (n² graph, per-instance cones), kept to pin the
  /// indexed graph and the skipping loop to the same output.
  fn rule_placement_naive(
    rules: &[Rule],
    stored: &HashSet<Key>,
    loaded: &[HashSet<Key>],
    schema: Option<&Schema>,
    hierarchy: Option<(&SubsumptionIndex, &SubsumptionIndex)>,
  ) -> Vec<Placement> {
    if loaded.is_empty() {
      return Vec::new();
    }
    let empty = SubsumptionIndex::new(PLACEMENT_INDEX_NAME);
    let (classes, props) = hierarchy.unwrap_or((&empty, &empty));
    let g = rule_graph(rules, schema, classes, props, false, GraphEdges::All);
    let clock = clock_dependent_with(rules, schema, hierarchy).names;
    let n = g.rule_of.len();
    let mut preds = vec![Vec::new(); n];
    for (i, succ) in g.adj.iter().enumerate() {
      for &j in succ {
        preds[j].push(i);
      }
    }
    for p in &mut preds {
      p.sort_unstable();
    }
    let same_as_key = Key::Prop(NamedNode::new_unchecked(owl::SAME_AS).into());
    // ponytail: same_as is all-or-nothing; restrict to rules whose subject can
    // carry a keyed class if keys get common.
    let same_as = stored.contains(&same_as_key) || g.writes.iter().flatten().any(|k| *k == same_as_key);
    let local: Vec<Option<ServerReason>> = (0..n)
      .map(|v| {
        let r = &rules[g.rule_of[v]];
        let w = &g.writes[v];
        if has_aggregate(&r.conditions) {
          Some(ServerReason::Aggregate)
        } else if r.is_non_monotonic() {
          Some(ServerReason::Negation)
        } else if r.conditions.iter().any(|c| matches!(c, Condition::Path { .. })) {
          Some(ServerReason::Path)
        } else if clock.contains(&r.name) {
          Some(ServerReason::Clock)
        } else if same_as {
          Some(ServerReason::SameAs)
        } else if w.contains(&Key::Any) {
          Some(ServerReason::Unbounded)
        } else if w.iter().any(is_schema_key) {
          Some(ServerReason::Schema)
        } else if !is_star(r) {
          Some(ServerReason::Join)
        } else {
          None
        }
      })
      .collect();

    let cone_reason = |v: usize, loaded: &HashSet<Key>| -> Option<ServerReason> {
      let mut seen = vec![false; n];
      seen[v] = true;
      let mut work = vec![v];
      while let Some(u) = work.pop() {
        if let Some(r) = &local[u] {
          return Some(r.clone());
        }
        for (k, _) in &g.reads[u] {
          if is_schema_key(k) || matches!(k, Key::Class(_)) && loaded.contains(k) {
            continue;
          }
          if *k == Key::Any {
            return Some(ServerReason::Unbounded);
          }
          // Exact key first, so the reported key is the one read when it is stored.
          if stored.contains(k) && !loaded.contains(k) {
            return Some(ServerReason::OutOfSlice(k.clone()));
          }
          if let Some(s) = stored.iter().find(|s| !loaded.contains(*s) && feeds(s, k, classes, props)) {
            return Some(ServerReason::OutOfSlice(s.clone()));
          }
          for &w in &preds[u] {
            if !seen[w] && g.writes[w].iter().any(|wk| feeds(wk, k, classes, props)) {
              seen[w] = true;
              work.push(w);
            }
          }
        }
      }
      None
    };

    loaded
      .iter()
      .map(|form| {
        let mut out = Placement::default();
        for v in 0..n {
          let placed = cone_reason(v, form).map_or(Placed::Client, Placed::Server);
          let name = &rules[g.rule_of[v]].name;
          match out.rules.get(name) {
            Some(Placed::Server(_)) => {}
            Some(Placed::Client) if placed == Placed::Client => {}
            _ => {
              out.rules.insert(name.clone(), placed);
            }
          }
        }
        out
      })
      .collect()
  }

  #[test]
  fn rule_placement_matches_naive_on_generated_schema() {
    // Domain / range rules instantiated per schema pair (as CCO's ~13k
    // entailed domains), a chain, an aggregate and a join, over many forms.
    let rules = load(
      "{ ?x ?p ?y . ?p rdfs:domain ?c } => { ?x a ?c } .\n\
       { ?x ?p ?y . ?p rdfs:range ?c } => { ?y a ?c } .\n\
       { ?p rdfs:domain ?c . ?c rdfs:subClassOf ?d } => { ?p rdfs:domain ?d } .\n\
       { ?x a :C3 . ?x :p4 ?y } => { ?x :q1 ?y } .\n\
       { ?x :q1 ?y } => { ?x :q2 ?y } .\n\
       { ?x :p1 ?y . ?y :p2 ?z } => { ?x :q3 ?z } .\n",
    );
    let rules: Vec<Rule> = rules.into_iter().chain(load(AGG)).collect();
    const PROPS: usize = 60;
    const CLASSES: usize = 25;
    let pair = |i: usize, m: usize| (iri(&format!("p{i}")), iri(&format!("C{}", (i * m) % CLASSES)));
    let schema = Schema {
      domains: (0..PROPS).flat_map(|i| [pair(i, 7), pair(i, 11)]).collect(),
      ranges: (0..PROPS).map(|i| pair(i, 13)).collect(),
      ..Schema::default()
    };
    let stored: HashSet<Key> = (0..PROPS).step_by(2).map(|i| k(&format!("p{i}"))).chain([c("W"), k("b")]).collect();
    let loaded: Vec<HashSet<Key>> = (0..40)
      .map(|f| {
        (0..PROPS)
          .filter(|i| (i * 31 + f * 17) % 5 < 2)
          .map(|i| k(&format!("p{i}")))
          .chain((0..CLASSES).filter(|i| (i + f) % 3 == 0).map(|i| c(&format!("C{i}"))))
          .chain((f % 4 == 0).then(|| stored.iter().cloned()).into_iter().flatten())
          .collect()
      })
      .chain([HashSet::new(), stored.clone()])
      .collect();
    let fast = rule_placement(&rules, &stored, &loaded, Some(&schema), None);
    let naive = rule_placement_naive(&rules, &stored, &loaded, Some(&schema), None);
    assert_eq!(fast.len(), loaded.len());
    let (mut client, mut server) = (0, 0);
    for (f, (a, b)) in fast.iter().zip(&naive).enumerate() {
      assert_eq!(a.rules, b.rules, "form {f}");
      for p in a.rules.values() {
        if *p == Placed::Client { client += 1 } else { server += 1 }
      }
    }
    assert!(client > 0 && server > 0, "the set exercises both outcomes: {client} client, {server} server");
  }

}
