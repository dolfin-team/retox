//! Replays a rule body against the completed memo table and records where
//! each branch dies. Conjuncts are picked with the engine's own
//! `walk_conjunction`, so a branch dies where `prove_conjunction` would; every
//! pattern goes through `prove`, whose answers are final once it returns.

use oxrdf::{Term, Triple};

use crate::engine::backward_chain::{
  BackwardChainEngine, ConjunctHooks, Remaining, bound_term, builtin_input_vars,
};
use crate::engine::forward_chain::EngineError;
use crate::engine::rete::builtin_filter::AggFailure;
use crate::model::dataset::Dataset;
use crate::model::pattern::Bindings;
use crate::rules::model::{AggOp, BuiltinCall, Condition, PathCond};
use crate::{PatternTerm, TriplePattern, Variable};

/// The aggregate a variable's value comes from (directly or through builtins
/// computed from it), so a failing check on it reads "count = 2, needed ≥ 3".
#[derive(Debug, Clone)]
pub(super) struct AggInfo {
  pub op: AggOp,
  pub value: Term,
  pub set_size: usize,
}

/// Why a branch died.
#[derive(Debug, Clone)]
pub(super) enum Death {
  /// The subgoal has no answer.
  Pattern(TriplePattern),
  /// A builtin that fails (or binds a conflicting value) under `bindings`.
  Builtin {
    call: BuiltinCall,
    bindings: Bindings,
    agg: Option<AggInfo>,
  },
  /// `log:notIncludes { formula }` with a solution.
  Negation {
    formula: Vec<Condition>,
    solution: Bindings,
  },
  Aggregate {
    op: AggOp,
    value: Option<Term>,
    set_size: usize,
    requirement: String,
    reason: String,
  },
  /// `log:forAllIn`: the domain row `row` has no body solution.
  ForAll { row: Bindings },
  Path {
    subject: String,
    path: String,
    object: String,
  },
  /// No conjunct is processable; `needs` the never-bound builtin inputs.
  Stuck { needs: Vec<String> },
  /// All-failing mode: the conjunct needs `needs`, bound only by others.
  Untestable { needs: Vec<String> },
}

/// One dead branch: the conjuncts it passed (body indices, engine order),
/// its bindings, the conjunct it died at and why.
#[derive(Debug, Clone)]
pub(super) struct Branch {
  pub done: Vec<usize>,
  pub bindings: Bindings,
  pub at: usize,
  pub death: Death,
}

#[derive(Debug, Default)]
pub(super) struct Replay {
  pub branches: Vec<Branch>,
  pub solutions: Vec<Bindings>,
  pub truncated: bool,
}

/// The engine and the branch budget of one replay.
pub(super) struct Replayer<'e, 'a, D: Dataset> {
  pub eng: &'e BackwardChainEngine<'a, D>,
  pub max_branches: usize,
}

impl<D: Dataset> Replayer<'_, '_, D> {
  /// Every branch of `conds` from `seed`: dead ones and solutions.
  pub fn replay(&self, conds: &[Condition], seed: Bindings) -> Result<Replay, EngineError> {
    let mut out = Replay::default();
    let mut rec = Recorder { rp: self, out: &mut out };
    self.eng.walk_conjunction(&mut rec, conds, Remaining::all(conds.len()), seed, Trail::default())?;
    Ok(out)
  }

  /// The solutions of a quantifier formula (complete: patterns via `prove`).
  fn solutions(&self, conds: &[Condition], b: &Bindings) -> Result<Vec<Bindings>, EngineError> {
    Ok(self.replay(conds, b.clone())?.solutions)
  }
}

/// One branch's state: the conjuncts it passed and the aggregate values its
/// variables carry.
#[derive(Clone, Default)]
struct Trail {
  done: Vec<usize>,
  aggs: Vec<(Variable, AggInfo)>,
}

impl Trail {
  /// The aggregate an input of `call` comes from.
  fn agg_of(&self, call: &BuiltinCall) -> Option<AggInfo> {
    builtin_input_vars(call)
      .iter()
      .find_map(|v| self.aggs.iter().find(|(a, _)| a == *v))
      .map(|(_, i)| i.clone())
  }
}

/// The replay's hooks: patterns through `prove`, formulas through a sub-replay,
/// every dead branch recorded, at most `max_branches` branches.
struct Recorder<'r, 'e, 'a, D: Dataset> {
  rp: &'r Replayer<'e, 'a, D>,
  out: &'r mut Replay,
}

impl<D: Dataset> Recorder<'_, '_, '_, D> {
  fn die(&mut self, t: &Trail, at: usize, bindings: Bindings, death: Death) {
    self.out.branches.push(Branch { done: t.done.clone(), bindings, at, death });
  }
}

impl<D: Dataset> ConjunctHooks for Recorder<'_, '_, '_, D> {
  type Err = EngineError;
  type Trail = Trail;
  fn exhausted(&mut self) -> bool {
    let full = self.out.branches.len() + self.out.solutions.len() >= self.rp.max_branches;
    self.out.truncated |= full;
    full
  }
  fn answers(&mut self, goal: &TriplePattern) -> Result<Vec<Triple>, EngineError> {
    self.rp.eng.prove(goal)
  }
  fn solve(&mut self, conds: &[Condition], b: &Bindings) -> Result<Vec<Bindings>, EngineError> {
    self.rp.solutions(conds, b)
  }
  fn forall_row(&mut self, t: &Trail, at: usize, b: &Bindings, body: &[Condition], row: Bindings) -> Result<bool, EngineError> {
    let holds = !self.rp.solutions(body, &row)?.is_empty();
    if !holds {
      self.die(t, at, b.clone(), Death::ForAll { row });
    }
    Ok(holds)
  }
  fn on_solution(&mut self, b: Bindings) {
    self.out.solutions.push(b);
  }
  fn advance(&self, t: &Trail, at: usize) -> Trail {
    let mut next = t.clone();
    next.done.push(at);
    next
  }
  fn on_builtin_bind(&self, t: &mut Trail, call: &BuiltinCall, var: Variable) {
    if let Some(info) = t.agg_of(call) {
      t.aggs.push((var, info));
    }
  }
  fn on_aggregate_bind(&self, t: &mut Trail, var: &Variable, op: AggOp, value: &Term, set_size: usize) {
    t.aggs.push((var.clone(), AggInfo { op, value: value.clone(), set_size }));
  }
  fn dead_stuck(&mut self, t: &Trail, at: usize, b: Bindings, conds: &[Condition], rem: Remaining<'_>) {
    let needs = rem
      .iter()
      .flat_map(|i| match &conds[i] {
        Condition::Builtin(call) => unbound_inputs(call, &b),
        _ => Vec::new(),
      })
      .collect();
    self.die(t, at, b, Death::Stuck { needs });
  }
  fn dead_pattern(&mut self, t: &Trail, at: usize, b: Bindings, sub: TriplePattern) {
    self.die(t, at, b, Death::Pattern(sub));
  }
  fn dead_builtin(&mut self, t: &Trail, at: usize, b: Bindings, call: &BuiltinCall) {
    let death = Death::Builtin { call: call.clone(), bindings: b.clone(), agg: t.agg_of(call) };
    self.die(t, at, b, death);
  }
  fn dead_negation(&mut self, t: &Trail, at: usize, b: Bindings, formula: &[Condition], solution: Bindings) {
    self.die(t, at, b, Death::Negation { formula: formula.to_vec(), solution });
  }
  fn dead_aggregate(
    &mut self,
    t: &Trail,
    at: usize,
    b: Bindings,
    op: AggOp,
    target: &PatternTerm,
    set_size: usize,
    value: Result<&Term, &AggFailure>,
  ) {
    let requirement = super::show_pt(target);
    let (value, reason) = match value {
      Err(e) => (None, e.to_string()),
      Ok(n) => {
        let have = bound_term(target, &b).map_or(requirement.clone(), |t| super::show(&t));
        (Some(n.clone()), format!("computed {}, needed {have}", super::show(n)))
      }
    };
    self.die(t, at, b, Death::Aggregate { op, value, set_size, requirement, reason });
  }
  fn dead_path(&mut self, t: &Trail, at: usize, b: Bindings, subject: &PatternTerm, path: &PathCond, object: &PatternTerm) {
    let death = Death::Path {
      subject: super::show_bound(subject, &b),
      path: super::path_text(path),
      object: super::show_bound(object, &b),
    };
    self.die(t, at, b, death);
  }
}

/// The input variables of `call` not bound in `b`, display names.
pub(super) fn unbound_inputs(call: &BuiltinCall, b: &Bindings) -> Vec<String> {
  builtin_input_vars(call)
    .into_iter()
    .filter(|v| b.get(v).is_none())
    .map(super::var_name)
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::engine::backward_chain::lift_triple_builtins;
  use crate::load_n3_rules_from_str;
  use crate::model::dataset::InMemoryDataset;
  use oxrdf::{GraphName, NamedNode, Quad};

  fn ex(l: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{l}")).unwrap()
  }

  /// The replay of the single rule body in `rule` over `facts` (no rules: the
  /// body never reaches `prove_conjunction` or `add_rules`' compile check).
  fn replay(rule: &str, facts: &[(&str, &str, &str)]) -> Replay {
    let prefixes = "@prefix : <http://example.org/> .
      @prefix math: <http://www.w3.org/2000/10/swap/math#> .";
    let (rules, _) = load_n3_rules_from_str(&format!("{prefixes}\n{rule}")).unwrap();
    let mut ds = InMemoryDataset::new();
    for (s, p, o) in facts {
      ds.insert(Quad::new(ex(s), ex(p), ex(o), GraphName::DefaultGraph));
    }
    let mut conds = rules[0].conditions.clone();
    lift_triple_builtins(&mut conds);
    let engine = BackwardChainEngine::new(vec![], &ds);
    Replayer { eng: &engine, max_branches: 100 }
      .replay(&conds, Bindings::new())
      .unwrap()
  }

  #[test]
  fn replay_stuck_builtin_records_stuck_without_panic() {
    let out = replay("{ ?x :p ?v . ?y math:greaterThan 5 } => { ?x :q :yes } .", &[("a", "p", "b")]);
    assert!(out.solutions.is_empty());
    assert_eq!(out.branches.len(), 1);
    let b = &out.branches[0];
    assert_eq!((b.at, b.done.as_slice()), (1, [0].as_slice()));
    assert!(matches!(&b.death, Death::Stuck { needs } if needs == &["?y".to_string()]), "{:?}", b.death);
  }

  #[test]
  fn replay_pattern_death_requires_match_and_merge() {
    // `:a :q :c` is an answer of `?x :q ?x` that does not match (?x twice).
    let out = replay("{ ?x :q ?x } => { ?x :r :yes } .", &[("a", "q", "c")]);
    assert!(out.solutions.is_empty());
    assert_eq!(out.branches.len(), 1);
    assert_eq!(out.branches[0].at, 0);
    assert!(matches!(&out.branches[0].death, Death::Pattern(_)), "{:?}", out.branches[0].death);
  }
}
