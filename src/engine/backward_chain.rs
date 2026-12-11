//! Goal-directed (backward-chaining) inference.
//!
//! This is the goal-directed dual of the forward Rete engine: instead of
//! pushing every derivable triple to fixpoint, [`BackwardChainEngine::prove`]
//! answers a *specific* goal pattern on demand.
//!
//! # Why this is simple here
//!
//! `retox` is Datalog-shaped, not full N3 (rules are range-restricted and the
//! query API is position-independent). As a consequence every goal position is
//! **concrete or wildcard** — never a shared unknown — so `prove` always
//! returns *ground* triples and the substitution is always
//! `Variable -> concrete Term` (the existing [`Bindings`]). No general unifier
//! or `Substitution` type is needed; we reuse `TriplePattern::matches`,
//! `Bindings::merge`, and `TriplePattern::apply`/`instantiate` directly.
//!
//! # Phase status
//!
//! **P1 (this file): oracle + single non-recursive rule.** `prove` answers from
//! the fact oracle (the underlying [`Dataset`]) *and* a rule step: each
//! candidate rule is standardized apart, its head bound to the goal, and its
//! body proven left-to-right as a conjunction (`prove_conjunction` over
//! [`Condition`]s). Recursion is not yet safe — the recursive OWL rules need the
//! P2 memo table for termination, and builtin body conjuncts are deferred to P3.
//! The conjunctive body proof iterating `Vec<Condition>` (rather than the old
//! `Vec<TriplePattern>`) is also the structural half of the load-set-7 migrate.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

use oxrdf::{Literal, NamedNode, NamedOrBlankNode, Term, Triple};
use rustc_hash::FxHashMap;

use crate::engine::forward_chain::{DEFAULT_MAX_ROUNDS, EngineError};
use crate::model::dataset::Dataset;
use crate::engine::rete::builtin_filter::{AggFailure, aggregate_of, eval_builtin, is_builtin_predicate, BuiltinOutcome, Now, UnitMeta};
use crate::model::pattern::Bindings;
use crate::rules::model::{AggOp, BuiltinCall, Condition, PathCond, skolemize};
use crate::rules::path::{Label, Nfa};
use crate::{PatternTerm, Rule, TriplePattern, Variable};

/// The goal-directed inference engine.
///
/// Borrows a fact oracle (`oracle`) and owns a copy of the rule set, indexed by
/// head predicate for candidate lookup in later phases. In P0 only `oracle` is
/// consulted; the remaining fields are populated by [`new`](Self::new) so that
/// P1/P2 can build on them.
pub struct BackwardChainEngine<'a, D: Dataset> {
  /// Rules indexed by the predicate IRI of a conclusion (head) pattern, for
  /// candidate lookup when the goal predicate is concrete.
  rules_by_head_pred: FxHashMap<NamedNode, Vec<Rule>>,
  /// Rules whose head predicate is a variable (no concrete key): a catch-all
  /// bucket that must be tried for every goal.
  var_head_rules: Vec<Rule>,
  /// Unsplit [`Rule::frontier`] of every rule with existentials, keyed by rule
  /// name: a per-conclusion part (see [`new`](Self::new)) sees a smaller
  /// frontier than the Rete, which would mint a different Skolem bnode.
  // ponytail: keyed by name; two same-named existential rules collide (Rete
  // names are unique, strata/quantified sets assumed so). Upgrade: carry
  // `(Rule, Vec<Variable>)` in the head index.
  skolem_frontier: FxHashMap<String, Vec<Variable>>,
  /// The fact oracle: the leaf source of ground answers.
  pub(super) oracle: &'a D,
  /// Memo table for tabled resolution (termination + completeness on
  /// recursive rules). Keyed by canonicalized goal. Live as of P2: consulted
  /// and populated by [`prove`](Self::prove).
  table: RefCell<FxHashMap<GoalKey, GoalEntry>>,
  /// Fresh-var counter for standardize-apart (rename rule vars per activation).
  gensym: Cell<u64>,
  /// Fixpoint round counter, monotonic across `prove` calls; stamps [`Born`].
  round: Cell<u32>,
  /// Global answer-insertion counter; stamps [`Born`] with a total order.
  clock: Cell<u64>,
  /// Path reach-set memo, keyed by start node, `PathCond` identity (pointer,
  /// never dereferenced) and walked NFA. Only used when [`rule_less`]: the
  /// oracle is then the whole answer and, borrowed `&'a`, cannot change while
  /// the engine lives (barring interior mutability in `D`), so a reach set is
  /// final. Callers build a fresh engine per solve, so the memo never outlives
  /// the dataset state it was computed on.
  ///
  /// [`rule_less`]: Self::rule_less
  path_cache: RefCell<FxHashMap<(Term, *const PathCond, Dir), Rc<Vec<Term>>>>,
  /// Hits on `path_cache`, for tests.
  path_cache_hits: Cell<usize>,
  /// Cap on [`run_to_fixpoint`](Self::run_to_fixpoint) rounds per `prove`.
  max_rounds: usize,
  /// Nesting of `resolve` expansions on the stack, bounded by
  /// [`MAX_RESOLVE_DEPTH`].
  depth: Cell<usize>,
  /// The instant `time:currentTime` evaluates to.
  pub(super) now: Now,
  /// `qudt:` unit datatype descriptions for the quantity comparisons.
  pub(super) units: UnitMeta,
}

/// Past this many nested expansions `resolve` tables a goal without expanding
/// it; the next fixpoint round expands it from depth 0. A long chain of user
/// rules is thus processed in slices instead of overflowing the stack.
/// A two-conjunct rule costs ~9.5 KB of stack per level in debug builds, so
/// 128 levels (~1.2 MB) fit a 2 MB test thread; 256 did not.
const MAX_RESOLVE_DEPTH: usize = 128;

/// Which NFA of a [`PathCond`] a cached reach set walked: `nfa` from a subject
/// or `rev` from an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Dir {
  Fwd,
  Rev,
}

/// Canonical, position-anonymous key for a goal in the memo table.
///
/// Wildcards are anonymized so that e.g. `? :parent ?` keys identically
/// regardless of the variable names used. Placeholder for P2 (tabling).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GoalKey {
  /// Per-position key: `Some(term)` for a concrete position, `None` for a
  /// wildcard (variable) position.
  positions: [Option<Term>; 3],
}

impl GoalKey {
  /// Build the canonical key for `goal`.
  ///
  /// Each position maps to `Some(term.clone())` when concrete and `None` when a
  /// wildcard (`PatternTerm::Variable`), so the key is *position-anonymous*: two
  /// goals that differ only in their variable names — e.g. `? :parent ?` and
  /// `?a :parent ?b` — produce equal keys, while differing concrete terms or a
  /// concrete-vs-wildcard mismatch in any position produce different keys.
  fn from_goal(goal: &TriplePattern) -> GoalKey {
    GoalKey {
      positions: [
        position_key(&goal.subject),
        position_key(&goal.predicate),
        position_key(&goal.object),
      ],
    }
  }

  /// Reconstruct a goal pattern from this key, for re-expansion in the C5
  /// fixpoint loop (which iterates tabled *keys*, not the original patterns).
  ///
  /// Concrete slots become `Concrete`; anonymized (`None`) slots become a
  /// placeholder wildcard variable. The variable's *name* is irrelevant — the
  /// oracle/rule steps key only on concrete-vs-wildcard, never on a goal var's
  /// name, and `from_goal` re-anonymizes — so any name round-trips to the same
  /// key.
  fn to_goal(&self) -> TriplePattern {
    TriplePattern::new(
      slot_to_term(&self.positions[0]),
      slot_to_term(&self.positions[1]),
      slot_to_term(&self.positions[2]),
    )
  }
}

/// Reconstruct a pattern term from a memo-key slot (see [`GoalKey::to_goal`]).
fn slot_to_term(slot: &Option<Term>) -> PatternTerm {
  match slot {
    Some(t) => PatternTerm::Concrete(t.clone()),
    None => PatternTerm::Variable(Variable::new("_")),
  }
}

/// Canonicalize one pattern position into a memo-key slot.
///
/// Concrete terms clone their underlying [`Term`] (a concrete predicate is
/// typically a `Term::NamedNode`); any variable collapses to `None`, discarding
/// its name.
fn position_key(term: &PatternTerm) -> Option<Term> {
  match term {
    PatternTerm::Concrete(t) => Some(t.clone()),
    PatternTerm::Variable(_) => None,
  }
}

/// When an answer first entered its entry: the fixpoint round and a global
/// insertion stamp. The derived `Ord` is lexicographic `(round, stamp)`; both
/// grow together, so it equals stamp order. Read only by `explain`, which tries
/// earliest-born premises first: an answer's first insertion was derived from
/// premises already in the table, so they are born strictly earlier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Born {
  pub(super) round: u32,
  pub(super) stamp: u64,
}

/// A memo-table entry: the answers found so far for a goal and whether its
/// evaluation has completed. Placeholder for P2 (tabling).
#[derive(Debug, Clone, Default)]
struct GoalEntry {
  /// Ground answers accumulated for this goal.
  answers: Vec<Triple>,
  /// Birth of each answer, parallel to `answers`.
  born: Vec<Born>,
  /// `true` once the goal's evaluation has run to fixpoint.
  complete: bool,
  /// Insertion order in the table: `run_to_fixpoint` expands newest (deepest)
  /// goals first, so a round carries answers all the way up a chain.
  seq: usize,
}

impl GoalEntry {
  /// Dedup-insert a ground answer, preserving discovery order.
  ///
  /// Returns `true` iff `triple` was not already present (a *new* answer was
  /// added) — the changed-flag C5's fixpoint loop needs to know whether a round
  /// made progress. Dedup is by value against the ordered `answers` vec, which
  /// stays small enough for a linear `contains` scan. A new answer is stamped
  /// with `round` and the next tick of `clock` (see [`Born`]).
  fn insert_answer(&mut self, triple: Triple, round: u32, clock: &Cell<u64>) -> bool {
    if self.answers.contains(&triple) {
      false
    } else {
      self.answers.push(triple);
      let stamp = clock.get();
      clock.set(stamp + 1);
      self.born.push(Born { round, stamp });
      true
    }
  }

  /// Mark this goal's evaluation as run to fixpoint (its in-progress marker
  /// becomes a completed entry). Called by C5's fixpoint driver on quiescence.
  fn mark_complete(&mut self) {
    self.complete = true;
  }

  /// Whether this goal's evaluation has completed. Consulted by C5's fixpoint
  /// driver and by `prove`'s cached-path check.
  fn is_complete(&self) -> bool {
    self.complete
  }
}

impl<'a, D: Dataset> BackwardChainEngine<'a, D> {
  /// Every rule of the engine (both head indices), lifted builtins included.
  pub(crate) fn all_rules(&self) -> impl Iterator<Item = &Rule> {
    self.rules_by_head_pred.values().flatten().chain(&self.var_head_rules)
  }

  /// Builds an engine over the given rules and fact oracle.
  ///
  /// Rules are indexed by the predicate of their (first) conclusion head:
  /// rules with a concrete head predicate go in [`rules_by_head_pred`], rules
  /// with a variable head predicate go in [`var_head_rules`]. The index is not
  /// consulted in P0 but is built here so later phases need no re-indexing.
  pub fn new(rules: Vec<Rule>, oracle: &'a D) -> Self {
    let mut rules_by_head_pred: FxHashMap<NamedNode, Vec<Rule>> = FxHashMap::default();
    let mut var_head_rules: Vec<Rule> = Vec::new();
    let mut skolem_frontier: FxHashMap<String, Vec<Variable>> = FxHashMap::default();

    for mut rule in rules {
      // A builtin written as a plain triple (`?x math:lessThan ?y`, the W3C
      // form) arrives as a `Condition::Pattern`; only the list-subject form is
      // a `Condition::Builtin` from the loader. The Rete recognises both, so
      // lift the triple form here too, or it would be proven as a data subgoal
      // that no fact ever matches.
      lift_triple_builtins(&mut rule.conditions);
      if !rule.existentials.is_empty() {
        let prev = skolem_frontier.insert(rule.name.clone(), rule.frontier());
        debug_assert!(prev.is_none(), "duplicate existential rule name '{}'", rule.name);
      }
      // Indexing keys on the *first* conclusion's predicate only, so a
      // multi-conclusion rule (N3 `=> { a . b }`) is split into one rule per
      // conclusion: same name, body and existentials. Skolem terms stay those
      // of the whole rule through `skolem_frontier`.
      let parts = if rule.conclusions.len() <= 1 {
        vec![rule]
      } else {
        std::mem::take(&mut rule.conclusions)
          .into_iter()
          .map(|c| Rule { conclusions: vec![c], ..rule.clone() })
          .collect()
      };
      for rule in parts {
        debug_assert!(
          rule.conclusions.len() <= 1,
          "rule '{}' has {} conclusions; head index keys only the first \
           (see backward_chain::new)",
          rule.name,
          rule.conclusions.len()
        );
        match head_predicate(&rule) {
          Some(pred) => rules_by_head_pred.entry(pred).or_default().push(rule),
          None => var_head_rules.push(rule),
        }
      }
    }

    Self {
      rules_by_head_pred,
      var_head_rules,
      skolem_frontier,
      oracle,
      table: RefCell::new(FxHashMap::default()),
      gensym: Cell::new(0),
      round: Cell::new(0),
      clock: Cell::new(0),
      path_cache: RefCell::new(FxHashMap::default()),
      path_cache_hits: Cell::new(0),
      max_rounds: DEFAULT_MAX_ROUNDS,
      depth: Cell::new(0),
      now: Now::default(),
      units: UnitMeta::default(),
    }
  }

  /// Use `now` for `time:currentTime` (default: a fresh clock read on first use).
  pub fn with_now(mut self, now: Now) -> Self {
    self.now = now;
    self
  }

  /// Use `units` to resolve unit datatypes outside the built-in table.
  pub(crate) fn with_units(mut self, units: UnitMeta) -> Self {
    self.units = units;
    self
  }

  /// Cap fixpoint rounds per `prove` (default [`DEFAULT_MAX_ROUNDS`]).
  pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
    self.max_rounds = max_rounds;
    self
  }

  /// No rules: the stratum `solve_heads` mode, where `resolve` is the frozen
  /// oracle and results are final.
  fn rule_less(&self) -> bool {
    self.rules_by_head_pred.is_empty() && self.var_head_rules.is_empty()
  }

  /// Enumerate all ground triples that satisfy `goal`.
  ///
  /// Each goal position is concrete or a wildcard (a `PatternTerm::Variable`,
  /// which matches anything). The returned triples are ground and deduplicated.
  ///
  /// **P2: tabled with fixpoint completion (C5).** The memo
  /// [`table`](Self::table) makes recursion terminate; an outer round loop makes
  /// it *complete* on transitive closure.
  ///
  /// This is the **top-level entry**. A goal already driven to completeness by a
  /// prior call returns its cached answers directly. Otherwise it seeds the table
  /// with one expansion pass ([`resolve`](Self::resolve), which transitively
  /// seeds every subgoal too) and then runs [`run_to_fixpoint`](Self::run_to_fixpoint)
  /// to re-drive all in-progress goals across rounds until quiescence.
  ///
  /// Recursive subgoals do **not** re-enter here — [`prove_conjunction`] calls
  /// [`resolve`](Self::resolve) (a single pass with the cycle cutoff), so the
  /// round loop is driven from exactly one place.
  ///
  /// A single pass alone is *sound* and *terminating* but not *complete*: a
  /// recursive goal returns before its own later-discovered answers feed back
  /// into callers. The round loop closes that gap — each round re-expands every
  /// tabled goal, so a subgoal's grown answer set propagates into its parents on
  /// the next round; quiescence (a full round adding nothing) means closure.
  ///
  /// Fails with [`EngineError::NoFixpoint`] past `max_rounds` rounds (rules
  /// inventing terms); partial answers are never returned.
  pub fn prove(&self, goal: &TriplePattern) -> Result<Vec<Triple>, EngineError> {
    let key = GoalKey::from_goal(goal);

    // Cached: a prior `prove` already drove this goal to completeness, so its
    // answer set is final. (An incomplete entry, if any, is re-driven below.)
    if let Some(answers) = self
      .table
      .borrow()
      .get(&key)
      .filter(|e| e.is_complete())
      .map(|e| e.answers.clone())
    {
      return Ok(answers);
    }

    // Seed one expansion pass for this goal and every subgoal it reaches, then
    // drive rounds to fixpoint and return the top goal's final answers.
    self.resolve(goal);
    self.run_to_fixpoint()?;
    Ok(
      self
        .table
        .borrow()
        .get(&key)
        .map(|e| e.answers.clone())
        .unwrap_or_default(),
    )
  }

  /// Single-pass subgoal resolver: the recursion-safe core called by
  /// [`prove_conjunction`] and by [`prove`](Self::prove) to seed the table.
  ///
  /// On entry the goal is canonicalized to a [`GoalKey`] and looked up:
  ///
  /// - a **present** entry returns its current `answers` *without recursing* —
  ///   for a complete entry the final set, for an in-progress one the **cycle
  ///   cutoff** that breaks recursion when a goal already on the stack is
  ///   re-entered (the partial answers known so far).
  /// - an **absent** entry is marked in-progress (so a re-entry hits the cutoff),
  ///   then expanded once ([`expand_once`](Self::expand_once)). It is **not**
  ///   marked complete here — completeness is the fixpoint's call.
  /// - past [`MAX_RESOLVE_DEPTH`] nested expansions the entry is installed but
  ///   not expanded: the table grew, so `run_to_fixpoint` runs another round
  ///   and expands it from depth 0.
  ///
  /// `RefCell` discipline: every table borrow is read/written under a short scope
  /// and dropped before the oracle/rule steps run, because `rule_step` recurses
  /// into `resolve` and holding a borrow across that recursion would panic with
  /// `already borrowed`.
  pub(super) fn resolve(&self, goal: &TriplePattern) -> Vec<Triple> {
    let key = GoalKey::from_goal(goal);

    // Present → return current answers without recursing. Borrow dropped here.
    if let Some(answers) = self.table.borrow().get(&key).map(|e| e.answers.clone()) {
      return answers;
    }
    // Absent: install an in-progress marker so a recursive re-entry of this goal
    // hits the cutoff above instead of looping. Drop the borrow before recursing.
    {
      let mut table = self.table.borrow_mut();
      let seq = table.len();
      table.insert(key.clone(), GoalEntry { seq, ..GoalEntry::default() });
    }
    let depth = self.depth.get();
    if depth >= MAX_RESOLVE_DEPTH {
      return Vec::new();
    }

    // No early return between the increment and the decrement.
    self.depth.set(depth + 1);
    self.expand_once(&key, goal);
    self.depth.set(depth);
    self
      .table
      .borrow()
      .get(&key)
      .map(|e| e.answers.clone())
      .expect("in-progress entry was just inserted and is never removed")
  }

  /// Run one expansion pass for `goal` (oracle step + rule step) and fold every
  /// ground triple into the already-present entry under `key`. Returns `true`
  /// iff a *new* answer was added — the changed-flag the fixpoint loop ORs to
  /// decide whether to run another round.
  ///
  /// No table borrow is held across the oracle/rule steps (they recurse through
  /// `resolve`); the borrow is taken only to fold the collected triples.
  fn expand_once(&self, key: &GoalKey, goal: &TriplePattern) -> bool {
    // Collect ground triples while holding NO table borrow.
    let mut seen: HashSet<Triple> = HashSet::new();
    let mut answers: Vec<Triple> = Vec::new();
    self.oracle_step(goal, &mut seen, &mut answers);
    self.rule_step(goal, &mut seen, &mut answers);

    // Re-borrow to fold this pass's triples into the entry's dedup answer set.
    let mut table = self.table.borrow_mut();
    let entry = table
      .get_mut(key)
      .expect("entry must be present before expand_once");
    let mut changed = false;
    for triple in answers {
      changed |= entry.insert_answer(triple, self.round.get(), &self.clock);
    }
    changed
  }

  /// Drive the tabled goals to fixpoint, then mark them complete (C5).
  ///
  /// Invariant: each round re-expands every *incomplete* tabled goal and ORs
  /// each [`expand_once`](Self::expand_once) result into `changed`. `changed`
  /// thus means "some tabled entry gained a new answer this round". While it
  /// holds we loop again, because a new answer in one goal can become derivable
  /// in another (the transitive-closure propagation). When a full round adds
  /// nothing anywhere (`!changed`), no further answer is derivable — the table
  /// is at its closure, so every entry is marked **complete**.
  ///
  /// `RefCell` discipline / mutation-during-iteration: the set of tabled goals
  /// can *grow* mid-round (a subgoal first reached this round gets its own
  /// entry, created and seeded inside `resolve`). We snapshot the keys to
  /// process under a short borrow and drop it before expanding — never iterate a
  /// live borrow while `expand_once` inserts. New keys roll into the next round.
  ///
  /// We loop again if **either** a snapshotted entry gained an answer (`changed`)
  /// **or** the table grew (a new entry appeared). The size check is essential:
  /// a new entry's *seed* growth happens inside `resolve`, whose return is
  /// discarded, so it is invisible to `changed`. Without it the loop could break
  /// — and `mark_complete` a still-partial fresh entry — the same round it was
  /// born, losing answers that depend on re-driving it. Entries are never
  /// removed before completion, so the count is monotonic and a strict increase
  /// uniquely signals "new goal reached". Both signals are bounded when the
  /// rules invent no terms, or only deterministic Skolem bnodes of jointly
  /// acyclic rules (finitely many distinct `GoalKey`s, monotone answer
  /// sets), so the loop terminates; when they do (a `math:sum` counter), the
  /// `max_rounds` cap fails with [`EngineError::NoFixpoint`].
  ///
  /// Keys are expanded newest first: a goal tabled after its parent is usually
  /// its subgoal, so answers climb a whole chain in one round.
  fn run_to_fixpoint(&self) -> Result<(), EngineError> {
    let mut rounds = 0;
    loop {
      rounds += 1;
      self.round.set(self.round.get() + 1);
      if rounds > self.max_rounds {
        return Err(EngineError::NoFixpoint { rounds: self.max_rounds });
      }
      // Snapshot incomplete keys (complete entries are closed — re-expanding
      // them is wasted work and would never change `changed`).
      let mut keys: Vec<(usize, GoalKey)> = self
        .table
        .borrow()
        .iter()
        .filter(|(_, e)| !e.is_complete())
        .map(|(k, e)| (e.seq, k.clone()))
        .collect();
      keys.sort_unstable_by(|a, b| b.0.cmp(&a.0));
      let len_before = self.table.borrow().len();

      let mut changed = false;
      for (_, key) in &keys {
        changed |= self.expand_once(key, &key.to_goal());
      }
      // `changed` misses entries first created (and seeded) this round; the size
      // increase catches them. See the doc-comment's invariant.
      if !changed && self.table.borrow().len() == len_before {
        break;
      }
    }

    // Quiescence ⇒ closure: mark every (still-incomplete) entry complete so the
    // next `prove` of any of them hits the cached path.
    for entry in self.table.borrow_mut().values_mut() {
      if !entry.is_complete() {
        entry.mark_complete();
      }
    }
    Ok(())
  }

  /// Step 1 of `prove`: ask the oracle for ground facts matching the goal's
  /// concrete positions, appending each fresh answer to `answers`.
  ///
  /// A goal whose concrete position is invalid for its RDF role (e.g. a literal
  /// in subject position) can match nothing, so we short-circuit to no answers.
  fn oracle_step(
    &self,
    goal: &TriplePattern,
    seen: &mut HashSet<Triple>,
    answers: &mut Vec<Triple>,
  ) {
    // Resolve each concrete position to the role its RDF position requires.
    // `Err(())` means "concrete but role-invalid" → the goal is unsatisfiable.
    let subject = match concrete_subject(&goal.subject) {
      Ok(s) => s,
      Err(()) => return,
    };
    let predicate = match concrete_predicate(&goal.predicate) {
      Ok(p) => p,
      Err(()) => return,
    };
    let object = concrete_object(&goal.object);

    for quad in self.oracle.quads_matching(
      subject.as_ref().map(|s| s.as_ref()),
      predicate.as_ref().map(|p| p.as_ref()),
      object.as_ref().map(|o| o.as_ref()),
      None,
    ) {
      let quad = match quad {
        Ok(q) => q,
        // The oracle iterator can surface storage errors; a fact we cannot read
        // is not an answer. Skip it rather than panicking inside `prove`.
        Err(_) => continue,
      };
      let triple = Triple::new(quad.subject, quad.predicate, quad.object);
      if seen.insert(triple.clone()) {
        answers.push(triple);
      }
    }
  }

  /// Step 2 of `prove`: for each candidate rule, bind its head to the goal,
  /// prove the body left-to-right, and instantiate the head into a ground
  /// answer for every full-body solution.
  ///
  /// **P1: single non-recursive rule.** Each candidate is *standardized apart*
  /// (its variables renamed per activation) before binding, so the same
  /// source-level name at two activations or two recursion depths cannot
  /// false-merge through the name-keyed [`Bindings`]. The active rule sets here
  /// (`rdfs2-domain` / `rdfs3-range`) are non-recursive — left-to-right body
  /// proof binds the property variable before the generic `?x ?p ?y` conjunct,
  /// so that conjunct carries a concrete predicate and matches no rule head.
  /// Genuinely recursive rules (`owl-transitive`) need the P2 memo table for
  /// termination and are not exercised in this phase.
  fn rule_step(&self, goal: &TriplePattern, seen: &mut HashSet<Triple>, answers: &mut Vec<Triple>) {
    for rule in self.candidate_rules(goal) {
      let renamed = self.standardize_apart(rule);
      // P1 indexes only single-conclusion rules (see `new`); a headless rule
      // derives nothing.
      let Some(head) = renamed.conclusions.first() else {
        continue;
      };
      // Seed bindings by binding the head to the goal. `None` = a concrete head
      // position conflicts with a concrete goal position → this rule cannot
      // contribute, skip it.
      let Some(seed) = bind_head_to_goal(head, goal, &renamed.existentials) else {
        continue;
      };
      let skolem = !renamed.existentials.is_empty();
      // ponytail: a concrete-bnode goal leaves the frontier unseeded, so the
      // body is enumerated in full per such goal; seed from the bnode if slow.
      for solution in self.prove_conjunction(&renamed.conditions, seed) {
        let solution = self.bind_existentials(&renamed, solution);
        // Range restriction binds every other head var from the body and
        // existentials are bound just above, so `instantiate` only returns
        // `None` on an RDF role violation (e.g. a literal bound into subject
        // position) — skip those rather than panic. An existential position
        // was left unseeded, so a concrete goal there is checked here.
        if let Some(triple) = head.instantiate(&solution).filter(|t| !skolem || fits(goal, t))
          && seen.insert(triple.clone())
        {
          answers.push(triple);
        }
      }
    }
  }

  /// Rules whose head could unify with `goal`.
  ///
  /// A concrete goal predicate selects the rules keyed under it **plus** every
  /// variable-head rule (whose head predicate matches any goal); a wildcard
  /// goal predicate selects all rules. The active rule sets have no
  /// variable-head rules, but the union is built now so the all-wildcard P5
  /// goal (`?s ?p ?o`) is handled without a later shape change.
  pub(super) fn candidate_rules(&self, goal: &TriplePattern) -> Vec<&Rule> {
    match &goal.predicate {
      PatternTerm::Concrete(Term::NamedNode(pred)) => self
        .rules_by_head_pred
        .get(pred)
        .into_iter()
        .flatten()
        .chain(self.var_head_rules.iter())
        .collect(),
      // A concrete non-IRI predicate can never match a triple head; only
      // variable-head rules remain in play.
      PatternTerm::Concrete(_) => self.var_head_rules.iter().collect(),
      PatternTerm::Variable(_) => self
        .rules_by_head_pred
        .values()
        .flatten()
        .chain(self.var_head_rules.iter())
        .collect(),
    }
  }

  /// Rename every variable in `rule` (conditions **and** conclusions) with one
  /// fresh `#<gensym>` suffix shared across the whole rule activation.
  ///
  /// `#` is forbidden in the N3 lexer, so a renamed variable can never collide
  /// with a user-authored name. Using the *same* suffix for the whole rule is
  /// essential: a body var `x#7` and the head var it grounds must keep the same
  /// name, or `instantiate` would see the head var as unbound and the rule would
  /// silently derive nothing.
  pub(super) fn standardize_apart(&self, rule: &Rule) -> Rule {
    let n = self.gensym.get();
    self.gensym.set(n + 1);
    let suffix = format!("{GENSYM_SEP}{n}");

    let conditions = rule
      .conditions
      .iter()
      .map(|c| rename_condition(c, &suffix))
      .collect();
    let conclusions = rule
      .conclusions
      .iter()
      .map(|p| p.map_vars(&|v| Variable::new(format!("{}{suffix}", v.0))))
      .collect();
    Rule {
      name: rule.name.clone(),
      conditions,
      conclusions,
      existentials: rule.existentials.iter().map(|v| Variable::new(format!("{}{suffix}", v.0))).collect(),
      synthetic: rule.synthetic,
    }
  }

  /// `sol` (a body solution of `renamed`, a [`standardize_apart`] copy) with
  /// every existential bound to the forward engine's Skolem bnode: `skolemize`
  /// on the original rule name, labels, unsplit frontier and its values.
  ///
  /// [`standardize_apart`]: Self::standardize_apart
  pub(super) fn bind_existentials(&self, renamed: &Rule, sol: Bindings) -> Bindings {
    let Some(first) = renamed.existentials.first() else {
      return sol;
    };
    let suffix = &first.0[original_name(&first.0).len()..];
    // No fallback to `renamed.frontier()`: on a split part it is smaller, so a
    // gap would silently mint a bnode the Rete never does.
    let frontier = self
      .skolem_frontier
      .get(&renamed.name)
      .expect("existential rule frontier recorded in new");
    let mut plain = Bindings::new();
    for f in frontier {
      if let Some(t) = sol.get(&Variable::new(format!("{}{suffix}", f.0))) {
        plain.bind(f, t.clone());
      }
    }
    let originals: Vec<Variable> =
      renamed.existentials.iter().map(|v| Variable::new(original_name(&v.0))).collect();
    let sk = skolemize(&renamed.name, &originals, frontier, &plain);
    let mut out = sol;
    for (o, r) in originals.iter().zip(&renamed.existentials) {
      out.bind(r, sk.get(o).expect("skolemize binds every existential").clone());
    }
    out
  }

  /// All bindings satisfying `conds`, starting from empty bindings. Used by
  /// the stratum loop with `rules = vec![]` over a saturated oracle.
  pub(crate) fn solve(&self, conds: &[Condition]) -> Vec<Bindings> {
    // Raw rule bodies: lift triple-form builtins as `new` does for its rules.
    let mut conds = conds.to_vec();
    lift_triple_builtins(&mut conds);
    self.prove_conjunction(&conds, Bindings::new())
  }

  /// Earliest birth of every tabled answer (min over all entries). Explain
  /// only, off the hot path.
  pub(super) fn answer_births(&self) -> FxHashMap<Triple, Born> {
    let mut out: FxHashMap<Triple, Born> = FxHashMap::default();
    for entry in self.table.borrow().values() {
      for (t, b) in entry.answers.iter().zip(&entry.born) {
        out.entry(t.clone()).and_modify(|old| *old = (*old).min(*b)).or_insert(*b);
      }
    }
    out
  }

  /// Number of tabled goals (explain refreshes its births map when it grows).
  pub(super) fn table_len(&self) -> usize {
    self.table.borrow().len()
  }

  /// Prove a conjunctive rule body, threading `bindings`, with skip-until-bound
  /// builtin scheduling.
  ///
  /// Pattern conjuncts prove left-to-right: each is partially instantiated with
  /// the bindings so far ([`apply`](TriplePattern::apply)), recursively proven
  /// as a subgoal, then re-matched against each ground answer to extend the
  /// bindings. Returns one [`Bindings`] per full-body solution.
  ///
  /// Builtin conjuncts are evaluated in place via [`eval_builtin`], but only
  /// once their inputs are resolvable ([`builtin_ready`]). A not-yet-ready
  /// builtin at the head is **deferred**: we pick the first *processable*
  /// conjunct (any pattern, or a ready builtin) and recurse on the remaining
  /// conjuncts with order otherwise preserved. This lets a builtin appear
  /// before the conjunct that produces its inputs. The three builtin outcomes:
  /// [`BuiltinOutcome::Bind`] extends the bindings and recurses;
  /// [`BuiltinOutcome::Pass`] recurses unchanged; [`BuiltinOutcome::Fail`]
  /// prunes the branch. If every remaining conjunct is a not-ready builtin
  /// (inputs that never bind), the branch is malformed: debug-assert loudly,
  /// then prune in release.
  ///
  /// Quantified conjuncts (`NotIncludes` / `Aggregate` / `ForAll`) run only once
  /// nothing else is processable, so every outer variable their formula shares
  /// is bound; formula-only variables stay local to the inner proof. They are
  /// sound only when the formula's subgoals are complete — i.e. over a
  /// saturated oracle with no rule deriving them (stratified evaluation). A
  /// single `resolve` pass on a recursive goal is not complete.
  pub(super) fn prove_conjunction(&self, conds: &[Condition], bindings: Bindings) -> Vec<Bindings> {
    let mut h = Solve { eng: self, out: Vec::new() };
    match self.walk_conjunction(&mut h, conds, Remaining::all(conds.len()), bindings, ()) {
      Ok(()) => h.out,
      Err(e) => match e {},
    }
  }

  /// The conjunct step shared by [`prove_conjunction`](Self::prove_conjunction)
  /// and the why-not replay: [`pick_conjunct`] among `rem`, evaluate it under
  /// `b`, recurse on the rest. `h` supplies subgoal answers and quantifier
  /// solutions and is told of every solution and dead branch.
  pub(super) fn walk_conjunction<H: ConjunctHooks>(
    &self,
    h: &mut H,
    conds: &[Condition],
    rem: Remaining<'_>,
    mut b: Bindings,
    trail: H::Trail,
  ) -> Result<(), H::Err> {
    if h.exhausted() {
      return Ok(());
    }
    if rem.len() == 0 {
      h.on_solution(b);
      return Ok(());
    }
    let Some(k) = pick_conjunct(rem.len(), |k| &conds[rem.nth(k)], &b) else {
      // Only not-yet-ready builtins remain: their inputs never bind.
      h.dead_stuck(&trail, rem.nth(0), b, conds, rem);
      return Ok(());
    };
    let i = rem.nth(k);
    let taken = Taken { idx: i, prev: rem.taken };
    let rest = Remaining { n: rem.n, depth: rem.depth + 1, taken: Some(&taken) };
    let mut next = h.advance(&trail, i);

    match &conds[i] {
      Condition::Pattern(p) => {
        let sub = p.apply(&b);
        let mut any = false;
        for answer in h.answers(&sub)? {
          if let Some(merged) = sub.matches(&answer).and_then(|extra| b.merge(&extra)) {
            any = true;
            self.walk_conjunction(h, conds, rest, merged, next.clone())?;
          }
        }
        if !any {
          h.dead_pattern(&trail, i, b, sub);
        }
      }
      Condition::Builtin(call) => match eval_builtin(call, &b, &self.now, &self.units) {
        BuiltinOutcome::Pass => self.walk_conjunction(h, conds, rest, b, next)?,
        // `bind` leaves `b` unchanged on a conflict.
        BuiltinOutcome::Bind(var, term) => {
          if b.bind(&var, term) {
            h.on_builtin_bind(&mut next, call, var);
            self.walk_conjunction(h, conds, rest, b, next)?;
          } else {
            h.dead_builtin(&trail, i, b, call);
          }
        }
        BuiltinOutcome::Fail => h.dead_builtin(&trail, i, b, call),
      },
      Condition::NotIncludes { formula } => match h.solve(formula, &b)?.into_iter().next() {
        None => self.walk_conjunction(h, conds, rest, b, next)?,
        Some(solution) => h.dead_negation(&trail, i, b, formula, solution),
      },
      Condition::Aggregate { op, select, formula, out: target } => {
        let vals = agg_values(*op, select, &h.solve(formula, &b)?);
        let set_size = vals.len();
        match aggregate_term(*op, &vals, &self.units) {
          Err(e) => h.dead_aggregate(&trail, i, b, *op, target, set_size, Err(&e)),
          Ok(n) => match target {
            PatternTerm::Concrete(t) if *t == n => self.walk_conjunction(h, conds, rest, b, next)?,
            PatternTerm::Variable(v) if b.get(v).is_none_or(|x| *x == n) => {
              b.bind(v, n);
              h.on_aggregate_bind(&mut next, v, *op, b.get(v).expect("just bound"), set_size);
              self.walk_conjunction(h, conds, rest, b, next)?;
            }
            _ => h.dead_aggregate(&trail, i, b, *op, target, set_size, Ok(&n)),
          },
        }
      }
      Condition::ForAll { domain, body } => {
        let mut holds = true;
        for row in h.solve(domain, &b)? {
          if !h.forall_row(&trail, i, &b, body, row)? {
            holds = false;
            break;
          }
        }
        if holds {
          self.walk_conjunction(h, conds, rest, b, next)?;
        }
      }
      Condition::Path { subject, path, object } => {
        let (s, o) = (bound_term(subject, &b), bound_term(object, &b));
        let mut any = false;
        for (ps, po) in self.eval_path(s.as_ref(), path, o.as_ref()) {
          // `bind` rejects a conflict, so `?x p+ ?x` keeps only equal ends.
          let mut merged = b.clone();
          if bind_end(subject, ps, &mut merged) && bind_end(object, po, &mut merged) {
            any = true;
            self.walk_conjunction(h, conds, rest, merged, next.clone())?;
          }
        }
        if !any {
          h.dead_path(&trail, i, b, subject, path, object);
        }
      }
    }
    Ok(())
  }

  /// Every `(subject, object)` pair joined by `path`, given the ends already
  /// bound (`None` = free). Deduplicated.
  ///
  /// Starts from the bound side: the forward NFA from a bound subject, else the
  /// reversed NFA from a bound object (pairs swapped back). With both ends
  /// bound it is an existence check that stops at the first hit. With both
  /// free it starts from every node the path's first steps can leave, which
  /// misses only the zero-length pairs of a nullable path (`validate` rejects
  /// that case).
  pub(super) fn eval_path(
    &self,
    subject: Option<&Term>,
    path: &PathCond,
    object: Option<&Term>,
  ) -> Vec<(Term, Term)> {
    match (subject, object) {
      (Some(s), Some(o)) => {
        // Reuse a full forward reach set if one is cached; never cache the
        // early-exit result, it is truncated.
        let cached = self.path_cache_get(&(s.clone(), path as *const PathCond, Dir::Fwd));
        let hit = match cached {
          Some(reach) => reach.contains(o),
          None => !self.path_reach(&path.nfa, s, Some(o)).is_empty(),
        };
        if hit { vec![(s.clone(), o.clone())] } else { Vec::new() }
      }
      (Some(s), None) => {
        self.cached_reach(path, Dir::Fwd, s).iter().map(|o| (s.clone(), o.clone())).collect()
      }
      (None, Some(o)) => {
        self.cached_reach(path, Dir::Rev, o).iter().map(|s| (s.clone(), o.clone())).collect()
      }
      (None, None) => {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for s in self.path_start_nodes(&path.nfa) {
          for o in self.cached_reach(path, Dir::Fwd, &s).iter() {
            let pair = (s.clone(), o.clone());
            if seen.insert(pair.clone()) {
              out.push(pair);
            }
          }
        }
        out
      }
    }
  }

  /// The full reach set of `start` along `path` (`dir` picks `nfa` or `rev`),
  /// memoized in `path_cache` in rule-less mode only.
  fn cached_reach(&self, path: &PathCond, dir: Dir, start: &Term) -> Rc<Vec<Term>> {
    let nfa = match dir {
      Dir::Fwd => &path.nfa,
      Dir::Rev => &path.rev,
    };
    if !self.rule_less() {
      return Rc::new(self.path_reach(nfa, start, None));
    }
    let key = (start.clone(), path as *const PathCond, dir);
    if let Some(reach) = self.path_cache_get(&key) {
      return reach;
    }
    let reach = Rc::new(self.path_reach(nfa, start, None));
    self.path_cache.borrow_mut().insert(key, Rc::clone(&reach));
    reach
  }

  /// A cached reach set, counting the hit; always `None` in rule-ful mode.
  fn path_cache_get(&self, key: &(Term, *const PathCond, Dir)) -> Option<Rc<Vec<Term>>> {
    if !self.rule_less() {
      return None;
    }
    let reach = self.path_cache.borrow().get(key).cloned()?;
    self.path_cache_hits.set(self.path_cache_hits.get() + 1);
    Some(reach)
  }

  /// Iterative BFS over `(node, state)` from `(start, nfa.start)`; returns the
  /// distinct nodes reached in the accept state. ε-edges go through the same
  /// `visited` set, so cycles in the graph or in the NFA terminate. With
  /// `target`, returns `[target]` as soon as it is accepted, else nothing.
  fn path_reach(&self, nfa: &Nfa, start: &Term, target: Option<&Term>) -> Vec<Term> {
    let mut visited: HashSet<(Term, usize)> = HashSet::new();
    let mut queue = std::collections::VecDeque::new();
    let mut out = Vec::new();
    visited.insert((start.clone(), nfa.start));
    queue.push_back((start.clone(), nfa.start));
    while let Some((node, state)) = queue.pop_front() {
      if state == nfa.accept {
        match target {
          Some(t) if *t == node => return vec![node],
          Some(_) => {}
          None => out.push(node.clone()),
        }
      }
      for (_, label, to) in nfa.edges.iter().filter(|(from, _, _)| *from == state) {
        for (next, _) in self.path_edges(label, &node) {
          if visited.insert((next.clone(), *to)) {
            queue.push_back((next, *to));
          }
        }
      }
    }
    // Each node is accepted at most once (`visited`), so `out` is distinct.
    out
  }

  /// The nodes one `label` step away from `node`, each with the edge triple
  /// that reached it (`None` for ε). Every lookup goes through
  /// [`resolve`](Self::resolve) so derived edges count and are tabled; `explain`
  /// reuses it to rebuild the walked path.
  pub(super) fn path_edges(&self, label: &Label, node: &Term) -> Vec<(Term, Option<Triple>)> {
    let any = |name: &str| PatternTerm::Variable(Variable::new(name));
    let at = || PatternTerm::Concrete(node.clone());
    let pred = |p: &NamedNode| PatternTerm::Concrete(p.clone().into());
    let fwd = |t: Triple| (t.object.clone(), Some(t));
    let inv = |t: Triple| (t.subject.clone().into(), Some(t));
    match label {
      Label::Eps => vec![(node.clone(), None)],
      Label::Fwd(p) => self
        .resolve(&TriplePattern::new(at(), pred(p), any("o")))
        .into_iter()
        .map(fwd)
        .collect(),
      Label::Inv(p) => self
        .resolve(&TriplePattern::new(any("s"), pred(p), at()))
        .into_iter()
        .map(inv)
        .collect(),
      Label::Neg { .. } => {
        let out = self
          .resolve(&TriplePattern::new(at(), any("p"), any("o")))
          .into_iter()
          .filter(|t| label.matches(&t.predicate, false))
          .map(fwd);
        let back = self
          .resolve(&TriplePattern::new(any("s"), any("p"), at()))
          .into_iter()
          .filter(|t| label.matches(&t.predicate, true))
          .map(inv);
        out.chain(back).collect()
      }
    }
  }

  /// Candidate start nodes for a path with both ends free: the nodes the
  /// steps leaving the ε-closure of `nfa.start` can depart from.
  fn path_start_nodes(&self, nfa: &Nfa) -> Vec<Term> {
    let mut closure = vec![nfa.start];
    let mut i = 0;
    while i < closure.len() {
      for (from, label, to) in &nfa.edges {
        if *from == closure[i] && *label == Label::Eps && !closure.contains(to) {
          closure.push(*to);
        }
      }
      i += 1;
    }
    let any = |name: &str| PatternTerm::Variable(Variable::new(name));
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (_, label, _) in nfa.edges.iter().filter(|(f, _, _)| closure.contains(f)) {
      let (p, subjects, objects) = match label {
        Label::Eps => continue,
        Label::Fwd(p) => (PatternTerm::Concrete(p.clone().into()), true, false),
        Label::Inv(p) => (PatternTerm::Concrete(p.clone().into()), false, true),
        Label::Neg { .. } => (any("p"), true, true),
      };
      for t in self.resolve(&TriplePattern::new(any("s"), p, any("o"))) {
        let ends = [subjects.then(|| t.subject.into()), objects.then_some(t.object)];
        for n in ends.into_iter().flatten() {
          if seen.insert(n.clone()) {
            out.push(n);
          }
        }
      }
    }
    out
  }
}

/// A conjunct consumed on the current path of
/// [`walk_conjunction`](BackwardChainEngine::walk_conjunction), linked through
/// the recursion's stack frames so a step allocates nothing.
pub(super) struct Taken<'t> {
  idx: usize,
  prev: Option<&'t Taken<'t>>,
}

/// The conjuncts of `0..n` not yet taken, in their original order.
#[derive(Clone, Copy)]
pub(super) struct Remaining<'t> {
  n: usize,
  depth: usize,
  taken: Option<&'t Taken<'t>>,
}

impl Remaining<'_> {
  pub(super) fn all(n: usize) -> Self {
    Remaining { n, depth: 0, taken: None }
  }

  fn len(&self) -> usize {
    self.n - self.depth
  }

  // ponytail: O(n·depth) scan per lookup; rule bodies hold a handful of conjuncts.
  pub(super) fn iter(&self) -> impl Iterator<Item = usize> + '_ {
    (0..self.n).filter(|&i| {
      std::iter::successors(self.taken, |t| t.prev).all(|t| t.idx != i)
    })
  }

  /// The `k`-th remaining conjunct.
  fn nth(&self, k: usize) -> usize {
    self.iter().nth(k).expect("k < len")
  }
}

/// What differs between [`prove_conjunction`](BackwardChainEngine::prove_conjunction)
/// and the why-not replay around the shared
/// [`walk_conjunction`](BackwardChainEngine::walk_conjunction). `Trail` is
/// per-branch state passed down the recursion. The `dead_*` hooks get the
/// conjunct index `at`, the trail and bindings at that conjunct, and what
/// failed; they default to a silent prune, so the solver builds no payload.
pub(super) trait ConjunctHooks {
  type Err;
  type Trail: Clone;
  /// Stop walking (checked on every entry).
  fn exhausted(&mut self) -> bool {
    false
  }
  /// The ground answers of a pattern subgoal.
  fn answers(&mut self, goal: &TriplePattern) -> Result<Vec<Triple>, Self::Err>;
  /// The solutions of a quantifier formula under `b`.
  fn solve(&mut self, conds: &[Condition], b: &Bindings) -> Result<Vec<Bindings>, Self::Err>;
  /// Whether a `ForAll` domain `row` extends to a `body` solution; on `false`
  /// the hook records the death itself (it owns `row`).
  fn forall_row(
    &mut self,
    trail: &Self::Trail,
    at: usize,
    b: &Bindings,
    body: &[Condition],
    row: Bindings,
  ) -> Result<bool, Self::Err>;
  fn on_solution(&mut self, b: Bindings);
  /// The trail of the branch that passed conjunct `at`.
  fn advance(&self, trail: &Self::Trail, at: usize) -> Self::Trail;
  fn on_builtin_bind(&self, _trail: &mut Self::Trail, _call: &BuiltinCall, _var: Variable) {}
  fn on_aggregate_bind(&self, _trail: &mut Self::Trail, _var: &Variable, _op: AggOp, _value: &Term, _set_size: usize) {}
  /// No conjunct of `rem` is processable (`at` = the first of them).
  fn dead_stuck(&mut self, _trail: &Self::Trail, _at: usize, _b: Bindings, _conds: &[Condition], _rem: Remaining<'_>) {}
  /// No answer of `sub` both matched and merged.
  fn dead_pattern(&mut self, _trail: &Self::Trail, _at: usize, _b: Bindings, _sub: TriplePattern) {}
  /// The builtin failed or bound a conflicting value.
  fn dead_builtin(&mut self, _trail: &Self::Trail, _at: usize, _b: Bindings, _call: &BuiltinCall) {}
  fn dead_negation(&mut self, _trail: &Self::Trail, _at: usize, _b: Bindings, _formula: &[Condition], _solution: Bindings) {}
  /// `Err`: the aggregate cannot be computed; `Ok(n)`: `n` differs from `target`.
  #[allow(clippy::too_many_arguments)]
  fn dead_aggregate(
    &mut self,
    _trail: &Self::Trail,
    _at: usize,
    _b: Bindings,
    _op: AggOp,
    _target: &PatternTerm,
    _set_size: usize,
    _value: Result<&Term, &AggFailure>,
  ) {
  }
  #[allow(clippy::too_many_arguments)]
  fn dead_path(
    &mut self,
    _trail: &Self::Trail,
    _at: usize,
    _b: Bindings,
    _subject: &PatternTerm,
    _path: &PathCond,
    _object: &PatternTerm,
  ) {
  }
}

/// The solver's hooks: patterns through `resolve`, formulas through
/// `prove_conjunction`, dead branches pruned silently.
struct Solve<'s, 'a, D: Dataset> {
  eng: &'s BackwardChainEngine<'a, D>,
  out: Vec<Bindings>,
}

impl<D: Dataset> ConjunctHooks for Solve<'_, '_, D> {
  type Err = std::convert::Infallible;
  type Trail = ();
  fn answers(&mut self, goal: &TriplePattern) -> Result<Vec<Triple>, Self::Err> {
    Ok(self.eng.resolve(goal))
  }
  fn solve(&mut self, conds: &[Condition], b: &Bindings) -> Result<Vec<Bindings>, Self::Err> {
    Ok(self.eng.prove_conjunction(conds, b.clone()))
  }
  fn forall_row(&mut self, _: &(), _: usize, _: &Bindings, body: &[Condition], row: Bindings) -> Result<bool, Self::Err> {
    Ok(!self.eng.prove_conjunction(body, row).is_empty())
  }
  fn on_solution(&mut self, b: Bindings) {
    self.out.push(b);
  }
  fn advance(&self, _: &(), _: usize) {}
  fn dead_stuck(&mut self, _: &(), at: usize, _: Bindings, conds: &[Condition], _: Remaining<'_>) {
    // Surface loudly, then prune in release builds.
    let Condition::Builtin(call) = &conds[at] else {
      unreachable!("patterns, paths and quantifiers are always processable")
    };
    debug_assert!(
      false,
      "stuck builtin '{}': no remaining conjunct is processable \
       (its inputs are never bound)",
      call.predicate
    );
  }
}

/// The values an aggregate folds over: the distinct `select` values for
/// [`AggOp::Count`], else the `select` value of each distinct solution row.
/// Pattern subgoals re-match ground answers, so rows hold no renamed
/// rule-internal variables: lazy and materialize dedupe alike.
pub(super) fn agg_values(op: AggOp, select: &Variable, sols: &[Bindings]) -> Vec<Term> {
  let mut seen_vals = HashSet::new();
  let mut seen_rows = HashSet::new();
  sols
    .iter()
    .filter(|b| op == AggOp::Count || seen_rows.insert(b.row_key()))
    .filter_map(|b| b.get(select).cloned())
    .filter(|v| op != AggOp::Count || seen_vals.insert(v.clone()))
    .collect()
}

/// The conjunct [`prove_conjunction`](BackwardChainEngine::prove_conjunction)
/// processes next among `n` conjuncts (`get(i)`): the first pattern, ready
/// builtin or path with a bound end; failing that, the first path (both ends
/// free, it enumerates its start nodes), then the first quantifier. `None`
/// when only not-ready builtins remain. Shared with the why-not replay, which
/// must die where the engine would.
pub(super) fn pick_conjunct<'c>(n: usize, get: impl Fn(usize) -> &'c Condition, b: &Bindings) -> Option<usize> {
  let ready = |c: &Condition| match c {
    Condition::Pattern(_) => true,
    Condition::Builtin(call) => builtin_ready(call, b),
    Condition::Path { subject, object, .. } => bound_term(subject, b).is_some() || bound_term(object, b).is_some(),
    _ => false,
  };
  (0..n)
    .find(|&i| ready(get(i)))
    .or_else(|| (0..n).find(|&i| matches!(get(i), Condition::Path { .. })))
    .or_else(|| (0..n).find(|&i| get(i).is_quantified()))
}

/// The order [`prove_conjunction`](BackwardChainEngine::prove_conjunction)
/// would process `conds` in, computed ahead of time (the Rete chain order):
/// repeatedly [`pick_conjunct`] against the variables bound so far, then mark
/// the chosen conjunct's variables bound (a pattern binds its vars; a ready
/// builtin has its inputs bound and binds its output in function mode).
/// `conds` must already be passed through [`lift_triple_builtins`]. A
/// well-ordered body returns `0..n` unchanged. `Err` holds the unbound
/// variables of the stuck builtins, sorted and deduped.
pub(super) fn static_order(conds: &[Condition]) -> Result<Vec<usize>, Vec<Variable>> {
  // `builtin_ready` tests that a variable is bound, never its value: any term marks it.
  let mark: Term = Literal::from(true).into();
  let mut bound = Bindings::new();
  let mut remaining: Vec<usize> = (0..conds.len()).collect();
  let mut order = Vec::with_capacity(conds.len());
  while !remaining.is_empty() {
    let Some(k) = pick_conjunct(remaining.len(), |k| &conds[remaining[k]], &bound) else {
      let mut unbound: Vec<Variable> = remaining
        .iter()
        .flat_map(|&i| conds[i].variables())
        .filter(|v| bound.get(v).is_none())
        .cloned()
        .collect();
      unbound.sort_by(|a, b| a.0.cmp(&b.0));
      unbound.dedup();
      return Err(unbound);
    };
    let i = remaining.remove(k);
    for v in conds[i].variables() {
      bound.bind(v, mark.clone());
    }
    order.push(i);
  }
  Ok(order)
}

/// The value of an aggregate over `vals` (from [`agg_values`]): the count of
/// distinct values, or the fold, with why it cannot be computed.
pub(super) fn aggregate_term(op: AggOp, vals: &[Term], units: &UnitMeta) -> Result<Term, AggFailure> {
  match op {
    AggOp::Count => Ok(Literal::from(vals.len() as i64).into()),
    AggOp::Sum | AggOp::Min | AggOp::Max | AggOp::Avg => aggregate_of(op, vals, units),
  }
}

/// The term a path end stands for under `bindings`: a constant, a bound
/// variable's value, or `None` when free.
pub(super) fn bound_term(end: &PatternTerm, bindings: &Bindings) -> Option<Term> {
  match end {
    PatternTerm::Concrete(t) => Some(t.clone()),
    PatternTerm::Variable(v) => bindings.get(v).cloned(),
  }
}

/// Bind a path end to `value`: a constant must equal it, a variable binds
/// (failing on a conflicting earlier binding).
pub(super) fn bind_end(end: &PatternTerm, value: Term, bindings: &mut Bindings) -> bool {
  match end {
    PatternTerm::Concrete(t) => *t == value,
    PatternTerm::Variable(v) => bindings.bind(v, value),
  }
}

/// Rewrite triple-form builtins (`?x math:lessThan ?y`) as
/// [`Condition::Builtin`], recursing into quantifier formulas.
pub(super) fn lift_triple_builtins(conds: &mut [Condition]) {
  for cond in conds {
    if let Condition::Pattern(p) = cond {
      if let (Some(_), PatternTerm::Concrete(Term::NamedNode(pred))) =
        (is_builtin_predicate(p), &p.predicate)
      {
        *cond = Condition::Builtin(crate::BuiltinCall {
          predicate: pred.clone(),
          args: vec![p.subject.clone()],
          output: p.object.clone(),
        });
      }
    } else {
      cond.sub_formulas_mut().for_each(lift_triple_builtins);
    }
  }
}

/// Separator of the per-activation suffix [`standardize_apart`] appends.
///
/// [`standardize_apart`]: BackwardChainEngine::standardize_apart
const GENSYM_SEP: char = '#';

/// Inverse of `standardize_apart`'s renaming: the variable's original label.
/// `#` is illegal in N3 labels, so cutting at it is safe.
pub(super) fn original_name(v: &str) -> &str {
  v.split(GENSYM_SEP).next().unwrap_or(v)
}

/// Bind a standardized-apart rule head to the goal, per position.
///
/// Weaker than unification — no var↔var case exists (the concrete-or-wildcard
/// invariant). Returns `None` when a concrete goal position conflicts with a
/// concrete head position, or puts an IRI/literal at an `existentials` one.
pub(super) fn bind_head_to_goal(
  head: &TriplePattern,
  goal: &TriplePattern,
  existentials: &[Variable],
) -> Option<Bindings> {
  let mut bindings = Bindings::new();
  [(&goal.subject, &head.subject), (&goal.predicate, &head.predicate), (&goal.object, &head.object)]
    .into_iter()
    .all(|(g, h)| bind_position(g, h, existentials, &mut bindings))
    .then_some(bindings)
}

/// Bind one head position to the corresponding goal position.
///
/// - goal Concrete / head Concrete → match iff equal, no binding.
/// - goal Concrete / head existential → only a bnode can match, left unseeded:
///   it is the Skolem term of some body solution, checked after the body.
/// - goal Concrete / head Variable → bind the head var to the goal term.
/// - goal Variable (wildcard) / head anything → leave open (the body grounds it).
fn bind_position(
  goal: &PatternTerm,
  head: &PatternTerm,
  existentials: &[Variable],
  bindings: &mut Bindings,
) -> bool {
  match (goal, head) {
    (PatternTerm::Concrete(g), PatternTerm::Concrete(h)) => g == h,
    (PatternTerm::Concrete(g), PatternTerm::Variable(v)) if existentials.contains(v) => g.is_blank_node(),
    (PatternTerm::Concrete(g), PatternTerm::Variable(v)) => bindings.bind(v, g.clone()),
    (PatternTerm::Variable(_), _) => true,
  }
}

/// Whether `t` agrees with every concrete position of `goal`. Unlike
/// `TriplePattern::matches`, repeated goal variables are not checked (same as
/// the seed binding, which never joins goal vars).
fn fits(goal: &TriplePattern, t: &Triple) -> bool {
  let ok = |g: &PatternTerm, v: Term| !matches!(g, PatternTerm::Concrete(c) if *c != v);
  ok(&goal.subject, t.subject.clone().into())
    && ok(&goal.predicate, t.predicate.clone().into())
    && ok(&goal.object, t.object.clone())
}

/// Rename every variable of a condition with `suffix`, preserving its kind.
fn rename_condition(cond: &Condition, suffix: &str) -> Condition {
  cond.map_terms(&|v| Variable::new(format!("{}{suffix}", v.0)))
}

/// The predicate IRI of a rule's head, if it is concrete.
///
/// Indexes on the first conclusion's predicate. Returns `None` when there is no
/// conclusion or the head predicate is a variable (catch-all bucket).
fn head_predicate(rule: &Rule) -> Option<NamedNode> {
  match rule.conclusions.first() {
    Some(head) => match &head.predicate {
      PatternTerm::Concrete(Term::NamedNode(n)) => Some(n.clone()),
      _ => None,
    },
    None => None,
  }
}

/// Resolve a goal's subject position to an owned `NamedOrBlankNode` filter.
///
/// `Ok(None)` = wildcard (match any subject). `Ok(Some(_))` = concrete subject.
/// `Err(())` = concrete but role-invalid (a literal subject matches nothing).
fn concrete_subject(term: &PatternTerm) -> Result<Option<NamedOrBlankNode>, ()> {
  match term {
    PatternTerm::Variable(_) => Ok(None),
    PatternTerm::Concrete(Term::NamedNode(n)) => Ok(Some(n.clone().into())),
    PatternTerm::Concrete(Term::BlankNode(b)) => Ok(Some(b.clone().into())),
    // A literal or an RDF 1.2 triple term is never a subject.
    PatternTerm::Concrete(Term::Literal(_) | Term::Triple(_)) => Err(()),
  }
}

/// Resolve a goal's predicate position to an owned `NamedNode` filter.
///
/// `Ok(None)` = wildcard. `Err(())` = concrete but role-invalid (a non-IRI
/// predicate matches nothing).
fn concrete_predicate(term: &PatternTerm) -> Result<Option<NamedNode>, ()> {
  match term {
    PatternTerm::Variable(_) => Ok(None),
    PatternTerm::Concrete(Term::NamedNode(n)) => Ok(Some(n.clone())),
    PatternTerm::Concrete(_) => Err(()),
  }
}

/// Resolve a goal's object position to an owned `Term` filter.
///
/// Any RDF term is valid in object position, so this never fails: `None` is a
/// wildcard, `Some(_)` is the concrete object.
fn concrete_object(term: &PatternTerm) -> Option<Term> {
  match term {
    PatternTerm::Variable(_) => None,
    PatternTerm::Concrete(t) => Some(t.clone()),
  }
}

/// The INPUT variables of a builtin call whose binding gates readiness.
///
/// The output position is the explicit `output` field; in function mode it is
/// bound by evaluation, in compare/filter mode it is a required input.
///
/// - **Compare** predicate: variables among `args` **and** `output` (output is
///   an input in compare mode).
/// - **Unary/Nary** function predicate: variables among `args` only (output is
///   the producible result, not a gating input).
/// - **Unknown** predicate (`BuiltinOp::from_iri` returns `None`): no inputs are
///   reported; pair this with [`builtin_ready`], which treats it as never-ready.
pub(crate) fn builtin_input_vars(call: &crate::BuiltinCall) -> Vec<&Variable> {
  use crate::engine::rete::builtin_filter::BuiltinOp;

  let mut vars: Vec<&Variable> = call
    .args
    .iter()
    .filter_map(|t| match t {
      PatternTerm::Variable(v) => Some(v),
      PatternTerm::Concrete(_) => None,
    })
    .collect();

  match BuiltinOp::from_iri(call.predicate.as_str()) {
    Some(BuiltinOp::Compare(..)) | Some(BuiltinOp::TermEq(_)) => {
      if let PatternTerm::Variable(v) = &call.output {
        vars.push(v);
      }
    }
    Some(BuiltinOp::Unary(_)) | Some(BuiltinOp::Nary(_)) | Some(BuiltinOp::Years) | Some(BuiltinOp::Part(_)) | Some(BuiltinOp::IllTyped) => {}
    // Nullary: the subject is ignored, so it gates nothing.
    Some(BuiltinOp::Now) | None => return Vec::new(),
  }
  vars
}

/// Whether every gating input position of a builtin call is resolvable in `b`.
///
/// The output position is the explicit `output` field; in function mode it is
/// bound by evaluation, in compare/filter mode it is a required input.
///
/// A position is resolvable iff it is [`PatternTerm::Concrete`], or a
/// [`PatternTerm::Variable`] already bound in `b`. Compare predicates require
/// all `args` **and** `output`; unary/n-ary functions require only `args`
/// (the output may be unbound — evaluation will bind it). An unknown predicate
/// (`BuiltinOp::from_iri` returns `None`) is never ready: a malformed builtin
/// must not be silently treated as ready.
pub(crate) fn builtin_ready(call: &crate::BuiltinCall, b: &Bindings) -> bool {
  use crate::engine::rete::builtin_filter::BuiltinOp;

  let resolvable = |t: &PatternTerm| match t {
    PatternTerm::Concrete(_) => true,
    PatternTerm::Variable(v) => b.get(v).is_some(),
  };

  let args_ready = call.args.iter().all(&resolvable);
  match BuiltinOp::from_iri(call.predicate.as_str()) {
    Some(BuiltinOp::Compare(..)) | Some(BuiltinOp::TermEq(_)) => args_ready && resolvable(&call.output),
    Some(BuiltinOp::Unary(_)) | Some(BuiltinOp::Nary(_)) | Some(BuiltinOp::Years) | Some(BuiltinOp::Part(_)) | Some(BuiltinOp::IllTyped) => args_ready,
    Some(BuiltinOp::Now) => true,
    None => false,
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::Variable;
  use crate::model::dataset::InMemoryDataset;
  use oxrdf::{GraphName, Literal, NamedNode, Quad};

  fn ex(local: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{local}")).unwrap()
  }

  fn rdf_type() -> NamedNode {
    NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap()
  }

  /// ```turtle
  /// :alice a :Person .
  /// :alice :name "Alice" .
  /// :bob   a :Person .
  /// :bob   a :Employee .
  /// ```
  fn sample_dataset() -> InMemoryDataset {
    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("alice"),
      rdf_type(),
      ex("Person"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("alice"),
      ex("name"),
      Literal::new_simple_literal("Alice"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("bob"),
      rdf_type(),
      ex("Person"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("bob"),
      rdf_type(),
      ex("Employee"),
      GraphName::DefaultGraph,
    ));
    ds
  }

  fn var(name: &str) -> PatternTerm {
    PatternTerm::Variable(Variable::new(name))
  }

  fn con(term: impl Into<Term>) -> PatternTerm {
    PatternTerm::Concrete(term.into())
  }

  /// The set of triples the oracle would return for the same position filters,
  /// used as the ground-truth comparison for `prove`.
  fn quads_matching_triples(ds: &InMemoryDataset, goal: &TriplePattern) -> HashSet<Triple> {
    let s = concrete_subject(&goal.subject).unwrap();
    let p = concrete_predicate(&goal.predicate).unwrap();
    let o = concrete_object(&goal.object);
    ds.quads_matching(
      s.as_ref().map(|s| s.as_ref()),
      p.as_ref().map(|p| p.as_ref()),
      o.as_ref().map(|o| o.as_ref()),
      None,
    )
    .map(|q| q.unwrap())
    .map(|q| Triple::new(q.subject, q.predicate, q.object))
    .collect()
  }

  fn prove_set<D: Dataset>(
    engine: &BackwardChainEngine<'_, D>,
    goal: &TriplePattern,
  ) -> HashSet<Triple> {
    engine.prove(goal).unwrap().into_iter().collect()
  }

  #[test]
  fn all_wildcards_returns_every_fact() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    let goal = TriplePattern::new(var("s"), var("p"), var("o"));

    let got = prove_set(&engine, &goal);
    assert_eq!(got, quads_matching_triples(&ds, &goal));
    assert_eq!(got.len(), 4);
  }

  #[test]
  fn concrete_subject_matches_oracle() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    // :alice ? ?
    let goal = TriplePattern::new(con(ex("alice")), var("p"), var("o"));

    let got = prove_set(&engine, &goal);
    assert_eq!(got, quads_matching_triples(&ds, &goal));
    assert_eq!(got.len(), 2); // a Person, name "Alice"
  }

  #[test]
  fn concrete_predicate_matches_oracle() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    // ? rdf:type ?
    let goal = TriplePattern::new(var("s"), con(rdf_type()), var("o"));

    let got = prove_set(&engine, &goal);
    assert_eq!(got, quads_matching_triples(&ds, &goal));
    assert_eq!(got.len(), 3); // alice/Person, bob/Person, bob/Employee
  }

  #[test]
  fn fully_concrete_goal_is_ground_lookup() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    // :bob rdf:type :Employee
    let goal = TriplePattern::new(con(ex("bob")), con(rdf_type()), con(ex("Employee")));

    let got = prove_set(&engine, &goal);
    assert_eq!(got.len(), 1);
    assert!(got.contains(&Triple::new(ex("bob"), rdf_type(), ex("Employee"))));
  }

  #[test]
  fn literal_object_goal_matches_oracle() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    // ? ? "Alice"
    let goal = TriplePattern::new(
      var("s"),
      var("p"),
      con(Literal::new_simple_literal("Alice")),
    );

    let got = prove_set(&engine, &goal);
    assert_eq!(got, quads_matching_triples(&ds, &goal));
    assert_eq!(got.len(), 1);
  }

  #[test]
  fn unsatisfiable_goal_returns_nothing() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    // nobody as subject
    let goal = TriplePattern::new(con(ex("nobody")), var("p"), var("o"));
    assert!(engine.prove(&goal).unwrap().is_empty());
  }

  #[test]
  fn literal_subject_goal_is_role_invalid_and_empty() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    // A literal can never be a subject → no answers, no panic.
    let goal = TriplePattern::new(
      con(Literal::new_simple_literal("Alice")),
      var("p"),
      var("o"),
    );
    assert!(engine.prove(&goal).unwrap().is_empty());
  }

  #[test]
  fn answers_are_deduplicated() {
    // Two identical quads → prove returns one triple.
    let mut ds = InMemoryDataset::new();
    let q = Quad::new(
      ex("alice"),
      rdf_type(),
      ex("Person"),
      GraphName::DefaultGraph,
    );
    ds.insert(q.clone());
    ds.insert(q);
    let engine = BackwardChainEngine::new(vec![], &ds);
    let goal = TriplePattern::new(var("s"), var("p"), var("o"));
    assert_eq!(engine.prove(&goal).unwrap().len(), 1);
  }

  // ---- P1: single non-recursive rule (rdfs2-domain / rdfs3-range) ----

  fn rdfs(local: &str) -> NamedNode {
    NamedNode::new(format!("http://www.w3.org/2000/01/rdf-schema#{local}")).unwrap()
  }

  /// ```turtle
  /// :authored rdfs:domain :Author .   # p domain C
  /// :authored rdfs:range  :Book .     # p range  C
  /// :alice :authored :book1 .         # x p y
  /// ```
  /// Nothing here is an `rdf:type` fact: every `?_ rdf:type ?_` answer must come
  /// from the rule step, so these tests cannot pass on the oracle step alone.
  fn domain_range_dataset() -> InMemoryDataset {
    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("authored"),
      rdfs("domain"),
      ex("Author"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("authored"),
      rdfs("range"),
      ex("Book"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("alice"),
      ex("authored"),
      ex("book1"),
      GraphName::DefaultGraph,
    ));
    ds
  }

  /// rdfs2-domain: `p domain C` + `x p y` ⇒ `x rdf:type C`.
  #[test]
  fn p1_rdfs2_domain_derives_subject_type() {
    let ds = domain_range_dataset();
    let engine = BackwardChainEngine::new(crate::rdfs_rules(), &ds);
    let goal = TriplePattern::new(var("x"), con(rdf_type()), var("C"));

    let got = prove_set(&engine, &goal);
    assert!(
      got.contains(&Triple::new(ex("alice"), rdf_type(), ex("Author"))),
      "rdfs2-domain should derive (:alice rdf:type :Author); got {got:?}"
    );

    // Guard: the oracle alone (no rules) returns nothing for this goal, so the
    // answer above genuinely exercises the rule step, not Source 1.
    let oracle_only = BackwardChainEngine::new(vec![], &ds);
    assert!(prove_set(&oracle_only, &goal).is_empty());
  }

  /// rdfs3-range: `p range C` + `x p y` ⇒ `y rdf:type C`.
  #[test]
  fn p1_rdfs3_range_derives_object_type() {
    let ds = domain_range_dataset();
    let engine = BackwardChainEngine::new(crate::rdfs_rules(), &ds);
    let goal = TriplePattern::new(var("y"), con(rdf_type()), var("C"));

    let got = prove_set(&engine, &goal);
    assert!(
      got.contains(&Triple::new(ex("book1"), rdf_type(), ex("Book"))),
      "rdfs3-range should derive (:book1 rdf:type :Book); got {got:?}"
    );
  }

  /// A concrete subject in the goal must be threaded into the rule's head var
  /// (head-to-goal bind, the `goal Concrete / head Variable` case).
  #[test]
  fn p1_concrete_subject_goal_constrains_derivation() {
    let ds = domain_range_dataset();
    let engine = BackwardChainEngine::new(crate::rdfs_rules(), &ds);
    // :alice rdf:type ?C — only alice's derivations, not book1's.
    let goal = TriplePattern::new(con(ex("alice")), con(rdf_type()), var("C"));

    let got = prove_set(&engine, &goal);
    assert!(got.contains(&Triple::new(ex("alice"), rdf_type(), ex("Author"))));
    assert!(
      !got.iter().any(|t| t.subject != ex("alice").into()),
      "concrete subject must filter out book1's range-derived type; got {got:?}"
    );
  }

  /// A fully-concrete goal whose head predicate matches but whose object cannot
  /// be derived yields nothing (rule fires, body fails, no false positive).
  #[test]
  fn p1_unsatisfiable_typed_goal_is_empty() {
    let ds = domain_range_dataset();
    let engine = BackwardChainEngine::new(crate::rdfs_rules(), &ds);
    // :alice rdf:type :Book — only :book1 is a Book, not :alice.
    let goal = TriplePattern::new(con(ex("alice")), con(rdf_type()), con(ex("Book")));
    assert!(engine.prove(&goal).unwrap().is_empty());
  }

  /// All-wildcard goal (the P5 shape) must surface both oracle facts and
  /// rule-derived triples through the catch-all candidate selection.
  #[test]
  fn p1_all_wildcard_includes_derived_and_base() {
    let ds = domain_range_dataset();
    let engine = BackwardChainEngine::new(crate::rdfs_rules(), &ds);
    let goal = TriplePattern::new(var("s"), var("p"), var("o"));

    let got = prove_set(&engine, &goal);
    // base facts
    assert!(got.contains(&Triple::new(ex("alice"), ex("authored"), ex("book1"))));
    // derived facts (both rules)
    assert!(got.contains(&Triple::new(ex("alice"), rdf_type(), ex("Author"))));
    assert!(got.contains(&Triple::new(ex("book1"), rdf_type(), ex("Book"))));
  }

  // ---- C3: GoalEntry state machine ----

  #[test]
  fn goal_entry_insert_answer_dedups_and_reports_change() {
    let mut entry = GoalEntry::default();
    let clock = Cell::new(0u64);
    let triple = Triple::new(ex("alice"), rdf_type(), ex("Person"));

    // Fresh answer → added, changed.
    assert!(entry.insert_answer(triple.clone(), 0, &clock));
    // Duplicate → not added, unchanged.
    assert!(!entry.insert_answer(triple.clone(), 0, &clock));
    // Only the distinct answer is kept.
    assert_eq!(entry.answers.len(), 1);
    assert_eq!(entry.answers[0], triple);

    // A second distinct answer is still added.
    let other = Triple::new(ex("bob"), rdf_type(), ex("Person"));
    assert!(entry.insert_answer(other, 1, &clock));
    assert_eq!(entry.answers.len(), 2);
    // One birth per answer, stamps increasing.
    assert_eq!(entry.born.len(), entry.answers.len());
    assert!(entry.born.windows(2).all(|w| w[0].stamp < w[1].stamp));
  }

  #[test]
  fn goal_entry_mark_complete_flips_flag() {
    let mut entry = GoalEntry::default();
    assert!(!entry.is_complete());
    entry.mark_complete();
    assert!(entry.is_complete());
    assert!(entry.complete);
  }

  #[test]
  fn goal_entry_default_is_empty_and_incomplete() {
    let entry = GoalEntry::default();
    assert!(entry.answers.is_empty());
    assert!(!entry.complete);
  }

  // ---- C2: GoalKey::from_goal (position-anonymous memo key) ----

  /// `? :parent ?` and `?a :parent ?b` differ only in variable names, so their
  /// keys must be equal (positions are anonymized).
  #[test]
  fn goalkey_var_names_do_not_affect_key() {
    let g1 = TriplePattern::new(var("s"), con(ex("parent")), var("o"));
    let g2 = TriplePattern::new(var("a"), con(ex("parent")), var("b"));
    assert_eq!(GoalKey::from_goal(&g1), GoalKey::from_goal(&g2));
  }

  /// Differing concrete terms in a position yield different keys.
  #[test]
  fn goalkey_differing_concrete_terms_differ() {
    let g1 = TriplePattern::new(var("s"), con(ex("parent")), var("o"));
    let g2 = TriplePattern::new(var("s"), con(ex("child")), var("o"));
    assert_ne!(GoalKey::from_goal(&g1), GoalKey::from_goal(&g2));
  }

  /// A concrete position and a wildcard position do not key the same.
  #[test]
  fn goalkey_concrete_vs_wildcard_differ() {
    let g1 = TriplePattern::new(con(ex("alice")), con(ex("parent")), var("o"));
    let g2 = TriplePattern::new(var("s"), con(ex("parent")), var("o"));
    assert_ne!(GoalKey::from_goal(&g1), GoalKey::from_goal(&g2));
  }

  /// A `HashSet<GoalKey>` dedups two name-variant-but-equal goals to one entry.
  #[test]
  fn goalkey_hashset_dedups_equal_keys() {
    let g1 = TriplePattern::new(var("s"), con(ex("parent")), var("o"));
    let g2 = TriplePattern::new(var("a"), con(ex("parent")), var("b"));
    let mut set: HashSet<GoalKey> = HashSet::new();
    set.insert(GoalKey::from_goal(&g1));
    set.insert(GoalKey::from_goal(&g2));
    assert_eq!(set.len(), 1);
  }

  // ---- C6: standardize-apart freshness ----
  //
  // The mechanism is implemented (`standardize_apart` + `gensym: Cell<u64>`);
  // these tests verify and harden it. They inspect the renamed variables
  // *directly* rather than through an end-to-end proof, because in this engine a
  // cross-activation suffix collision is structurally unobservable: every
  // recursive `prove` seeds from its own `Bindings::new()` and returns *ground*
  // triples, so inner-activation variable names never escape to corrupt an outer
  // binding. (A removed-renaming control would still pass an "ancestor" proof —
  // the isolation comes from ground returns + per-call seed, not the renaming.)
  // Direct inspection is therefore the discriminating check, and the task
  // explicitly permits it.

  /// The variable name at a pattern position, or panic if it is concrete.
  fn var_name(term: &PatternTerm) -> &str {
    match term {
      PatternTerm::Variable(v) => v.0.as_str(),
      PatternTerm::Concrete(t) => panic!("expected a variable, got concrete {t:?}"),
    }
  }

  /// A naive `owl-transitive`-shape rule, built directly (the preset is
  /// commented out, being recursive and deferred to P2). The join variable `?y`
  /// is shared between the two body literals; `?x` and `?z` flow to the head:
  ///
  /// ```text
  /// (?x :rel ?y) ∧ (?y :rel ?z) ⇒ (?x :rel ?z)
  /// ```
  fn transitive_shape_rule() -> Rule {
    let rel = || con(ex("rel"));
    Rule::new(
      "test-transitive",
      vec![
        TriplePattern::new(var("x"), rel(), var("y")),
        TriplePattern::new(var("y"), rel(), var("z")),
      ],
      vec![TriplePattern::new(var("x"), rel(), var("z"))],
    )
  }

  /// The `#<n>` suffix of a renamed variable, e.g. `"x#3"` → `"#3"`.
  fn suffix_of(name: &str) -> &str {
    let hash = name.find('#').expect("renamed var must contain '#'");
    &name[hash..]
  }

  /// Requirement 1: two activations of the *same* rule get DISTINCT suffixes,
  /// so the same source-level name cannot false-merge across activations /
  /// recursion depths through the name-keyed `Bindings`.
  #[test]
  fn c6_distinct_suffix_across_activations() {
    let ds = InMemoryDataset::new();
    let engine = BackwardChainEngine::new(vec![], &ds);
    let rule = transitive_shape_rule();

    let a = engine.standardize_apart(&rule);
    let b = engine.standardize_apart(&rule);

    let name_a = var_name(&a.conclusions[0].subject); // ?x of activation A
    let name_b = var_name(&b.conclusions[0].subject); // ?x of activation B
    assert_ne!(
      suffix_of(name_a),
      suffix_of(name_b),
      "two activations must not share a suffix: {name_a} vs {name_b}"
    );
    // The first activation is #0, the second #1 — the global counter, not a
    // per-depth one, so distinctness holds across the whole proof.
    assert_eq!(suffix_of(name_a), "#0");
    assert_eq!(suffix_of(name_b), "#1");
  }

  /// Requirement 2: within ONE activation the shared join var `?y` keeps the
  /// SAME suffix in both body literals (so the join still joins), and every var
  /// of that activation shares that one suffix; a second activation's copy of
  /// `?y` stays distinct.
  #[test]
  fn c6_shared_suffix_within_activation() {
    let ds = InMemoryDataset::new();
    let engine = BackwardChainEngine::new(vec![], &ds);
    let rule = transitive_shape_rule();

    let r = engine.standardize_apart(&rule);
    let Condition::Pattern(lit0) = &r.conditions[0] else {
      panic!("body literal 0 must be a pattern");
    };
    let Condition::Pattern(lit1) = &r.conditions[1] else {
      panic!("body literal 1 must be a pattern");
    };

    // ?y is the object of literal 0 and the subject of literal 1.
    let y_in_lit0 = var_name(&lit0.object);
    let y_in_lit1 = var_name(&lit1.subject);
    assert_eq!(
      y_in_lit0, y_in_lit1,
      "the join var ?y must keep one name across both body literals: \
       {y_in_lit0} vs {y_in_lit1}"
    );

    // One suffix for the whole activation (head var ?x ↔ body var ?x must agree,
    // or `instantiate` would see the head var as unbound — the doc-comment's
    // invariant).
    let suffix = suffix_of(y_in_lit0);
    for name in [
      var_name(&lit0.subject),             // ?x
      var_name(&lit0.object),              // ?y
      var_name(&lit1.subject),             // ?y
      var_name(&lit1.object),              // ?z
      var_name(&r.conclusions[0].subject), // ?x (head)
      var_name(&r.conclusions[0].object),  // ?z (head)
    ] {
      assert_eq!(
        suffix_of(name),
        suffix,
        "var {name} must share the activation suffix {suffix}"
      );
    }

    // A second activation's ?y must differ from the first's.
    let r2 = engine.standardize_apart(&rule);
    let Condition::Pattern(lit0_b) = &r2.conditions[0] else {
      panic!("body literal 0 must be a pattern");
    };
    assert_ne!(
      suffix_of(y_in_lit0),
      suffix_of(var_name(&lit0_b.object)),
      "cross-activation copies of ?y must stay distinct"
    );
  }

  /// Requirement 3: `gensym` is bumped exactly once per `standardize_apart`.
  #[test]
  fn c6_gensym_bumped_exactly_once_per_activation() {
    let ds = InMemoryDataset::new();
    let engine = BackwardChainEngine::new(vec![], &ds);
    let rule = transitive_shape_rule();

    let before = engine.gensym.get();
    let _ = engine.standardize_apart(&rule);
    assert_eq!(
      engine.gensym.get(),
      before + 1,
      "one activation must consume one gensym"
    );

    let _ = engine.standardize_apart(&rule);
    assert_eq!(
      engine.gensym.get(),
      before + 2,
      "two activations must consume two gensyms"
    );
  }

  /// Confirm the `#` collision guarantee: `#` is forbidden in the N3 lexer, so a
  /// renamed var (which always gains exactly one `#`) can never collide with a
  /// user-authored name (which has none).
  #[test]
  fn c6_renamed_vars_carry_one_hash_originals_none() {
    let ds = InMemoryDataset::new();
    let engine = BackwardChainEngine::new(vec![], &ds);
    let rule = transitive_shape_rule();

    // Originals: no '#'.
    for cond in &rule.conditions {
      let Condition::Pattern(p) = cond else {
        unreachable!()
      };
      for t in [&p.subject, &p.predicate, &p.object] {
        if let PatternTerm::Variable(v) = t {
          assert!(
            !v.0.contains('#'),
            "source var must not contain '#': {}",
            v.0
          );
        }
      }
    }

    // Renamed: exactly one '#'.
    let r = engine.standardize_apart(&rule);
    for cond in &r.conditions {
      let Condition::Pattern(p) = cond else {
        unreachable!()
      };
      for t in [&p.subject, &p.predicate, &p.object] {
        if let PatternTerm::Variable(v) = t {
          assert_eq!(
            v.0.matches('#').count(),
            1,
            "renamed var must carry exactly one '#': {}",
            v.0
          );
        }
      }
    }
  }

  // ---- C1: multi-candidate union + var-head reachability ----

  /// Two distinct concrete-head rules can each satisfy the same goal pattern;
  /// `prove` must return the UNION of both rules' outputs, not just the first
  /// candidate's. Both rules key under `:result` in `rules_by_head_pred`, so the
  /// goal `? :result ?` selects both, and `rule_step` must loop over all of them.
  ///
  /// The fixture is deliberately acyclic: each rule's single body conjunct has a
  /// *concrete* predicate (`:a` / `:b`) that differs from the head predicate
  /// (`:result`). A re-entered subgoal therefore matches no rule head and bottoms
  /// out at the oracle — no recursion, no memo table needed (that is C5).
  ///
  /// ```turtle
  /// :s1 :a :o1 .   # only Rule A can turn this into a :result triple
  /// :s2 :b :o2 .   # only Rule B can turn this into a :result triple
  /// ```
  #[test]
  fn c1_two_rules_for_same_goal_return_union() {
    // Rule A: `?x :a ?y` ⇒ `?x :result ?y`.
    let rule_a = Rule::new(
      "via-a",
      vec![TriplePattern::new(var("x"), con(ex("a")), var("y"))],
      vec![TriplePattern::new(var("x"), con(ex("result")), var("y"))],
    );
    // Rule B: `?x :b ?y` ⇒ `?x :result ?y` (same head predicate, distinct body).
    let rule_b = Rule::new(
      "via-b",
      vec![TriplePattern::new(var("x"), con(ex("b")), var("y"))],
      vec![TriplePattern::new(var("x"), con(ex("result")), var("y"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("s1"),
      ex("a"),
      ex("o1"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("s2"),
      ex("b"),
      ex("o2"),
      GraphName::DefaultGraph,
    ));

    let engine = BackwardChainEngine::new(vec![rule_a, rule_b], &ds);
    // ? :result ? — neither :result triple is a base fact, so both come from rules.
    let goal = TriplePattern::new(var("s"), con(ex("result")), var("o"));

    let got = prove_set(&engine, &goal);
    assert!(
      got.contains(&Triple::new(ex("s1"), ex("result"), ex("o1"))),
      "Rule A's output must appear; got {got:?}"
    );
    assert!(
      got.contains(&Triple::new(ex("s2"), ex("result"), ex("o2"))),
      "Rule B's output must appear; got {got:?}"
    );
    // Exactly the union — no extra, no missing candidate.
    assert_eq!(
      got.len(),
      2,
      "expected the union of both rules; got {got:?}"
    );
  }

  /// A concrete-predicate goal must still reach a rule whose *head predicate is a
  /// variable* (such rules live in `var_head_rules`, not `rules_by_head_pred`).
  /// This guards `candidate_rules`' `.chain(self.var_head_rules.iter())`: drop it
  /// and a concrete-predicate goal silently loses every var-head rule (the
  /// owl-transitive / owl-symmetric rules in `src/rules/builtins.rs` have
  /// `var("p")` heads).
  ///
  /// End-to-end half. The fixture is an **empty-body** var-head rule: head
  /// `?s ?p ?o` with no conditions, which lands in `var_head_rules` (variable
  /// head predicate) and derives every goal it is bound to. An empty body is the
  /// only var-head shape that terminates *without* the C5 memo table: any
  /// non-empty var-head rule re-enters itself on its own body's first conjunct
  /// (var-head rules are candidates for every predicate, and `rule_step` recurses
  /// data-independently), so it would loop. `Rule::new` does not validate, so the
  /// empty body is legal here; we never call `validate`.
  ///
  /// It is also the ONLY producer for the goal: no base `:knows` fact and no
  /// concrete-head rule, so the answer is reachable *only* through
  /// `var_head_rules`. Mentally delete the `.chain(...)` in `candidate_rules` and
  /// the concrete predicate `:knows` keys nothing in `rules_by_head_pred` → empty.
  #[test]
  fn c1_concrete_goal_reaches_var_head_rule() {
    // Variable head predicate `?p` ⇒ this rule lands in `var_head_rules`. No body
    // ⇒ no self re-entry ⇒ terminates without the C5 memo table.
    let any = Rule::new(
      "any-fact",
      Vec::<TriplePattern>::new(),
      vec![TriplePattern::new(var("s"), var("p"), var("o"))],
    );

    let mut ds = InMemoryDataset::new();
    // An unrelated base fact, so the dataset is non-empty but contains no :knows.
    ds.insert(Quad::new(
      ex("alice"),
      ex("name"),
      ex("Alice"),
      GraphName::DefaultGraph,
    ));

    let engine = BackwardChainEngine::new(vec![any], &ds);
    // :alice :knows :bob — concrete predicate `:knows`, derivable only via the
    // var-head rule (no base fact, no concrete-head rule keyed on :knows).
    let goal = TriplePattern::new(con(ex("alice")), con(ex("knows")), con(ex("bob")));

    let got = prove_set(&engine, &goal);
    assert!(
      got.contains(&Triple::new(ex("alice"), ex("knows"), ex("bob"))),
      "concrete-predicate goal must reach the var-head rule; got {got:?}"
    );
    assert_eq!(
      got.len(),
      1,
      "exactly the one var-head derivation; got {got:?}"
    );

    // Guard: the oracle alone derives nothing for this goal, so the answer above
    // genuinely came through the var-head candidate, not Source 1.
    let oracle_only = BackwardChainEngine::new(vec![], &ds);
    assert!(prove_set(&oracle_only, &goal).is_empty());
  }

  /// Unit half: `candidate_rules` itself must include a realistic (non-empty)
  /// var-head rule for a concrete-predicate goal. This pins the exact line the
  /// matters, without executing the rule's body (so no recursion):
  /// drop the `.chain(self.var_head_rules.iter())` and this assertion fails even
  /// though the end-to-end test above could be argued degenerate.
  #[test]
  fn c1_candidate_rules_includes_var_head_for_concrete_pred() {
    // owl-symmetric-shaped: head predicate is the variable `?p`.
    let symmetric = Rule::new(
      "symmetric",
      vec![
        TriplePattern::new(var("p"), con(rdf_type()), con(ex("SymmetricProperty"))),
        TriplePattern::new(var("x"), var("p"), var("y")),
      ],
      vec![TriplePattern::new(var("y"), var("p"), var("x"))],
    );

    let ds = InMemoryDataset::new();
    let engine = BackwardChainEngine::new(vec![symmetric], &ds);
    // Concrete predicate `:knows` — keys nothing in `rules_by_head_pred`, so the
    // var-head rule can only surface through the `var_head_rules` chain.
    let goal = TriplePattern::new(con(ex("alice")), con(ex("knows")), con(ex("bob")));

    let cands = engine.candidate_rules(&goal);
    assert!(
      cands.iter().any(|r| r.name == "symmetric"),
      "concrete-predicate goal must select the var-head rule; got {:?}",
      cands.iter().map(|r| &r.name).collect::<Vec<_>>()
    );
  }

  // ---- C4: memo lookup/insert — termination + soundness (not completeness) ----
  //
  // C4 alone is sound and terminating but *incomplete* on transitive closure:
  // the in-progress cutoff returns a goal's partial answers before its own
  // later-discovered answers feed back into callers. These tests assert the goal
  // returns (no hang) and derives nothing wrong — full closure is C5's job.

  /// A recursive transitive rule over a **cyclic** graph (a→b, b→a) must
  /// **terminate**. Without the in-progress cutoff the join conjunct
  /// `?x :rel ?y` re-enters `? :rel ?` — itself — and loops forever; the memo
  /// table's in-progress marker breaks that re-entry by returning the partial
  /// answers known so far. The body has a *variable* predicate join, so the
  /// recursive subgoal genuinely re-keys to the same in-progress entry.
  #[test]
  fn c4_cyclic_transitive_terminates() {
    // `?x :rel ?y` ∧ `?y :rel ?z` ⇒ `?x :rel ?z` — concrete-head, recursive.
    let transitive = Rule::new(
      "rel-transitive",
      vec![
        TriplePattern::new(var("x"), con(ex("rel")), var("y")),
        TriplePattern::new(var("y"), con(ex("rel")), var("z")),
      ],
      vec![TriplePattern::new(var("x"), con(ex("rel")), var("z"))],
    );

    // A 2-cycle: a :rel b, b :rel a. Transitive closure is unbounded without
    // tabling (a→a, b→b, a→b, b→a …); the cutoff must bound it.
    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("rel"),
      ex("b"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("b"),
      ex("rel"),
      ex("a"),
      GraphName::DefaultGraph,
    ));

    let engine = BackwardChainEngine::new(vec![transitive], &ds);
    // ? :rel ? — recursive goal. The assertion is simply that this RETURNS.
    let goal = TriplePattern::new(var("s"), con(ex("rel")), var("o"));

    let got = prove_set(&engine, &goal);
    // Soundness: the two base edges are always present; every answer is a
    // `:rel` triple between `:a`/`:b` (no spurious term).
    assert!(got.contains(&Triple::new(ex("a"), ex("rel"), ex("b"))));
    assert!(got.contains(&Triple::new(ex("b"), ex("rel"), ex("a"))));
    for t in &got {
      assert_eq!(t.predicate, ex("rel"), "no spurious predicate; got {t:?}");
      assert!(
        [ex("a"), ex("b")]
          .iter()
          .any(|n| t.subject == (*n).clone().into()),
        "subject must be a or b; got {t:?}"
      );
    }
  }

  /// Standardize-apart suffixes never reach a `GoalKey`: re-proving a
  /// recursive goal under other variable names adds no table entry, and the
  /// table stays within the finite key space over `{a, b}`.
  #[test]
  fn renamed_vars_do_not_grow_table() {
    let transitive = Rule::new(
      "rel-transitive",
      vec![
        TriplePattern::new(var("x"), con(ex("rel")), var("y")),
        TriplePattern::new(var("y"), con(ex("rel")), var("z")),
      ],
      vec![TriplePattern::new(var("x"), con(ex("rel")), var("z"))],
    );
    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(ex("a"), ex("rel"), ex("b"), GraphName::DefaultGraph));
    ds.insert(Quad::new(ex("b"), ex("rel"), ex("a"), GraphName::DefaultGraph));
    let engine = BackwardChainEngine::new(vec![transitive], &ds).with_max_rounds(20);

    let first = engine.prove(&TriplePattern::new(var("s"), con(ex("rel")), var("o"))).unwrap();
    let len = engine.table.borrow().len();
    // Subject and object each in {?, a, b}.
    assert!(len <= 9, "table grew to {len} keys");
    let again = engine.prove(&TriplePattern::new(var("p"), con(ex("rel")), var("q"))).unwrap();
    assert_eq!(engine.table.borrow().len(), len);
    assert_eq!(first, again);
  }

  /// A self-referential goal — a rule whose body re-derives the head predicate —
  /// must not panic with `RefCell already borrowed`. This pins the borrow
  /// discipline: `prove` drops its table borrow before the rule step recurses.
  #[test]
  fn c4_self_referential_goal_no_refcell_panic() {
    // `?x :p ?y` ⇒ `?x :p ?y` — trivially self-recursive on the same predicate,
    // so proving `? :p ?` re-enters `? :p ?` and would re-borrow the table if the
    // borrow were held across recursion.
    let loopy = Rule::new(
      "p-self",
      vec![TriplePattern::new(var("x"), con(ex("p")), var("y"))],
      vec![TriplePattern::new(var("x"), con(ex("p")), var("y"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("p"),
      ex("b"),
      GraphName::DefaultGraph,
    ));

    let engine = BackwardChainEngine::new(vec![loopy], &ds);
    let goal = TriplePattern::new(var("s"), con(ex("p")), var("o"));

    // Must not panic and must return the base fact.
    let got = prove_set(&engine, &goal);
    assert!(got.contains(&Triple::new(ex("a"), ex("p"), ex("b"))));
  }

  /// The memo table actually caches: a fully-concrete repeated goal returns the
  /// same answer set, and the second `prove` is served from the complete-or-
  /// in-progress entry rather than re-running the steps. (Behavioral check — we
  /// assert idempotence, the observable contract of the table.)
  #[test]
  fn c4_repeated_goal_is_idempotent() {
    let ds = sample_dataset();
    let engine = BackwardChainEngine::new(vec![], &ds);
    let goal = TriplePattern::new(var("s"), con(rdf_type()), var("o"));

    let first = prove_set(&engine, &goal);
    let second = prove_set(&engine, &goal);
    assert_eq!(first, second, "tabled goal must be idempotent");
    assert_eq!(second.len(), 3);
  }

  // ---- C5: fixpoint-over-rounds driver — completeness on transitive closure ----
  //
  // C4 is sound + terminating but incomplete; C5's round loop supplies
  // completeness. These tests pin the closure payload: the exact answer set over
  // a chain, and termination + soundness over a cycle (re-asserted here, since
  // the round loop is the layer that could reintroduce divergence).

  /// A recursive transitive rule over the chain a→b→c→d. The single-pass tabled
  /// engine (C4) returns before later-discovered answers feed back into callers,
  /// so it would miss a→c, a→d, b→d. The C5 fixpoint loop must derive the **full
  /// transitive closure** — assert the exact expected set, no more, no less.
  #[test]
  fn c5_chain_yields_full_transitive_closure() {
    // `?x :rel ?y` ∧ `?y :rel ?z` ⇒ `?x :rel ?z` — concrete-head, recursive.
    let transitive = Rule::new(
      "rel-transitive",
      vec![
        TriplePattern::new(var("x"), con(ex("rel")), var("y")),
        TriplePattern::new(var("y"), con(ex("rel")), var("z")),
      ],
      vec![TriplePattern::new(var("x"), con(ex("rel")), var("z"))],
    );

    // Chain a→b→c→d. Closure = the 3 base edges + a→c, b→d, a→d.
    let mut ds = InMemoryDataset::new();
    for (s, o) in [("a", "b"), ("b", "c"), ("c", "d")] {
      ds.insert(Quad::new(ex(s), ex("rel"), ex(o), GraphName::DefaultGraph));
    }

    let engine = BackwardChainEngine::new(vec![transitive], &ds);
    let goal = TriplePattern::new(var("s"), con(ex("rel")), var("o"));

    let got = prove_set(&engine, &goal);
    let expected: HashSet<Triple> = [
      ("a", "b"),
      ("b", "c"),
      ("c", "d"),
      ("a", "c"),
      ("b", "d"),
      ("a", "d"),
    ]
    .into_iter()
    .map(|(s, o)| Triple::new(ex(s), ex("rel"), ex(o)))
    .collect();
    assert_eq!(
      got, expected,
      "C5 must derive the exact transitive closure of a→b→c→d"
    );
  }

  /// The fixpoint loop must still **terminate** on a cycle (a↔b): the in-progress
  /// cutoff bounds each round and quiescence ends the outer loop. The closure of
  /// a 2-cycle is the 4 reflexive/symmetric `:rel` edges among {a, b}.
  #[test]
  fn c5_cyclic_transitive_terminates_with_full_closure() {
    let transitive = Rule::new(
      "rel-transitive",
      vec![
        TriplePattern::new(var("x"), con(ex("rel")), var("y")),
        TriplePattern::new(var("y"), con(ex("rel")), var("z")),
      ],
      vec![TriplePattern::new(var("x"), con(ex("rel")), var("z"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("rel"),
      ex("b"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("b"),
      ex("rel"),
      ex("a"),
      GraphName::DefaultGraph,
    ));

    let engine = BackwardChainEngine::new(vec![transitive], &ds);
    let goal = TriplePattern::new(var("s"), con(ex("rel")), var("o"));

    let got = prove_set(&engine, &goal);
    // Closure of a↔b under transitivity: a→b, b→a, a→a, b→b.
    let expected: HashSet<Triple> = [("a", "b"), ("b", "a"), ("a", "a"), ("b", "b")]
      .into_iter()
      .map(|(s, o)| Triple::new(ex(s), ex("rel"), ex(o)))
      .collect();
    assert_eq!(got, expected, "C5 closure of the 2-cycle a↔b");
  }

  /// After a `prove` runs to fixpoint, every tabled goal is marked complete and a
  /// second `prove` of the same goal takes the cached path — no re-expansion.
  /// Checked behaviorally: the second result equals the first and the entry is
  /// complete.
  #[test]
  fn c5_completed_goal_is_cached() {
    let transitive = Rule::new(
      "rel-transitive",
      vec![
        TriplePattern::new(var("x"), con(ex("rel")), var("y")),
        TriplePattern::new(var("y"), con(ex("rel")), var("z")),
      ],
      vec![TriplePattern::new(var("x"), con(ex("rel")), var("z"))],
    );
    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("rel"),
      ex("b"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("b"),
      ex("rel"),
      ex("c"),
      GraphName::DefaultGraph,
    ));

    let engine = BackwardChainEngine::new(vec![transitive], &ds);
    let goal = TriplePattern::new(var("s"), con(ex("rel")), var("o"));

    let first = prove_set(&engine, &goal);
    // The entry is complete after the first fixpoint run.
    let key = GoalKey::from_goal(&goal);
    assert!(
      engine
        .table
        .borrow()
        .get(&key)
        .is_some_and(|e| e.is_complete()),
      "the top goal must be marked complete after prove"
    );
    let second = prove_set(&engine, &goal);
    assert_eq!(first, second, "completed goal must serve cached answers");
  }

  /// Completeness across *two* predicates, where a recursive subgoal is first
  /// reached only through a *derived* subject. Two rules:
  ///
  /// ```text
  /// (?x :p ?y) ∧ (?y :q ?z) ⇒ (?x :p ?z)        # p-hop bridges through q
  /// (?a :q ?b) ∧ (?b :q ?c) ⇒ (?a :q ?c)        # q is itself transitive
  /// ```
  ///
  /// Data: `a :p m`, `m :q n`, `n :q o`. The answer `a :p o` needs q's derived
  /// edge `m→o`, which only exists after `:q`'s own closure; the `:q` subgoal
  /// `m :q ?` is first reached mid-round via the derived `?y = m`. This exercises
  /// `run_to_fixpoint` re-driving a freshly-born recursive subgoal to its own
  /// fixpoint before the parent is completed, across `FxHashMap` iteration orders
  /// (looped). Note: this fixture has a single path to each answer, so the parent
  /// grows the same round the subgoal is born — it does not on its own show the
  /// table-grew guard is *necessary* (it passes with the guard removed under the
  /// current hash order). The guard is kept as a sound, cheap defense for the
  /// dual-path case the round loop could otherwise complete prematurely.
  #[test]
  fn c5_recursive_subgoal_via_derived_subject_reaches_fixpoint() {
    let p_hop = Rule::new(
      "p-hop",
      vec![
        TriplePattern::new(var("x"), con(ex("p")), var("y")),
        TriplePattern::new(var("y"), con(ex("q")), var("z")),
      ],
      vec![TriplePattern::new(var("x"), con(ex("p")), var("z"))],
    );
    let q_transitive = Rule::new(
      "q-transitive",
      vec![
        TriplePattern::new(var("a"), con(ex("q")), var("b")),
        TriplePattern::new(var("b"), con(ex("q")), var("c")),
      ],
      vec![TriplePattern::new(var("a"), con(ex("q")), var("c"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("p"),
      ex("m"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("m"),
      ex("q"),
      ex("n"),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("n"),
      ex("q"),
      ex("o"),
      GraphName::DefaultGraph,
    ));

    // Run repeatedly: the fix must hold regardless of FxHashMap iteration order.
    for _ in 0..8 {
      let engine = BackwardChainEngine::new(vec![p_hop.clone(), q_transitive.clone()], &ds);
      let goal = TriplePattern::new(con(ex("a")), con(ex("p")), var("o"));
      let got = prove_set(&engine, &goal);
      // a :p m (base), a :p n (via m→n), a :p o (via derived m→o).
      let expected: HashSet<Triple> = ["m", "n", "o"]
        .into_iter()
        .map(|o| Triple::new(ex("a"), ex("p"), ex(o)))
        .collect();
      assert_eq!(
        got, expected,
        "a :p o requires q's derived edge m→o; subgoal must reach fixpoint"
      );
    }
  }

  // ---- C7: P2 acceptance gate ----
  //
  // The prior C1–C6 tests use hand-rolled *concrete-head* rules (e.g.
  // `rel-transitive` with head predicate `:rel`). Those never exercise the
  // var-head candidate bucket or the `?p rdf:type owl:TransitiveProperty` body
  // conjunct. C7 is the gate for the *real shipped* `owl_simple_rules()` /
  // `rdfs_rules()`: it loads those presets, drives the recursive owl rules
  // through `var_head_rules` (C1), and pins the exact closure (C5).
  //
  // Oracle of truth: the forward Rete engine. `forward_closure` materializes the
  // same rule set + base facts and the backward `prove(?s ?p ?o)` set must equal
  // it (parity). Every hardcoded expected set in tests 1–3 is *also* cross-checked
  // against `forward_closure` on the same facts, so a hardcoded typo cannot pass
  // silently — and a backward≠forward divergence means a real engine bug, not a
  // test error.

  use crate::ForwardChainEngine;

  /// The OWL namespace IRI for a local name (`owl:TransitiveProperty` etc.).
  /// `owl::SAME_AS` / `owl::INVERSE_OF` are exported, but `TransitiveProperty` /
  /// `SymmetricProperty` live only as inline strings in `owl_simple_rules`.
  fn owlc(local: &str) -> NamedNode {
    NamedNode::new(format!("http://www.w3.org/2002/07/owl#{local}")).unwrap()
  }

  /// Build the `InMemoryDataset` for backward proving from a `(s, p, o)` edge
  /// list. The *same* list seeds the forward oracle (see `forward_closure`), so a
  /// fact typo can never make the two engines diverge spuriously.
  fn dataset_from(facts: &[(NamedNode, NamedNode, NamedNode)]) -> InMemoryDataset {
    let mut ds = InMemoryDataset::new();
    for (s, p, o) in facts {
      ds.insert(Quad::new(
        s.clone(),
        p.clone(),
        o.clone(),
        GraphName::DefaultGraph,
      ));
    }
    ds
  }

  /// The forward engine's materialized closure of `rules` over `facts`: base
  /// facts ∪ every rule-derived triple. The sink fires *only* on derived triples
  /// (seed triples are excluded by contract), so the base facts are unioned in
  /// explicitly. This is the parity oracle.
  fn forward_closure(
    rules: Vec<Rule>,
    facts: &[(NamedNode, NamedNode, NamedNode)],
  ) -> HashSet<Triple> {
    let mut engine = ForwardChainEngine::with_rules(rules).expect("rules compile");
    let mut all: HashSet<Triple> = HashSet::new();
    for (s, p, o) in facts {
      let t = Triple::new(s.clone(), p.clone(), o.clone());
      all.insert(t.clone());
      engine.assert_triple(t);
    }
    engine
      .run_to_fixpoint_with_sink(|t| {
        all.insert(t.clone());
      })
      .expect("forward fixpoint terminates");
    all
  }

  /// Scenario 1 — `owl-transitive` closure over the real preset rule.
  ///
  /// `:p a owl:TransitiveProperty` + the chain a→b→c→d. `owl-transitive` has a
  /// **variable head predicate**, so a concrete-predicate goal `? :p ?` only
  /// reaches it through `var_head_rules` (C1). The fixpoint loop (C5) must derive
  /// the full transitive closure: 3 base edges + a→c, b→d, a→d. Both the
  /// all-subjects goal and a concrete-subject variant `:a :p ?` are pinned.
  #[test]
  fn c7_owl_transitive_full_closure() {
    let p = ex("p");
    let mut facts = vec![(p.clone(), rdf_type(), owlc("TransitiveProperty"))];
    for (s, o) in [("a", "b"), ("b", "c"), ("c", "d")] {
      facts.push((ex(s), p.clone(), ex(o)));
    }

    let ds = dataset_from(&facts);
    let engine = BackwardChainEngine::new(crate::owl_simple_rules(), &ds);

    // ? :p ? — full closure of the chain under transitivity.
    let goal = TriplePattern::new(var("s"), con(p.clone()), var("o"));
    let got = prove_set(&engine, &goal);
    let expected: HashSet<Triple> = [
      ("a", "b"),
      ("b", "c"),
      ("c", "d"),
      ("a", "c"),
      ("b", "d"),
      ("a", "d"),
    ]
    .into_iter()
    .map(|(s, o)| Triple::new(ex(s), p.clone(), ex(o)))
    .collect();
    assert_eq!(got, expected, "transitive closure of a→b→c→d over :p");

    // Cross-check the hardcoded set against the forward oracle restricted to :p
    // edges (the declaration triple has predicate rdf:type, not :p).
    let oracle_p: HashSet<Triple> = forward_closure(crate::owl_simple_rules(), &facts)
      .into_iter()
      .filter(|t| t.predicate == p)
      .collect();
    assert_eq!(
      got, oracle_p,
      "scenario-1 expected set must match forward oracle"
    );

    // Concrete-subject variant: :a :p ? — only a's reachable nodes.
    let goal_a = TriplePattern::new(con(ex("a")), con(p.clone()), var("o"));
    let got_a = prove_set(&engine, &goal_a);
    let expected_a: HashSet<Triple> = ["b", "c", "d"]
      .into_iter()
      .map(|o| Triple::new(ex("a"), p.clone(), ex(o)))
      .collect();
    assert_eq!(got_a, expected_a, ":a :p ? = {{b, c, d}}");
  }

  /// Scenario 2 — `owl-sameAs-trans` + `owl-sameAs-sym` equivalence closure.
  ///
  /// `:a owl:sameAs :b`, `:b owl:sameAs :c`. With *both* sameAs rules in the
  /// preset, the closure is the full equivalence relation over {a, b, c}. The
  /// reflexive `:a owl:sameAs :a` is **load-bearing**: it is reachable only via
  /// the sym+trans interplay (a~b → b~a → trans → a~a), exactly the kind of
  /// answer a backward-incompleteness bug drops. `:a owl:sameAs ?` therefore
  /// returns objects {a, b, c}, not just {b, c}.
  #[test]
  fn c7_owl_sameas_equivalence_closure() {
    let same = NamedNode::new(crate::owl::SAME_AS).unwrap();
    let facts = vec![
      (ex("a"), same.clone(), ex("b")),
      (ex("b"), same.clone(), ex("c")),
    ];

    let ds = dataset_from(&facts);
    let engine = BackwardChainEngine::new(crate::owl_simple_rules(), &ds);

    // :a owl:sameAs ? — a's equivalence class includes a itself (reflexive via
    // sym+trans), so the objects are {a, b, c}.
    let goal = TriplePattern::new(con(ex("a")), con(same.clone()), var("o"));
    let got = prove_set(&engine, &goal);
    let expected: HashSet<Triple> = ["a", "b", "c"]
      .into_iter()
      .map(|o| Triple::new(ex("a"), same.clone(), ex(o)))
      .collect();
    assert_eq!(
      got, expected,
      ":a owl:sameAs ? = {{a, b, c}} (reflexive a~a is the sym+trans tell)"
    );

    // Cross-check against the forward oracle restricted to :a-subject sameAs.
    let oracle_a: HashSet<Triple> = forward_closure(crate::owl_simple_rules(), &facts)
      .into_iter()
      .filter(|t| t.predicate == same && t.subject == ex("a").into())
      .collect();
    assert_eq!(
      got, oracle_a,
      "scenario-2 expected set must match forward oracle"
    );
  }

  /// Scenario 3 — cyclic transitive graph **terminates** with finite closure.
  ///
  /// `:p a owl:TransitiveProperty`, a→b and b→a. Without the in-progress cutoff
  /// the recursive `?x :p ?y` subgoal re-enters itself and loops forever; the
  /// memo table bounds it. The closure of the 2-cycle is the 4 edges a→a, a→b,
  /// b→a, b→b. The test passing at all *is* the termination guarantee.
  #[test]
  fn c7_owl_transitive_cyclic_terminates() {
    let p = ex("p");
    let facts = vec![
      (p.clone(), rdf_type(), owlc("TransitiveProperty")),
      (ex("a"), p.clone(), ex("b")),
      (ex("b"), p.clone(), ex("a")),
    ];

    let ds = dataset_from(&facts);
    let engine = BackwardChainEngine::new(crate::owl_simple_rules(), &ds);
    let goal = TriplePattern::new(var("s"), con(p.clone()), var("o"));

    // Must RETURN (not hang) and yield the finite closure.
    let got = prove_set(&engine, &goal);
    let expected: HashSet<Triple> = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
      .into_iter()
      .map(|(s, o)| Triple::new(ex(s), p.clone(), ex(o)))
      .collect();
    assert_eq!(got, expected, "closure of the 2-cycle a↔b under :p");

    let oracle_p: HashSet<Triple> = forward_closure(crate::owl_simple_rules(), &facts)
      .into_iter()
      .filter(|t| t.predicate == p)
      .collect();
    assert_eq!(
      got, oracle_p,
      "scenario-3 expected set must match forward oracle"
    );
  }

  /// Scenario 4a — parity vs forward `materialize` on `rdfs_rules()`.
  ///
  /// Same rule set + same base facts: backward `prove(?s ?p ?o)` must enumerate
  /// exactly what the forward engine materializes. `rdfs_rules` (rdfs2-domain /
  /// rdfs3-range) is non-recursive — the easy half of the gate.
  #[test]
  fn c7_parity_rdfs_all_wildcard() {
    let facts = vec![
      (ex("authored"), rdfs("domain"), ex("Author")),
      (ex("authored"), rdfs("range"), ex("Book")),
      (ex("alice"), ex("authored"), ex("book1")),
    ];

    let ds = dataset_from(&facts);
    let engine = BackwardChainEngine::new(crate::rdfs_rules(), &ds);
    let goal = TriplePattern::new(var("s"), var("p"), var("o"));

    let backward = prove_set(&engine, &goal);
    let forward = forward_closure(crate::rdfs_rules(), &facts);
    assert_eq!(
      backward, forward,
      "backward prove(?s ?p ?o) must equal forward materialize on rdfs_rules"
    );
  }

  /// Scenario 4b — parity vs forward `materialize` on `owl_simple_rules()`,
  /// split **per feature** so a mismatch localizes to one rule rather than
  /// hiding in a kitchen-sink dataset. Tests 1–3 cover transitive/sameAs; these
  /// add symmetric and inverseOf. Each asserts the full all-wildcard backward set
  /// equals the forward closure.
  #[test]
  fn c7_parity_owl_symmetric_all_wildcard() {
    // :m a owl:SymmetricProperty, :x :m :y ⇒ :y :m :x.
    let m = ex("m");
    let facts = vec![
      (m.clone(), rdf_type(), owlc("SymmetricProperty")),
      (ex("x"), m.clone(), ex("y")),
    ];

    let ds = dataset_from(&facts);
    let engine = BackwardChainEngine::new(crate::owl_simple_rules(), &ds);
    let goal = TriplePattern::new(var("s"), var("p"), var("o"));

    let backward = prove_set(&engine, &goal);
    let forward = forward_closure(crate::owl_simple_rules(), &facts);
    assert_eq!(
      backward, forward,
      "owl-symmetric: backward ?s ?p ?o must equal forward materialize"
    );
  }

  #[test]
  fn c7_parity_owl_inverseof_all_wildcard() {
    // :r owl:inverseOf :s, :u :r :v. `owl_simple_rules` has no inverseOf rule
    // any more (`ReasoningDataset`'s InverseIndex answers :v :s :u, see
    // `rules_test::inverse_of_index`), so neither bare engine derives it: the
    // parity still holds, now over the base facts.
    let inv = NamedNode::new(crate::owl::INVERSE_OF).unwrap();
    let facts = vec![(ex("r"), inv.clone(), ex("s")), (ex("u"), ex("r"), ex("v"))];

    let ds = dataset_from(&facts);
    let engine = BackwardChainEngine::new(crate::owl_simple_rules(), &ds);
    let goal = TriplePattern::new(var("s"), var("p"), var("o"));

    let backward = prove_set(&engine, &goal);
    let forward = forward_closure(crate::owl_simple_rules(), &facts);
    assert_eq!(
      backward, forward,
      "owl-inverseOf: backward ?s ?p ?o must equal forward materialize"
    );
  }

  // ---- 8a-3: rule-builder fixtures for backward builtin evaluation (8c) ----
  //
  // These construct `Rule`s (and seed datasets) exercising the four builtin
  // shapes the backward engine must learn to prove. They assert nothing yet —
  // `prove_conjunction`'s `Condition::Builtin` branch is still a stub (:551),
  // so 8c implements evaluation and these fixtures supply its inputs.
  //
  // Representation note: every builtin condition is encoded as
  // `Condition::Builtin(BuiltinCall { .. })` — including unary and comparison
  // builtins — because that is the only branch through which this backward
  // engine routes builtins (the `Condition::Pattern` branch is pure dataset
  // resolution). This intentionally follows load-set 8a-3's "How to build"
  // spec rather than the Rete/forward classifier described in `model.rs`,
  // which recognizes unary/comparison builtins as plain patterns by predicate.

  /// Base IRI for the W3C SWAP math builtins (`math:sum`, `math:negation`, …).
  fn math(local: &str) -> NamedNode {
    NamedNode::new(format!("http://www.w3.org/2000/10/swap/math#{local}")).unwrap()
  }

  /// (a) Value-producing UNARY rule: a builtin output grounds the head.
  ///
  /// ```turtle
  /// {  ?x :in ?v .              # pattern binds ?v to a numeric literal
  ///    ( ?v ) math:negation ?out .   # unary builtin: ?out := -(?v)
  /// } => {
  ///    ?x :negated ?out .       # head uses the builtin-produced ?out
  /// }
  /// ```
  ///
  /// Returns the rule plus a seed dataset (`:a :in 5`), so a 8c prover can
  /// check `?out = -5`.
  fn fixture_unary_value_rule() -> (Vec<Rule>, InMemoryDataset) {
    let rule = Rule::new(
      "unary_value",
      vec![
        Condition::Pattern(TriplePattern::new(
          var("x"),
          con(ex("in")),
          var("v"),
        )),
        Condition::Builtin(crate::BuiltinCall {
          predicate: math("negation"),
          args: vec![var("v")],
          output: var("out"),
        }),
      ],
      vec![TriplePattern::new(var("x"), con(ex("negated")), var("out"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("in"),
      Literal::from(5i64),
      GraphName::DefaultGraph,
    ));
    (vec![rule], ds)
  }

  /// (b) Tier-2 CHAINED-arithmetic rule: one builtin's output feeds the next.
  ///
  /// ```turtle
  /// {  ?x :a ?a . ?x :b ?b . ?x :c ?c .
  ///    ( ?a ?b ) math:sum ?s .          # ?s := ?a + ?b
  ///    ( ?s ?c ) math:difference ?d .   # ?d := ?s - ?c   (consumes ?s)
  /// } => {
  ///    ?x :result ?d .                  # head uses the chained ?d
  /// }
  /// ```
  ///
  /// Seed dataset (`:x :a 3 ; :b 4 ; :c 2`) ⇒ expected `?d = (3+4)-2 = 5`.
  fn fixture_chained_arith_rule() -> (Vec<Rule>, InMemoryDataset) {
    let rule = Rule::new(
      "chained_arith",
      vec![
        Condition::Pattern(TriplePattern::new(var("x"), con(ex("a")), var("a"))),
        Condition::Pattern(TriplePattern::new(var("x"), con(ex("b")), var("b"))),
        Condition::Pattern(TriplePattern::new(var("x"), con(ex("c")), var("c"))),
        Condition::Builtin(crate::BuiltinCall {
          predicate: math("sum"),
          args: vec![var("a"), var("b")],
          output: var("s"),
        }),
        Condition::Builtin(crate::BuiltinCall {
          predicate: math("difference"),
          args: vec![var("s"), var("c")],
          output: var("d"),
        }),
      ],
      vec![TriplePattern::new(var("x"), con(ex("result")), var("d"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("x"),
      ex("a"),
      Literal::from(3i64),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("x"),
      ex("b"),
      Literal::from(4i64),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("x"),
      ex("c"),
      Literal::from(2i64),
      GraphName::DefaultGraph,
    ));
    (vec![rule], ds)
  }

  /// (c) OUT-OF-ORDER rule: a builtin is placed BEFORE the pattern that produces
  /// its input, forcing the prover to reorder conditions before evaluation.
  ///
  /// Same logical content as (a), but the body lists the builtin first:
  ///
  /// ```turtle
  /// {  ( ?v ) math:negation ?out .   # builtin precedes its producer
  ///    ?x :in ?v .                   # pattern that actually binds ?v
  /// } => {
  ///    ?x :negated ?out .
  /// }
  /// ```
  ///
  /// Shares the seed dataset shape of (a) (`:a :in 5` ⇒ `?out = -5`).
  fn fixture_out_of_order_rule() -> (Vec<Rule>, InMemoryDataset) {
    let rule = Rule::new(
      "out_of_order",
      vec![
        Condition::Builtin(crate::BuiltinCall {
          predicate: math("negation"),
          args: vec![var("v")],
          output: var("out"),
        }),
        Condition::Pattern(TriplePattern::new(var("x"), con(ex("in")), var("v"))),
      ],
      vec![TriplePattern::new(var("x"), con(ex("negated")), var("out"))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("in"),
      Literal::from(5i64),
      GraphName::DefaultGraph,
    ));
    (vec![rule], ds)
  }

  /// (d) COMPARISON rule: a `math:greaterThan` builtin acts as a filter.
  ///
  /// ```turtle
  /// {  ?x :score ?v .
  ///    ?v math:greaterThan 60 .   # filter: keep only ?v > 60
  /// } => {
  ///    ?x a :Passing .
  /// }
  /// ```
  ///
  /// The engine's Compare semantics evaluate `args[0] OP output`, so the
  /// comparison operand `60` is the `output` position (not a `( ?v 60 ) … true`
  /// N3-style triple): `?v > 60`. Seed dataset has one passing (`:a 75`) and one
  /// failing (`:b 50`) subject so 8c can assert the filter discriminates.
  fn fixture_comparison_rule() -> (Vec<Rule>, InMemoryDataset) {
    let rule = Rule::new(
      "comparison_filter",
      vec![
        Condition::Pattern(TriplePattern::new(var("x"), con(ex("score")), var("v"))),
        Condition::Builtin(crate::BuiltinCall {
          predicate: math("greaterThan"),
          args: vec![var("v")],
          output: con(Literal::from(60i64)),
        }),
      ],
      vec![TriplePattern::new(var("x"), con(rdf_type()), con(ex("Passing")))],
    );

    let mut ds = InMemoryDataset::new();
    ds.insert(Quad::new(
      ex("a"),
      ex("score"),
      Literal::from(75i64),
      GraphName::DefaultGraph,
    ));
    ds.insert(Quad::new(
      ex("b"),
      ex("score"),
      Literal::from(50i64),
      GraphName::DefaultGraph,
    ));
    (vec![rule], ds)
  }

  // ---- 8c: assertion tests proving backward builtin ordering ----------------
  //
  // These exercise the skip-until-bound builtin scheduling in
  // `prove_conjunction` against the 8a-3 fixtures. Each proves the rule's head
  // goal and asserts the builtin-grounded answer (value + Trap-D datatype).

  /// 8c-1: value-producing unary proof. `fixture_unary_value_rule` negates the
  /// integer 5 bound by `:a :in 5`. The derived triple must be exactly
  /// `:a :negated -5` with `-5` typed `xsd:integer` (Trap-D parity with
  /// forward, which canonicalizes int→int). Exact `Triple` equality pins the
  /// literal datatype, not just the value.
  #[test]
  fn c1_unary_builtin_grounds_head() {
    let (rules, ds) = fixture_unary_value_rule();
    let engine = BackwardChainEngine::new(rules, &ds);
    let goal = TriplePattern::new(con(ex("a")), con(ex("negated")), var("out"));

    let got = prove_set(&engine, &goal);
    let expected = Triple::new(ex("a"), ex("negated"), Literal::from(-5i64));
    assert!(
      got.contains(&expected),
      "unary builtin must derive :a :negated -5 (xsd:integer); got {got:?}"
    );
    assert_eq!(got.len(), 1, "exactly one derivation expected; got {got:?}");
  }

  /// 8c-2: Tier-2 chained arithmetic. `fixture_chained_arith_rule` computes
  /// `?s := ?a + ?b` then `?d := ?s - ?c`. The presence of the final
  /// `:x :result 5` triple proves the second builtin (`math:difference`) saw
  /// the first builtin's output `?s` — i.e. ordering holds across two builtins.
  #[test]
  fn c2_chained_arithmetic_threads_first_builtin_output() {
    let (rules, ds) = fixture_chained_arith_rule();
    let engine = BackwardChainEngine::new(rules, &ds);
    let goal = TriplePattern::new(con(ex("x")), con(ex("result")), var("d"));

    let got = prove_set(&engine, &goal);
    // (3 + 4) - 2 = 5, as xsd:integer.
    let expected = Triple::new(ex("x"), ex("result"), Literal::from(5i64));
    assert!(
      got.contains(&expected),
      "chained builtins must derive :x :result 5; got {got:?}"
    );
    assert_eq!(got.len(), 1, "exactly one derivation expected; got {got:?}");
  }

  /// 8c-3: out-of-order body. `fixture_out_of_order_rule` lists the
  /// `math:negation` builtin BEFORE the pattern that binds its input `?v`. The
  /// skip-until-bound scheduler must defer the not-ready builtin, prove the
  /// pattern, then evaluate the builtin — yielding the SAME answer set as the
  /// in-order unary form (8c-1). Equal result sets prove reordering, not luck.
  #[test]
  fn c3_out_of_order_body_matches_in_order() {
    let (in_rules, in_ds) = fixture_unary_value_rule();
    let in_engine = BackwardChainEngine::new(in_rules, &in_ds);
    let in_goal = TriplePattern::new(con(ex("a")), con(ex("negated")), var("out"));
    let in_order = prove_set(&in_engine, &in_goal);

    let (ooo_rules, ooo_ds) = fixture_out_of_order_rule();
    let ooo_engine = BackwardChainEngine::new(ooo_rules, &ooo_ds);
    let ooo_goal = TriplePattern::new(con(ex("a")), con(ex("negated")), var("out"));
    let ooo = prove_set(&ooo_engine, &ooo_goal);

    assert_eq!(
      ooo, in_order,
      "out-of-order body must derive the same answers as the in-order form"
    );
    assert!(
      ooo.contains(&Triple::new(ex("a"), ex("negated"), Literal::from(-5i64))),
      "out-of-order body must still derive :a :negated -5; got {ooo:?}"
    );
  }

  /// 8c-4: comparison filter. `fixture_comparison_rule` keeps only subjects
  /// whose score is `> 60` via `math:greaterThan ... true`. `:a` (75) must be
  /// derived `a :Passing`; `:b` (50) must be pruned. This exercises
  /// compare-mode `Pass` (admit) vs `Fail` (prune) in backward chaining.
  #[test]
  fn c4_comparison_filter_admits_and_prunes() {
    let (rules, ds) = fixture_comparison_rule();
    let engine = BackwardChainEngine::new(rules, &ds);
    let goal = TriplePattern::new(var("x"), con(rdf_type()), con(ex("Passing")));

    let got = prove_set(&engine, &goal);
    assert!(
      got.contains(&Triple::new(ex("a"), rdf_type(), ex("Passing"))),
      ":a (75 > 60) must be derived :Passing; got {got:?}"
    );
    assert!(
      !got.contains(&Triple::new(ex("b"), rdf_type(), ex("Passing"))),
      ":b (50 !> 60) must be pruned; got {got:?}"
    );
    assert_eq!(got.len(), 1, "only :a should pass the filter; got {got:?}");
  }

  /// 8c-5: forward/backward parity gate (in-module). For the unary (a) and
  /// chained (b) rules, the forward `materialize()` closure and the backward
  /// `prove` answer set must agree on the rule-derived head predicate. The
  /// forward side enumerates via `quads_matching(None×4)` (the established
  /// harness path, not raw `prove`), filtered to the head predicate; the
  /// backward side proves the head goal directly. Equal sets close the gate.
  fn forward_derived<P: Fn(&Triple) -> bool>(
    rules: Vec<Rule>,
    ds: InMemoryDataset,
    keep: P,
  ) -> HashSet<Triple> {
    use crate::model::reasoning_dataset::ReasoningDataset;
    let mut reasoner = ReasoningDataset::new(ds).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();
    reasoner
      .quads_matching(None, None, None, None)
      .filter_map(|r| r.ok())
      .map(|q| Triple::new(q.subject, q.predicate, q.object))
      .filter(|t| keep(t))
      .collect()
  }

  #[test]
  fn c5_forward_backward_parity() {
    // (a) unary negation: parity on the :negated head predicate.
    {
      let negated = ex("negated");
      let keep = |t: &Triple| t.predicate == negated;

      let (b_rules, b_ds) = fixture_unary_value_rule();
      let b_engine = BackwardChainEngine::new(b_rules, &b_ds);
      let goal = TriplePattern::new(var("x"), con(ex("negated")), var("out"));
      let backward = prove_set(&b_engine, &goal);

      let (f_rules, f_ds) = fixture_unary_value_rule();
      let forward = forward_derived(f_rules, f_ds, keep);

      assert_eq!(
        forward, backward,
        "unary rule: forward materialize and backward prove must agree on :negated"
      );
      assert!(
        backward.contains(&Triple::new(ex("a"), ex("negated"), Literal::from(-5i64))),
        "parity must be non-vacuous: :a :negated -5 present; got {backward:?}"
      );
    }

    // (b) chained arithmetic: parity on the :result head predicate.
    {
      let result = ex("result");
      let keep = |t: &Triple| t.predicate == result;

      let (b_rules, b_ds) = fixture_chained_arith_rule();
      let b_engine = BackwardChainEngine::new(b_rules, &b_ds);
      let goal = TriplePattern::new(var("x"), con(ex("result")), var("d"));
      let backward = prove_set(&b_engine, &goal);

      let (f_rules, f_ds) = fixture_chained_arith_rule();
      let forward = forward_derived(f_rules, f_ds, keep);

      assert_eq!(
        forward, backward,
        "chained rule: forward materialize and backward prove must agree on :result"
      );
      assert!(
        backward.contains(&Triple::new(ex("x"), ex("result"), Literal::from(5i64))),
        "parity must be non-vacuous: :x :result 5 present; got {backward:?}"
      );
    }
  }

  // -- Path reach-set memo ----------------------------------------------------

  use std::sync::Arc;

  fn plus_p(local: &str) -> Arc<PathCond> {
    use crate::rules::path::PropertyPath;
    Arc::new(PathCond::new(PropertyPath::OneOrMore(Box::new(PropertyPath::Iri(ex(local))))))
  }

  fn path_cond(s: PatternTerm, path: &Arc<PathCond>, o: PatternTerm) -> Condition {
    Condition::Path { subject: s, path: Arc::clone(path), object: o }
  }

  fn chain(facts: &[(&str, &str, &str)]) -> InMemoryDataset {
    let mut ds = InMemoryDataset::new();
    for (s, p, o) in facts {
      ds.insert(Quad::new(ex(s), ex(p), ex(o), GraphName::DefaultGraph));
    }
    ds
  }

  fn objects(answers: &[Bindings]) -> HashSet<Term> {
    answers.iter().filter_map(|b| b.get(&Variable::new("y")).cloned()).collect()
  }

  #[test]
  fn path_cache_hits_in_rule_less_mode() {
    let ds = chain(&[("a", "p", "b"), ("b", "p", "c")]);
    let engine = BackwardChainEngine::new(vec![], &ds);
    let pc = plus_p("p");
    let cond = path_cond(con(ex("a")), &pc, var("y"));
    let first = engine.solve(std::slice::from_ref(&cond));
    assert_eq!(engine.path_cache_hits.get(), 0);
    let second = engine.solve(&[path_cond(con(ex("a")), &pc, var("y"))]);
    assert!(engine.path_cache_hits.get() >= 1);
    assert_eq!(first, second);
    assert_eq!(objects(&first), [ex("b"), ex("c")].into_iter().map(Term::from).collect());
    // Both-bound reuses the cached forward set, same answers.
    assert_eq!(engine.solve(&[path_cond(con(ex("a")), &pc, con(ex("c")))]).len(), 1);
    assert!(engine.solve(&[path_cond(con(ex("c")), &pc, con(ex("a")))]).is_empty());
  }

  #[test]
  fn path_cache_unused_with_rules() {
    // `q` edges become `p` edges through a rule, so `p+` grows across rounds.
    let ds = chain(&[("a", "p", "b"), ("b", "q", "c"), ("c", "p", "d")]);
    let q_to_p = crate::RuleBuilder::named("q-to-p")
      .when(TriplePattern::new(var("x"), con(ex("q")), var("z")))
      .then(TriplePattern::new(var("x"), con(ex("p")), var("z")))
      .build()
      .unwrap();
    let engine = BackwardChainEngine::new(vec![q_to_p], &ds);
    let pc = plus_p("p");
    let want: HashSet<Term> = [ex("b"), ex("c"), ex("d")].into_iter().map(Term::from).collect();
    for _ in 0..2 {
      assert_eq!(objects(&engine.solve(&[path_cond(con(ex("a")), &pc, var("y"))])), want);
    }
    assert_eq!(engine.path_cache_hits.get(), 0);
    assert!(engine.path_cache.borrow().is_empty());
  }

  #[test]
  fn path_cache_is_per_engine() {
    let pc = plus_p("p");
    let cond = path_cond(con(ex("a")), &pc, var("y"));
    let small = chain(&[("a", "p", "b")]);
    let before = objects(&BackwardChainEngine::new(vec![], &small).solve(std::slice::from_ref(&cond)));
    let grown = chain(&[("a", "p", "b"), ("b", "p", "c")]);
    let after = objects(&BackwardChainEngine::new(vec![], &grown).solve(std::slice::from_ref(&cond)));
    assert_eq!(before.len(), 1);
    assert_eq!(after.len(), 2);
  }
}

#[cfg(test)]
mod quantifier_tests {
  //! `NotIncludes` / `Aggregate` / `ForAll` over a saturated oracle (no rules):
  //! the evaluation the stratified materializer runs per stratum.
  use super::*;
  use crate::load_n3_rules_from_str;
  use crate::model::dataset::InMemoryDataset;
  use oxrdf::{GraphName, Quad};

  const PREFIXES: &str = "@prefix : <http://example.org/> .
    @prefix log: <http://www.w3.org/2000/10/swap/log#> .
    @prefix list: <http://www.w3.org/2000/10/swap/list#> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .";

  fn ex(l: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{l}")).unwrap()
  }

  /// Local names bound to `?c` by the single rule body in `rule`, over `facts`.
  fn solutions(rule: &str, facts: &[(&str, &str, &str)]) -> Vec<String> {
    let (rules, _) = load_n3_rules_from_str(&format!("{PREFIXES}\n{rule}")).unwrap();
    let mut ds = InMemoryDataset::new();
    for (s, p, o) in facts {
      ds.insert(Quad::new(ex(s), ex(p), ex(o), GraphName::DefaultGraph));
    }
    let mut conds = rules[0].conditions.clone();
    lift_triple_builtins(&mut conds);
    let engine = BackwardChainEngine::new(vec![], &ds);
    let mut out: Vec<String> = engine
      .prove_conjunction(&conds, Bindings::new())
      .iter()
      .filter_map(|b| match b.get(&Variable::new("c")) {
        Some(Term::NamedNode(n)) => Some(n.as_str().trim_start_matches("http://example.org/").to_string()),
        _ => None,
      })
      .collect();
    out.sort();
    out.dedup();
    out
  }

  const CUSTOMERS: &[(&str, &str, &str)] = &[
    ("alice", "type", "Customer"),
    ("bob", "type", "Customer"),
    ("carol", "type", "Customer"),
    ("r1", "customer", "alice"),
    ("r2", "customer", "alice"),
    ("r3", "customer", "bob"),
    ("r1", "type", "Late"),
    ("r2", "type", "Late"),
    ("r3", "type", "OnTime"),
  ];

  #[test]
  fn not_includes_keeps_customers_without_rentals() {
    let rule = "{ ?c :type :Customer . ?_scope log:notIncludes { ?r :customer ?c } . } => { ?c :type :Idle } .";
    assert_eq!(solutions(rule, CUSTOMERS), ["carol"]);
  }

  #[test]
  fn count_at_least_two() {
    // dolfin's `at least 2` shape, verbatim (irukame turtle_rule_quantifier).
    let rule = "{ ?c :type :Customer .
        ( ?r { ?r :customer ?c . } ?_v1 ) log:collectAllIn ?_scope . ?_v1 list:length ?_v2 .
        ?_v2 math:notLessThan 2 . } => { ?c :type :Flag } .";
    assert_eq!(solutions(rule, CUSTOMERS), ["alice"]);
  }

  #[test]
  fn count_compared_to_constant() {
    // `exactly 0`, with the count compared to a constant object of list:length.
    let rule = "{ ?c :type :Customer .
        ( ?r { ?r :customer ?c } ?l ) log:collectAllIn ?_scope . ?l list:length 0 . }
        => { ?c :type :Idle } .";
    assert_eq!(solutions(rule, CUSTOMERS), ["carol"]);
  }

  #[test]
  fn for_all_is_vacuous_on_empty_domain() {
    // Every rental of ?c is Late: alice (all late), carol (no rentals).
    let rule = "{ ?c :type :Customer .
        ( { ?r :customer ?c } { ?r :type :Late } ) log:forAllIn ?_scope . }
        => { ?c :type :AlwaysLate } .";
    assert_eq!(solutions(rule, CUSTOMERS), ["alice", "carol"]);
  }

  #[test]
  fn quantifier_before_its_outer_pattern_is_deferred() {
    // Written first, still evaluated after ?c is bound.
    let rule = "{ ?_scope log:notIncludes { ?r :customer ?c } . ?c :type :Customer . } => { ?c :type :Idle } .";
    assert_eq!(solutions(rule, CUSTOMERS), ["carol"]);
  }
}

#[cfg(test)]
mod static_order_tests {
  use super::*;
  use crate::load_n3_rules_from_str;

  fn order(body: &str) -> Result<Vec<usize>, Vec<String>> {
    let src = format!(
      "@prefix : <http://example.org/> . @prefix math: <http://www.w3.org/2000/10/swap/math#> .
       {{ {body} }} => {{ ?x :q :yes }} ."
    );
    let (rules, _) = load_n3_rules_from_str(&src).unwrap();
    let mut conds = rules[0].conditions.clone();
    lift_triple_builtins(&mut conds);
    static_order(&conds).map_err(|vs| vs.into_iter().map(|v| v.0).collect())
  }

  #[test]
  fn static_order_keeps_ready_order_and_moves_builtin_after_binder() {
    assert_eq!(order("?x :p ?v . ?v math:greaterThan 5"), Ok(vec![0, 1]));
    assert_eq!(order("?v math:greaterThan 5 . ?x :p ?v"), Ok(vec![1, 0]));
    assert_eq!(order("?y math:greaterThan 5 . ?x :p ?v"), Err(vec!["y".to_string()]));
  }
}
