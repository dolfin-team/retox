use std::collections::{HashSet, VecDeque};

use log::info;
use oxrdf::Triple;
use rustc_hash::FxHashMap;

use crate::{
  Now, Rule, engine::rete::network::ReteNetwork, index::inverse_of::InverseIndex,
};

/// Errors from the forward-chaining engine.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
  #[error("rule compilation failed: {0}")]
  RuleCompilation(String),

  #[error("cycle limit exceeded after {0} iterations")]
  CycleLimit(u64),

  /// More than `rounds` fixpoint rounds: the rules keep inventing terms (e.g.
  /// a `math:sum` counter in a recursive rule). Raised instead of returning
  /// partial results.
  #[error("no fixpoint after {rounds} rounds (rules keep deriving new terms)")]
  NoFixpoint { rounds: usize },
  /// More than `limit` derived triples in one materialization: a rule likely
  /// joins unrelated patterns (cross product). Raised instead of running out
  /// of memory.
  #[error("too many derived facts (over {limit}): a rule likely joins unrelated patterns")]
  TooManyFacts { limit: usize },
}

/// Default cap on fixpoint rounds (Rete generations, backward tabling rounds,
/// stratum iterations) before [`EngineError::NoFixpoint`].
pub const DEFAULT_MAX_ROUNDS: usize = 10_000;

/// Default cap on triples popped per `run_to_fixpoint_with_sink` call
/// before [`EngineError::CycleLimit`].
pub(crate) const DEFAULT_MAX_ITERATIONS: u64 = 10_000_000;

/// Default cap on derived triples per materialization: Rete-derived triples
/// and stratum heads alike. Past it the run stops with
/// [`EngineError::TooManyFacts`].
pub const DEFAULT_MAX_DERIVED: usize = 2_000_000;

/// Quantified rules (`log:notIncludes` / `forAllIn` / `collectAllIn`) and
/// property-path rules need stratified evaluation, which lives in
/// `ReasoningDataset`. This engine is
/// Rete-only: reject them rather than let Rete evaluate them wrongly.
fn check_monotonic(rule: &Rule) -> Result<(), EngineError> {
  if rule.needs_strata() {
    return Err(EngineError::RuleCompilation(format!(
      "rule '{}': quantified or property-path conditions need stratified evaluation; load it into a ReasoningDataset",
      rule.name
    )));
  }
  Ok(())
}

/// [`Rule::validate`] as an [`EngineError`]. Its messages already start with
/// `Rule '<name>'`, so no prefix is added.
pub(crate) fn validate_rule(rule: &Rule) -> Result<(), EngineError> {
  rule.validate().map_err(EngineError::RuleCompilation)
}

/// What the forward engine requires of a rule: monotonic first (callers rely
/// on its "load it into a ReasoningDataset" message), then valid. Touches no
/// state.
fn check_rule(rule: &Rule) -> Result<(), EngineError> {
  check_monotonic(rule)?;
  validate_rule(rule)
}

/// The forward chaining inference engine.
///
/// This engine implements forward-chaining reasoning using the Rete algorithm.
/// It takes a set of rules; triples are fed with
/// [`assert_triple`](Self::assert_triple), processed through the Rete network,
/// and derived triples are handed to a sink.
///
/// # Process Overview
///
/// 1. **Initialization**: Rules are compiled into the Rete network
/// 2. **Assertion**: Triples are asserted into the engine
/// 3. **Matching**: Each triple is matched against alpha nodes in the network
/// 4. **Joining**: Beta nodes join partial matches from multiple conditions
/// 5. **Firing**: When all conditions match, terminal nodes fire and produce
///    inferred triples
/// 6. **Iteration**: New triples are queued and processed until fixpoint
///    (no new triples can be derived)
///
/// # Example
///
/// ```
/// use oxrdf::{NamedNode, Triple, vocab::{rdf, rdfs}};
/// use retox::{ForwardChainEngine, rdfs_rules};
///
/// let ex = |s: &str| NamedNode::new(format!("http://example.org/{s}")).unwrap();
/// let mut engine = ForwardChainEngine::with_rules(rdfs_rules()).unwrap();
/// engine.assert_triple(Triple::new(ex("owns"), rdfs::DOMAIN.into_owned(), ex("Person")));
/// engine.assert_triple(Triple::new(ex("alice"), ex("owns"), ex("car")));
///
/// let mut derived = Vec::new();
/// engine.run_to_fixpoint_with_sink(|t| derived.push(t.clone())).unwrap();
/// assert!(derived.contains(&Triple::new(ex("alice"), rdf::TYPE.into_owned(), ex("Person"))));
/// ```
#[derive(Clone)]
pub struct ForwardChainEngine {
  /// The compiled Rete network for this engine.
  network: ReteNetwork,
  /// Derivation counts: per rule-derived triple in reference form, the number
  /// of rule instances (terminal tokens × heads) deriving it. Counted at the
  /// terminal before duplicate suppression, so a re-derivation increments it;
  /// novelty is the 0 → 1 step. Seeds are not counted. `rebuild_network`
  /// leaves the counts as they are: its callers mark the dataset stale and the
  /// next run [`reset`](Self::reset)s them before they are read again.
  known: FxHashMap<Triple, u32>,
  /// Every triple already fed to the Rete (seeded or derived). A rule
  /// re-deriving a seed (`rdfs:domain` re-typing a typed instance) still
  /// counts and reaches the sink, but is not fed again: a second copy only
  /// duplicates every alpha match and join (a list-key deployment: each
  /// `?x a C` twice, 4x the `?this`/`?o` pairs).
  fed: HashSet<Triple>,
  /// Queue of newly asserted triples to process.
  ///
  /// Triples are added to this queue when asserted and processed
  /// in FIFO order during forward chaining.
  pending: VecDeque<Triple>,
  /// Rules indexed by name for O(1) lookup
  rules_by_name: FxHashMap<String, Rule>,
  /// Cap on rounds per [`run_to_fixpoint_with_sink`](Self::run_to_fixpoint_with_sink) call.
  max_rounds: usize,
  /// Cap on triples popped per `run_to_fixpoint_with_sink` call (backstop;
  /// `max_rounds` is the real runaway guard).
  max_iterations: u64,
  /// Cap on the size of `known` (derived triples) before
  /// [`EngineError::TooManyFacts`].
  max_derived: usize,
  /// `owl:inverseOf` classes: every triple entering the network (seed or
  /// derived) is rewritten into its reference property, and the network is
  /// compiled from the rewritten rules. Empty by default (no rewriting).
  inverse: InverseIndex,
  /// Statistics about engine execution.
  pub stats: EngineStats,
}

impl ForwardChainEngine {
  /// Creates a new forward chaining engine with the given rules.
  ///
  /// This constructor compiles all rules into the Rete network. Each rule
  /// is validated before compilation to ensure variables in conclusions
  /// are properly bound in conditions; rules that need stratified evaluation
  /// (quantified or property-path conditions) are rejected.
  ///
  /// # Arguments
  ///
  /// * `rules` - A vector of rules to use for inference
  ///
  /// # Returns
  ///
  /// Returns `Ok(ForwardChainEngine)` if all rules are valid and
  /// compilation succeeds, or an error if validation or compilation fails.
  ///
  /// # Example
  ///
  /// ```
  /// use retox::{ForwardChainEngine, rdfs_rules};
  ///
  /// let engine = ForwardChainEngine::with_rules(rdfs_rules()).unwrap();
  /// assert_eq!(engine.rule_count(), rdfs_rules().len());
  /// ```
  ///
  /// Rule names must be unique: a later duplicate replaces an earlier one.
  pub fn with_rules(rules: Vec<Rule>) -> Result<Self, EngineError> {
    for rule in &rules {
      check_rule(rule)?;
    }

    // Index rules by name for fast lookup
    let rules_by_name: FxHashMap<String, Rule> =
      rules.into_iter().map(|r| (r.name.to_string(), r)).collect();

    let mut engine = Self {
      network: ReteNetwork::new(),
      known: FxHashMap::default(),
      fed: HashSet::new(),
      pending: VecDeque::new(),
      stats: EngineStats::default(),
      rules_by_name,
      max_rounds: DEFAULT_MAX_ROUNDS,
      max_iterations: DEFAULT_MAX_ITERATIONS,
      max_derived: DEFAULT_MAX_DERIVED,
      inverse: InverseIndex::new(),
    };
    engine.rebuild_network()?;
    for name in engine.rules_by_name.keys() {
      info!("Compiled rule: {name}");
    }
    engine.network.info_stats();
    Ok(engine)
  }

  pub fn new() -> Result<Self, EngineError> {
    Self::with_rules(vec![])
  }

  /// Discard all state (known triples, pending queue, Rete tokens)
  /// but keep the compiled rules.  Called by `ReasoningDataset::materialize`
  /// before re-seeding.
  pub fn reset(&mut self) -> Result<(), EngineError> {
    self.pending.clear();
    self.known.clear();
    self.fed.clear();
    self.network.clear_tokens();
    self.network.units = Default::default();
    self.stats = EngineStats::default();
    Ok(())
  }

  // -- Rule management --------------------------------------------------

  pub fn rule_count(&self) -> usize {
    self.rules_by_name.len()
  }

  /// Look up a rule by its exact name in O(1) time.
  ///
  /// Returns a reference to the `Rule` if found, or `None` if no rule
  /// with that name has been loaded into the engine.
  pub fn get_rule(&self, name: &str) -> Option<&Rule> {
    self.rules_by_name.get(name)
  }

  /// Return all rules loaded into this engine.
  ///
  /// The order is not guaranteed since rules are stored in a hash map.
  /// Useful for listing available rules in the REPL.
  pub fn rules(&self) -> impl Iterator<Item = &Rule> {
    self.rules_by_name.values()
  }

  /// Add a single rule to the engine at runtime.
  ///
  /// The rule is checked first (stratified-only conditions, then
  /// [`Rule::validate`]); on error the engine is left untouched. A new name is
  /// compiled incrementally into the Rete network. A rule with the name of an
  /// already loaded rule replaces it: the network is rebuilt from all rules so
  /// the old version stops firing. The rebuild drops Rete tokens, and triples
  /// the old version derived stay in `known`: as for `set_inverse_index`,
  /// replace rules on a [`reset`](Self::reset) engine and re-seed
  /// (`ReasoningDataset::add_rule` marks it stale, `materialize` resets).
  pub fn add_rule(&mut self, rule: Rule) -> Result<(), EngineError> {
    check_rule(&rule)?;
    let name = rule.name.to_string();
    match self.rules_by_name.insert(name.clone(), rule) {
      None => {
        let compiled = self
          .network
          .add_rule(&self.inverse.canonicalize_rule(&self.rules_by_name[&name]));
        if let Err(e) = compiled {
          self.rules_by_name.remove(&name);
          return Err(e);
        }
      }
      Some(old) => {
        if let Err(e) = self.rebuild_network() {
          self.rules_by_name.insert(name, old);
          return Err(e);
        }
      }
    }
    Ok(())
  }

  /// Remove a rule by name and rebuild the network so it stops firing. Same
  /// reset convention as [`add_rule`](Self::add_rule). Returns the removed
  /// rule, or `None` (no rebuild) for an unknown name. On a rebuild error the
  /// rule is put back.
  pub fn remove_rule(&mut self, name: &str) -> Result<Option<Rule>, EngineError> {
    let Some(old) = self.rules_by_name.remove(name) else {
      return Ok(None);
    };
    if let Err(e) = self.rebuild_network() {
      self.rules_by_name.insert(name.to_string(), old);
      return Err(e);
    }
    Ok(Some(old))
  }

  /// Remove every rule of `names` (unknown names are skipped) with one network
  /// rebuild, instead of one per [`remove_rule`](Self::remove_rule). Same reset
  /// convention as [`add_rule`](Self::add_rule). On a rebuild error the removed
  /// rules are put back.
  pub fn remove_rules(&mut self, names: &[String]) -> Result<(), EngineError> {
    let removed: Vec<(String, Rule)> =
      names.iter().filter_map(|n| self.rules_by_name.remove_entry(n.as_str())).collect();
    if removed.is_empty() {
      return Ok(());
    }
    if let Err(e) = self.rebuild_network() {
      self.rules_by_name.extend(removed);
      return Err(e);
    }
    Ok(())
  }

  /// Recompile the network from `rules_by_name` (through `self.inverse`),
  /// keeping `now` and `units`. Built into a local network swapped in only on
  /// success, so the old network survives an error. Rule order (hash map) does
  /// not matter: each rule compiles independently. Rete tokens are dropped.
  fn rebuild_network(&mut self) -> Result<(), EngineError> {
    let mut network = ReteNetwork::new();
    (network.now, network.units) = (self.network.now.clone(), self.network.units.clone());
    for rule in self.rules_by_name.values() {
      network.add_rule(&self.inverse.canonicalize_rule(rule))?;
    }
    self.network = network;
    Ok(())
  }

  /// Asserts a triple into the engine: canonicalises it through the
  /// `owl:inverseOf` index and queues it for the Rete, unless it was already
  /// fed. This does not run inference; call
  /// [`run_to_fixpoint_with_sink`](Self::run_to_fixpoint_with_sink) or
  /// [`run_to_fixpoint`](Self::run_to_fixpoint).
  pub fn assert_triple(&mut self, triple: Triple) {
    self.network.units.observe(&triple);
    for t in self.inverse.canonicalize_triple(&triple) {
      if self.fed.insert(t.clone()) {
        self.pending.push_back(t);
      }
    }
    self.stats.triples_processed += 1;
  }

  /// Rewrite everything into the reference properties of `inverse` from now
  /// on, recompiling the network from the rewritten rules (the rules
  /// themselves are kept as written). Call on a reset engine: already queued
  /// or matched triples are not rewritten.
  ///
  /// `canonicalize_rule` only rewrites predicates and swaps subject/object, so
  /// variable sets are unchanged and re-adding a rule that already compiled
  /// cannot fail. If it ever did, `self.inverse` is already replaced but the
  /// old network is kept: the error is not recoverable.
  pub(crate) fn set_inverse_index(&mut self, inverse: InverseIndex) -> Result<(), EngineError> {
    if inverse.is_empty() && self.inverse.is_empty() {
      return Ok(());
    }
    self.inverse = inverse;
    self.rebuild_network()
  }
  // -- Fixpoint execution -----------------------------------------------

  /// Run the Rete network until the pending queue is empty.
  ///
  /// Each derived triple that passes duplicate suppression is handed to
  /// `sink` — typically a closure in `ReasoningDataset` that collects
  /// it into `self.entailed`.
  ///
  /// # The contract
  ///
  /// - `sink` is called exactly once per novel derived triple (its derivation
  ///   count going 0 → 1; every firing still counts, see `known`).
  /// - `sink` is **not** called for triples that were `assert_triple`'d
  ///   by the caller (seed triples).  It only receives rule-derived output.
  /// - Termination: a re-derived triple is suppressed by `known`, so only
  ///   rules inventing terms can run forever. A *round* is one generation of
  ///   the FIFO queue (the triples pending at its start; what they derive is
  ///   the next round). Past `max_rounds` rounds of this call the run stops
  ///   with [`EngineError::NoFixpoint`]. Past `max_iterations` triples popped
  ///   in this call (default 10M, a cheap backstop) it stops with
  ///   [`EngineError::CycleLimit`].
  pub fn run_to_fixpoint_with_sink(
    &mut self,
    mut sink: impl FnMut(&Triple),
  ) -> Result<(), EngineError> {
    let mut rounds = 0;
    let mut round_left = 0;
    let mut popped: u64 = 0;
    while let Some(triple) = self.pending.pop_front() {
      if round_left == 0 {
        rounds += 1;
        if rounds > self.max_rounds {
          return Err(EngineError::NoFixpoint { rounds: self.max_rounds });
        }
        // The popped triple plus what is still queued form this generation.
        round_left = self.pending.len() + 1;
      }
      round_left -= 1;
      self.stats.iterations += 1;
      popped += 1;
      if popped > self.max_iterations {
        return Err(EngineError::CycleLimit(self.max_iterations));
      }

      // Feed the triple into every alpha node in the Rete network.
      let derived = self
        .network
        .process_triple_attributed(&triple, &mut self.stats.rules_fired)
        .into_iter();

      let derived: Vec<Triple> = derived
        .flat_map(|(t, _rule)| self.inverse.canonicalize_triple(&t))
        .collect();
      for new_triple in derived {
        let count = self.known.entry(new_triple.clone()).or_insert(0);
        *count += 1;
        if *count == 1 {
          self.stats.triples_inferred += 1;
          if self.known.len() > self.max_derived {
            return Err(EngineError::TooManyFacts { limit: self.max_derived });
          }
          self.stats.rules_fired += 1;
          sink(&new_triple);
          if self.fed.insert(new_triple.clone()) {
            self.pending.push_back(new_triple);
          }
        }
      }
    }

    Ok(())
  }

  /// Number of rule instances currently deriving `t` (reference form).
  pub(crate) fn derivations(&self, t: &Triple) -> u32 {
    self.known.get(t).copied().unwrap_or(0)
  }

  /// Retract `t` from the Rete in every reference form (see
  /// [`retract_canonical`](Self::retract_canonical)).
  pub fn retract_triple(&mut self, t: &Triple) -> Vec<(String, Vec<Triple>)> {
    self.inverse.canonicalize_triple(t).iter().flat_map(|f| self.retract_canonical(f)).collect()
  }

  /// Un-feed `t` (reference form) from the Rete and decrement the count of
  /// every head of the rule instances that stop firing, through the same
  /// `canonicalize_triple` as insertion so the counts balance. Returns those
  /// instances `(rule, heads in reference form)`. No cascade: the caller
  /// decides what else goes (a head whose count reached 0 may still be stated).
  /// A no-op when `t` was not fed.
  pub(crate) fn retract_canonical(&mut self, t: &Triple) -> Vec<(String, Vec<Triple>)> {
    debug_assert!(self.pending.is_empty(), "retract on a run in progress");
    if !self.fed.remove(t) {
      return Vec::new();
    }
    let lost: Vec<(String, Vec<Triple>)> = self
      .network
      .retract_triple(t)
      .into_iter()
      .map(|(rule, heads)| (rule, heads.iter().flat_map(|h| self.inverse.canonicalize_triple(h)).collect()))
      .collect();
    for h in lost.iter().flat_map(|(_, heads)| heads) {
      if let Some(c) = self.known.get_mut(h) {
        *c -= 1;
        if *c == 0 {
          self.known.remove(h);
        }
      }
    }
    lost
  }

  #[cfg(test)]
  pub(crate) fn token_totals(&self) -> (usize, usize, usize) {
    self.network.token_totals()
  }

  /// The instant `time:currentTime` evaluates to. [`reset`](Self::reset) keeps
  /// it: the caller decides when a new run starts (`ReasoningDataset` sets a
  /// fresh one per materialization). Set it on a reset engine, or tokens
  /// computed with the old instant stay in the Rete.
  pub fn set_now(&mut self, now: Now) {
    self.network.now = now;
  }

  pub fn now(&self) -> &Now {
    &self.network.now
  }

  /// The `qudt:` unit descriptions of the seeded facts, for the backward engine.
  pub(crate) fn units(&self) -> &crate::engine::rete::builtin_filter::UnitMeta {
    &self.network.units
  }

  /// Cap the rounds of each [`run_to_fixpoint_with_sink`](Self::run_to_fixpoint_with_sink)
  /// call (default [`DEFAULT_MAX_ROUNDS`]).
  pub fn set_max_rounds(&mut self, max_rounds: usize) {
    self.max_rounds = max_rounds;
  }

  /// Cap the triples popped per `run_to_fixpoint_with_sink` call.
  pub(crate) fn set_max_iterations(&mut self, max_iterations: u64) {
    self.max_iterations = max_iterations;
  }

  /// Cap the derived triples kept per run (default [`DEFAULT_MAX_DERIVED`]).
  pub fn set_max_derived(&mut self, max_derived: usize) {
    self.max_derived = max_derived;
  }

  /// Convenience: run to fixpoint discarding derived triples.
  /// Useful when you only care about side effects on the Rete state
  /// (e.g., testing rule compilation).
  pub fn run_to_fixpoint(&mut self) -> Result<(), EngineError> {
    self.run_to_fixpoint_with_sink(|_| {})
  }
}

/// Statistics about the forward chaining engine's execution.
///
/// These metrics are collected during engine operation and can be
/// used for debugging and performance analysis.
#[derive(Debug, Default, Clone, Copy)]
pub struct EngineStats {
  /// Total number of triples that have been processed through the network.
  pub triples_processed: u64,
  /// Total number of times rules have fired (conclusions were generated).
  pub rules_fired: u64,
  /// Number of unique triples that were inferred during reasoning.
  pub triples_inferred: u64,
  /// Number of iterations the forward chaining loop has run.
  ///
  /// Each iteration processes all triples currently in the pending queue
  /// and checks if new triples were inferred.
  pub iterations: u64,
}

#[cfg(test)]
mod tests {
  use oxrdf::{NamedNode, vocab::rdf};

  use super::*;
  use crate::{PatternTerm, TriplePattern, Variable};

  fn ex(s: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{s}")).unwrap()
  }
  fn typed(var: &str, class: &str) -> TriplePattern {
    TriplePattern::new(
      PatternTerm::Variable(Variable::new(var)),
      PatternTerm::Concrete(rdf::TYPE.into_owned().into()),
      PatternTerm::Concrete(ex(class).into()),
    )
  }
  fn ty(class: &str) -> Triple {
    Triple::new(ex("a"), rdf::TYPE.into_owned(), ex(class))
  }
  fn derived(engine: &mut ForwardChainEngine) -> Vec<Triple> {
    engine.assert_triple(ty("A"));
    let mut out = Vec::new();
    engine.run_to_fixpoint_with_sink(|t| out.push(t.clone())).unwrap();
    out
  }

  #[test]
  fn add_rule_same_name_replaces_and_invalid_is_rejected() {
    let mut engine = ForwardChainEngine::new().unwrap();
    engine.add_rule(Rule::new("R", vec![typed("x", "A")], vec![typed("x", "B")])).unwrap();
    engine.add_rule(Rule::new("R", vec![typed("x", "A")], vec![typed("x", "C")])).unwrap();
    assert_eq!(engine.rule_count(), 1);
    // ?y is unbound in the conclusion: validate() fails and the old rule stays.
    assert!(engine.add_rule(Rule::new("R", vec![typed("x", "A")], vec![typed("y", "D")])).is_err());
    assert_eq!(engine.rule_count(), 1);

    let derived = derived(&mut engine);
    assert!(derived.contains(&ty("C")));
    assert!(!derived.contains(&ty("B")), "old version must stop firing");
    assert!(!derived.contains(&ty("D")));
  }

  const PREFIXES: &str = "@prefix : <http://example.org/> .\n@prefix math: <http://www.w3.org/2000/10/swap/math#> .\n";

  /// An engine over the rules of `n3`, fed `facts` (minus `skip`), at fixpoint.
  fn engine_over(n3: &str, skip: Option<&Triple>) -> (ForwardChainEngine, Vec<Triple>) {
    let (rules, facts) = crate::load_n3_rules_from_str(&format!("{PREFIXES}{n3}")).unwrap();
    let mut e = ForwardChainEngine::with_rules(rules).unwrap();
    let facts: Vec<Triple> = facts.into_iter().filter(|f| Some(f) != skip).collect();
    for f in &facts {
      e.assert_triple(f.clone());
    }
    e.run_to_fixpoint().unwrap();
    (e, facts)
  }

  /// Retract the stated `gone` and cascade (heads whose count hits 0 and are
  /// not stated), the way `ReasoningDataset::remove_quad` drives the engine.
  fn retract_cascade(e: &mut ForwardChainEngine, stated: &[Triple], gone: &Triple) {
    let mut work = vec![gone.clone()];
    while let Some(f) = work.pop() {
      if (&f != gone && stated.contains(&f)) || e.derivations(&f) > 0 {
        continue;
      }
      for (_, heads) in e.retract_triple(&f) {
        work.extend(heads.into_iter().filter(|h| e.derivations(h) == 0));
      }
    }
  }

  /// Remove `gone` incrementally and compare memories and counts with a fresh
  /// engine never fed it; then assert `more` into both (stale join indexes
  /// would join wrongly) and compare again.
  fn retract_matches_fresh(n3: &str, gone: Triple, more: Triple) {
    let (mut a, stated) = engine_over(n3, None);
    retract_cascade(&mut a, &stated, &gone);
    let (mut b, _) = engine_over(n3, Some(&gone));
    assert_eq!(a.token_totals(), b.token_totals(), "memories after retracting {gone}");
    assert_eq!(a.known, b.known, "counts after retracting {gone}");
    for e in [&mut a, &mut b] {
      e.assert_triple(more.clone());
      e.run_to_fixpoint().unwrap();
    }
    assert_eq!(a.token_totals(), b.token_totals(), "memories after re-asserting {more}");
    assert_eq!(a.known, b.known, "counts after re-asserting {more}");
  }

  fn exs(s: &str, p: &str, o: &str) -> Triple {
    Triple::new(ex(s), ex(p), ex(o))
  }

  fn lit(s: &str, p: &str, v: i64) -> Triple {
    Triple::new(ex(s), ex(p), oxrdf::Literal::from(v))
  }

  #[test]
  fn retract_triple_self_join_matches_fresh() {
    let n3 = "{ ?x :p ?y . ?y :p ?z } => { ?x :q ?z } .\n:a :p :a . :a :p :b . :b :p :c . :c :p :a .";
    retract_matches_fresh(n3, exs("a", "p", "a"), exs("a", "p", "a"));
    retract_matches_fresh(n3, exs("b", "p", "c"), exs("c", "p", "b"));
  }

  /// Self-join over `n` chained `:p` facts: retract `gone` in batches, then
  /// assert `more`, comparing memories and counts with a fresh engine over the
  /// final facts after the retractions and after the asserts. Small
  /// `COMPACT_MIN_DEAD` under test: the memories compact between batches, while
  /// their join indexes are live (a stale index would diverge from fresh).
  #[test]
  fn retract_triple_many_then_assert_matches_fresh() {
    let p = |i: usize| exs(&format!("n{i}"), "p", &format!("n{}", (i * 7 + 1) % 200));
    let mut n3 = "{ ?x :p ?y . ?y :p ?z } => { ?x :q ?z } .\n".to_string();
    (0..200).for_each(|i| n3 += &format!("{} .\n", p(i)));
    let (mut a, mut stated) = engine_over(&n3, None);
    let w0 = crate::engine::rete::network::ReteNetwork::work();
    let fresh = |facts: &[Triple]| {
      let (rules, _) = crate::load_n3_rules_from_str(&format!("{PREFIXES}{n3}")).unwrap();
      let mut e = ForwardChainEngine::with_rules(rules).unwrap();
      facts.iter().for_each(|f| e.assert_triple(f.clone()));
      e.run_to_fixpoint().unwrap();
      e
    };
    let check = |a: &ForwardChainEngine, facts: &[Triple], ctx: &str| {
      let b = fresh(facts);
      assert_eq!(a.token_totals(), b.token_totals(), "memories {ctx}");
      assert_eq!(a.known, b.known, "counts {ctx}");
    };
    // 150 retractions in batches of 30, then new facts joining the survivors,
    // then retract some of those (live positions past a compaction).
    let more: Vec<Triple> = (0..20).map(|i| exs(&format!("m{i}"), "p", &format!("n{}", 150 + i))).collect();
    for batch in (0..150).collect::<Vec<_>>().chunks(30) {
      for &i in batch {
        let gone = p(i);
        retract_cascade(&mut a, &stated, &gone);
        stated.retain(|f| *f != gone);
      }
      check(&a, &stated, "after a retraction batch");
    }
    for m in &more {
      a.assert_triple(m.clone());
      stated.push(m.clone());
    }
    a.run_to_fixpoint().unwrap();
    check(&a, &stated, "after asserting more");
    for m in &more[..15] {
      retract_cascade(&mut a, &stated, m);
      stated.retain(|f| f != m);
    }
    check(&a, &stated, "after retracting the new facts");
    let w = crate::engine::rete::network::ReteNetwork::work() - w0;
    assert!(w.compactions > 0, "the test must compact: {w:?}");
  }

  #[test]
  fn retract_triple_two_condition_chain() {
    let n3 = "{ ?x a :A } => { ?x a :B } .\n{ ?x a :B } => { ?x a :C } .\n\
      { ?x :p ?y . ?y a :C } => { ?x :r ?y } .\n:y a :A . :x :p :y . :z :p :y .";
    retract_matches_fresh(n3, Triple::new(ex("y"), rdf::TYPE, ex("A")), Triple::new(ex("w"), rdf::TYPE, ex("A")));
    retract_matches_fresh(n3, exs("x", "p", "y"), exs("w", "p", "y"));
  }

  #[test]
  fn retract_triple_math_sum_chain() {
    let n3 = "{ ?x :v ?a . ?x :w ?b . ( ?a ?b ) math:sum ?s . ?x :tag ?t } => { ?x :total ?s } .\n\
      :a :v 2 . :a :w 3 . :a :w 4 . :a :tag :t . :b :v 1 . :b :w 1 . :b :tag :t .";
    retract_matches_fresh(n3, lit("a", "w", 3), lit("b", "w", 5));
    retract_matches_fresh(n3, exs("a", "tag", "t"), exs("a", "tag", "u"));
  }

  #[test]
  fn retract_triple_filter_builtin_chain() {
    let n3 = "{ ?x :v ?a . ?a math:greaterThan 3 . ?x :tag ?t } => { ?x a :Big } .\n\
      :a :v 5 . :a :v 7 . :a :tag :t . :b :v 1 . :b :tag :t .";
    retract_matches_fresh(n3, lit("a", "v", 5), lit("b", "v", 9));
    retract_matches_fresh(n3, exs("a", "tag", "t"), exs("b", "tag", "u"));
  }

  #[test]
  fn retract_triple_then_assert_joins_correctly() {
    let n3 = "{ ?x :p ?y . ?y :p ?z } => { ?x :q ?z } .\n:a :p :b . :b :p :c . :b :p :d . :e :p :b .";
    retract_matches_fresh(n3, exs("b", "p", "c"), exs("f", "p", "b"));
  }

  #[test]
  fn rederivation_increments_count() {
    let (mut e, _) = engine_over("{ ?x :p ?y } => { ?x a :T } .\n:a :p :b . :a :p :c .", None);
    let head = Triple::new(ex("a"), rdf::TYPE, ex("T"));
    assert_eq!(e.derivations(&head), 2);
    let lost = e.retract_triple(&exs("a", "p", "b"));
    assert_eq!(lost.len(), 1);
    assert_eq!(lost[0].1, vec![head.clone()]);
    assert_eq!(e.derivations(&head), 1);
    assert!(e.retract_triple(&exs("a", "p", "b")).is_empty(), "not fed any more");
    e.retract_triple(&exs("a", "p", "c"));
    assert_eq!(e.derivations(&head), 0);
    assert_eq!(e.token_totals(), (0, 0, 0));
  }

  #[test]
  fn remove_rule_stops_firing_and_unknown_name_is_none() {
    let mut engine = ForwardChainEngine::new().unwrap();
    engine.add_rule(Rule::new("R", vec![typed("x", "A")], vec![typed("x", "B")])).unwrap();
    assert!(engine.remove_rule("nope").unwrap().is_none());
    assert!(engine.remove_rule("R").unwrap().is_some());
    assert_eq!(engine.rule_count(), 0);
    assert!(derived(&mut engine).is_empty());
  }
}
