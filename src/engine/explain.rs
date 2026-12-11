//! Positive explanation: why a ground fact holds.
//!
//! [`BackwardChainEngine::explain`] first runs `prove(<ground goal>)`, which
//! fills the memo table, then enumerates proof trees with a lazy depth-first
//! search over the completed table, in Prolog order: which justification
//! (stored fact, index closure, candidate rule), which body solution, then
//! which sub-proof of each premise (rightmost varies fastest). Each pull of
//! [`Explanations::next`] resumes the search where the previous proof left it,
//! like Prolog's `;`: nothing past the returned proof is computed.
//!
//! The table records answers only, never rules, bindings or premises, so the
//! justifications are **replayed**: each candidate rule body is re-matched
//! against the oracle and the completed table with the engine's own
//! `prove_conjunction`. Oracle answers (stored quads and the query-time index
//! closures of a `ReasoningDataset`) come from an [`OracleProvenance`] hook.
//!
//! **No circular proofs:** a fact never appears again on its own root→leaf
//! branch (an ancestor set), so every proof is well-founded, and as there are
//! finitely many ground facts the enumeration terminates.
//!
//! **First proof = shortest:** each answer is stamped with its birth (see
//! [`Born`]); an answer's first derivation used premises already tabled, so
//! trying the justification whose latest premise is earliest-born first walks
//! strictly back in time and needs no backtracking. Premises the table never
//! saw (index-closure edges and witnesses) rank as born first, so for closures
//! "shortest" is a heuristic: stored witnesses are tried first.

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::hash::Hash;
use std::rc::Rc;

use oxrdf::{GraphName, Term, Triple};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use super::backward_chain::{
  BackwardChainEngine, Born, agg_values, bind_head_to_goal, bound_term, builtin_input_vars, original_name,
};
use crate::engine::forward_chain::EngineError;
use crate::model::dataset::Dataset;
use crate::model::pattern::Bindings;
use crate::rules::clock::clock_dependent;
use crate::rules::model::{BuiltinCall, Condition, PathCond, Rule};
use crate::{PatternTerm, TriplePattern};

pub mod why_not;

/// [`Justification::Builtin`] outcome of a check (comparison) that held.
pub const OUTCOME_HELD: &str = "held";
/// Prefix of a [`Justification::Builtin`] outcome that bound its output:
/// `"= <value>"`.
pub const OUTCOME_BOUND_PREFIX: &str = "= ";
/// Reason of a [`Justification::Unexplained`] leaf.
const UNEXPLAINED_REASON: &str = "the oracle answers it, but no source could be rebuilt";

/// One proof tree: a fact and why it holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Proof {
  /// The fact proved; `None` for condition leaves (builtin, notIncludes,
  /// aggregate, forAll) and path nodes.
  #[serde(serialize_with = "nt::opt_triple", deserialize_with = "nt::de_opt")]
  pub fact: Option<Triple>,
  pub justification: Justification,
}

/// Why a [`Proof`] node holds. Serialized with a `"kind"` tag; terms as
/// N-Triples strings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Justification {
  /// A stored quad (base data or asserted fact) in `graph`.
  Fact {
    #[serde(serialize_with = "nt::display", deserialize_with = "nt::de_graph")]
    graph: GraphName,
  },
  /// A user rule or an active preset rule, with its body bindings (variable
  /// names as written) and one sub-proof per body condition, in body order.
  Rule {
    name: String,
    #[serde(serialize_with = "nt::bindings", deserialize_with = "nt::de_bindings")]
    bindings: Vec<(String, Term)>,
    premises: Vec<Proof>,
    /// The rule is clock-dependent (`time:currentTime`, directly or through a
    /// rule it reads): its heads change with `now`. Omitted from JSON when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    clock_dependent: bool,
  },
  /// A query-time index closure. `witness` is the instance fact the chain
  /// lifts (`x a Dog` for `x a Animal`; `None` when the chain is the whole
  /// proof, as for subClassOf); `steps` are the chain's edges, each its own
  /// sub-proof (`Dog ⊑ Mammal`, `Mammal ⊑ Animal`).
  Closure {
    #[serde(rename = "closure")]
    kind: ClosureKind,
    witness: Option<Box<Proof>>,
    steps: Vec<Proof>,
  },
  /// A builtin call that succeeded: `call` with its arguments bound,
  /// `outcome` [`OUTCOME_HELD`] or [`OUTCOME_BOUND_PREFIX`]`<value>`.
  Builtin { call: String, outcome: String },
  /// `log:notIncludes`: the formula (readable text, bound values in, N-Triples
  /// IRIs) had no solution under `bindings`. A leaf;
  /// why it has none: `ReasoningDataset::why_not_expand` with
  /// [`WhyNotQuery::NoSolution`](why_not::WhyNotQuery::NoSolution) of the
  /// rule's condition.
  NotIncludes {
    formula: String,
    #[serde(serialize_with = "nt::bindings", deserialize_with = "nt::de_bindings")]
    bindings: Vec<(String, Term)>,
  },
  /// A `log:collectAllIn` fold: the values counted / summed and the result.
  Aggregate {
    op: String,
    #[serde(serialize_with = "nt::terms", deserialize_with = "nt::de_terms")]
    values: Vec<Term>,
    #[serde(serialize_with = "nt::display", deserialize_with = "nt::de")]
    result: Term,
  },
  /// A property-path condition: the walked edges, each a sub-proof.
  Path { path: String, steps: Vec<Proof> },
  /// `log:forAllIn`: a generic leaf, its domain/body proofs are not expanded.
  ForAll {
    #[serde(serialize_with = "nt::bindings", deserialize_with = "nt::de_bindings")]
    bindings: Vec<(String, Term)>,
  },
  /// The oracle answers the fact but no source could be rebuilt (e.g. an
  /// `owl:sameAs` edge only a rule derived). Never a panic.
  Unexplained { reason: String },
}

/// Which index a [`Justification::Closure`] walked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClosureKind {
  SubClassOf,
  SubPropertyOf,
  SameAs,
  InverseOf,
  TypeHierarchy,
}

/// `serialize_with` helpers: oxrdf's `Display` is N-Triples.
pub(crate) mod nt {
  use oxrdf::{GraphName, Term, Triple};
  use serde::{Deserialize, Deserializer, Serializer};

  pub fn display<T: std::fmt::Display, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
    s.collect_str(v)
  }
  pub fn opt_triple<S: Serializer>(v: &Option<Triple>, s: S) -> Result<S::Ok, S::Error> {
    match v {
      Some(t) => s.collect_str(t),
      None => s.serialize_none(),
    }
  }
  pub fn terms<S: Serializer>(v: &[Term], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(v.iter().map(Term::to_string))
  }
  pub fn bindings<S: Serializer>(v: &[(String, Term)], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(v.iter().map(|(k, t)| (k, t.to_string())))
  }

  // The inverses, parsing N-Triples back (round trip through JSON).
  fn parse<T: std::str::FromStr<Err: std::fmt::Display>, E: serde::de::Error>(s: &str) -> Result<T, E> {
    s.parse().map_err(E::custom)
  }
  pub fn de<'d, T: std::str::FromStr<Err: std::fmt::Display>, D: Deserializer<'d>>(d: D) -> Result<T, D::Error> {
    parse(&String::deserialize(d)?)
  }
  pub fn de_opt<'d, D: Deserializer<'d>>(d: D) -> Result<Option<Triple>, D::Error> {
    Option::<String>::deserialize(d)?.map(|s| parse(&s)).transpose()
  }
  pub fn de_terms<'d, D: Deserializer<'d>>(d: D) -> Result<Vec<Term>, D::Error> {
    Vec::<String>::deserialize(d)?.iter().map(|s| parse(s)).collect()
  }
  pub fn de_bindings<'d, D: Deserializer<'d>>(d: D) -> Result<Vec<(String, Term)>, D::Error> {
    // A JSON object keeps no order: sorted by name, as `clean_bindings` emits.
    let m = std::collections::BTreeMap::<String, String>::deserialize(d)?;
    m.into_iter().map(|(k, v)| Ok((k, parse(&v)?))).collect()
  }
  /// `GraphName`'s `Display` writes `DEFAULT` for the default graph.
  pub fn de_graph<'d, D: Deserializer<'d>>(d: D) -> Result<GraphName, D::Error> {
    let s = String::deserialize(d)?;
    if s == GraphName::DefaultGraph.to_string() {
      return Ok(GraphName::DefaultGraph);
    }
    match parse::<Term, D::Error>(&s)? {
      Term::NamedNode(n) => Ok(n.into()),
      Term::BlankNode(b) => Ok(b.into()),
      t => Err(serde::de::Error::custom(format!("not a graph name: {t}"))),
    }
  }
}

// -- Internal justifications --------------------------------------------------

/// One way a fact holds, before its premises are proven. The public
/// [`Justification`] is built from it in one place, `Cursor::assemble`.
#[derive(Debug, PartialEq)]
pub(crate) struct Just {
  kind: JustKind,
  /// Facts to prove, in order: closure `[witness?] ++ steps`; rule pattern
  /// and path-edge premises in body order.
  premises: Vec<Triple>,
  /// Latest birth among the premises (unknown = born first).
  key: Born,
}

#[derive(Debug, PartialEq)]
enum JustKind {
  Stored(GraphName),
  Closure { kind: ClosureKind, witness: bool },
  Rule { name: String, bindings: Vec<(String, Term)>, items: Vec<Item>, clock: bool },
  Unexplained,
}

impl JustKind {
  /// Tie-break between justifications born together.
  fn rank(&self) -> u8 {
    match self {
      JustKind::Stored(_) => 0,
      JustKind::Closure { .. } => 1,
      JustKind::Rule { .. } => 2,
      JustKind::Unexplained => 3,
    }
  }
}

/// One rule body condition: consumes sub-proofs left to right on assembly.
#[derive(Debug, PartialEq)]
enum Item {
  Premise,
  Path { expr: String, len: usize },
  Leaf(Box<Proof>),
}

impl Just {
  /// A stored quad in `graph`.
  pub(crate) fn stored(graph: GraphName) -> Self {
    Just { kind: JustKind::Stored(graph), premises: Vec::new(), key: Born::default() }
  }

  /// An index closure lifting `witness` along `steps`.
  pub(crate) fn closure(kind: ClosureKind, witness: Option<Triple>, steps: Vec<Triple>) -> Self {
    let has_witness = witness.is_some();
    let premises = witness.into_iter().chain(steps).collect();
    Just { kind: JustKind::Closure { kind, witness: has_witness }, premises, key: Born::default() }
  }
}

/// Where the oracle's answers come from: one [`Just`] per stored quad or index
/// closure that yields `fact`. The engine is generic over its oracle, so it
/// cannot tell a stored fact from a closure itself.
pub(crate) trait OracleProvenance {
  fn oracle_justifications(&self, fact: &Triple) -> Vec<Just>;
}

/// A borrowed provenance (why-not embeds proofs through the walk's own).
impl<T: OracleProvenance + ?Sized> OracleProvenance for &T {
  fn oracle_justifications(&self, fact: &Triple) -> Vec<Just> {
    (**self).oracle_justifications(fact)
  }
}

/// Default provenance for any [`Dataset`]: every matching quad is stored.
pub(crate) struct StoredFacts<'a, D>(pub(crate) &'a D);

impl<D: Dataset> OracleProvenance for StoredFacts<'_, D> {
  fn oracle_justifications(&self, fact: &Triple) -> Vec<Just> {
    self
      .0
      .quads_matching(
        Some(fact.subject.as_ref()),
        Some(fact.predicate.as_ref()),
        Some(fact.object.as_ref()),
        None,
      )
      .filter_map(Result::ok)
      .map(|q| Just::stored(q.graph_name))
      .collect()
  }
}

/// Breadth-first search from `from` to the first node `goal` accepts; the
/// edges of a shortest path, in order (`Some(vec![])` when `from` is a goal,
/// `None` when none is reachable). `visited` makes it terminate on cycles.
fn bfs<N: Clone + Eq + Hash, E: Clone>(
  from: N,
  goal: impl Fn(&N) -> bool,
  mut next: impl FnMut(&N) -> Vec<(N, E)>,
) -> Option<Vec<E>> {
  let mut parent: FxHashMap<N, (N, E)> = FxHashMap::default();
  let mut visited = HashSet::from([from.clone()]);
  let mut queue = VecDeque::from([from]);
  while let Some(n) = queue.pop_front() {
    if goal(&n) {
      let mut path = Vec::new();
      let mut cur = n;
      while let Some((p, e)) = parent.get(&cur) {
        path.push(e.clone());
        cur = p.clone();
      }
      path.reverse();
      return Some(path);
    }
    for (m, e) in next(&n) {
      if visited.insert(m.clone()) {
        parent.insert(m.clone(), (n.clone(), e));
        queue.push_back(m);
      }
    }
  }
  None
}

/// The edges of a shortest chain `from → … → to` over `next`'s edges.
pub(crate) fn bfs_chain(
  from: &Term,
  to: &Term,
  next: impl Fn(&Term) -> Vec<(Term, Triple)>,
) -> Option<Vec<Triple>> {
  bfs(from.clone(), |n| n == to, next)
}

// -- Lazy DFS -------------------------------------------------------------------

/// The facts on the current root→leaf path (persistent, shared by siblings).
/// ponytail: O(depth) `contains`; a hash set if proofs get deep.
enum Ancestors {
  Root,
  Cons(Triple, Rc<Ancestors>),
}

impl Ancestors {
  fn contains(&self, fact: &Triple) -> bool {
    let mut cur = self;
    while let Ancestors::Cons(f, up) = cur {
      if f == fact {
        return true;
      }
      cur = up;
    }
    false
  }
}

/// The DFS state of one fact: its justifications, the one being tried (`ji`)
/// and one [`Slot`] per premise of it (an odometer, rightmost fastest).
struct Cursor {
  fact: Triple,
  /// `fact` plus its ancestors.
  ancestors: Rc<Ancestors>,
  justs: Rc<[Just]>,
  ji: usize,
  slots: Vec<Slot>,
  started: bool,
}

/// A premise's own cursor and the sub-proof it currently contributes.
struct Slot {
  sub: Cursor,
  current: Proof,
}

/// Everything a cursor needs besides its own state.
struct Ctx<'e, 'a, D: Dataset> {
  engine: &'e BackwardChainEngine<'a, D>,
  prov: Box<dyn OracleProvenance + 'e>,
  cache: FxHashMap<Triple, Rc<[Just]>>,
  /// Births as of a table size: refreshed when the table grows.
  births: (usize, FxHashMap<Triple, Born>),
  expansions: usize,
  error: Option<EngineError>,
  /// Names of the clock-dependent rules (`Justification::Rule::clock_dependent`).
  clock: BTreeSet<String>,
}

impl<D: Dataset> Ctx<'_, '_, D> {
  /// The justifications of `fact`, best first. Memoised; each miss is one
  /// expansion.
  fn justifications(&mut self, fact: &Triple) -> Rc<[Just]> {
    if let Some(j) = self.cache.get(fact) {
      return Rc::clone(j);
    }
    self.expansions += 1;
    let goal = ground(fact);
    let justs: Rc<[Just]> = match self.engine.prove(&goal) {
      Ok(_) => self.rebuild(fact, &goal).into(),
      Err(e) => {
        self.error.get_or_insert(e);
        Rc::from([])
      }
    };
    self.cache.insert(fact.clone(), Rc::clone(&justs));
    justs
  }

  /// Rebuild the justifications of `fact` once `goal` is tabled and complete:
  /// the provenance hook's, then every candidate rule body solution replayed.
  fn rebuild(&mut self, fact: &Triple, goal: &TriplePattern) -> Vec<Just> {
    let engine = self.engine;
    // ponytail: O(table) per miss (most `prove(ground)` calls add a key), so
    // O(n²) overall; update incrementally if a debug session gets slow.
    if self.births.0 != engine.table_len() {
      self.births = (engine.table_len(), engine.answer_births());
    }
    let mut out: Vec<Just> = Vec::new();
    let mut push = |j: Just| {
      // A justification resting on the fact itself is never well-founded.
      if !j.premises.contains(fact) && !out.contains(&j) {
        out.push(j);
      }
    };
    self.prov.oracle_justifications(fact).into_iter().for_each(&mut push);
    // Synthetic rdfs7 lifts are rebuilt as Source-5 closures, never rule nodes.
    for rule in engine.candidate_rules(goal).into_iter().filter(|r| !r.synthetic) {
      let renamed = engine.standardize_apart(rule);
      let Some(head) = renamed.conclusions.first() else { continue };
      let Some(seed) = bind_head_to_goal(head, goal, &renamed.existentials) else { continue };
      for sol in engine.prove_conjunction(&renamed.conditions, seed) {
        // Existentials bound to their Skolem bnode; the equality below is the
        // post-check of a concrete bnode goal.
        let sol = engine.bind_existentials(&renamed, sol);
        if head.instantiate(&sol).as_ref() != Some(fact) {
          continue;
        }
        let Some((premises, items)) = replay(engine, &renamed.conditions, &sol) else { continue };
        let kind = JustKind::Rule {
          name: rule.name.clone(),
          bindings: clean_bindings(&sol),
          items,
          clock: self.clock.contains(&rule.name),
        };
        push(Just { kind, premises, key: Born::default() });
      }
    }
    for j in &mut out {
      j.key = j.premises.iter().filter_map(|p| self.births.1.get(p)).max().copied().unwrap_or_default();
    }
    out.sort_by_key(|j| (j.key, j.kind.rank()));
    if out.is_empty() {
      out.push(Just { kind: JustKind::Unexplained, premises: Vec::new(), key: Born::default() });
    }
    out
  }
}

/// The premises and items of one rule body solution, condition by condition.
/// `None` drops the solution (a premise that does not instantiate, a path walk
/// not found again).
fn replay<D: Dataset>(
  engine: &BackwardChainEngine<'_, D>,
  conds: &[Condition],
  sol: &Bindings,
) -> Option<(Vec<Triple>, Vec<Item>)> {
  let mut premises = Vec::new();
  let mut items = Vec::new();
  for cond in conds {
    let leaf = |justification| Item::Leaf(Box::new(Proof { fact: None, justification }));
    items.push(match cond {
      Condition::Pattern(p) => {
        premises.push(p.instantiate(sol)?);
        Item::Premise
      }
      Condition::Builtin(call) => leaf(builtin_justification(call, sol)),
      Condition::Path { subject, path, object } => {
        let walk = path_walk(engine, path, &bound_term(subject, sol)?, &bound_term(object, sol)?)?;
        let len = walk.len();
        premises.extend(walk);
        Item::Path { expr: path.expr.to_string(), len }
      }
      Condition::NotIncludes { formula } => {
        leaf(Justification::NotIncludes { formula: why_not::negation_text(formula, sol), bindings: clean_bindings(sol) })
      }
      Condition::Aggregate { op, select, formula, out } => {
        let values = agg_values(*op, select, &engine.prove_conjunction(formula, sol.clone()));
        leaf(Justification::Aggregate { op: op.n3_name().into(), values, result: bound_term(out, sol)? })
      }
      Condition::ForAll { .. } => leaf(Justification::ForAll { bindings: clean_bindings(sol) }),
    });
  }
  Some((premises, items))
}

/// A builtin that held under `sol`: the call with its arguments bound, and
/// either the value it bound its output to or [`OUTCOME_HELD`] for a check.
/// No re-evaluation: the solution exists, so the builtin succeeded.
fn builtin_justification(call: &BuiltinCall, sol: &Bindings) -> Justification {
  let show = |t: &PatternTerm| match (bound_term(t, sol), t) {
    (Some(v), _) => v.to_string(),
    (None, PatternTerm::Variable(v)) => v.to_string(),
    (None, PatternTerm::Concrete(c)) => c.to_string(),
  };
  let mut args: Vec<String> = call.args.iter().map(show).collect();
  let binds_output =
    matches!(&call.output, PatternTerm::Variable(v) if !builtin_input_vars(call).contains(&v));
  let outcome = if binds_output {
    format!("{OUTCOME_BOUND_PREFIX}{}", show(&call.output))
  } else {
    args.push(show(&call.output));
    OUTCOME_HELD.to_string()
  };
  // A held comparison reads as `2 > 0`, not `<math#greaterThan>(2, 0)`.
  let text = match crate::engine::rete::builtin_filter::compare_symbol(call.predicate.as_str()) {
    Some(sym) if !binds_output && args.len() >= 2 => {
      let out = args.pop().unwrap_or_default();
      format!("{} {sym} {out}", args.join(", "))
    }
    _ => format!("{}({})", call.predicate, args.join(", ")),
  };
  Justification::Builtin { call: text, outcome }
}

/// A shortest walk of `path` from `s` to `o`: the edge triples, through the
/// engine's own one-step lookups. ponytail: one walk per solution.
fn path_walk<D: Dataset>(
  engine: &BackwardChainEngine<'_, D>,
  path: &PathCond,
  s: &Term,
  o: &Term,
) -> Option<Vec<Triple>> {
  let nfa = &path.nfa;
  let edges = bfs(
    (s.clone(), nfa.start),
    |(n, q)| *q == nfa.accept && n == o,
    |(n, q)| {
      let mut out = Vec::new();
      for (_, label, to) in nfa.edges.iter().filter(|(from, _, _)| from == q) {
        out.extend(engine.path_edges(label, n).into_iter().map(|(m, e)| ((m, *to), e)));
      }
      out
    },
  )?;
  Some(edges.into_iter().flatten().collect())
}

/// A solution's bindings, `#n` standardize-apart suffixes cut, sorted by name.
fn clean_bindings(sol: &Bindings) -> Vec<(String, Term)> {
  let mut out: Vec<(String, Term)> = sol
    .row_key()
    .into_iter()
    .map(|(k, v)| (original_name(k).to_string(), v.clone()))
    .collect();
  out.sort_by(|a, b| a.0.cmp(&b.0));
  out
}

/// The ground goal pattern of `fact`.
fn ground(fact: &Triple) -> TriplePattern {
  TriplePattern::new(
    PatternTerm::Concrete(fact.subject.clone().into()),
    PatternTerm::Concrete(fact.predicate.clone().into()),
    PatternTerm::Concrete(fact.object.clone()),
  )
}

impl Cursor {
  fn new<D: Dataset>(fact: Triple, parent: &Rc<Ancestors>, ctx: &mut Ctx<'_, '_, D>) -> Self {
    let justs = ctx.justifications(&fact);
    let ancestors = Rc::new(Ancestors::Cons(fact.clone(), Rc::clone(parent)));
    Cursor { fact, ancestors, justs, ji: 0, slots: Vec::new(), started: false }
  }

  /// The next proof of `fact`, or `None` once every justification is spent.
  fn next<D: Dataset>(&mut self, ctx: &mut Ctx<'_, '_, D>) -> Option<Proof> {
    while self.ji < self.justs.len() {
      let found = if self.started {
        self.advance(ctx)
      } else {
        self.started = true;
        let circular = self.justs[self.ji].premises.iter().any(|p| self.ancestors.contains(p));
        !circular && self.fill(0, ctx)
      };
      if found {
        return Some(self.assemble());
      }
      self.ji += 1;
      self.started = false;
    }
    None
  }

  /// Rebuild the slots from `from` on, each at its premise's first proof.
  /// `false` when a premise has none (then it never has: its ancestors are
  /// the same for every choice to its left).
  fn fill<D: Dataset>(&mut self, from: usize, ctx: &mut Ctx<'_, '_, D>) -> bool {
    self.slots.truncate(from);
    let justs = Rc::clone(&self.justs);
    for premise in &justs[self.ji].premises[from..] {
      let mut sub = Cursor::new(premise.clone(), &self.ancestors, ctx);
      match sub.next(ctx) {
        Some(current) => self.slots.push(Slot { sub, current }),
        None => return false,
      }
    }
    true
  }

  /// Step the odometer: the rightmost slot with another proof advances, the
  /// slots to its right restart.
  fn advance<D: Dataset>(&mut self, ctx: &mut Ctx<'_, '_, D>) -> bool {
    for i in (0..self.slots.len()).rev() {
      if let Some(p) = self.slots[i].sub.next(ctx) {
        self.slots[i].current = p;
        return self.fill(i + 1, ctx);
      }
    }
    false
  }

  /// The proof the current justification and slots spell.
  fn assemble(&self) -> Proof {
    let mut subs = self.slots.iter().map(|s| s.current.clone());
    let justification = match &self.justs[self.ji].kind {
      JustKind::Stored(graph) => Justification::Fact { graph: graph.clone() },
      JustKind::Closure { kind, witness } => {
        let witness = if *witness { subs.next().map(Box::new) } else { None };
        Justification::Closure { kind: *kind, witness, steps: subs.collect() }
      }
      JustKind::Rule { name, bindings, items, clock } => {
        let premises = items
          .iter()
          .filter_map(|item| match item {
            Item::Premise => subs.next(),
            Item::Path { expr, len } => Some(Proof {
              fact: None,
              justification: Justification::Path { path: expr.clone(), steps: subs.by_ref().take(*len).collect() },
            }),
            Item::Leaf(p) => Some((**p).clone()),
          })
          .collect();
        Justification::Rule {
          name: name.clone(),
          bindings: bindings.clone(),
          premises,
          clock_dependent: *clock,
        }
      }
      JustKind::Unexplained => Justification::Unexplained { reason: UNEXPLAINED_REASON.to_string() },
    };
    Proof { fact: Some(self.fact.clone()), justification }
  }
}

/// Lazy proofs of one ground fact (see the [module docs](self)). Each
/// [`next`](Iterator::next) computes one more proof; an engine error ends the
/// iteration and is kept in [`error`](Self::error).
pub struct Explanations<'e, 'a, D: Dataset> {
  ctx: Ctx<'e, 'a, D>,
  root: Option<Cursor>,
}

impl<D: Dataset> Explanations<'_, '_, D> {
  /// The engine error (`NoFixpoint`) that ended the iteration, if any.
  pub fn error(&self) -> Option<&EngineError> {
    self.ctx.error.as_ref()
  }

  /// Take the error that ended the iteration, if any.
  pub(crate) fn take_error(&mut self) -> Option<EngineError> {
    self.ctx.error.take()
  }

  /// Facts whose justifications were rebuilt so far (laziness tests).
  #[cfg(test)]
  pub(crate) fn expansions(&self) -> usize {
    self.ctx.expansions
  }
}

impl<D: Dataset> Iterator for Explanations<'_, '_, D> {
  type Item = Proof;

  fn next(&mut self) -> Option<Proof> {
    if self.ctx.error.is_some() {
      return None;
    }
    let proof = self.root.as_mut()?.next(&mut self.ctx);
    // A proof finished past an error may be missing branches: drop it.
    proof.filter(|_| self.ctx.error.is_none())
  }
}

impl<'a, D: Dataset> BackwardChainEngine<'a, D> {
  /// Lazy proofs of the ground `triple`: empty when it is not derived. The
  /// first proof is the earliest-born (shortest) one and is found without
  /// backtracking; each further proof is computed only when pulled. See the
  /// [`explain` module](crate::engine::explain) for the search and its
  /// caveat: premises first tabled by a later `prove` (closure witnesses)
  /// rank as born first, so ties may backtrack, though never into a
  /// circular proof.
  ///
  /// Answers come through `self.oracle` only, and every oracle answer is
  /// reported as a stored [`Justification::Fact`]. Over a `ReasoningDataset`
  /// use `ReasoningDataset::explain`, which passes the Source-8-free oracle
  /// and rebuilds its index closures.
  ///
  /// Fails with [`EngineError::NoFixpoint`] when proving `triple` does.
  ///
  /// The clock flag here is schema-less ([`clock_dependent`]): with RDFS
  /// presets active, the `Key::Any` cascade can flag more rules than
  /// `ReasoningDataset::explain`, which is schema- and hierarchy-aware.
  pub fn explain(&self, triple: &Triple) -> Result<Explanations<'_, 'a, D>, EngineError> {
    self.explain_with(triple, Box::new(StoredFacts(self.oracle)), self.clock_names())
  }

  /// Schema-less clock-dependent rule names of this engine (see [`explain`](Self::explain)).
  pub(crate) fn clock_names(&self) -> BTreeSet<String> {
    let rules: Vec<Rule> = self.all_rules().cloned().collect();
    clock_dependent(&rules).names
  }

  /// [`explain`](Self::explain) with the oracle's answers explained by `prov`.
  pub(crate) fn explain_with<'e>(
    &'e self,
    triple: &Triple,
    prov: Box<dyn OracleProvenance + 'e>,
    clock: BTreeSet<String>,
  ) -> Result<Explanations<'e, 'a, D>, EngineError> {
    let derived = self.prove(&ground(triple))?.contains(triple);
    let mut ctx = Ctx {
      engine: self,
      prov,
      cache: FxHashMap::default(),
      births: (0, FxHashMap::default()),
      expansions: 0,
      error: None,
      clock,
    };
    let root = derived.then(|| Cursor::new(triple.clone(), &Rc::new(Ancestors::Root), &mut ctx));
    Ok(Explanations { ctx, root })
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use oxrdf::NamedNode;

  fn n(s: &str) -> Term {
    NamedNode::new(format!("http://e/{s}")).unwrap().into()
  }

  fn edge(a: &Term, b: &Term) -> Triple {
    let Term::NamedNode(a) = a else { unreachable!() };
    Triple::new(a.clone(), NamedNode::new("http://e/e").unwrap(), b.clone())
  }

  /// a→b, b→a, b→c.
  fn next(x: &Term) -> Vec<(Term, Triple)> {
    [("a", "b"), ("b", "a"), ("b", "c")]
      .into_iter()
      .filter(|(f, _)| n(f) == *x)
      .map(|(_, t)| (n(t), edge(x, &n(t))))
      .collect()
  }

  #[test]
  fn bfs_chain_cycle_shortest_and_terminates() {
    let chain = bfs_chain(&n("a"), &n("c"), next).unwrap();
    assert_eq!(chain, [edge(&n("a"), &n("b")), edge(&n("b"), &n("c"))]);
  }

  #[test]
  fn bfs_chain_same_node_is_empty_chain() {
    assert_eq!(bfs_chain(&n("a"), &n("a"), next), Some(vec![]));
  }

  #[test]
  fn bfs_chain_unreachable_is_none() {
    assert_eq!(bfs_chain(&n("c"), &n("a"), next), None);
  }
}
