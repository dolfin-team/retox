use std::sync::Arc;

use oxrdf::NamedNode;

use super::path::{Nfa, PropertyPath};
use crate::engine::rete::builtin_filter::{CURRENT_TIME_IRI, MATH_NS};
use crate::{Bindings, PatternTerm, TriplePattern, Variable};

/// `list:length`, the reader that makes a fused `log:collectAllIn` a count.
pub(crate) const LIST_LENGTH: &str = "http://www.w3.org/2000/10/swap/list#length";

const FNV64_OFFSET: u64 = 0xcbf29ce484222325;
const FNV64_PRIME: u64 = 0x100000001b3;
/// Id prefix of Skolem bnodes.
const SKOLEM_PREFIX: &str = "sk";
/// Length marker for an unbound frontier variable (no real length can equal it).
const UNBOUND_LEN: u64 = u64::MAX;

/// Fold of a fused `log:collectAllIn` list (see [`Condition::Aggregate`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggOp {
  /// `?L list:length ?n`: number of distinct selected values.
  Count,
  /// `?L math:sum ?s`.
  Sum,
  /// `?L math:min ?m`.
  Min,
  /// `?L math:max ?m`.
  Max,
  /// `?L math:avg ?a`: a retox extension (SWAP has no `math:avg`), named in
  /// the SWAP math namespace next to `math:sum`.
  Avg,
}

impl AggOp {
  /// Reader predicate IRI to op; `None` when `iri` is not an aggregate reader.
  pub(crate) fn from_iri(iri: &str) -> Option<Self> {
    if iri == LIST_LENGTH {
      return Some(Self::Count);
    }
    match iri.strip_prefix(MATH_NS)? {
      "sum" => Some(Self::Sum),
      "min" => Some(Self::Min),
      "max" => Some(Self::Max),
      "avg" => Some(Self::Avg),
      _ => None,
    }
  }

  /// Prefixed N3 name, for the pretty-printer and error messages. Must match
  /// `rowl::AggKind::n3_reader` (rowl cannot depend on retox).
  pub fn n3_name(self) -> &'static str {
    match self {
      Self::Count => "list:length",
      Self::Sum => "math:sum",
      Self::Min => "math:min",
      Self::Max => "math:max",
      Self::Avg => "math:avg",
    }
  }
}

/// A single rule-body condition.
///
/// Most conditions are ordinary triple patterns ([`Condition::Pattern`]). The
/// exception is an **n-ary builtin call** ([`Condition::Builtin`]): a list-subject
/// math builtin such as `( ?x ?y ) math:sum ?z`, whose argument list has no slot
/// in a three-position [`TriplePattern`]. Keeping the list off the normal
/// matching path (it never flows through `match_component` / `instantiate`) is
/// why a condition is an enum rather than a richer `TriplePattern`.
///
/// Unary builtins (`?in math:negation ?out`) and comparison builtins
/// (`?a math:greaterThan ?b`) still fit a plain triple and therefore arrive as
/// [`Condition::Pattern`]; the Rete classifier recognizes them by predicate.
#[derive(Debug, Clone)]
pub enum Condition {
  /// An ordinary triple pattern (the common case).
  Pattern(TriplePattern),
  /// A list-subject builtin invocation: `( args… ) predicate output`.
  Builtin(BuiltinCall),
  /// `?_scope log:notIncludes { F }`: holds iff `F` has no solution under the
  /// current bindings (scoped negation as failure).
  NotIncludes { formula: Vec<Condition> },
  /// `( ?sel { F } ?L ) log:collectAllIn ?_scope . ?L <reader> ?out`, fused at
  /// load (`reader` is `list:length`, `math:sum`, `math:min`, `math:max` or
  /// `math:avg`):
  /// binds (or checks) `out` to a fold over the solutions of `F` under the
  /// current bindings.
  ///
  /// - [`AggOp::Count`]: number of **distinct `select` values**, `xsd:integer`.
  /// - Sum / Min / Max / Avg fold over the **distinct solutions** of `F` (deduped by
  ///   their full binding set), so two loans with the same amount both count.
  ///   Rows where `select` is unbound are skipped.
  /// - Values must all be plain numeric literals, or all share one resolved
  ///   unit datatype. Anything else fails the condition (no solution): IRIs,
  ///   strings, temporals, durations, mixed units (even `kg` + `g`), plain +
  ///   unit, NaN / ±INF, a sum that overflows, and a sum over an offset unit
  ///   (°C / °F; min / max / avg over them are fine).
  /// - Result: any `xsd:double` input ⇒ `xsd:double`; else any `xsd:float`
  ///   input ⇒ `xsd:float` (Sum / Avg folded in `f32`, canonical form, the
  ///   term SPARQL and so SHACL-AF compute); else all inputs `xsd:integer` ⇒
  ///   `xsd:integer`, else `xsd:double` (min / max return the promoted value
  ///   too); Avg of integers / decimals is `xsd:double` (100, 100, 200 ⇒
  ///   133.33…, never 133); unit values keep their unit datatype. Arithmetic is `f64`, as for the n-ary math builtins. Avg
  ///   accumulates `(sum, rows)` and divides once at the end.
  /// - Empty set: Sum is `"0"^^xsd:integer` (always plain); Min / Max / Avg fail.
  /// - A bound or concrete `out` is checked by exact `Term` equality, as Count
  ///   does: `?L math:sum 10` fails against a computed `"1.0E1"^^xsd:double`.
  ///
  /// Every op is non-monotonic and stratified like negation.
  Aggregate {
    op: AggOp,
    select: Variable,
    formula: Vec<Condition>,
    out: PatternTerm,
  },
  /// `( { D } { B } ) log:forAllIn ?_scope`: holds iff every solution of `D`
  /// extends to a solution of `B`.
  ForAll {
    domain: Vec<Condition>,
    body: Vec<Condition>,
  },
  /// `subject <path> object` with a non-trivial property path (`p+`, `p*`,
  /// `p1/p2`, …). A single-IRI path is a plain [`Condition::Pattern`]; build
  /// through [`Condition::from_path`] to keep it that way.
  Path {
    subject: PatternTerm,
    path: Arc<PathCond>,
    object: PatternTerm,
  },
}

/// A property path with its automata, compiled once at load and shared behind
/// an `Arc` (renaming a condition never recompiles).
#[derive(Debug, Clone)]
pub struct PathCond {
  pub expr: PropertyPath,
  /// Forward automaton, walked from the subject.
  pub nfa: Nfa,
  /// Reversed automaton, walked from the object.
  pub rev: Nfa,
}

impl PathCond {
  pub fn new(expr: PropertyPath) -> Self {
    let nfa = expr.compile();
    let rev = nfa.reversed();
    Self { expr, nfa, rev }
  }
}

/// An n-ary builtin invocation parsed from a list-subject triple.
///
/// `( arg0 arg1 … ) predicate output`. The inputs live in `args` (in order);
/// `output` is the object position, bound (function mode) when it is an unbound
/// variable, or checked for equality (filter mode) when it is already bound.
#[derive(Debug, Clone)]
pub struct BuiltinCall {
  /// The builtin predicate IRI (e.g. `math:sum`).
  pub predicate: NamedNode,
  /// Input operands, in argument order.
  pub args: Vec<PatternTerm>,
  /// Output position (the triple object): bound or checked.
  pub output: PatternTerm,
}

impl Condition {
  /// Whether this condition reads `time:currentTime`, also inside
  /// `NotIncludes` / `Aggregate` formulas and `ForAll` domain/body. Looks at
  /// the IRI only, never at the builtins around it.
  pub fn uses_clock(&self) -> bool {
    let any = |cs: &[Condition]| cs.iter().any(Condition::uses_clock);
    match self {
      Condition::Pattern(p) => matches!(
        &p.predicate,
        PatternTerm::Concrete(oxrdf::Term::NamedNode(n)) if n.as_str() == CURRENT_TIME_IRI
      ),
      // `lift_triple_builtins` (backward engine) turns `"" time:currentTime ?t`
      // into a builtin call.
      Condition::Builtin(b) => b.predicate.as_str() == CURRENT_TIME_IRI,
      c @ (Condition::NotIncludes { .. } | Condition::Aggregate { .. } | Condition::ForAll { .. }) => {
        c.sub_formulas().any(any)
      }
      Condition::Path { .. } => false,
    }
  }

  /// Whether this condition reads the absence or number of matches
  /// (`NotIncludes`, `Aggregate`, `ForAll`). Such conditions are non-monotonic: a
  /// later fact can falsify them, so their rules need stratified evaluation.
  pub fn is_quantified(&self) -> bool {
    matches!(
      self,
      Condition::NotIncludes { .. } | Condition::Aggregate { .. } | Condition::ForAll { .. }
    )
  }

  /// Whether a rule holding this condition must run in the stratified pass:
  /// quantified conditions, and property paths (monotonic, but their BFS needs
  /// the whole relation, which Rete's node-local matching cannot give).
  pub fn needs_strata(&self) -> bool {
    self.is_quantified() || matches!(self, Condition::Path { .. })
  }

  /// `subject expr object`: a plain [`Condition::Pattern`] when `expr` is a
  /// single IRI, a [`Condition::Path`] otherwise.
  pub fn from_path(subject: PatternTerm, expr: PropertyPath, object: PatternTerm) -> Self {
    match expr {
      PropertyPath::Iri(p) => {
        Condition::Pattern(TriplePattern::new(subject, PatternTerm::Concrete(p.into()), object))
      }
      expr => Condition::Path { subject, path: Arc::new(PathCond::new(expr)), object },
    }
  }

  /// All variables this condition makes visible to the rest of the rule.
  ///
  /// For a builtin call this includes both the argument variables **and** the
  /// output variable, so that [`Rule::validate`] counts a builtin-bound output
  /// as a legitimately grounded variable for the head. A quantified condition
  /// exposes only `Aggregate.out`: formula variables are local (or bound by other
  /// conditions, which already report them).
  pub fn variables(&self) -> Vec<&Variable> {
    match self {
      Condition::Pattern(p) => p.variables(),
      Condition::Builtin(call) => {
        let mut vars = Vec::new();
        for a in &call.args {
          if let PatternTerm::Variable(v) = a {
            vars.push(v);
          }
        }
        if let PatternTerm::Variable(v) = &call.output {
          vars.push(v);
        }
        vars
      }
      Condition::Path { subject, object, .. } => [subject, object]
        .into_iter()
        .filter_map(|t| match t {
          PatternTerm::Variable(v) => Some(v),
          _ => None,
        })
        .collect(),
      Condition::Aggregate { out: PatternTerm::Variable(v), .. } => vec![v],
      Condition::Aggregate { .. } | Condition::NotIncludes { .. } | Condition::ForAll { .. } => {
        Vec::new()
      }
    }
  }

  /// The nested formulas: `NotIncludes` / `Aggregate` give `[formula]`,
  /// `ForAll` gives `[domain, body]`, the others none.
  pub(crate) fn sub_formulas(&self) -> impl Iterator<Item = &[Condition]> {
    let (a, b): (Option<&[Condition]>, Option<&[Condition]>) = match self {
      Condition::NotIncludes { formula } | Condition::Aggregate { formula, .. } => (Some(formula), None),
      Condition::ForAll { domain, body } => (Some(domain), Some(body)),
      Condition::Pattern(_) | Condition::Builtin(_) | Condition::Path { .. } => (None, None),
    };
    a.into_iter().chain(b)
  }

  /// [`sub_formulas`](Self::sub_formulas), mutable.
  pub(crate) fn sub_formulas_mut(&mut self) -> impl Iterator<Item = &mut [Condition]> {
    let (a, b): (Option<&mut [Condition]>, Option<&mut [Condition]>) = match self {
      Condition::NotIncludes { formula } | Condition::Aggregate { formula, .. } => (Some(formula), None),
      Condition::ForAll { domain, body } => (Some(domain), Some(body)),
      Condition::Pattern(_) | Condition::Builtin(_) | Condition::Path { .. } => (None, None),
    };
    a.into_iter().chain(b)
  }

  /// A copy with every variable rewritten by `f`, nested formulas included:
  /// pattern terms, builtin args and output, path ends, aggregate `select` and
  /// `out`. Concrete terms, predicates, ops and the compiled path are kept.
  pub(crate) fn map_terms(&self, f: &impl Fn(&Variable) -> Variable) -> Condition {
    let all = |cs: &[Condition]| cs.iter().map(|c| c.map_terms(f)).collect();
    match self {
      Condition::Pattern(p) => Condition::Pattern(p.map_vars(f)),
      Condition::Builtin(call) => Condition::Builtin(BuiltinCall {
        predicate: call.predicate.clone(),
        args: call.args.iter().map(|a| a.map_var(f)).collect(),
        output: call.output.map_var(f),
      }),
      Condition::Path { subject, path, object } => Condition::Path {
        subject: subject.map_var(f),
        path: Arc::clone(path),
        object: object.map_var(f),
      },
      Condition::NotIncludes { formula } => Condition::NotIncludes { formula: all(formula) },
      Condition::Aggregate { op, select, formula, out } => Condition::Aggregate {
        op: *op,
        select: f(select),
        formula: all(formula),
        out: out.map_var(f),
      },
      Condition::ForAll { domain, body } => Condition::ForAll { domain: all(domain), body: all(body) },
    }
  }
}

impl From<TriplePattern> for Condition {
  fn from(p: TriplePattern) -> Self {
    Condition::Pattern(p)
  }
}

impl From<BuiltinCall> for Condition {
  fn from(call: BuiltinCall) -> Self {
    Condition::Builtin(call)
  }
}

/// A forward-chaining rule.
///
/// Rules are the core mechanism for deriving new RDF triples from existing ones.
/// They consist of conditions (the "body" or "if" part) and conclusions (the "head"
/// or "then" part). When all conditions match a set of triples in the graph, the
/// conclusions are asserted.
///
/// # Safety/Validation
///
/// All variables appearing in conclusions must also appear in conditions,
/// except `existentials` (bound per firing to a Skolem bnode). This ensures
/// that derived triples are grounded in existing data. The [`validate`]
/// method enforces this constraint.
///
/// # Example
///
/// ```
/// use retox::{PatternTerm, Variable, TriplePattern};
/// use retox::{Rule, RuleBuilder};
///
/// // Rule: If ?person rdf:type Person AND ?person foaf:name ?name
/// //       Then ?person a :NamedPerson
/// let rule = Rule::new(
///     "named-person-rule",
///     vec![
///         TriplePattern::new(
///             PatternTerm::Variable(Variable::new("person")),
///             PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap())),
///             PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://example.org/Person").unwrap())),
///         ),
///         TriplePattern::new(
///             PatternTerm::Variable(Variable::new("person")),
///             PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://xmlns.com/foaf/0.1/name").unwrap())),
///             PatternTerm::Variable(Variable::new("name")),
///         ),
///     ],
///     vec![
///         TriplePattern::new(
///             PatternTerm::Variable(Variable::new("person")),
///             PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap())),
///             PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://example.org/NamedPerson").unwrap())),
///         ),
///     ],
/// );
///
/// assert!(rule.validate().is_ok());
/// ```
#[derive(Debug, Clone)]
pub struct Rule {
  /// The name of the rule, used for identification and debugging.
  pub name: String,
  /// Conditions (body) — all must match simultaneously.
  ///
  /// Each condition is a triple pattern that must match against triples
  /// in the RDF graph. All conditions must be satisfied for the rule
  /// to fire. Variables in different conditions can bind to different
  /// or the same values, allowing for flexible pattern matching.
  pub conditions: Vec<Condition>,
  /// Conclusions (head) — triples to assert when conditions match.
  ///
  /// These triple patterns are evaluated using the variable bindings
  /// from matching the conditions, and the resulting concrete triples
  /// are added to the graph.
  pub conclusions: Vec<TriplePattern>,
  /// Head-only `_:` labels (as `?bn-<label>`): bound per firing to a Skolem
  /// bnode derived from the frontier, never by the body.
  pub existentials: Vec<Variable>,
  /// Engine-generated bridge (an rdfs7 lift), not a user or preset rule.
  /// Proofs show these as closure steps, never as rule nodes: the rebuild
  /// skips them by this flag, so no user rule is hidden by its name.
  pub synthetic: bool,
}

impl Rule {
  /// Creates a new rule with the given name, conditions, and conclusions.
  ///
  /// The rule is not automatically validated. Call [`Rule::validate`] to
  /// check that all conclusion variables are bound in conditions.
  ///
  /// `conditions` accepts anything convertible into [`Condition`], so callers
  /// can pass a `Vec<TriplePattern>` (each becomes `Condition::Pattern`) or a
  /// `Vec<Condition>` mixing patterns and builtin calls.
  pub fn new<C: Into<Condition>>(
    name: impl Into<String>,
    conditions: impl IntoIterator<Item = C>,
    conclusions: Vec<TriplePattern>,
  ) -> Self {
    Self {
      name: name.into(),
      conditions: conditions.into_iter().map(Into::into).collect(),
      conclusions,
      existentials: Vec::new(),
      synthetic: false,
    }
  }

  /// This rule marked engine-generated (see [`Rule::synthetic`]).
  pub fn into_synthetic(mut self) -> Self {
    self.synthetic = true;
    self
  }

  /// Body variables (from [`Condition::variables`]; nested-formula-only ones
  /// excluded) that also occur in the head, minus existentials, sorted by
  /// name. The name order is the Skolem key contract shared by the Rete and
  /// strata paths, so both derive the same bnode for the same match.
  pub fn frontier(&self) -> Vec<Variable> {
    let head: std::collections::HashSet<&Variable> =
      self.conclusions.iter().flat_map(|c| c.variables()).collect();
    let mut v: Vec<Variable> = self
      .conditions
      .iter()
      .flat_map(|c| c.variables())
      .filter(|v| head.contains(v) && !self.existentials.contains(v))
      .cloned()
      .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v.dedup();
    v
  }

  /// Whether any condition is quantified (see [`Condition::is_quantified`]).
  pub fn is_non_monotonic(&self) -> bool {
    self.conditions.iter().any(Condition::is_quantified)
  }

  /// Whether the body itself reads `time:currentTime` (direct use only; see
  /// [`clock_dependent`](crate::clock_dependent) for the transitive flag).
  pub fn uses_clock(&self) -> bool {
    self.conditions.iter().any(Condition::uses_clock)
  }

  /// Whether any condition needs the stratified pass (see
  /// [`Condition::needs_strata`]).
  pub fn needs_strata(&self) -> bool {
    self.conditions.iter().any(Condition::needs_strata)
  }

  /// Validates that all variables in conclusions appear in conditions.
  ///
  /// In forward-chaining rules, all variables in the conclusion must be
  /// bound by the conditions. This ensures that derived triples are
  /// fully grounded in existing data and don't contain unbound variables.
  ///
  /// # Errors
  ///
  /// Returns an error if any variable in a conclusion does not appear
  /// in at least one condition.
  ///
  /// # Example
  ///
  /// ```
  /// use retox::{PatternTerm, Variable, TriplePattern};
  /// use retox::Rule;
  ///
  /// // Invalid rule: ?x in conclusion not bound in conditions
  /// let invalid_rule = Rule::new(
  ///     "invalid-rule",
  ///     vec![TriplePattern::new(
  ///         PatternTerm::Variable(Variable::new("y")),
  ///         PatternTerm::Variable(Variable::new("p")),
  ///         PatternTerm::Variable(Variable::new("z")),
  ///     )],
  ///     vec![TriplePattern::new(
  ///         PatternTerm::Variable(Variable::new("x")),
  ///         PatternTerm::Variable(Variable::new("p")),
  ///         PatternTerm::Variable(Variable::new("z")),
  ///     )],
  /// );
  ///
  /// assert!(invalid_rule.validate().is_err());
  /// ```
  pub fn validate(&self) -> Result<(), String> {
    // A nullable path pairs every node with itself, so with both ends free it
    // would have to enumerate every node. One end bound elsewhere (or
    // concrete) is enough: the walk starts from it.
    for (i, cond) in self.conditions.iter().enumerate() {
      let Condition::Path { subject, path, object } = cond else { continue };
      if !path.expr.nullable() {
        continue;
      }
      let bound = |t: &PatternTerm| match t {
        PatternTerm::Variable(v) => self
          .conditions
          .iter()
          .enumerate()
          .any(|(j, c)| j != i && c.variables().contains(&v)),
        _ => true,
      };
      if !bound(subject) && !bound(object) {
        return Err(format!(
          "Rule '{}': nullable property path {} needs one end bound by another condition",
          self.name, path.expr
        ));
      }
    }

    // Heads cannot hold a path: `conclusions` is `Vec<TriplePattern>`, and the
    // N3 loader builds heads through `convert_pattern`, so no check is needed.
    let condition_vars: std::collections::HashSet<&Variable> =
      self.conditions.iter().flat_map(|c| c.variables()).collect();

    for conclusion in &self.conclusions {
      for var in conclusion.variables() {
        if !condition_vars.contains(var) && !self.existentials.contains(var) {
          return Err(format!(
            "Rule '{}': variable ?{} in conclusion not bound in conditions",
            self.name, var.0
          ));
        }
      }
    }
    Ok(())
  }
}

/// Builder for ergonomic rule construction.
///
/// Provides a fluent API for creating rules with a more readable syntax.
/// Start with [`RuleBuilder::named`] and chain [`when`](RuleBuilder::when)
/// and [`then`](RuleBuilder::then) calls before building.
///
/// # Example
///
/// ```
/// use retox::{PatternTerm, Variable, TriplePattern};
/// use retox::RuleBuilder;
///
/// let rule = RuleBuilder::named("example-rule")
///     .when(TriplePattern::new(
///         PatternTerm::Variable(Variable::new("s")),
///         PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap())),
///         PatternTerm::Variable(Variable::new("type")),
///     ))
///     .then(TriplePattern::new(
///         PatternTerm::Variable(Variable::new("s")),
///         PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://example.org/processed").unwrap())),
///         PatternTerm::Concrete(oxrdf::Term::from(oxrdf::NamedNode::new("http://example.org/true").unwrap())),
///     ))
///     .build();
///
/// assert!(rule.is_ok());
/// ```
pub struct RuleBuilder {
  /// The name of the rule being built.
  name: String,
  /// The conditions accumulated so far.
  conditions: Vec<Condition>,
  /// The conclusions accumulated so far.
  conclusions: Vec<TriplePattern>,
  /// Head variables bound per firing to a Skolem bnode (see [`Rule::existentials`]).
  existentials: Vec<Variable>,
}

impl RuleBuilder {
  /// Create a new RuleBuilder with no name (will need to be set later or defaulted)
  pub fn new(name: &str) -> Self {
    Self {
      name: name.to_string(),
      conditions: Vec::new(),
      conclusions: Vec::new(),
      existentials: Vec::new(),
    }
  }

  /// Creates a new builder with the given rule name.
  pub fn named(name: impl Into<String>) -> Self {
    Self {
      name: name.into(),
      conditions: Vec::new(),
      conclusions: Vec::new(),
      existentials: Vec::new(),
    }
  }

  /// Adds a condition (pattern) to the rule being built.
  ///
  /// Conditions are matched against the RDF graph when evaluating the rule.
  /// Multiple conditions must all match for the rule to fire. Accepts a
  /// [`TriplePattern`] or a [`Condition`] (e.g. a [`BuiltinCall`]).
  pub fn when(mut self, condition: impl Into<Condition>) -> Self {
    self.conditions.push(condition.into());
    self
  }

  /// Adds a conclusion (pattern) to the rule being built.
  ///
  /// Conclusions are the triples that will be derived when all conditions
  /// match. They are evaluated using the variable bindings from the
  /// matched conditions.
  pub fn then(mut self, pattern: TriplePattern) -> Self {
    self.conclusions.push(pattern);
    self
  }

  /// Marks `v` as existential (see [`Rule::existentials`]); no duplicates.
  pub fn exists(mut self, v: Variable) -> Self {
    if !self.existentials.contains(&v) {
      self.existentials.push(v);
    }
    self
  }

  /// Builds the rule, validating it for correctness.
  ///
  /// Validates that all variables in conclusions appear in conditions.
  ///
  /// # Errors
  ///
  /// Returns an error if validation fails (e.g., unbound variables in conclusions).
  pub fn build(self) -> Result<Rule, String> {
    let mut rule = Rule::new(self.name, self.conditions, self.conclusions);
    rule.existentials = self.existentials;
    rule.validate()?;
    Ok(rule)
  }
}

/// `b` extended with one Skolem bnode per existential: [`SKOLEM_PREFIX`] +
/// FNV-1a 64 of (rule, var, frontier names and values in order). Same match
/// => same bnode, so the fixpoint's `known` dedup terminates. Bnode-free
/// rules borrow `b` unchanged.
// ponytail: FNV-1a hand-rolled, retox depends on none of the crates carrying a
// copy (dolfin-viz graph.rs, force_layout.rs, instances_panel.rs). A user bnode
// literally named `sk` + 16 hex could collide; use a longer prefix if it matters.
pub(crate) fn skolemize<'b>(
  rule: &str,
  existentials: &[Variable],
  frontier: &[Variable],
  b: &'b Bindings,
) -> std::borrow::Cow<'b, Bindings> {
  if existentials.is_empty() {
    return std::borrow::Cow::Borrowed(b);
  }
  fn feed(h: &mut u64, bytes: &[u8]) {
    for byte in bytes {
      *h = (*h ^ u64::from(*byte)).wrapping_mul(FNV64_PRIME);
    }
  }
  fn item(h: &mut u64, s: Option<&str>) {
    match s {
      Some(s) => {
        feed(h, &(s.len() as u64).to_le_bytes());
        feed(h, s.as_bytes());
      }
      None => feed(h, &UNBOUND_LEN.to_le_bytes()),
    }
  }
  let mut out = b.clone();
  for e in existentials {
    let mut h = FNV64_OFFSET;
    item(&mut h, Some(rule));
    item(&mut h, Some(&e.0));
    for f in frontier {
      item(&mut h, Some(&f.0));
      item(&mut h, b.get(f).map(ToString::to_string).as_deref());
    }
    // `bind` is false only if a body-bound variable was listed as existential.
    out.bind(e, oxrdf::BlankNode::new_unchecked(format!("{SKOLEM_PREFIX}{h:016x}")).into());
  }
  std::borrow::Cow::Owned(out)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn var(n: &str) -> PatternTerm {
    PatternTerm::Variable(Variable::new(n))
  }
  fn iri(n: &str) -> NamedNode {
    NamedNode::new(format!("http://ex.org/{n}")).unwrap()
  }
  fn star(p: &str) -> PropertyPath {
    PropertyPath::ZeroOrMore(Box::new(PropertyPath::Iri(iri(p))))
  }
  fn triple(s: PatternTerm, p: &str, o: PatternTerm) -> TriplePattern {
    TriplePattern::new(s, PatternTerm::Concrete(iri(p).into()), o)
  }
  fn is_person(v: &str) -> TriplePattern {
    triple(var(v), "type", PatternTerm::Concrete(iri("Person").into()))
  }

  #[test]
  fn from_path_keeps_iri_a_pattern() {
    let c = Condition::from_path(var("x"), PropertyPath::Iri(iri("p")), var("y"));
    assert!(matches!(c, Condition::Pattern(_)));
    let c = Condition::from_path(var("x"), star("p"), var("y"));
    assert!(matches!(c, Condition::Path { .. }));
    assert_eq!(c.variables().len(), 2);
  }

  #[test]
  fn path_rule_needs_strata_but_is_monotonic() {
    let rule = RuleBuilder::named("anc")
      .when(Condition::Path {
        subject: var("x"),
        path: Arc::new(PathCond::new(PropertyPath::OneOrMore(Box::new(PropertyPath::Iri(
          iri("parent"),
        ))))),
        object: var("y"),
      })
      .then(triple(var("x"), "ancestor", var("y")))
      .build()
      .unwrap();
    assert!(rule.needs_strata());
    assert!(!rule.is_non_monotonic());

    let plain = RuleBuilder::named("plain")
      .when(triple(var("x"), "parent", var("y")))
      .then(triple(var("x"), "ancestor", var("y")))
      .build()
      .unwrap();
    assert!(!plain.needs_strata());
  }

  #[test]
  fn nullable_path_needs_one_end_bound_elsewhere() {
    let path = || Condition::from_path(var("x"), star("p"), var("y"));
    let head = triple(var("x"), "q", var("y"));

    let err = RuleBuilder::named("free").when(path()).then(head.clone()).build().unwrap_err();
    assert!(err.contains("'free'") && err.contains("nullable"), "{err}");

    let ok = RuleBuilder::named("bound").when(is_person("x")).when(path()).then(head).build();
    assert!(ok.is_ok(), "{ok:?}");

    // A concrete end is a start point too.
    let concrete = Condition::from_path(PatternTerm::Concrete(iri("a").into()), star("p"), var("y"));
    assert!(Rule::new("c", vec![concrete], vec![]).validate().is_ok());
  }

  #[test]
  fn non_nullable_path_with_free_ends_is_accepted() {
    let plus = PropertyPath::OneOrMore(Box::new(PropertyPath::Iri(iri("p"))));
    let rule = Rule::new("plus", vec![Condition::from_path(var("x"), plus, var("y"))], vec![]);
    assert!(rule.validate().is_ok());
  }

  #[test]
  fn path_in_head_is_unrepresentable() {
    // `conclusions` is `Vec<TriplePattern>` and `then` takes a `TriplePattern`:
    // a path can only be a head when it is a single IRI, i.e. a plain triple.
    let Condition::Pattern(head) = Condition::from_path(var("x"), PropertyPath::Iri(iri("p")), var("y"))
    else {
      panic!("single-IRI path must be a pattern");
    };
    let rule = RuleBuilder::named("h").when(is_person("x")).when(is_person("y")).then(head).build();
    assert!(rule.is_ok());
  }
}

#[cfg(test)]
mod map_terms_tests {
  use super::*;

  fn v(n: &str) -> Variable {
    Variable::new(n)
  }
  fn pv(n: &str) -> PatternTerm {
    PatternTerm::Variable(v(n))
  }

  #[test]
  fn map_terms_renames_nested_vars() {
    let p = NamedNode::new("http://e/p").unwrap();
    let pc = PatternTerm::Concrete(p.clone().into());
    let inner = Condition::NotIncludes {
      formula: vec![Condition::Pattern(TriplePattern::new(pv("a"), pc.clone(), pv("x")))],
    };
    let agg = Condition::Aggregate { op: AggOp::Count, select: v("a"), formula: vec![inner], out: pv("n") };
    let f = |x: &Variable| Variable::new(format!("{}#1", x.0));

    let Condition::Aggregate { select, formula, out, .. } = agg.map_terms(&f) else { panic!() };
    assert_eq!((select, out), (v("a#1"), pv("n#1")));
    let Condition::NotIncludes { formula: nf } = &formula[0] else { panic!() };
    let Condition::Pattern(tp) = &nf[0] else { panic!() };
    assert_eq!((&tp.subject, &tp.predicate, &tp.object), (&pv("a#1"), &pc, &pv("x#1")));

    let path = Condition::from_path(pv("s"), PropertyPath::OneOrMore(Box::new(PropertyPath::Iri(p))), pc.clone());
    let (Condition::Path { path: p0, .. }, Condition::Path { subject, path: p1, object }) = (&path, path.map_terms(&f))
    else {
      panic!()
    };
    assert_eq!((subject, object), (pv("s#1"), pc));
    assert!(Arc::ptr_eq(p0, &p1), "path never recompiled");
  }

  #[test]
  fn sub_formulas_shapes() {
    let leaf = Condition::Pattern(TriplePattern::new(pv("a"), pv("b"), pv("c")));
    assert_eq!(leaf.sub_formulas().count(), 0);
    let fa = Condition::ForAll { domain: vec![leaf.clone()], body: vec![leaf.clone(), leaf] };
    let lens: Vec<usize> = fa.sub_formulas().map(<[_]>::len).collect();
    assert_eq!(lens, [1, 2], "domain, then body");
  }
}

#[cfg(test)]
mod skolem_tests {
  use super::*;

  fn bound(iri: &str) -> Bindings {
    let mut b = Bindings::new();
    b.bind(&Variable::new("p"), NamedNode::new(iri).unwrap().into());
    b
  }

  #[test]
  fn skolem_deterministic_and_frontier_sensitive() {
    let e = vec![Variable::new("bn-m")];
    let f = vec![Variable::new("p")];
    let g = |b: &Bindings| skolemize("r", &e, &f, b).get(&e[0]).cloned().unwrap();
    assert_eq!(g(&bound("http://e/a")), g(&bound("http://e/a")));
    assert_ne!(g(&bound("http://e/a")), g(&bound("http://e/b")));
    assert!(g(&bound("http://e/a")).is_blank_node());
  }

  #[test]
  fn skolemize_no_existentials_borrows() {
    let b = Bindings::new();
    assert!(matches!(skolemize("r", &[], &[], &b), std::borrow::Cow::Borrowed(_)));
  }
}
