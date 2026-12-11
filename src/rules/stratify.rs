//! Rule graph and strata for non-monotonic (quantified) rules.
//!
//! Vertices are rules. `R → R2` when a head of `R` writes a key a condition of
//! `R2` reads. The edge is **strict** when the read sits inside a quantified
//! formula (`NotIncludes`, `Aggregate` of any op, `ForAll`). SCCs are collapsed; an SCC with
//! a strict edge inside is a negative cycle. A rule's stratum is the maximum
//! number of strict edges on a path into its SCC.
//!
//! Schema heads (`rdfs:subClassOf`, `rdfs:subPropertyOf`, `owl:equivalentClass`) must stay in
//! stratum 0. A monotonic `owl:sameAs` head (e.g. a key rule) may sit higher:
//! it runs in the Rete from stratum 0, and `eval_strata` refuses any merge it
//! makes only after stratum 0 ([`StratifyError::LateSameAs`]).
//!
//! The graph depends on data (schema + hierarchy), so it is recomputed per
//! materialization.

use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use oxrdf::vocab::{rdf, rdfs};
use oxrdf::{NamedNode, Quad, Term};
use rdfs_hierarchy::SubsumptionIndex;

use crate::engine::rete::builtin_filter::is_builtin_predicate;
use crate::index::inverse_of::InverseIndex;
use crate::model::vocab::{inconsistency::is_report_predicate, owl};
use crate::rules::builtins::DOMAIN_RANGE_RULES;
use crate::rules::path::Label;
use crate::{Condition, PatternTerm, Rule, TriplePattern, Variable};

/// OWL restriction and axiom predicates (the `owl_rl_rules` / `owl_inconsistency_rules` T-box): instantiated by
/// [`schema_envs`] like `rdfs:domain`, so a restriction rule reads and writes
/// the keys of the declared restrictions, not `Key::Any`.
pub const OWL_RESTRICTION_PREDS: [&str; 11] = [
  owl::PROPERTY_DISJOINT_WITH,
  owl::ASSERTION_PROPERTY,
  owl::DISJOINT_WITH,
  owl::COMPLEMENT_OF,
  owl::ON_PROPERTY,
  owl::SOME_VALUES_FROM,
  owl::ALL_VALUES_FROM,
  owl::HAS_VALUE,
  owl::MAX_CARDINALITY,
  owl::MAX_QUALIFIED_CARDINALITY,
  owl::ON_CLASS,
];

/// Property characteristics read by `owl_rl_rules` / `owl_inconsistency_rules` (`?p a owl:FunctionalProperty`).
pub const OWL_TYPED_CLASSES: [&str; 4] = [
  owl::FUNCTIONAL_PROPERTY,
  owl::INVERSE_FUNCTIONAL_PROPERTY,
  owl::IRREFLEXIVE_PROPERTY,
  owl::ASYMMETRIC_PROPERTY,
];

/// Schema facts used to instantiate variable-predicate rules (`rdfs2`,
/// `rdfs3`, `owl-symmetric`, `owl-transitive`, and user rules reading
/// `?p owl:inverseOf ?q`). The built-in inverseOf handling is the
/// `InverseIndex`: the rules reaching `stratify` are already rewritten into
/// reference properties.
#[derive(Debug, Clone, Default)]
pub struct Schema {
  /// `(p, D)` for each `p rdfs:domain D`.
  pub domains: Vec<(Term, Term)>,
  /// `(p, R)` for each `p rdfs:range R`.
  pub ranges: Vec<(Term, Term)>,
  /// `(p, q)` for each `p owl:inverseOf q`, as declared.
  pub inverses: Vec<(Term, Term)>,
  /// `p` for each `p rdf:type owl:SymmetricProperty`.
  pub symmetric: HashSet<Term>,
  /// `p` for each `p rdf:type owl:TransitiveProperty`.
  pub transitive: HashSet<Term>,
  /// `(x, v)` for each `x P v`, keyed by its [`OWL_RESTRICTION_PREDS`] entry `P`.
  pub restrictions: HashMap<&'static str, Vec<(Term, Term)>>,
  /// `p` for each `p rdf:type C`, keyed by its [`OWL_TYPED_CLASSES`] entry `C`.
  pub typed: HashMap<&'static str, HashSet<Term>>,
}

/// The one list of T-box (schema) quads: a [`schema_preds`] predicate, or
/// `rdf:type` with a [`schema_classes`] object.
pub fn is_tbox_quad(q: &Quad) -> bool {
  let p = q.predicate.as_str();
  schema_preds().contains(&p)
    || (q.predicate == rdf::TYPE && matches!(&q.object, Term::NamedNode(n) if schema_classes().contains(&n.as_str())))
}

impl Schema {
  /// Collect schema facts from quads (graph names are ignored).
  pub fn from_quads<Q: Borrow<Quad>>(quads: impl IntoIterator<Item = Q>) -> Self {
    let mut s = Schema::default();
    for q in quads {
      let q = q.borrow();
      if !is_tbox_quad(q) {
        continue;
      }
      let (sub, obj) = (Term::from(q.subject.clone()), q.object.clone());
      let p = q.predicate.as_ref();
      if p == rdfs::DOMAIN {
        s.domains.push((sub, obj));
      } else if p == rdfs::RANGE {
        s.ranges.push((sub, obj));
      } else if p.as_str() == owl::INVERSE_OF {
        s.inverses.push((sub, obj));
      } else if p == rdf::TYPE {
        match &obj {
          Term::NamedNode(n) if n.as_str() == owl::SYMMETRIC_PROPERTY => {
            s.symmetric.insert(sub);
          }
          Term::NamedNode(n) if n.as_str() == owl::TRANSITIVE_PROPERTY => {
            s.transitive.insert(sub);
          }
          Term::NamedNode(n) => {
            if let Some(k) = OWL_TYPED_CLASSES.iter().find(|k| **k == n.as_str()) {
              s.typed.entry(k).or_default().insert(sub);
            }
          }
          _ => {}
        }
      } else if let Some(k) = OWL_RESTRICTION_PREDS.iter().find(|k| **k == p.as_str()) {
        s.restrictions.entry(k).or_default().push((sub, obj));
      }
    }
    s
  }
}

/// Rules grouped by stratum.
#[derive(Debug, Clone)]
pub struct Strata {
  /// strata[0] = monotonic rules (Rete). strata[k>0] = rules evaluated after
  /// stratum k-1 saturates. A stratum k>0 may contain monotonic rules too:
  /// those that depend (normal edge) on a stratum-k rule.
  pub strata: Vec<Vec<Rule>>,
  /// `(key, stratum, strict)`: every key a quantified or path rule reads, with
  /// that rule's stratum; strict = read inside a quantified formula.
  reads: Vec<(Key, usize, bool)>,
}

/// What a changed (added or removed) quad does to the strata.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Affect {
  /// Lowest stratum with a rule reading the quad's key (any read): strata
  /// below it never see the change.
  pub start: Option<usize>,
  /// Lowest stratum reading the key inside a quantified formula: an added
  /// quad can retract heads there, so evaluation must cut at it. A removal
  /// cuts at `start` instead (it shrinks positive reads too).
  pub cut: Option<usize>,
  /// A schema or `owl:sameAs` quad: the strata themselves may change.
  pub full: bool,
}

impl Affect {
  /// Combine two affects: lowest `start` / `cut`, either `full`.
  pub fn merge(self, o: Affect) -> Affect {
    let min = |a: Option<usize>, b: Option<usize>| a.into_iter().chain(b).min();
    Affect { start: min(self.start, o.start), cut: min(self.cut, o.cut), full: self.full || o.full }
  }
}

impl Strata {
  /// [`Affect`] of adding or removing `q`.
  pub fn affect(&self, q: &Quad, classes: &SubsumptionIndex, props: &SubsumptionIndex) -> Affect {
    let w = fact_key(&q.predicate, &q.object);
    if is_schema_key(&w) || q.predicate.as_str() == owl::SAME_AS {
      return Affect { full: true, ..Affect::default() };
    }
    let fed = self.reads.iter().filter(|(r, _, _)| feeds(&w, r, classes, props));
    fed.fold(Affect::default(), |a, &(_, k, strict)| {
      a.merge(Affect { start: Some(k), cut: strict.then_some(k), full: false })
    })
  }

  /// [`affect`](Self::affect) of several quads, merged.
  pub fn affect_all<'q>(
    &self,
    qs: impl IntoIterator<Item = &'q Quad>,
    classes: &SubsumptionIndex,
    props: &SubsumptionIndex,
  ) -> Affect {
    qs.into_iter().fold(Affect::default(), |a, q| a.merge(self.affect(q, classes, props)))
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StratifyError {
  /// Rules of a cycle that goes through a strict (quantified) read.
  NegativeCycle(Vec<String>),
  /// A rule in stratum > 0 concludes a schema predicate.
  SchemaHead { rule: String, predicate: String },
  /// Raised at materialize time by `ReasoningDataset::eval_strata`, not by
  /// [`stratify`]: an `owl:sameAs` merged two nodes for the first time after
  /// stratum 0, when quantified heads had already read the identities.
  LateSameAs { stratum: usize, subject: String, object: String },
  /// Raised by [`check_jointly_acyclic`]: N3 rules whose head `_:` (existential)
  /// can match all of its own creating condition again, directly or through
  /// other rules, so the chase never terminates (not jointly acyclic, Krötzsch
  /// & Rudolph 2011). `rules` = the rules on the existential cycle (creators
  /// in its SCC plus rules carrying the node). `cycle` = position labels, per
  /// hop the creating head position then the body position it satisfies; the
  /// first hop is the existential one (see [`cycle_text`]).
  NonTerminatingExistential { rules: Vec<String>, cycle: Vec<String> },
}

impl fmt::Display for StratifyError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      StratifyError::NegativeCycle(rules) => write!(
        f,
        "rules {} form a cycle through a quantified condition (log:notIncludes / \
         log:collectAllIn / log:forAllIn); they cannot be stratified",
        rules.join(", ")
      ),
      StratifyError::SchemaHead { rule, predicate } => write!(
        f,
        "rule '{rule}' concludes <{predicate}> but depends on a quantified condition \
         (stratum > 0); rdfs:subClassOf / rdfs:subPropertyOf heads, and owl:sameAs \
         heads of quantified rules, must stay in stratum 0"
      ),
      StratifyError::LateSameAs { stratum, subject, object } => write!(
        f,
        "owl:sameAs {subject} = {object} was merged in stratum {stratum}; only merges \
         derivable in stratum 0 are supported (derive the typing they depend on there)"
      ),
      StratifyError::NonTerminatingExistential { rules, cycle } => write!(
        f,
        "rules {} create a blank node (`_:` in a conclusion) that can match its own \
         condition again on the cycle {}; the rule set is not jointly acyclic, so \
         materialization would never terminate",
        rules.join(", "),
        cycle_text(cycle)
      ),
    }
  }
}

impl std::error::Error for StratifyError {}

/// `c0 => c1 -> c2 -> c0`: the cycle of a [`StratifyError::NonTerminatingExistential`],
/// closed back to its first position; the first hop (` => `) is the existential one.
/// One position prints `p => p`.
pub fn cycle_text(cycle: &[String]) -> String {
  let Some(first) = cycle.first() else { return String::new() };
  let mut out = first.clone();
  for (i, c) in cycle.iter().skip(1).chain(std::iter::once(first)).enumerate() {
    out.push_str(if i == 0 { " => " } else { " -> " });
    out.push_str(c);
  }
  out
}

/// What a condition reads or a head writes: a predicate, an `rdf:type`
/// class, or `Any` for an uninstantiated variable position.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Key {
  Prop(Term),
  Class(Term),
  Any,
}

/// The edges the subsumption indices own (`class_index`, `property_index`):
/// never lifted by rdfs7, and schema heads that must stay in stratum 0.
pub(crate) fn hierarchy_preds() -> [&'static str; 3] {
  [rdfs::SUB_CLASS_OF.as_str(), rdfs::SUB_PROPERTY_OF.as_str(), owl::EQUIVALENT_CLASS]
}

/// THE T-box predicates: every T-box membership test goes through
/// [`is_schema_key`]. Not `owl:sameAs` (merged natively, not schema).
fn schema_preds() -> Vec<&'static str> {
  hierarchy_preds()
    .into_iter()
    .chain([rdfs::DOMAIN.as_str(), rdfs::RANGE.as_str(), owl::INVERSE_OF])
    .chain(OWL_RESTRICTION_PREDS)
    .collect()
}

/// THE T-box classes (property characteristics declared with `rdf:type`).
fn schema_classes() -> Vec<&'static str> {
  [owl::SYMMETRIC_PROPERTY, owl::TRANSITIVE_PROPERTY].into_iter().chain(OWL_TYPED_CLASSES).collect()
}

/// Whether `k` is T-box vocabulary (see [`schema_preds`] / [`schema_classes`]).
pub(crate) fn is_schema_key(k: &Key) -> bool {
  match k {
    Key::Prop(Term::NamedNode(n)) => schema_preds().contains(&n.as_str()),
    Key::Class(Term::NamedNode(n)) => schema_classes().contains(&n.as_str()),
    _ => false,
  }
}

/// The key a ground fact `_ p o` writes: its `rdf:type` class, else its predicate.
pub(crate) fn fact_key(p: &NamedNode, o: &Term) -> Key {
  if *p == rdf::TYPE {
    Key::Class(o.clone())
  } else {
    Key::Prop(p.clone().into())
  }
}

/// Whether `k` is an identity predicate the `InverseIndex` / `SameAsIndex`
/// canonicalize terms with (`owl:sameAs`, `owl:inverseOf`,
/// `owl:equivalentProperty`).
pub(crate) fn is_identity_key(k: &Key) -> bool {
  matches!(k, Key::Prop(Term::NamedNode(n)) if [owl::SAME_AS, owl::INVERSE_OF, owl::EQUIVALENT_PROPERTY].contains(&n.as_str()))
}

/// Values a variable can take, from the rule's schema conditions
/// (`?p rdfs:domain ?C`, `?p a owl:SymmetricProperty`, …).
pub(crate) type Env = HashMap<Variable, Vec<Term>>;

fn concrete(t: &PatternTerm) -> Option<&Term> {
  match t {
    PatternTerm::Concrete(t) => Some(t),
    PatternTerm::Variable(_) => None,
  }
}

fn is_iri(t: &PatternTerm, iri: &str) -> bool {
  matches!(concrete(t), Some(Term::NamedNode(n)) if n.as_str() == iri)
}

/// Extend each joint binding with the `pairs` (subject, object) matching
/// `pat`, honouring concrete positions and variables already bound.
fn join_pairs(envs: Vec<HashMap<Variable, Term>>, pat: &TriplePattern, pairs: &[(Term, Term)]) -> Vec<HashMap<Variable, Term>> {
  let bind = |env: &mut HashMap<Variable, Term>, pt: &PatternTerm, t: &Term| match pt {
    PatternTerm::Concrete(c) => c == t,
    PatternTerm::Variable(v) => env.entry(v.clone()).or_insert_with(|| t.clone()) == t,
  };
  let mut out = Vec::new();
  for env in envs {
    for (s, o) in pairs {
      let mut e = env.clone();
      if bind(&mut e, &pat.subject, s) && bind(&mut e, &pat.object, o) {
        out.push(e);
      }
    }
  }
  out
}

/// Joint bindings of the rule's schema conditions (`?p rdfs:domain ?C`,
/// `?p a owl:SymmetricProperty`, …): one `Env` per schema solution, so
/// `rdfs2` pairs each property with its own domain only. No schema
/// condition = one empty `Env`. No solution = one `Env` binding the schema
/// variables to nothing (the rule reads and writes no key through them).
///
/// Every predicate / class dispatched here must be in [`schema_preds`] /
/// [`schema_classes`] (test `schema_envs_vocab_is_schema_key`). The two
/// differ on purpose: subClassOf / subPropertyOf are native, with no
/// `Schema` field to instantiate.
// ponytail: scm-* 4-condition rules instantiate O(R²) vertices per property;
// revisit if T-boxes get large.
fn schema_envs(rule: &Rule, schema: &Schema) -> Vec<Env> {
  let mut envs = vec![HashMap::new()];
  let mut vars = HashSet::new();
  for c in &rule.conditions {
    let Condition::Pattern(p) = c else { continue };
    let pred = &p.predicate;
    let typed: Vec<(Term, Term)>;
    let pairs: &[(Term, Term)] = if is_iri(pred, rdfs::DOMAIN.as_str()) {
      &schema.domains
    } else if is_iri(pred, rdfs::RANGE.as_str()) {
      &schema.ranges
    } else if is_iri(pred, owl::INVERSE_OF) {
      &schema.inverses
    } else if let Some(k) = OWL_RESTRICTION_PREDS.iter().find(|k| is_iri(pred, k)) {
      schema.restrictions.get(k).map_or(&[], Vec::as_slice)
    } else if is_iri(pred, rdf::TYPE.as_str()) {
      let empty = HashSet::new();
      let set = if is_iri(&p.object, owl::SYMMETRIC_PROPERTY) {
        &schema.symmetric
      } else if is_iri(&p.object, owl::TRANSITIVE_PROPERTY) {
        &schema.transitive
      } else if let Some(k) = OWL_TYPED_CLASSES.iter().find(|k| is_iri(&p.object, k)) {
        schema.typed.get(k).unwrap_or(&empty)
      } else {
        continue;
      };
      let class = concrete(&p.object).unwrap();
      typed = set.iter().map(|s| (s.clone(), class.clone())).collect();
      &typed
    } else {
      continue;
    };
    for t in [&p.subject, &p.object] {
      if let PatternTerm::Variable(v) = t {
        vars.insert(v.clone());
      }
    }
    envs = join_pairs(envs, p, pairs);
  }
  if envs.is_empty() {
    return vec![vars.into_iter().map(|v| (v, Vec::new())).collect()];
  }
  envs
    .into_iter()
    .map(|e| e.into_iter().map(|(v, t)| (v, vec![t])).collect())
    .collect()
}

/// Candidate values of a position: `None` = unconstrained (→ `Key::Any`).
fn candidates(t: &PatternTerm, env: &Env) -> Option<Vec<Term>> {
  match t {
    PatternTerm::Concrete(t) => Some(vec![t.clone()]),
    PatternTerm::Variable(v) => env.get(v).cloned(),
  }
}

pub(crate) fn pattern_keys(p: &TriplePattern, env: &Env, out: &mut Vec<Key>) {
  let Some(preds) = candidates(&p.predicate, env) else {
    out.push(Key::Any);
    return;
  };
  let is_type = |t: &Term| matches!(t, Term::NamedNode(n) if n.as_ref() == rdf::TYPE);
  for pred in preds {
    if !is_type(&pred) {
      out.push(Key::Prop(pred));
    } else if let Some(classes) = candidates(&p.object, env) {
      out.extend(classes.into_iter().map(Key::Class));
    } else {
      out.push(Key::Any);
    }
  }
}

/// Reads of `conds` as `(key, strict)`; formula reads are strict.
fn reads(conds: &[Condition], strict: bool, env: &Env, out: &mut Vec<(Key, bool)>) {
  for c in conds {
    match c {
      Condition::Pattern(p) if is_builtin_predicate(p).is_none() => {
        let mut keys = Vec::new();
        pattern_keys(p, env, &mut keys);
        out.extend(keys.into_iter().map(|k| (k, strict)));
      }
      // Monotonic, so non-strict at top level: `?x p+ ?y => ?x p ?y` may
      // recurse through its own path. A negated set reads any predicate.
      Condition::Path { path, .. } => {
        if path.nfa.edges.iter().any(|(_, l, _)| matches!(l, Label::Neg { .. })) {
          out.push((Key::Any, strict));
        } else {
          out.extend(path.expr.iris().into_iter().map(|p| (Key::Prop(p.into()), strict)));
        }
      }
      Condition::Pattern(_) | Condition::Builtin(_) => {}
      c @ (Condition::NotIncludes { .. } | Condition::Aggregate { .. } | Condition::ForAll { .. }) => {
        c.sub_formulas().for_each(|f| reads(f, true, env, out))
      }
    }
  }
}

pub(crate) fn feeds(w: &Key, r: &Key, classes: &SubsumptionIndex, props: &SubsumptionIndex) -> bool {
  match (w, r) {
    // A variable-predicate read skips inconsistency reports
    // (`TriplePattern::matches`, `without_reports`).
    (Key::Prop(Term::NamedNode(p)), Key::Any) if is_report_predicate(p.as_str()) => false,
    (Key::Any, _) | (_, Key::Any) => true,
    (Key::Class(w), Key::Class(r)) => classes.is_sub_of(w, r),
    (Key::Prop(w), Key::Prop(r)) => props.is_sub_of(w, r),
    _ => false,
  }
}

/// Keys `rule`'s body reads, per schema instance (the reads of
/// [`rule_graph_seeded`], without the graph).
pub(crate) fn rule_reads(rule: &Rule, schema: &Schema) -> Vec<Key> {
  let mut out = Vec::new();
  for env in schema_envs(rule, schema) {
    reads(&rule.conditions, false, &env, &mut out);
  }
  out.into_iter().map(|(k, _)| k).collect()
}

/// Whether a stored fact `_ p o` can reach a read of key `r`: [`feeds`] on
/// its key, tried for each predicate the engine can turn `p` into. The engine
/// lifts a fact (rdfs7) and rewrites it to the reference property of its
/// inverse / equivalent group, so the fact-side predicates are the closure of
/// `{p}` under `props` ancestors and `inverse` equivalents. `rdf:type` facts
/// are lifted by class (rdfs9), which `feeds` already follows.
pub(crate) fn fact_feeds(
  p: &NamedNode,
  o: &Term,
  r: &Key,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
  inverse: &InverseIndex,
) -> bool {
  if *p == rdf::TYPE {
    return feeds(&fact_key(p, o), r, classes, props);
  }
  let mut seen = HashSet::from([p.clone()]);
  let mut todo = vec![p.clone()];
  while let Some(q) = todo.pop() {
    let t = Term::NamedNode(q.clone());
    if feeds(&Key::Prop(t.clone()), r, classes, props) {
      return true;
    }
    let ancestors = props.ancestors(&t).into_iter().flatten().filter_map(|a| match a {
      Term::NamedNode(n) => Some(n.clone()),
      _ => None,
    });
    let equivalents = inverse.equivalents(&q).into_iter().map(|(n, _)| n);
    todo.extend(ancestors.chain(equivalents).filter(|n| seen.insert(n.clone())));
  }
  false
}

/// `p` with each variable that `env` binds to exactly one term made concrete.
pub(crate) fn with_env(p: &TriplePattern, env: &Env) -> TriplePattern {
  let sub = |t: &PatternTerm| match t {
    PatternTerm::Variable(v) => match env.get(v).map(Vec::as_slice) {
      Some([one]) => PatternTerm::Concrete(one.clone()),
      _ => t.clone(),
    },
    c => c.clone(),
  };
  TriplePattern::new(sub(&p.subject), sub(&p.predicate), sub(&p.object))
}

/// A rule's premises for [`head_already_premise`]: its top-level positive
/// pattern atoms. Not paths, builtins, nor atoms inside count / none / all
/// (retox has no optional condition).
pub(crate) fn premises(conds: &[Condition]) -> impl Iterator<Item = &TriplePattern> {
  conds.iter().filter_map(|c| match c {
    Condition::Pattern(p) if is_builtin_predicate(p).is_none() => Some(p),
    _ => None,
  })
}

/// Whether every fact `reader_heads` can derive from a fact of `writer_head`,
/// matched by `reader_atom`, already holds whenever the writer fires (levels
/// L1 + L2 of the harmless-cycle check). Then the writer → reader edge
/// carries nothing new and may be dropped.
///
/// - Patterns must already have their schema env applied.
/// - `writer_premises`: the writer's top-level positive pattern atoms only.
/// - `reader_atom` must be a top-level positive atom of the reader. A read
///   inside count / none / all can *lose* support when the writer adds a
///   fact, so such a pair never qualifies (the caller keeps the edge).
/// - The closure Sat(premises) uses `classes` / `props` (subClassOf /
///   subPropertyOf) and `schema.domains` / `schema.ranges` (L2). Pass
///   domains / ranges only when the rdfs2 / rdfs3 rules actually run.
/// - The unifier theta maps *reader* variables only, to writer terms, which
///   keeps the two rules' variables apart.
/// - Conservative (`false`): a variable predicate, a theta conflict, a
///   concrete reader term against a writer variable, a reader-head variable
///   theta leaves unbound (fresh variable, count result).
///
/// Soundness: the writer fires with σ and adds `f = writer_head·σ`. The
/// reader matches `f` with ρ(v) = theta(v)·σ, so each of its heads gives
/// `(H·theta)·σ`, in Sat(premises·σ): stored already, or derived by the Rete,
/// which runs in every stratum. Facts are never retracted; a late sameAs
/// merge is refused (`LateSameAs`).
pub fn head_already_premise(
  writer_head: &TriplePattern,
  writer_premises: &[TriplePattern],
  reader_atom: &TriplePattern,
  reader_heads: &[TriplePattern],
  schema: &Schema,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> bool {
  let (Some(wp), Some(rp)) = (concrete(&writer_head.predicate), concrete(&reader_atom.predicate)) else {
    return false;
  };
  let is_type = |t: &Term| matches!(t, Term::NamedNode(n) if n.as_ref() == rdf::TYPE);
  let typed = is_type(wp) && is_type(rp);
  let mut theta: HashMap<&Variable, &PatternTerm> = HashMap::new();
  let positions = [
    (&reader_atom.subject, &writer_head.subject, None),
    (&reader_atom.predicate, &writer_head.predicate, Some(props)),
    (&reader_atom.object, &writer_head.object, typed.then_some(classes)),
  ];
  for (b, h, index) in positions {
    let ok = match (b, h) {
      (PatternTerm::Variable(v), _) => *theta.entry(v).or_insert(h) == h,
      (PatternTerm::Concrete(c), PatternTerm::Concrete(c2)) => c == c2 || index.is_some_and(|ix| ix.is_sub_of(c2, c)),
      (PatternTerm::Concrete(_), PatternTerm::Variable(_)) => false,
    };
    if !ok {
      return false;
    }
  }
  let sub = |t: &PatternTerm| match t {
    PatternTerm::Variable(v) => theta.get(v).map(|&t| t.clone()),
    c => Some(c.clone()),
  };
  reader_heads.iter().all(|h| match (sub(&h.subject), sub(&h.predicate), sub(&h.object)) {
    (Some(s), Some(p), Some(o)) => entailed(&TriplePattern::new(s, p, o), writer_premises, schema, classes, props),
    _ => false,
  })
}

/// Whether `atom` is in Sat(`premises`): one step of subPropertyOf,
/// subClassOf, domain or range. No fixpoint (L3 is out of scope).
fn entailed(
  atom: &TriplePattern,
  premises: &[TriplePattern],
  schema: &Schema,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> bool {
  let is_type = |t: &PatternTerm| is_iri(t, rdf::TYPE.as_str());
  // `q` (concrete, not rdf:type) has a declared domain / range that is a subclass of `c`.
  let declared = |pairs: &[(Term, Term)], q: &PatternTerm, c: &Term| {
    !is_type(q) && concrete(q).is_some_and(|q| pairs.iter().any(|(q2, d)| props.is_sub_of(q, q2) && classes.is_sub_of(d, c)))
  };
  premises.iter().any(|p| {
    if *p == *atom {
      return true;
    }
    if let (Some(pq), Some(aq)) = (concrete(&p.predicate), concrete(&atom.predicate)) {
      if p.subject == atom.subject && p.object == atom.object && props.is_sub_of(pq, aq) {
        return true;
      }
    }
    let (true, Some(c)) = (is_type(&atom.predicate), concrete(&atom.object)) else {
      return false;
    };
    let subclass = is_type(&p.predicate)
      && p.subject == atom.subject
      && concrete(&p.object).is_some_and(|c0| classes.is_sub_of(c0, c));
    subclass
      || (p.subject == atom.subject && declared(&schema.domains, &p.predicate, c))
      || (p.object == atom.subject && declared(&schema.ranges, &p.predicate, c))
  })
}

/// Tarjan's SCC. Returns components in reverse topological order (sinks
/// first). `adj[i]` = successors of `i`.
fn tarjan(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
  struct T<'a> {
    adj: &'a [Vec<usize>],
    index: Vec<Option<usize>>,
    low: Vec<usize>,
    on_stack: Vec<bool>,
    stack: Vec<usize>,
    next: usize,
    out: Vec<Vec<usize>>,
  }
  // ponytail: recursive, depth = longest rule chain; go iterative if rule
  // sets reach tens of thousands.
  fn visit(t: &mut T, v: usize) {
    t.index[v] = Some(t.next);
    t.low[v] = t.next;
    t.next += 1;
    t.stack.push(v);
    t.on_stack[v] = true;
    for &w in &t.adj[v] {
      match t.index[w] {
        None => {
          visit(t, w);
          t.low[v] = t.low[v].min(t.low[w]);
        }
        Some(iw) if t.on_stack[w] => t.low[v] = t.low[v].min(iw),
        _ => {}
      }
    }
    if Some(t.low[v]) == t.index[v] {
      let mut comp = Vec::new();
      loop {
        let w = t.stack.pop().unwrap();
        t.on_stack[w] = false;
        comp.push(w);
        if w == v {
          break;
        }
      }
      t.out.push(comp);
    }
  }
  let n = adj.len();
  let mut t = T {
    adj,
    index: vec![None; n],
    low: vec![0; n],
    on_stack: vec![false; n],
    stack: Vec::new(),
    next: 0,
    out: Vec::new(),
  };
  for v in 0..n {
    if t.index[v].is_none() {
      visit(&mut t, v);
    }
  }
  t.out
}

/// Tarjan SCCs plus node → component index.
fn scc_of(adj: &[Vec<usize>]) -> (Vec<Vec<usize>>, Vec<usize>) {
  let comps = tarjan(adj);
  let mut comp_of = vec![0; adj.len()];
  for (c, members) in comps.iter().enumerate() {
    for &v in members {
      comp_of[v] = c;
    }
  }
  (comps, comp_of)
}

/// Rule instances and the `writes → reads` edges between them.
pub(crate) struct RuleGraph {
  /// Instance → index in `rules`.
  pub rule_of: Vec<usize>,
  /// `(key, strict)` each instance's body reads.
  pub reads: Vec<Vec<(Key, bool)>>,
  /// Keys each instance's heads write.
  pub writes: Vec<Vec<Key>>,
  /// `(i, j)` → strict: `i` writes a key `j` reads (inside a formula if strict).
  pub edges: HashMap<(usize, usize), bool>,
  /// `adj[i]` = successors of `i`.
  pub adj: Vec<Vec<usize>>,
  /// Instances the [`GraphEdges::FromSeeds`] walk reached; all `true` in the other modes.
  pub reached: Vec<bool>,
}

/// Which edges [`rule_graph`] builds. Vertices, reads and writes are always all.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GraphEdges {
  /// Every edge (stratification).
  All,
  /// Only edges into a non-T-box read (`!is_schema_key`): the only ones rule
  /// placement walks. Drops the dense T-box edges between schema rules.
  Data,
  /// Only edges out of instances reachable from a seed instance (the
  /// `is_seed` rules of [`rule_graph_seeded`]): all that clock propagation
  /// walks. `whole_rule`: reaching one instance of a rule reaches all of them
  /// (the clock overlay moves whole rules, `rules::clock::clock_overlay_with`).
  FromSeeds { whole_rule: bool },
  /// The `Data` edges, echo edges included ([`recursive_rules`]): an echo
  /// pair `x a C ⇒ x a D`, `x a D ⇒ x a C` adds nothing new for
  /// stratification but is a derivation cycle that keeps derivation counts
  /// above zero.
  Counting,
}

/// Build the rule graph. `schema = None`: no variable-position instantiation
/// (one empty `Env`, every variable position is `Key::Any`, conservative).
/// `merge_quantified`: instances of a quantified rule share one vertex
/// (stratify needs this: such a rule runs as a whole in one stratum).
pub(crate) fn rule_graph(
  rules: &[Rule],
  schema: Option<&Schema>,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
  merge_quantified: bool,
  mode: GraphEdges,
) -> RuleGraph {
  rule_graph_seeded(rules, schema, classes, props, merge_quantified, mode, &Rule::uses_clock)
}

/// [`rule_graph`] with the seed rules of [`GraphEdges::FromSeeds`] (`is_seed`;
/// the other modes ignore it).
pub(crate) fn rule_graph_seeded(
  rules: &[Rule],
  schema: Option<&Schema>,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
  merge_quantified: bool,
  mode: GraphEdges,
  is_seed: &dyn Fn(&Rule) -> bool,
) -> RuleGraph {
  // 1–2. Keys, with variable positions instantiated against the schema.
  // Vertices are rule instances: a monotonic rule gets one per schema
  // solution (`rdfs2` for `pet_count → Owner` is not the one for
  // `vaccinations → Dog`). That is exact because the Rete runs monotonic
  // rules in every stratum. A quantified rule runs as a whole in one
  // stratum, so its instances share a vertex.
  let mut rule_of = Vec::new();
  // Every env of each vertex: a merged quantified vertex keeps them all.
  let mut inst_envs: Vec<Vec<Env>> = Vec::new();
  let mut all_reads = Vec::new();
  let mut all_writes = Vec::new();
  for (idx, r) in rules.iter().enumerate() {
    let split = !(merge_quantified && r.needs_strata());
    let envs = schema.map_or_else(|| vec![Env::new()], |s| schema_envs(r, s));
    for (k, env) in envs.iter().enumerate() {
      if split || k == 0 {
        rule_of.push(idx);
        inst_envs.push(Vec::new());
        all_reads.push(Vec::new());
        all_writes.push(Vec::new());
      }
      inst_envs.last_mut().unwrap().push(env.clone());
      reads(&r.conditions, false, env, all_reads.last_mut().unwrap());
      for h in &r.conclusions {
        pattern_keys(h, env, all_writes.last_mut().unwrap());
      }
    }
  }
  let n = rule_of.len();

  // Closure schema for the echo check: domain / range typing only counts
  // when the rdfs2 / rdfs3 rules run (SHACL validation drops them).
  let has = |name: &str| rules.iter().any(|r| r.name == name);
  let sat = schema
    .map(|s| Schema {
      domains: if has(DOMAIN_RANGE_RULES[0]) { s.domains.clone() } else { Vec::new() },
      ranges: if has(DOMAIN_RANGE_RULES[1]) { s.ranges.clone() } else { Vec::new() },
      ..Schema::default()
    })
    .unwrap_or_default();
  // Whether every top-level read through which `i` feeds `j` is an echo
  // ([`head_already_premise`]): `j` only re-derives `i`'s premises.
  let echo_edge = |i: usize, j: usize| {
    let (ri, rj) = (&rules[rule_of[i]], &rules[rule_of[j]]);
    inst_envs[i].iter().all(|ei| {
      let prem_i: Vec<_> = premises(&ri.conditions).map(|p| with_env(p, ei)).collect();
      ri.conclusions.iter().all(|h| {
        let mut wk = Vec::new();
        pattern_keys(h, ei, &mut wk);
        let h = with_env(h, ei);
        inst_envs[j].iter().all(|ej| {
          let heads_j: Vec<_> = rj.conclusions.iter().map(|p| with_env(p, ej)).collect();
          rj.conditions.iter().all(|c| {
            let mut rk = Vec::new();
            reads(std::slice::from_ref(c), false, ej, &mut rk);
            let fed = rk.iter().any(|(r, strict)| !strict && wk.iter().any(|w| feeds(w, r, classes, props)));
            !fed
              || matches!(c, Condition::Pattern(b)
                if head_already_premise(&h, &prem_i, &with_env(b, ej), &heads_j, &sat, classes, props))
          })
        })
      })
    })
  };

  // 3–4. Edges `i → j`, strict if any feeding read is strict. A
  // non-strict edge made only of echo reads is dropped.
  // Candidate pairs come from an index of reads by key (each distinct write
  // key is matched once against each distinct read key), not from an n² scan:
  // with an entailed schema a big ontology has ~80k instances (CCO: rdfs2 /
  // scm-dom* per entailed domain), so the scan never ended and its T-box edges
  // (every scm-dom* instance writes and reads `rdfs:domain`) ran out of memory
  // (QA 1760 item 5). The edge test itself is unchanged.
  // ponytail: the echo check is O(envs² · heads · conds · |P| · |heads_j|) per
  // candidate pair; fine while candidates stay sparse.
  let edge = |i: usize, j: usize| -> Option<bool> {
    let mut strict = None;
    for w in &all_writes[i] {
      for (r, s) in &all_reads[j] {
        if feeds(w, r, classes, props) {
          *strict.get_or_insert(false) |= *s;
        }
      }
    }
    let s = strict?;
    (s || mode == GraphEdges::Counting || !echo_edge(i, j)).then_some(s)
  };
  // Distinct read keys (only the walked ones in `Data` mode) → their readers.
  let mut read_keys: Vec<&Key> = Vec::new();
  let mut readers: Vec<Vec<usize>> = Vec::new();
  {
    let mut at: HashMap<&Key, usize> = HashMap::new();
    for (j, rs) in all_reads.iter().enumerate() {
      for (r, _) in rs {
        if matches!(mode, GraphEdges::Data | GraphEdges::Counting) && is_schema_key(r) {
          continue;
        }
        let k = *at.entry(r).or_insert_with(|| {
          read_keys.push(r);
          readers.push(Vec::new());
          read_keys.len() - 1
        });
        if readers[k].last() != Some(&j) {
          readers[k].push(j);
        }
      }
    }
  }
  let mut fed_by: HashMap<&Key, Vec<usize>> = HashMap::new();
  let mut stamp = vec![usize::MAX; n];
  // Adds `i`'s edges; returns their targets.
  let mut out_edges = |i: usize, edges: &mut HashMap<(usize, usize), bool>| {
    let mut succ = Vec::new();
    for w in &all_writes[i] {
      let fed = fed_by
        .entry(w)
        .or_insert_with(|| (0..read_keys.len()).filter(|&k| feeds(w, read_keys[k], classes, props)).collect());
      for &k in fed.iter() {
        for &j in &readers[k] {
          if stamp[j] != i {
            stamp[j] = i;
            if let Some(s) = edge(i, j) {
              edges.insert((i, j), s);
              succ.push(j);
            }
          }
        }
      }
    }
    succ
  };
  let mut edges: HashMap<(usize, usize), bool> = HashMap::new();
  let reached = match mode {
    GraphEdges::All | GraphEdges::Data | GraphEdges::Counting => {
      (0..n).for_each(|i| {
        out_edges(i, &mut edges);
      });
      vec![true; n]
    }
    GraphEdges::FromSeeds { whole_rule } => {
      // Instances of each rule, for `whole_rule`.
      let mut inst: Vec<Vec<usize>> = vec![Vec::new(); if whole_rule { rules.len() } else { 0 }];
      if whole_rule {
        (0..n).for_each(|v| inst[rule_of[v]].push(v));
      }
      let mut seen = vec![false; n];
      let mut work: Vec<usize> = (0..n).filter(|&v| is_seed(&rules[rule_of[v]])).collect();
      while let Some(i) = work.pop() {
        if std::mem::replace(&mut seen[i], true) {
          continue;
        }
        if whole_rule {
          work.extend(inst[rule_of[i]].iter().filter(|&&w| !seen[w]));
        }
        work.extend(out_edges(i, &mut edges).into_iter().filter(|&j| !seen[j]));
      }
      seen
    }
  };
  let mut adj = vec![Vec::new(); n];
  for &(i, j) in edges.keys() {
    adj[i].push(j);
  }
  RuleGraph {
    rule_of,
    reads: all_reads,
    writes: all_writes,
    edges,
    adj,
    reached,
  }
}

/// Which rule instances sit on a derivation cycle, for incremental retraction
/// by counting (`ReasoningDataset::remove_quad`): counting is only sound when
/// no fact a removal can reach supports itself (Motik et al., AIJ 2019).
pub(crate) struct RecursionInfo {
  graph: RuleGraph,
  /// Per instance: its SCC has another instance, or it feeds itself.
  recursive: Vec<bool>,
  /// Per instance: it writes a key some T-box read takes. The graph drops
  /// edges into T-box reads (dense, CCO ran out of memory), so a cycle through
  /// one is invisible to the SCCs; but every such cycle holds a writer flagged
  /// here, reachable along the cycle's kept edges, so refusing these keeps the
  /// check sound.
  tbox_writer: Vec<bool>,
}

/// [`RecursionInfo`] of `rules` (reference form) over `schema` and the
/// hierarchy `classes` / `props`: the [`GraphEdges::Counting`] rule graph
/// (echo edges kept, subsumption-aware `feeds`) and its SCCs.
pub(crate) fn recursive_rules(
  rules: &[Rule],
  schema: &Schema,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> RecursionInfo {
  let graph = rule_graph(rules, Some(schema), classes, props, false, GraphEdges::Counting);
  let (comps, comp_of) = scc_of(&graph.adj);
  let recursive = (0..graph.adj.len()).map(|i| comps[comp_of[i]].len() > 1 || graph.adj[i].contains(&i)).collect();
  let tbox_reads: HashSet<&Key> = graph.reads.iter().flatten().map(|(r, _)| r).filter(|r| is_schema_key(r)).collect();
  let tbox_writer = graph
    .writes
    .iter()
    .map(|ws| ws.iter().any(|w| tbox_reads.iter().any(|r| feeds(w, r, classes, props))))
    .collect();
  RecursionInfo { graph, recursive, tbox_writer }
}

/// What the rule instances a changed fact can reach look like ([`RecursionInfo::reach`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reach {
  /// A reached instance is on a derivation cycle: counts may be self-support.
  pub recursive: bool,
  /// A reached instance writes a key some T-box read takes (cycle the graph cannot see).
  pub tbox: bool,
  /// A quantified or path instance is reached (not expanded: its heads are
  /// stratum seeds, recomputed by the stratum cut).
  pub strata: bool,
}

impl RecursionInfo {
  /// The rule instances a fact keyed by one of `starts` can reach: instances
  /// reading a fed key, then their successors, except past a quantified or
  /// path instance. Over-approximates the reach (keys, not facts), the safe
  /// direction.
  pub(crate) fn reach(
    &self,
    starts: &[Key],
    rules: &[Rule],
    classes: &SubsumptionIndex,
    props: &SubsumptionIndex,
  ) -> Reach {
    let g = &self.graph;
    let mut seen = vec![false; g.rule_of.len()];
    let mut work: Vec<usize> = (0..g.rule_of.len())
      .filter(|&j| g.reads[j].iter().any(|(r, _)| starts.iter().any(|w| feeds(w, r, classes, props))))
      .collect();
    for &j in &work {
      seen[j] = true;
    }
    let mut out = Reach::default();
    while let Some(j) = work.pop() {
      if rules[g.rule_of[j]].needs_strata() {
        out.strata = true;
        continue;
      }
      out.recursive |= self.recursive[j];
      out.tbox |= self.tbox_writer[j];
      for &k in &g.adj[j] {
        if !std::mem::replace(&mut seen[k], true) {
          work.push(k);
        }
      }
    }
    out
  }

  /// Whether every rule instance a fact keyed by one of `starts` can reach
  /// is non-recursive, writes no T-box read and is Rete-evaluated: removing
  /// it is exact by counting alone. Builtins need no check: every Rete
  /// function builtin yields at most one value per token (`compute_value`), so
  /// an instance maps to one set of heads; several instances sharing a head
  /// (incl. Skolem heads keyed by frontier) is what counts handle.
  #[cfg(test)]
  pub(crate) fn counting_safe(
    &self,
    starts: &[Key],
    rules: &[Rule],
    classes: &SubsumptionIndex,
    props: &SubsumptionIndex,
  ) -> bool {
    self.reach(starts, rules, classes, props) == Reach::default()
  }

  /// Keys the recursive instances write: a derived fact under one of them may
  /// be supported through a cycle, so its count proves nothing.
  pub(crate) fn recursive_writes(&self) -> HashSet<Key> {
    let rec = (0..self.recursive.len()).filter(|&i| self.recursive[i]);
    rec.flat_map(|i| self.graph.writes[i].iter().cloned()).collect()
  }

  /// Names of the rules with a recursive instance: a Rete terminal is per
  /// rule name, so one recursive instance makes the whole rule recursive.
  #[cfg(test)]
  pub(crate) fn recursive_names(&self, rules: &[Rule]) -> HashSet<String> {
    (0..self.recursive.len()).filter(|&i| self.recursive[i]).map(|i| rules[self.graph.rule_of[i]].name.to_string()).collect()
  }
}

/// A joint-acyclicity position: `(key, is_object)`. A key's subject and
/// object are separate positions.
type Position = (Key, bool);

/// One body occurrence of a variable: the positions it may sit at, a
/// disjunction (one per key: schema candidates, `Key::Any`, both sides of a
/// path). The occurrences of one variable form a conjunction.
type Group = Vec<Position>;

/// Groups of each variable of `pats` under `env`, via [`pattern_keys`]: one
/// per (pattern, side). The object of a typed triple keyed `Key::Class` is a
/// class constant (or a schema-bound one), not a value position, so it is
/// left out; `?x a ?c` with `?c` free keys `Key::Any` and keeps its object.
/// A pattern with no key (no schema solution) adds nothing.
fn var_groups<'a>(pats: impl Iterator<Item = &'a TriplePattern>, env: &Env, out: &mut HashMap<&'a Variable, Vec<Group>>) {
  for p in pats {
    let mut keys = Vec::new();
    pattern_keys(p, env, &mut keys);
    if let PatternTerm::Variable(v) = &p.subject {
      let g: Group = keys.iter().map(|k| (k.clone(), false)).collect();
      if !g.is_empty() {
        out.entry(v).or_default().push(g);
      }
    }
    if let PatternTerm::Variable(v) = &p.object {
      let g: Group = keys.iter().filter(|k| !matches!(k, Key::Class(_))).map(|k| (k.clone(), true)).collect();
      if !g.is_empty() {
        out.entry(v).or_default().push(g);
      }
    }
  }
}

/// `(mother, object)`, `(rdf:type, Person)`, `(any predicate, subject)`.
fn pos_label((k, obj): &Position) -> String {
  let side = if *obj { "object" } else { "subject" };
  let local = |t: &Term| match t {
    Term::NamedNode(n) => rdfs_hierarchy::local_name(n.as_str()).to_string(),
    t => t.to_string(),
  };
  match k {
    Key::Prop(p) => format!("({}, {side})", local(p)),
    Key::Class(c) => format!("(rdf:type, {})", local(c)),
    Key::Any => format!("(any predicate, {side})"),
  }
}

/// One (rule, schema env) instance; each is a separate rule for joint acyclicity.
struct Inst<'a> {
  rule: usize,
  /// Frontier variables only. No entry = no body occurrence (bound by a
  /// builtin or only inside count / none / all).
  body: HashMap<&'a Variable, Vec<Group>>,
  /// Head positions of each variable.
  head: HashMap<&'a Variable, Vec<Position>>,
}

fn instances<'a>(rules: &'a [Rule], schema: &Schema) -> Vec<Inst<'a>> {
  let mut out = Vec::new();
  for (ri, r) in rules.iter().enumerate() {
    let frontier = r.frontier();
    for env in schema_envs(r, schema) {
      let mut body = HashMap::new();
      var_groups(premises(&r.conditions), &env, &mut body);
      for c in &r.conditions {
        let Condition::Path { subject, path, object } = c else { continue };
        // One group per endpoint: `^p` swaps sides, so either side of any key
        // may match. A nullable path (`p*`, `p?`) binds the free end to the
        // bound end's value by a zero-length match: any node.
        let group: Group = if path.expr.nullable() {
          vec![(Key::Any, false), (Key::Any, true)]
        } else {
          let mut keys = Vec::new();
          reads(std::slice::from_ref(c), false, &env, &mut keys);
          keys.into_iter().flat_map(|(k, _)| [(k.clone(), false), (k, true)]).collect()
        };
        for t in [subject, object] {
          if let (PatternTerm::Variable(v), false) = (t, group.is_empty()) {
            body.entry(v).or_default().push(group.clone());
          }
        }
      }
      // ponytail: a frontier var with no body occurrence (bound by a builtin
      // or a count) adds nothing; max_derived is still the backstop.
      body.retain(|v, _| frontier.contains(v));
      let mut groups = HashMap::new();
      var_groups(r.conclusions.iter(), &env, &mut groups);
      let head = groups.into_iter().map(|(v, g)| (v, g.into_iter().flatten().collect())).collect();
      out.push(Inst { rule: ri, body, head });
    }
  }
  out
}

/// Whether every group is fed by `omega` (same side, [`feeds`]). Witness:
/// `(index in omega, read position)` of the group whose earliest feeding
/// position is latest in `omega`. `None` when a group is unfed or there is
/// no group (no vacuous match).
fn all_fed(
  groups: &[Group],
  omega: &[Position],
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> Option<(usize, Position)> {
  let mut best: Option<(usize, Position)> = None;
  for g in groups {
    let hit = omega.iter().enumerate().find_map(|(i, (wk, ws))| {
      g.iter().find(|(rk, rs)| ws == rs && feeds(wk, rk, classes, props)).map(|r| (i, r.clone()))
    })?;
    if best.as_ref().is_none_or(|b| hit.0 > b.0) {
      best = Some(hit);
    }
  }
  best
}

/// Ω_y: the positions a null created for existential `y` (of rule `ri`) can
/// reach, with provenance `why[i] = (parent index, rule)` (`None` for roots,
/// y's own head positions).
struct Omega {
  pos: Vec<Position>,
  why: Vec<Option<(usize, usize)>>,
}

impl Omega {
  fn of(ri: usize, y: &Variable, insts: &[Inst], classes: &SubsumptionIndex, props: &SubsumptionIndex) -> Self {
    let mut o = Omega { pos: Vec::new(), why: Vec::new() };
    for i in insts.iter().filter(|i| i.rule == ri) {
      o.add(i.head.get(y).into_iter().flatten(), None);
    }
    // ponytail: O(rounds · instances · groups · |Ω|) per existential; index Ω by key if rule sets grow.
    loop {
      let n = o.pos.len();
      for i in insts {
        for (x, groups) in &i.body {
          if let Some((w, _)) = all_fed(groups, &o.pos, classes, props) {
            o.add(i.head.get(x).into_iter().flatten(), Some((w, i.rule)));
          }
        }
      }
      if o.pos.len() == n {
        return o;
      }
    }
  }

  fn add<'p>(&mut self, qs: impl Iterator<Item = &'p Position>, why: Option<(usize, usize)>) {
    for q in qs {
      if !self.pos.contains(q) {
        self.pos.push(q.clone());
        self.why.push(why);
      }
    }
  }

  /// Root position of `i`'s provenance chain, and the rules along it.
  fn trace(&self, mut i: usize) -> (usize, Vec<usize>) {
    let mut rules = Vec::new();
    while let Some((p, r)) = self.why[i] {
      rules.push(r);
      i = p;
    }
    (i, rules)
  }
}

/// Reject rule sets whose existential heads (`_:` in an N3 conclusion,
/// [`Rule::existentials`]) are not jointly acyclic (Krötzsch & Rudolph 2011,
/// strictly more precise than Fagin's weak acyclicity): the chase would
/// never terminate, and only `max_derived` would stop it. In user terms: a
/// rule is rejected only when its new node can match **all** of a condition
/// again, directly or through other rules.
///
/// - Positions are `(predicate, subject|object)`. A typed subject is
///   `(rdf:type, C)`: the [`Key::Class`] / [`Key::Prop`] split of
///   [`pattern_keys`]. The object of a typed triple is a class constant, not
///   a value position, and is left out.
/// - Ω_y, the positions a null created for existential `y` can reach, starts
///   at y's head positions. A rule instance adds the head positions of a
///   frontier variable ([`Rule::frontier`]) when **every** body occurrence of
///   it is fed by Ω_y (same side, subsumption via [`feeds`]: `_:m a :Woman`
///   feeds `?x a :Person` when `Woman ⊑ Person`). One occurrence is a
///   disjunction of keys (schema candidates, `Key::Any`); a path endpoint is
///   one occurrence over both sides of each key (`^p` swaps sides), and a
///   nullable path (`p*`, `p?`) is fed by anything (a zero-length match binds
///   the free end to any node).
/// - Edge `y → y'` when Ω_y feeds every occurrence of a frontier variable of
///   the rule creating `y'`. A cycle (self-loop included) is an error.
/// - **Variable predicates not bound by a schema condition are `Key::Any`,
///   i.e. every position (conservative).** A generic `?x ?p ?o => ?o ?p ?x`
///   next to an existential rule can thus reject a set that terminates.
/// - Builtins (`rdfs2`/`rdfs3`, symmetric, transitive) are instantiated
///   through `schema` ([`schema_envs`]) like in [`rule_graph`], each instance
///   a separate rule, so they stay precise; never pass `Schema::default()`
///   for a real rule set.
/// - Atoms inside count / none / all / notIncludes are not requirements.
/// - Rule sets without existentials skip the check.
/// - Not modelled (false negatives, `max_derived` stays the backstop):
///   schema facts only rules derive (unseen before the chase; the re-check in
///   [`stratify`] sees those derived by then), frontier variables bound only
///   by a builtin or inside count / none / all (they add nothing),
///   `owl:sameAs` merges moving a value across positions.
pub fn check_jointly_acyclic(
  rules: &[Rule],
  schema: &Schema,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> Result<(), StratifyError> {
  if rules.iter().all(|r| r.existentials.is_empty()) {
    return Ok(());
  }
  let insts = instances(rules, schema);
  let ys: Vec<(usize, &Variable)> =
    rules.iter().enumerate().flat_map(|(ri, r)| r.existentials.iter().map(move |e| (ri, e))).collect();
  let omegas: Vec<Omega> = ys.iter().map(|&(ri, y)| Omega::of(ri, y, &insts, classes, props)).collect();
  // Edge (y, y') → witness (index in Ω_y, read position it feeds).
  let mut witness: HashMap<(usize, usize), (usize, Position)> = HashMap::new();
  let mut adj = vec![Vec::new(); ys.len()];
  for (a, o) in omegas.iter().enumerate() {
    for (b, &(rj, _)) in ys.iter().enumerate() {
      let hit = insts
        .iter()
        .filter(|i| i.rule == rj)
        .flat_map(|i| i.body.values())
        .find_map(|groups| all_fed(groups, &o.pos, classes, props));
      if let Some(w) = hit {
        witness.insert((a, b), w);
        adj[a].push(b);
      }
    }
  }
  let (comps, comp_of) = scc_of(&adj);
  let Some(y) = (0..ys.len()).find(|&y| adj[y].contains(&y) || comps[comp_of[y]].len() > 1) else {
    return Ok(());
  };
  // Shortest cycle y → … → y inside the component, for the message.
  let comp = comp_of[y];
  let mut parent: HashMap<usize, usize> = HashMap::new();
  let mut queue = std::collections::VecDeque::from([y]);
  'bfs: while let Some(n) = queue.pop_front() {
    for &m in &adj[n] {
      if comp_of[m] == comp && !parent.contains_key(&m) {
        parent.insert(m, n);
        if m == y {
          break 'bfs;
        }
        queue.push_back(m);
      }
    }
  }
  let mut path = vec![y];
  loop {
    let p = parent[path.last().unwrap()];
    path.push(p);
    if p == y {
      break;
    }
  }
  path.reverse(); // y … y
  let mut names: Vec<usize> = comps[comp].iter().map(|&v| ys[v].0).collect();
  let mut cycle = Vec::new();
  for hop in path.windows(2) {
    let (w, read) = &witness[&(hop[0], hop[1])];
    let (root, carriers) = omegas[hop[0]].trace(*w);
    names.extend(carriers);
    cycle.push(pos_label(&omegas[hop[0]].pos[root]));
    cycle.push(pos_label(read));
  }
  let mut names: Vec<String> = names.into_iter().map(|ri| rules[ri].name.clone()).collect();
  names.sort();
  names.dedup();
  cycle.dedup();
  if cycle.len() > 1 && cycle.first() == cycle.last() {
    cycle.pop();
  }
  Err(StratifyError::NonTerminatingExistential { rules: names, cycle })
}

/// Assign each rule a stratum. `classes` / `props` must be rebuilt
/// (`SubsumptionIndex::rebuild`) so `is_sub_of` sees the closure.
pub fn stratify(
  rules: &[Rule],
  schema: &Schema,
  classes: &SubsumptionIndex,
  props: &SubsumptionIndex,
) -> Result<Strata, StratifyError> {
  // ponytail: runs twice per materialize when strata rules exist; cheap and gated.
  check_jointly_acyclic(rules, schema, classes, props)?;
  let RuleGraph {
    rule_of,
    reads: all_reads,
    writes: all_writes,
    edges,
    adj,
    ..
  } = rule_graph(rules, Some(schema), classes, props, true, GraphEdges::All);
  let n = rule_of.len();

  // 5. SCCs; a strict edge inside one is a negative cycle.
  let (comps, comp_of) = scc_of(&adj);
  for (&(i, j), &strict) in &edges {
    if strict && comp_of[i] == comp_of[j] {
      let mut names: Vec<String> = comps[comp_of[i]]
        .iter()
        .map(|&v| rules[rule_of[v]].name.clone())
        .collect();
      names.sort();
      names.dedup();
      return Err(StratifyError::NegativeCycle(names));
    }
  }

  // 6. Longest path on the condensation, strict = 1. Tarjan emits sinks
  // first, so walk components in reverse for topological order.
  let mut comp_stratum = vec![0usize; comps.len()];
  let mut in_edges: Vec<Vec<(usize, bool)>> = vec![Vec::new(); comps.len()];
  for (&(i, j), &strict) in &edges {
    if comp_of[i] != comp_of[j] {
      in_edges[comp_of[j]].push((comp_of[i], strict));
    }
  }
  // A quantified or path rule never runs in the Rete stratum, even with no
  // strict edge upstream: it reads the saturated stratum 0.
  for c in (0..comps.len()).rev() {
    let own = comps[c].iter().any(|&v| rules[rule_of[v]].needs_strata()) as usize;
    comp_stratum[c] = in_edges[c]
      .iter()
      .map(|&(src, strict)| comp_stratum[src] + strict as usize)
      .fold(own, usize::max);
  }

  // 7. subClassOf / subPropertyOf / equivalentClass heads stay in stratum 0. A monotonic
  // sameAs head may sit higher: it runs in the Rete from stratum 0, and
  // `eval_strata` refuses a merge that only happens late. A quantified or
  // path sameAs head is solved outside the Rete, so it stays refused.
  let schema_preds: Vec<&str> = hierarchy_preds().into_iter().chain([owl::SAME_AS]).collect();
  let mut strata = vec![Vec::new(); comp_stratum.iter().max().map_or(1, |m| m + 1)];
  let mut rule_stratum = vec![0usize; rules.len()];
  for v in 0..n {
    let r = rule_of[v];
    rule_stratum[r] = rule_stratum[r].max(comp_stratum[comp_of[v]]);
  }
  for (idx, rule) in rules.iter().enumerate() {
    let k = rule_stratum[idx];
    if k > 0 {
      let late_ok = |p: &NamedNode| p.as_str() == owl::SAME_AS && !rule.needs_strata();
      let writes = (0..n).filter(|&v| rule_of[v] == idx).flat_map(|v| &all_writes[v]);
      for w in writes {
        if let Key::Prop(Term::NamedNode(p)) = w {
          if schema_preds.contains(&p.as_str()) && !late_ok(p) {
            return Err(StratifyError::SchemaHead {
              rule: rule.name.clone(),
              predicate: p.as_str().to_string(),
            });
          }
        }
      }
    }
    strata[k].push(rule.clone());
  }
  let reads = (0..n)
    .filter(|&v| rules[rule_of[v]].needs_strata())
    .flat_map(|v| all_reads[v].iter().map(move |(k, strict)| (k.clone(), v, *strict)))
    .map(|(k, v, strict)| (k, rule_stratum[rule_of[v]], strict))
    .collect();
  Ok(Strata { strata, reads })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::load_n3_rules_from_str;
  use oxrdf::{GraphName, NamedNode};

  const EX: &str = "http://example.org/";

  fn iri(local: &str) -> Term {
    NamedNode::new(format!("{EX}{local}")).unwrap().into()
  }

  fn no_hierarchy() -> (SubsumptionIndex, SubsumptionIndex) {
    (SubsumptionIndex::new("c"), SubsumptionIndex::new("p"))
  }

  fn recursion(rs: &[Rule], schema: &Schema) -> RecursionInfo {
    let (c, p) = no_hierarchy();
    recursive_rules(rs, schema, &c, &p)
  }

  /// `:s p o` in the default graph, `o` a full IRI.
  fn fact(s: &str, p: NamedNode, o: &str) -> Quad {
    Quad::new(NamedNode::new(format!("{EX}{s}")).unwrap(), p, NamedNode::new(o).unwrap(), GraphName::DefaultGraph)
  }

  #[test]
  fn fact_feeds_follows_hierarchy_and_inverse() {
    let nn = |l: &str| NamedNode::new(format!("{EX}{l}")).unwrap();
    let (mut classes, mut props) = no_hierarchy();
    classes.add_direct(iri("Adult").as_ref(), iri("Person").as_ref());
    props.add_direct(iri("hasKid").as_ref(), iri("hasChild").as_ref());
    // A sub-property of an inverse member: lifted, then rewritten.
    props.add_direct(iri("hasKid").as_ref(), iri("parentOf").as_ref());
    classes.rebuild();
    props.rebuild();
    let mut inverse = InverseIndex::new();
    inverse.update_for_quad(&fact("parentOf", NamedNode::new(owl::INVERSE_OF).unwrap(), &format!("{EX}childOf")));
    let feeds_of = |p: &str, o: &str, r: &Key| fact_feeds(&nn(p), &iri(o), r, &classes, &props, &inverse);
    let typ = |o: &str, r: &Key| fact_feeds(&rdf::TYPE.into_owned(), &iri(o), r, &classes, &props, &inverse);
    let (person, has_child, child_of) =
      (Key::Class(iri("Person")), Key::Prop(iri("hasChild")), Key::Prop(iri("childOf")));
    assert!(typ("Adult", &person));
    assert!(feeds_of("hasKid", "c", &has_child));
    assert!(feeds_of("parentOf", "e", &child_of));
    assert!(feeds_of("hasKid", "c", &child_of));
    for r in [&person, &has_child, &child_of] {
      assert!(!feeds_of("unrelated", "y", r));
      assert!(!typ("Other", r));
    }
    assert!(feeds_of("unrelated", "y", &Key::Any));
    for r in [&person, &has_child, &child_of, &Key::Any, &Key::Class(iri("Adult"))] {
      for o in ["Adult", "Other", "Person"] {
        let key = fact_key(&rdf::TYPE.into_owned(), &iri(o));
        assert_eq!(typ(o, r), feeds(&key, r, &classes, &props), "rdf:type {o} vs {r:?}");
      }
    }
  }

  #[test]
  fn recursion_transitive_preset_is_recursive() {
    let rs: Vec<Rule> = crate::owl_simple_rules().into_iter().filter(|r| r.name == "owl-transitive").collect();
    let schema = Schema::from_quads([fact("anc", rdf::TYPE.into_owned(), owl::TRANSITIVE_PROPERTY)]);
    assert!(recursion(&rs, &schema).recursive_names(&rs).contains("owl-transitive"));
    let (c, p) = no_hierarchy();
    let info = recursion(&rs, &schema);
    assert!(info.reach(&[Key::Prop(iri("anc"))], &rs, &c, &p).recursive);
    assert!(info.recursive_writes().contains(&Key::Prop(iri("anc"))));
  }

  #[test]
  fn reach_stops_at_strata_rule() {
    // `ab` feeds the quantified `idle`, whose head feeds the recursive echo pair:
    // the walk flags the strata rule and does not expand past it.
    let mut rs = rules(&[
      ("ab", "?x a :A .", "?x a :Customer ."),
      ("i2", "?x a :Idle .", "?x a :Z ."),
      ("z", "?x a :Z .", "?x a :Idle ."),
    ]);
    rs.extend(rules(&[IDLE]));
    let info = recursion(&rs, &Schema::default());
    let (c, p) = no_hierarchy();
    let r = info.reach(&[Key::Class(iri("A"))], &rs, &c, &p);
    assert_eq!(r, Reach { strata: true, ..Reach::default() });
    assert!(info.reach(&[Key::Class(iri("Idle"))], &rs, &c, &p).recursive);
  }

  #[test]
  fn recursion_three_rule_chain_not_recursive() {
    let rs = rules(&[("ab", "?x a :A .", "?x a :B ."), ("bc", "?x a :B .", "?x a :C ."), ("cd", "?x a :C .", "?x a :D .")]);
    let info = recursion(&rs, &Schema::default());
    assert!(info.recursive_names(&rs).is_empty());
    let (c, p) = no_hierarchy();
    assert!(info.counting_safe(&[Key::Class(iri("A"))], &rs, &c, &p));
  }

  #[test]
  fn recursion_echo_pair_recursive_under_counting() {
    let rs = rules(&[("cd", "?x a :C .", "?x a :D ."), ("dc", "?x a :D .", "?x a :C .")]);
    let (c, p) = no_hierarchy();
    // Stratification drops the echo edges; counting must not.
    assert!(rule_graph(&rs, Some(&Schema::default()), &c, &p, false, GraphEdges::All).edges.is_empty());
    let info = recursion(&rs, &Schema::default());
    assert_eq!(info.recursive_names(&rs), HashSet::from(["cd".to_string(), "dc".to_string()]));
    assert!(!info.counting_safe(&[Key::Class(iri("C"))], &rs, &c, &p));
  }

  /// rdfs2 has two instances (`p1 → A`, `p2 → B`); the seed writes `p1` only.
  #[test]
  fn seeded_whole_rule_marks_all_instances() {
    let mut rs: Vec<Rule> =
      crate::rdfs_rules().into_iter().filter(|r| r.name == DOMAIN_RANGE_RULES[0]).collect();
    rs.extend(rules(&[("seed", "?x a :S .", "?x :p1 ?x .")]));
    let domain = |p: &str, c: &str| fact(p, rdfs::DOMAIN.into_owned(), &format!("{EX}{c}"));
    let schema = Schema::from_quads([domain("p1", "A"), domain("p2", "B")]);
    let (c, p) = no_hierarchy();
    let reached = |whole_rule| {
      let g = rule_graph_seeded(&rs, Some(&schema), &c, &p, false, GraphEdges::FromSeeds { whole_rule }, &|r| {
        r.name == "seed"
      });
      (0..g.rule_of.len()).filter(|&v| g.reached[v] && g.rule_of[v] == 0).count()
    };
    assert_eq!(reached(false), 1);
    assert_eq!(reached(true), 2);
  }

  #[test]
  fn recursion_one_of_two_instances_marks_rule() {
    let mut rs: Vec<Rule> =
      crate::rdfs_rules().into_iter().filter(|r| r.name == DOMAIN_RANGE_RULES[0]).collect();
    rs.extend(rules(&[("back", "?x a :B .", "?x :p2 ?x .")]));
    let domain = |p: &str, c: &str| fact(p, rdfs::DOMAIN.into_owned(), &format!("{EX}{c}"));
    let schema = Schema::from_quads([domain("p1", "A"), domain("p2", "B")]);
    let info = recursion(&rs, &schema);
    // Only the `p2 → B` instance of rdfs2 is on the cycle; the rule is still recursive.
    assert_eq!(info.recursive.iter().filter(|r| **r).count(), 2);
    assert!(info.recursive_names(&rs).contains(DOMAIN_RANGE_RULES[0]));
    let (c, p) = no_hierarchy();
    assert!(info.counting_safe(&[Key::Prop(iri("p1"))], &rs, &c, &p));
    assert!(!info.counting_safe(&[Key::Prop(iri("p2"))], &rs, &c, &p));
  }

  #[test]
  fn recursion_tbox_writer_not_safe() {
    // `w → r` reads a T-box key: the edge is dropped, the writer is refused.
    let rs = rules(&[
      ("w", "?x :sub ?y .", "?x rdfs:subClassOf ?y ."),
      ("r", "?a rdfs:subClassOf ?b .", "?a a :Cls ."),
      ("d", "?x a :D .", "?x a :E ."),
    ]);
    let info = recursion(&rs, &Schema::default());
    let (c, p) = no_hierarchy();
    assert!(!info.counting_safe(&[Key::Prop(iri("sub"))], &rs, &c, &p));
    assert!(info.counting_safe(&[Key::Class(iri("D"))], &rs, &c, &p));
  }

  #[test]
  fn recursion_strata_rule_reachable_not_safe() {
    let mut rs = rules(&[("ab", "?x a :A .", "?x a :Customer .")]);
    rs.extend(rules(&[IDLE]));
    let info = recursion(&rs, &Schema::default());
    let (c, p) = no_hierarchy();
    assert!(!info.counting_safe(&[Key::Class(iri("A"))], &rs, &c, &p));
    assert!(info.counting_safe(&[Key::Class(iri("Z"))], &rs, &c, &p));
  }

  #[test]
  fn is_tbox_quad_accepts_schema_rejects_data() {
    let nn = |s: &str| NamedNode::new(s).unwrap();
    let ex = |l: &str| nn(&format!("{EX}{l}"));
    let q = |p: NamedNode, o: NamedNode| Quad::new(ex("a"), p, o, GraphName::DefaultGraph);
    for p in [rdfs::SUB_CLASS_OF, rdfs::SUB_PROPERTY_OF, rdfs::DOMAIN, rdfs::RANGE] {
      assert!(is_tbox_quad(&q(p.into_owned(), ex("b"))), "{p}");
    }
    assert!(is_tbox_quad(&q(nn(owl::INVERSE_OF), ex("b"))));
    assert!(is_tbox_quad(&q(nn(owl::EQUIVALENT_CLASS), ex("b"))));
    assert!(is_tbox_quad(&q(rdf::TYPE.into_owned(), nn(owl::SYMMETRIC_PROPERTY))));
    assert!(is_tbox_quad(&q(rdf::TYPE.into_owned(), nn(owl::TRANSITIVE_PROPERTY))));
    assert!(!is_tbox_quad(&q(rdf::TYPE.into_owned(), ex("C"))));
    assert!(!is_tbox_quad(&q(ex("q"), ex("r"))));
  }

  /// Load `{ body } => { head } .` rules, naming them.
  fn rules(src: &[(&str, &str, &str)]) -> Vec<Rule> {
    src
      .iter()
      .map(|(name, body, head)| {
        let text = format!(
          "@prefix : <{EX}> .
           @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
           @prefix owl: <http://www.w3.org/2002/07/owl#> .
           @prefix log: <http://www.w3.org/2000/10/swap/log#> .
           @prefix list: <http://www.w3.org/2000/10/swap/list#> .
           @prefix math: <http://www.w3.org/2000/10/swap/math#> .
           {{ {body} }} => {{ {head} }} ."
        );
        let (mut r, _) = load_n3_rules_from_str(&text).unwrap();
        let mut r = r.remove(0);
        r.name = name.to_string();
        r
      })
      .collect()
  }

  fn run(
    rs: &[Rule],
    schema: &Schema,
    classes: &SubsumptionIndex,
  ) -> Result<Strata, StratifyError> {
    stratify(rs, schema, classes, &SubsumptionIndex::new("p"))
  }

  fn strat(rs: &[Rule]) -> Vec<Vec<String>> {
    names(run(rs, &Schema::default(), &SubsumptionIndex::new("c")).unwrap())
  }

  fn names(s: Strata) -> Vec<Vec<String>> {
    s.strata
      .into_iter()
      .map(|st| st.into_iter().map(|r| r.name).collect())
      .collect()
  }

  const IDLE: (&str, &str, &str) = (
    "idle",
    "?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c . } .",
    "?c a :Idle .",
  );

  #[test]
  fn schema_envs_vocab_is_schema_key() {
    let (p, c, q) = (iri("p"), iri("C"), iri("q"));
    let schema = Schema {
      domains: vec![(p.clone(), c.clone())],
      ranges: vec![(p.clone(), c.clone())],
      inverses: vec![(p.clone(), q.clone())],
      symmetric: [p.clone()].into(),
      transitive: [p.clone()].into(),
      restrictions: OWL_RESTRICTION_PREDS.iter().map(|k| (*k, vec![(p.clone(), q.clone())])).collect(),
      typed: OWL_TYPED_CLASSES.iter().map(|k| (*k, [p.clone()].into())).collect(),
    };
    let mut pats: Vec<String> = [
      "?p rdfs:domain ?c .",
      "?p rdfs:range ?c .",
      "?p owl:inverseOf ?q .",
      "?p a owl:SymmetricProperty .",
      "?p a owl:TransitiveProperty .",
    ]
    .map(String::from)
    .into();
    pats.extend(OWL_RESTRICTION_PREDS.iter().map(|k| format!("?p <{k}> ?q .")));
    pats.extend(OWL_TYPED_CLASSES.iter().map(|k| format!("?p a <{k}> .")));
    for pat in &pats {
      let pat = pat.as_str();
      let r = rules(&[("r", pat, "?p :seen :yes .")]);
      // The dispatch branch is live: the schema variable is bound.
      let envs = schema_envs(&r[0], &schema);
      assert!(envs.iter().any(|e| e.get(&Variable::new("p")).is_some_and(|v| !v.is_empty())), "{pat}");
      // Its key is in the single T-box list.
      let Condition::Pattern(tp) = &r[0].conditions[0] else { panic!("{pat}") };
      let mut keys = Vec::new();
      pattern_keys(tp, &envs[0], &mut keys);
      assert!(!keys.is_empty() && keys.iter().all(is_schema_key), "{pat}: {keys:?}");
    }
    for k in [rdfs::SUB_CLASS_OF, rdfs::SUB_PROPERTY_OF] {
      assert!(is_schema_key(&Key::Prop(k.into_owned().into())));
    }
    assert!(!is_schema_key(&Key::Prop(NamedNode::new_unchecked(owl::SAME_AS).into())));
    assert!(!is_schema_key(&Key::Prop(iri("p"))));
  }

  #[test]
  fn affect_cuts_only_for_strict_reads_and_schema() {
    let (c, p) = (SubsumptionIndex::new("c"), SubsumptionIndex::new("p"));
    let s = run(&rules(&[IDLE]), &Schema::default(), &c).unwrap();
    let quad = |subj: &str, pred: NamedNode, obj: &str| {
      let Term::NamedNode(subj) = iri(subj) else { unreachable!() };
      Quad::new(subj, pred, iri(obj), GraphName::DefaultGraph)
    };
    let ex = |l: &str| NamedNode::new(format!("{EX}{l}")).unwrap();
    let sub = rdfs::SUB_CLASS_OF.into_owned();
    // A rental can retract `Idle` (strict read: cut); a new customer only adds
    // heads (positive read: start); schema facts can change the strata themselves.
    let at1 = Affect { start: Some(1), cut: Some(1), full: false };
    assert_eq!(s.affect(&quad("r9", ex("customer"), "bob"), &c, &p), at1);
    assert_eq!(s.affect(&quad("dave", rdf::TYPE.into_owned(), "Customer"), &c, &p), Affect { cut: None, ..at1 });
    assert!(s.affect(&quad("Student", sub, "Customer"), &c, &p).full);
    assert_eq!(s.affect(&quad("x", ex("other"), "y"), &c, &p), Affect::default());
  }

  #[test]
  fn idle_rule_in_stratum_1() {
    let rs = rules(&[("rent", "?r :of ?c .", "?r :customer ?c ."), IDLE]);
    assert_eq!(strat(&rs), vec![vec!["rent"], vec!["idle"]]);
  }

  #[test]
  fn negative_cycle() {
    let rs = rules(&[
      IDLE,
      ("back", "?c a :Idle . ?c :had ?r .", "?r :customer ?c ."),
      ("other", "?x :q ?y .", "?x :z ?y ."),
    ]);
    let err = run(&rs, &Schema::default(), &SubsumptionIndex::new("c")).unwrap_err();
    assert_eq!(
      err,
      StratifyError::NegativeCycle(vec!["back".into(), "idle".into()])
    );
  }

  #[test]
  fn self_negation_is_a_cycle() {
    let rs = rules(&[(
      "p",
      "?x a :A . ?_scope log:notIncludes { ?x a :B . } .",
      "?x a :B .",
    )]);
    let err = run(&rs, &Schema::default(), &SubsumptionIndex::new("c")).unwrap_err();
    assert_eq!(err, StratifyError::NegativeCycle(vec!["p".into()]));
  }

  #[test]
  fn two_chained_negations() {
    let rs = rules(&[
      ("base", "?x :p ?y .", "?x a :A ."),
      (
        "neg1",
        "?x :p ?y . ?_scope log:notIncludes { ?x a :A . } .",
        "?x a :B .",
      ),
      (
        "neg2",
        "?x :p ?y . ?_scope log:notIncludes { ?x a :B . } .",
        "?x a :C .",
      ),
    ]);
    assert_eq!(strat(&rs), vec![vec!["base"], vec!["neg1"], vec!["neg2"]]);
  }

  #[test]
  fn monotonic_rule_reading_stratum_1_head_lands_in_stratum_1() {
    let rs = rules(&[IDLE, ("follow", "?c a :Idle .", "?c a :Dormant .")]);
    assert_eq!(strat(&rs), vec![vec![], vec!["idle", "follow"]]);
  }

  #[test]
  fn count_and_forall_reads_are_strict() {
    let rs = rules(&[
      ("rent", "?r :of ?c .", "?r :customer ?c ."),
      (
        "count",
        "?c a :Customer . ( ?r { ?r :customer ?c . } ?l ) log:collectAllIn ?_s . \
         ?l list:length ?n . ?n math:notLessThan 2 .",
        "?c a :Flag .",
      ),
      (
        "all",
        "?c a :Flag . ( { ?c :x ?y } { ?y a :Flag } ) log:forAllIn ?_s .",
        "?c a :Top .",
      ),
    ]);
    assert_eq!(strat(&rs), vec![vec!["rent"], vec!["count"], vec!["all"]]);
  }

  #[test]
  fn subclass_edge_through_hierarchy() {
    let rs = rules(&[
      (
        "neg0",
        "?x :p ?y . ?_scope log:notIncludes { ?x :q ?y . } .",
        "?x a :Student .",
      ),
      (
        "neg1",
        "?x :p ?y . ?_scope log:notIncludes { ?x a :Customer . } .",
        "?x a :Z .",
      ),
    ]);
    let mut classes = SubsumptionIndex::new("c");
    classes.rebuild();
    let s = names(run(&rs, &Schema::default(), &classes).unwrap());
    assert_eq!(
      s,
      vec![vec![], vec!["neg0", "neg1"]],
      "no Student ⊑ Customer: no edge"
    );
    classes.add_direct(iri("Student").as_ref(), iri("Customer").as_ref());
    classes.rebuild();
    let s = names(run(&rs, &Schema::default(), &classes).unwrap());
    assert_eq!(s, vec![vec![], vec!["neg0"], vec!["neg1"]]);
  }

  #[test]
  fn rdfs2_instantiated_keeps_unrelated_count_out_of_cycle() {
    let mut rs = crate::rdfs_rules();
    rs.extend(rules(&[(
      "count",
      "?c a :Customer . ( ?r { ?r :customer ?c . } ?l ) log:collectAllIn ?_s . \
       ?l list:length ?n . ?n math:notLessThan 2 .",
      "?c a :Flag .",
    )]));
    let schema = Schema::from_quads([Quad::new(
      NamedNode::new(format!("{EX}owns")).unwrap(),
      rdfs::DOMAIN,
      iri("Owner"),
      GraphName::DefaultGraph,
    )]);
    assert_eq!(schema.domains.len(), 1);
    let s = names(run(&rs, &schema, &SubsumptionIndex::new("c")).unwrap());
    assert_eq!(s[0], vec!["rdfs2-domain", "rdfs3-range"]);
    assert_eq!(s[1], vec!["count"]);

    // Declaring a domain the count reads strictly closes the cycle.
    let schema = Schema {
      domains: vec![(iri("owns"), iri("Owner"))],
      ranges: vec![(iri("rents"), iri("Rental"))],
      ..Schema::default()
    };
    let rs2 = rules(&[
      ("rents", "?c a :Flag .", "?c :rents ?c ."),
      (
        "neg",
        "?x a :C . ?_scope log:notIncludes { ?x a :Rental . } .",
        "?x a :Flag .",
      ),
    ]);
    let mut all = crate::rdfs_rules();
    all.extend(rs2);
    assert!(matches!(
      run(&all, &schema, &SubsumptionIndex::new("c")),
      Err(StratifyError::NegativeCycle(_))
    ));
  }

  /// A count reading a class another
  /// count infers. `rdfs2` must pair each domain with its own property:
  /// `pet_count` (written by `busy_owner`) only types `Owner`, not `Dog`.
  #[test]
  fn aggregates_fixture_domains_are_correlated() {
    let count = |body: &str, cmp: &str| {
      format!(
        "( ?z {{ {body} }} ?l ) log:collectAllIn ?_s . ?l list:length ?n . ?n {cmp} ."
      )
    };
    let uvd = count("?dog :vaccinations ?z .", "math:lessThan 1");
    let busy = count("?z :owner ?owner .", "math:greaterThan 5");
    let negl = count("?z :owner ?owner . ?z a :UnderVaccinatedDog .", "math:notLessThan 1");
    let mut rs = crate::rdfs_rules();
    rs.extend(rules(&[
      ("n3_rule_1", &format!("?dog a :Dog . {uvd}"), "?dog a :UnderVaccinatedDog ."),
      ("n3_rule_2", &format!("?owner a :Owner . {busy}"), "?owner a :BusyOwner . ?owner :pet_count ?n ."),
      ("n3_rule_3", &format!("?owner a :Owner . {negl}"), "?owner a :NeglectfulOwner ."),
    ]));
    let xsd_int: Term = NamedNode::new("http://www.w3.org/2001/XMLSchema#integer").unwrap().into();
    let schema = Schema {
      domains: vec![
        (iri("pet_count"), iri("Owner")),
        (iri("owner"), iri("Pet")),
        (iri("vaccinations"), iri("Dog")),
      ],
      ranges: vec![
        (iri("pet_count"), xsd_int),
        (iri("owner"), iri("Owner")),
        (iri("vaccinations"), iri("Vaccination")),
      ],
      ..Schema::default()
    };
    let mut classes = SubsumptionIndex::new("c");
    for (sub, sup) in [
      ("BusyOwner", "Owner"),
      ("NeglectfulOwner", "Owner"),
      ("Dog", "Pet"),
      ("UnderVaccinatedDog", "Dog"),
    ] {
      classes.add_direct(iri(sub).as_ref(), iri(sup).as_ref());
    }
    classes.rebuild();
    let s = names(run(&rs, &schema, &classes).unwrap());
    let at = |n: &str| s.iter().position(|st| st.iter().any(|r| r == n)).unwrap();
    assert!(at("n3_rule_1") < at("n3_rule_3"), "{s:?}");

    // A real cycle through the same schema is still rejected: `pet_count`
    // now types `UnderVaccinatedDog`, which `n3_rule_3` counts.
    let mut bad = schema.clone();
    bad.domains[0] = (iri("pet_count"), iri("UnderVaccinatedDog"));
    let err = run(&rs, &bad, &classes).unwrap_err();
    assert!(matches!(err, StratifyError::NegativeCycle(ref r) if r.contains(&"n3_rule_3".to_string())), "{err:?}");
  }

  #[test]
  fn schema_head_in_upper_stratum() {
    let rs = rules(&[
      ("w", "?x :q ?y .", "?x :p ?y ."),
      (
        "bad",
        "?x a :A . ?_scope log:notIncludes { ?x :p ?y . } .",
        "?x rdfs:subClassOf :B .",
      ),
    ]);
    let err = run(&rs, &Schema::default(), &SubsumptionIndex::new("c")).unwrap_err();
    assert!(matches!(err, StratifyError::SchemaHead { ref rule, .. } if rule == "bad"));
    assert!(err.to_string().contains("subClassOf"));
  }

  #[test]
  fn equivalent_class_head_after_negation_is_schema_head() {
    let rs = rules(&[
      ("w", "?x :q ?y .", "?x :p ?y ."),
      ("bad", "?x a :A . ?_scope log:notIncludes { ?x :p ?y . } .", "?x owl:equivalentClass :B ."),
    ]);
    match run(&rs, &Schema::default(), &SubsumptionIndex::new("c")) {
      Err(StratifyError::SchemaHead { rule, predicate }) => {
        assert_eq!(rule, "bad");
        assert_eq!(predicate, owl::EQUIVALENT_CLASS);
      }
      other => panic!("{other:?}"),
    }
  }

  /// `?w a :Animal`, not `:Wolf`: rdfs2's head `?w a :Wolf` must not be an
  /// echo of agg's premise, or the agg → rdfs2 edge is dropped.
  const AGG_LOWEST: &str =
    "?w a :Animal . ( ?e { ?f :collar ?w . ?f :elev ?e . } ?l ) log:collectAllIn ?_s . ?l math:min ?m .";
  const KEY_WOLF: &str =
    "?a a :Wolf . ?a :tag ?k . ?b a :Wolf . ?b :tag ?k . ?a log:notEqualTo ?b .";

  #[test]
  fn monotonic_same_as_head_may_sit_in_upper_stratum() {
    let mut rs = crate::rdfs_rules();
    rs.extend(rules(&[
      ("agg", AGG_LOWEST, "?w :lowest ?m ."),
      ("key", KEY_WOLF, "?a owl:sameAs ?b ."),
    ]));
    let schema = Schema { domains: vec![(iri("lowest"), iri("Wolf"))], ..Schema::default() };
    let s = names(run(&rs, &schema, &SubsumptionIndex::new("c")).expect("monotonic sameAs head accepted"));
    let at = |n: &str| s.iter().position(|st| st.iter().any(|r| r == n)).unwrap();
    // The chain of the task: agg (1) → rdfs2 instance for `lowest` → key.
    assert_eq!(at("key"), 1, "{s:?}");
    assert_eq!(at("rdfs2-domain"), 1, "{s:?}");
  }

  #[test]
  fn quantified_same_as_head_in_upper_stratum() {
    let rs = rules(&[
      ("w", "?x :q ?y .", "?x :p ?y ."),
      ("bad", "?x a :A . ?_scope log:notIncludes { ?x :p ?y . } .", "?x owl:sameAs :B ."),
    ]);
    let err = run(&rs, &Schema::default(), &SubsumptionIndex::new("c")).unwrap_err();
    assert!(matches!(err, StratifyError::SchemaHead { ref rule, .. } if rule == "bad"), "{err:?}");
  }

  fn path_cond(s: &str, pred: &str, o: &str) -> Condition {
    use crate::rules::path::PropertyPath;
    let p = NamedNode::new(format!("{EX}{pred}")).unwrap();
    Condition::from_path(
      PatternTerm::Variable(Variable::new(s)),
      PropertyPath::OneOrMore(Box::new(PropertyPath::Iri(p))),
      PatternTerm::Variable(Variable::new(o)),
    )
  }

  fn pat(s: &str, pred: &str, o: &str) -> TriplePattern {
    TriplePattern::new(
      PatternTerm::Variable(Variable::new(s)),
      PatternTerm::Concrete(iri(pred)),
      PatternTerm::Variable(Variable::new(o)),
    )
  }

  #[test]
  fn recursive_path_rule_is_not_a_negative_cycle() {
    use crate::RuleBuilder;
    let fwd = RuleBuilder::named("fwd").when(path_cond("x", "p", "y")).then(pat("x", "q", "y"));
    let back = RuleBuilder::named("back").when(pat("x", "q", "y")).then(pat("x", "p", "y"));
    let rs = vec![fwd.build().unwrap(), back.build().unwrap()];
    // One SCC, lifted out of the Rete stratum by the path rule.
    let mut got = strat(&rs);
    got[1].sort();
    assert_eq!(got, vec![Vec::<String>::new(), vec!["back".into(), "fwd".into()]]);
  }

  #[test]
  fn path_inside_not_includes_is_strict() {
    use crate::RuleBuilder;
    let fwd = RuleBuilder::named("fwd").when(path_cond("x", "p", "y")).then(pat("x", "q", "y"));
    let neg = RuleBuilder::named("neg")
      .when(pat("x", "kind", "k"))
      .when(Condition::NotIncludes { formula: vec![path_cond("x", "q", "z")] })
      .then(pat("x", "lonely", "k"));
    let rs = vec![fwd.build().unwrap(), neg.build().unwrap()];
    assert_eq!(strat(&rs), vec![vec![], vec!["fwd"], vec!["neg"]]);
  }

  const COUNTING: (&str, &str, &str) = (
    "counting",
    "?c a :Ca . ?c :propOne ?b . ( ?o { ?o a :Ca . ?o :propOne ?b } ?l ) log:collectAllIn ?_s . ?l list:length ?n .",
    "?c :countOne ?n .",
  );
  const SUBPROP: (&str, &str, &str) = ("subprop", "?x :uniq ?y .", "?x :link ?y .");
  const LINK_COUNTING: (&str, &str, &str) = (
    "link_counting",
    "?x :link ?y . ( ?z { ?x :link ?z } ?l ) log:collectAllIn ?_s . ?l list:length ?n . ?n math:equalTo 1 .",
    "?x :uniq ?y .",
  );

  fn with_rdfs(extra: &[(&str, &str, &str)]) -> Vec<Rule> {
    let mut rs = crate::rdfs_rules();
    rs.extend(rules(extra));
    rs
  }

  /// The single premise of `{ body } => { body }`.
  fn tp(body: &str) -> TriplePattern {
    let r = rules(&[("x", body, body)]).remove(0);
    premises(&r.conditions).next().unwrap().clone()
  }

  fn sch(domains: Vec<(Term, Term)>, ranges: Vec<(Term, Term)>) -> Schema {
    Schema { domains, ranges, ..Schema::default() }
  }

  fn ci() -> SubsumptionIndex {
    SubsumptionIndex::new("c")
  }

  const MOTHER: (&str, &str, &str) = ("mother", "?x a :Person .", "?x :mother _:m . _:m a :Person .");
  const ADDRESS: (&str, &str, &str) = ("address", "?p a :Person .", "?p :address _:a . _:a a :Address .");

  fn wa(rs: &[Rule], schema: &Schema, classes: &SubsumptionIndex) -> Result<(), StratifyError> {
    check_jointly_acyclic(rs, schema, classes, &SubsumptionIndex::new("p"))
  }

  #[test]
  fn jointly_acyclic_rejects_mother_cycle() {
    let e = wa(&rules(&[MOTHER]), &Schema::default(), &ci()).unwrap_err();
    let StratifyError::NonTerminatingExistential { rules: names, cycle } = &e else { panic!("{e:?}") };
    assert_eq!(names, &vec!["mother".to_string()]);
    assert!(cycle.iter().any(|c| c == "(rdf:type, Person)"), "{cycle:?}");
    let s = e.to_string();
    assert!(s.contains("mother") && s.contains(" => "), "{s}");
    // `stratify` runs the same check.
    assert!(matches!(run(&rules(&[MOTHER]), &Schema::default(), &ci()), Err(StratifyError::NonTerminatingExistential { .. })));
  }

  #[test]
  fn jointly_acyclic_accepts_address() {
    wa(&rules(&[ADDRESS]), &Schema::default(), &ci()).unwrap();
  }

  #[test]
  fn jointly_acyclic_ignores_transitive() {
    let t = ("trans", "?a :p ?b . ?b :p ?c .", "?a :p ?c .");
    wa(&rules(&[t]), &Schema::default(), &ci()).unwrap();
    // Gate open (an existential rule is present): the transitive cycle is still fine.
    wa(&rules(&[t, ADDRESS]), &Schema::default(), &ci()).unwrap();
  }

  #[test]
  fn jointly_acyclic_subclass_closes_cycle() {
    let rs = rules(&[("m", "?x a :Person .", "?x :mother _:m . _:m a :Woman .")]);
    wa(&rs, &Schema::default(), &ci()).unwrap();
    let mut c = ci();
    c.add_direct(iri("Woman").as_ref(), iri("Person").as_ref());
    c.rebuild();
    assert!(matches!(wa(&rs, &Schema::default(), &c), Err(StratifyError::NonTerminatingExistential { .. })));
  }

  #[test]
  fn jointly_acyclic_range_closes_cycle() {
    let rs = with_rdfs(&[("m", "?x a :Person .", "?x :mother _:m .")]);
    wa(&rs, &Schema::default(), &ci()).unwrap();
    let schema = sch(vec![], vec![(iri("mother"), iri("Person"))]);
    let e = wa(&rs, &schema, &ci()).unwrap_err();
    let StratifyError::NonTerminatingExistential { rules: names, cycle } = &e else { panic!("{e:?}") };
    assert!(names.contains(&"m".to_string()) && names.iter().any(|r| r.starts_with("rdfs")), "{names:?}");
    assert!(cycle.iter().any(|c| c == "(mother, object)"), "{cycle:?}");
  }

  #[test]
  fn jointly_acyclic_builtins_unaffected() {
    let mut rs = crate::builtin_rules(true, true, |_| true);
    rs.extend(rules(&[ADDRESS]));
    let knows = iri("knows");
    let schema = Schema {
      domains: vec![(iri("owns"), iri("Owner"))],
      ranges: vec![(iri("owns"), iri("Pet"))],
      symmetric: [knows.clone()].into(),
      transitive: [knows].into(),
      ..Schema::default()
    };
    wa(&rs, &schema, &ci()).unwrap();
  }

  #[test]
  fn jointly_acyclic_edge_rules_all_named() {
    let rs = rules(&[MOTHER, ("mother2", MOTHER.1, MOTHER.2)]);
    let Err(StratifyError::NonTerminatingExistential { rules: names, .. }) = wa(&rs, &Schema::default(), &ci()) else {
      panic!()
    };
    assert_eq!(names, vec!["mother".to_string(), "mother2".to_string()]);
  }

  /// Documented over-approximation: an unbound variable predicate is
  /// `Key::Any` (every position), so this terminating set is rejected.
  #[test]
  fn jointly_acyclic_any_predicate_is_conservative() {
    let generic = ("gen", "?x ?p ?y .", "?y ?p ?x .");
    let mother = ("mother", "?x a :Person .", "?x :mother _:m .");
    assert!(matches!(
      wa(&rules(&[generic, mother]), &Schema::default(), &ci()),
      Err(StratifyError::NonTerminatingExistential { .. })
    ));
    wa(&rules(&[generic]), &Schema::default(), &ci()).unwrap();
    wa(&rules(&[mother]), &Schema::default(), &ci()).unwrap();
  }

  /// Dolfin's emission of `?trans depuis [ is etat of ?etape ]` in `match:`
  /// (temp var `?_vN`); the head `[ … ]` is a `_:` blank node.
  const TRANSITION: (&str, &str, &str) = (
    "executer_transition",
    "?etape :evenementRecu ?evt . ?etape :machine ?machine . ?trans a :Transition . \
     ?trans :depuis ?_v1 . ?etape :etat ?_v1 . ?trans :surEvenement ?evt . ?trans :vers ?nouvelEtat .",
    "?etape :etapeSuivante _:n . _:n a :Etape . _:n :etat ?nouvelEtat . _:n :machine ?machine .",
  );

  /// Weak acyclicity rejected this: `?etape` at (etat, subject) ⇒ `_:n` at
  /// (etat, subject). `_:n` never gets `evenementRecu`, so it never binds `?etape`.
  #[test]
  fn jointly_acyclic_accepts_transition() {
    let rs = rules(&[TRANSITION]);
    wa(&rs, &Schema::default(), &ci()).unwrap();
    run(&rs, &Schema::default(), &ci()).unwrap();
  }

  #[test]
  fn jointly_acyclic_rejects_transition_with_recevoir() {
    let recevoir = ("recevoir", "?e a :Etape . ?e :machine ?m . ?m :evenementSuivant ?evt .", "?e :evenementRecu ?evt .");
    let e = wa(&rules(&[TRANSITION, recevoir]), &Schema::default(), &ci()).unwrap_err();
    let StratifyError::NonTerminatingExistential { rules: names, cycle } = &e else { panic!("{e:?}") };
    assert_eq!(names, &vec!["executer_transition".to_string(), "recevoir".to_string()]);
    assert!(cycle.iter().any(|c| c == "(evenementRecu, subject)"), "{cycle:?}");
    assert_eq!(cycle_text(cycle), "(machine, subject) => (evenementRecu, subject) -> (machine, subject)");
  }

  /// The null lands only at (p, object). `^:p` reads it there: ONE group over
  /// both sides, not "all sides" (which would wrongly accept). `:q*` is
  /// nullable, so it matches whatever its positions.
  #[test]
  fn jointly_acyclic_path_occurrences_are_sound() {
    let inv = ("inv", "?x ^:p ?y .", "?x :p _:n .");
    assert!(matches!(wa(&rules(&[inv]), &Schema::default(), &ci()), Err(StratifyError::NonTerminatingExistential { .. })));
    let star = ("star", "?w :p ?x . ?x :q* ?y .", "?y :p _:n .");
    assert!(matches!(wa(&rules(&[star]), &Schema::default(), &ci()), Err(StratifyError::NonTerminatingExistential { .. })));
  }

  #[test]
  fn cycle_text_closes_loop() {
    let s = |v: &[&str]| cycle_text(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(s(&["p"]), "p => p");
    assert_eq!(s(&["a", "b", "c"]), "a => b -> c -> a");
  }

  /// Ex. 1: rdfs2 (countOne → Ca) only re-derives `?c a :Ca`, already a
  /// premise of `counting`: the counting → rdfs2 edge is dropped.
  #[test]
  fn count_echo_through_domain_is_not_a_cycle() {
    let rs = with_rdfs(&[COUNTING]);
    let schema = sch(vec![(iri("countOne"), iri("Ca"))], vec![]);
    let s = names(run(&rs, &schema, &ci()).expect("echo edge dropped"));
    assert_eq!(s[1], vec!["counting"], "{s:?}");
  }

  /// Ex. 2: subprop re-derives `?x :link ?y`, a premise of link_counting.
  #[test]
  fn count_echo_subprop_is_not_a_cycle() {
    run(&rules(&[SUBPROP, LINK_COUNTING]), &Schema::default(), &ci()).expect("echo edge dropped");
  }

  #[test]
  fn unguarded_writer_on_the_cycle_still_refused() {
    let rs = rules(&[SUBPROP, LINK_COUNTING, ("r2", "?x :uniq ?y .", "?y :link ?x .")]);
    match run(&rs, &Schema::default(), &ci()) {
      Err(StratifyError::NegativeCycle(m)) => {
        assert!(m.contains(&"link_counting".to_string()) && m.contains(&"r2".to_string()), "{m:?}")
      }
      other => panic!("{:?}", other.map(|_| ())),
    }
  }

  /// `peer`'s range is Cb, so tagging's `?d a :Ca` (via rdfs2) is no echo.
  #[test]
  fn domain_echo_via_peer_still_refused() {
    let rs = with_rdfs(&[COUNTING, ("tagging", "?c :countOne ?n . ?c :peer ?d .", "?d :countOne ?n .")]);
    let schema = sch(vec![(iri("countOne"), iri("Ca"))], vec![(iri("peer"), iri("Cb"))]);
    assert!(matches!(run(&rs, &schema, &ci()), Err(StratifyError::NegativeCycle(_))));
  }

  /// L2: the writer matches `?c :p ?n`, `p` has domain Ca, and the returning
  /// fact is `?c a :Ca`.
  #[test]
  fn l2_domain_premise_drops_edge() {
    let (w, prem) = (tp("?c :countOne ?n ."), [tp("?c :p ?n .")]);
    let (b, h) = (tp("?s :countOne ?o ."), [tp("?s a :Ca .")]);
    let yes = sch(vec![(iri("p"), iri("Ca"))], vec![]);
    assert!(head_already_premise(&w, &prem, &b, &h, &yes, &ci(), &ci()));
    assert!(!head_already_premise(&w, &prem, &b, &h, &Schema::default(), &ci(), &ci()));
    // End to end: counting without `?c a :Ca`, typed through propOne's domain.
    let counting = (
      "counting",
      "?c :propOne ?b . ( ?o { ?o a :Ca . ?o :propOne ?b } ?l ) log:collectAllIn ?_s . ?l list:length ?n .",
      "?c :countOne ?n .",
    );
    let schema = sch(vec![(iri("propOne"), iri("Ca")), (iri("countOne"), iri("Ca"))], vec![]);
    run(&with_rdfs(&[counting]), &schema, &ci()).expect("L2 echo");
    // Without the rdfs2 rule, its domains do not count (and nothing types Ca).
    let only_range: Vec<Rule> = with_rdfs(&[counting]).into_iter().filter(|r| r.name != "rdfs2-domain").collect();
    run(&only_range, &schema, &ci()).expect("no domain writer, no cycle");
  }

  #[test]
  fn range_and_hierarchy_closure() {
    let w = tp("?c :countOne ?n .");
    let (b, h) = (tp("?s :countOne ?o ."), [tp("?s a :Ca .")]);
    let none = Schema::default();
    let rng = sch(vec![], vec![(iri("q"), iri("Ca"))]);
    assert!(head_already_premise(&w, &[tp("?x :q ?c .")], &b, &h, &rng, &ci(), &ci()));
    assert!(!head_already_premise(&w, &[tp("?c :q ?x .")], &b, &h, &rng, &ci(), &ci()));
    let mut classes = ci();
    classes.add_direct(iri("Sub").as_ref(), iri("Ca").as_ref());
    classes.rebuild();
    assert!(head_already_premise(&w, &[tp("?c a :Sub .")], &b, &h, &none, &classes, &ci()));
    assert!(!head_already_premise(&w, &[tp("?c a :Sub .")], &b, &h, &none, &ci(), &ci()));
    let mut props = ci();
    props.add_direct(iri("sp").as_ref(), iri("link").as_ref());
    props.rebuild();
    let hl = [tp("?s :link ?o .")];
    assert!(head_already_premise(&w, &[tp("?c :sp ?n .")], &b, &hl, &none, &ci(), &props));
    assert!(!head_already_premise(&w, &[tp("?n :sp ?c .")], &b, &hl, &none, &ci(), &props));
  }

  /// A read inside the count can lose support: never dropped. Here i's
  /// head `?x :p ?z` changes j's count, whose head `?x :uniq :yes` is in P_i.
  #[test]
  fn strict_pair_never_dropped() {
    let rs = rules(&[
      ("i", "?x :uniq :yes . ?x :q ?z .", "?x :p ?z ."),
      (
        "j",
        "?x a :C . ( ?z { ?x :p ?z } ?l ) log:collectAllIn ?_s . ?l list:length ?n . ?n math:equalTo 1 .",
        "?x :uniq :yes .",
      ),
    ]);
    assert!(matches!(run(&rs, &Schema::default(), &ci()), Err(StratifyError::NegativeCycle(_))));
  }

  #[test]
  fn fresh_variable_head_keeps_edge() {
    let w = tp("?c :countOne ?n .");
    let prem = [tp("?c :countOne ?n .")];
    let fresh = [tp("?s :countOne ?fresh .")];
    assert!(!head_already_premise(&w, &prem, &tp("?s :countOne ?o ."), &fresh, &Schema::default(), &ci(), &ci()));
  }

  #[test]
  fn variable_predicate_is_conservative() {
    let w = tp("?c ?pp ?n .");
    let b = tp("?s :countOne ?o .");
    assert!(!head_already_premise(&w, &[w.clone()], &b, &[b.clone()], &Schema::default(), &ci(), &ci()));
  }
}
