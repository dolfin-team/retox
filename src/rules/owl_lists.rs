//! OWL 2 RL rules over rdf:List axioms (W3C OWL 2 Profiles §4.3: prp-spo2,
//! prp-key, prp-adp, cls-int1/2, cls-uni, cls-oo, cax-adc, scm-int, scm-uni,
//! eq-diff2/3), as one ordinary rule per axiom with the list unrolled: no
//! generic "every member" rule, no length bound.
//!
//! [`OwlListState::generate`] reads the stated quads; `ReasoningDataset`
//! regenerates at the start of every chaining run and swaps the previous set
//! out (see `regenerate_list_rules`).
//!
//! Names: `<w3c-id>:<axiom subject>` (`prp-spo2:<http://e/P>`), `#i` per
//! member (1-based), `#i-j` per pair, `@k` for the k-th list of the same id
//! and subject. Builtin names never hold `:`, so they cannot collide.

use std::collections::{HashMap, HashSet};
use std::fmt;

use oxrdf::vocab::{rdf, rdfs};
use oxrdf::{NamedOrBlankNode, Quad, Term};

use super::builtins::{
  CAX_ADC, CLS_INT1, CLS_INT2, CLS_OO, CLS_UNI, EQ_DIFF2, EQ_DIFF3, OWL_LIST_RULES, PRP_ADP, PRP_KEY, PRP_SPO2,
  SCM_INT, SCM_UNI, distinct, pt, report_row, report_rule, var,
};
use crate::model::vocab::owl;
use crate::{Condition, PatternTerm, Rule, RuleBuilder, TriplePattern};

/// Predicates of the list axioms. Read by discovery and by
/// [`OwlListState::touches`], so both see the same vocabulary.
pub(crate) const AXIOM_PREDICATES: [&str; 7] = [
  owl::PROPERTY_CHAIN_AXIOM,
  owl::INTERSECTION_OF,
  owl::UNION_OF,
  owl::ONE_OF,
  owl::HAS_KEY,
  owl::MEMBERS,
  owl::DISTINCT_MEMBERS,
];

/// Types of the `owl:members` axiom subjects, each selecting its rule.
pub(crate) const ALL_TYPES: [(&str, &str); 3] =
  [(owl::ALL_DIFFERENT, EQ_DIFF2), (owl::ALL_DISJOINT_CLASSES, CAX_ADC), (owl::ALL_DISJOINT_PROPERTIES, PRP_ADP)];

/// Why a list axiom generated no rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListFault {
  /// The walk stopped at this node: no `rdf:first` / `rdf:rest`, or a
  /// literal where a list node was expected.
  NoNil(Term),
  /// This node has two `rdf:first` or two `rdf:rest`.
  Branching(Term),
  /// This node was reached twice.
  Cycle(Term),
  /// An empty list where the rule needs members.
  Empty,
  /// A member the rule cannot use (a literal class, a blank chain link
  /// that is not `[ owl:inverseOf p ]`, ...).
  BadMember(Term),
  /// The engine refused the generated rule.
  Refused(String),
}

impl fmt::Display for ListFault {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::NoNil(t) => write!(f, "no rdf:nil, the list stops at {t}"),
      Self::Branching(t) => write!(f, "{t} has two rdf:first or two rdf:rest"),
      Self::Cycle(t) => write!(f, "cycle through {t}"),
      Self::Empty => write!(f, "empty list"),
      Self::BadMember(t) => write!(f, "unusable member {t}"),
      Self::Refused(e) => write!(f, "generated rule refused: {e}"),
    }
  }
}

/// A list axiom that generated no rule for `rule` (a W3C id).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListAxiomError {
  pub rule: &'static str,
  pub subject: NamedOrBlankNode,
  pub list: Term,
  pub fault: ListFault,
}

impl fmt::Display for ListAxiomError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "malformed list in {} axiom on {}: {}", self.rule, self.subject, self.fault)
  }
}

/// One generation: the rules, the faulty axioms, and every list node walked
/// (an `rdf:first` / `rdf:rest` on one of them changes the output).
#[derive(Debug, Default)]
pub struct OwlListRules {
  pub rules: Vec<Rule>,
  pub errors: Vec<ListAxiomError>,
  pub list_nodes: HashSet<Term>,
}

/// The generated rules of one dataset: which ids are on, what the last
/// generation loaded (to swap it out) and its diagnostics.
#[derive(Debug, Default, Clone)]
pub struct OwlListState {
  enabled: HashSet<&'static str>,
  /// `Debug` of the loaded rules: an unchanged generation is not reloaded.
  loaded: String,
  names: Vec<String>,
  nodes: HashSet<Term>,
  errors: Vec<ListAxiomError>,
}

impl OwlListState {
  /// The ids of [`OWL_LIST_RULES`] that `keep` accepts.
  pub fn new(keep: &dyn Fn(&str) -> bool) -> Self {
    Self { enabled: OWL_LIST_RULES.into_iter().filter(|id| keep(id)).collect(), ..Self::default() }
  }

  /// The rules of the list axioms in `stated`. Pure; never fails: a faulty
  /// axiom gets one [`ListAxiomError`] per id it feeds and no rule.
  pub fn generate<'a>(&self, stated: impl Iterator<Item = &'a Quad> + Clone) -> OwlListRules {
    Generator::new(&self.enabled, stated).run()
  }

  /// Store `out` as the loaded generation. Returns `(names to unload, rules
  /// to load)`, or `None` when the rules equal the loaded ones (nothing to swap).
  pub fn replace(&mut self, out: OwlListRules) -> Option<(Vec<String>, Vec<Rule>)> {
    self.nodes = out.list_nodes;
    let loaded = format!("{:?}", out.rules);
    if loaded == self.loaded {
      // Refusals came from the engine, not from the input: keep them.
      let refused = self.errors.drain(..).filter(|e| matches!(e.fault, ListFault::Refused(_)));
      self.errors = out.errors.into_iter().chain(refused.collect::<Vec<_>>()).collect();
      return None;
    }
    self.loaded = loaded;
    self.errors = out.errors;
    let old = std::mem::replace(&mut self.names, out.rules.iter().map(|r| r.name.clone()).collect());
    Some((old, out.rules))
  }

  /// Record that the engine refused generated `rule`.
  pub fn refuse(&mut self, rule: &Rule, why: String) {
    self.names.retain(|n| *n != rule.name);
    // Every generated body starts with the axiom triple `S pred L`.
    let Some(Condition::Pattern(p)) = rule.conditions.first() else { return };
    let (PatternTerm::Concrete(s), PatternTerm::Concrete(l)) = (&p.subject, &p.object) else { return };
    let subject = match s {
      Term::NamedNode(n) => n.clone().into(),
      Term::BlankNode(b) => b.clone().into(),
      _ => return,
    };
    let id = rule.name.split(':').next().unwrap_or_default();
    let Some(id) = OWL_LIST_RULES.into_iter().find(|x| *x == id) else { return };
    self.errors.push(ListAxiomError { rule: id, subject, list: l.clone(), fault: ListFault::Refused(why) });
  }

  /// Whether adding `q` can change the generated rules: an axiom predicate,
  /// an `owl:All*` type, or a cell of a list walked last time.
  pub fn touches(&self, q: &Quad) -> bool {
    let p = q.predicate.as_str();
    AXIOM_PREDICATES.contains(&p)
      || (q.predicate == rdf::TYPE
        && ALL_TYPES.iter().any(|(t, _)| matches!(&q.object, Term::NamedNode(n) if n.as_str() == *t)))
      || ((q.predicate == rdf::FIRST || q.predicate == rdf::REST)
        && self.nodes.contains(&Term::from(q.subject.clone())))
  }

  /// The faulty axioms of the last generation (and rules the engine refused).
  pub fn errors(&self) -> &[ListAxiomError] {
    &self.errors
  }

  /// Names of the generated rules currently loaded.
  pub fn names(&self) -> &[String] {
    &self.names
  }
}

/// One generation run over the stated quads.
struct Generator<'s> {
  enabled: &'s HashSet<&'static str>,
  /// List cells: `node -> (firsts, rests)`, deduplicated.
  cells: HashMap<Term, (Vec<Term>, Vec<Term>)>,
  /// `m owl:inverseOf q` for prp-spo2's blank chain links.
  inverse_of: HashMap<Term, Term>,
  /// `(predicate, subject, list head)` of every axiom, sorted.
  axioms: Vec<(&'static str, NamedOrBlankNode, Term)>,
  types: HashMap<NamedOrBlankNode, Vec<&'static str>>,
  out: OwlListRules,
  /// Lists seen per `(id, subject)`, for the `@k` suffix.
  seen: HashMap<(&'static str, String), usize>,
}

fn push_unique(v: &mut Vec<Term>, t: &Term) {
  if !v.contains(t) {
    v.push(t.clone());
  }
}

fn c(t: &Term) -> PatternTerm {
  PatternTerm::Concrete(t.clone())
}

fn tp(s: PatternTerm, p: PatternTerm, o: PatternTerm) -> TriplePattern {
  TriplePattern::new(s, p, o)
}

/// `?x rdf:type t`.
fn typed(x: &str, t: &Term) -> TriplePattern {
  tp(var(x), pt(rdf::TYPE), c(t))
}

impl<'s> Generator<'s> {
  fn new<'a>(enabled: &'s HashSet<&'static str>, stated: impl Iterator<Item = &'a Quad> + Clone) -> Self {
    let mut g = Self {
      enabled,
      cells: HashMap::new(),
      inverse_of: HashMap::new(),
      axioms: Vec::new(),
      types: HashMap::new(),
      out: OwlListRules::default(),
      seen: HashMap::new(),
    };
    for q in stated {
      let s = Term::from(q.subject.clone());
      if q.predicate == rdf::FIRST {
        push_unique(&mut g.cells.entry(s).or_default().0, &q.object);
      } else if q.predicate == rdf::REST {
        push_unique(&mut g.cells.entry(s).or_default().1, &q.object);
      } else if q.predicate == rdf::TYPE {
        if let Some((_, id)) =
          ALL_TYPES.iter().find(|(t, _)| matches!(&q.object, Term::NamedNode(n) if n.as_str() == *t))
        {
          g.types.entry(q.subject.clone()).or_default().push(id);
        }
      } else if q.predicate.as_str() == owl::INVERSE_OF {
        g.inverse_of.insert(s, q.object.clone());
      } else if let Some(p) = AXIOM_PREDICATES.into_iter().find(|p| *p == q.predicate.as_str()) {
        g.axioms.push((p, q.subject.clone(), q.object.clone()));
      }
    }
    g.axioms.sort_by_cached_key(|(p, s, l)| (s.to_string(), l.to_string(), *p));
    g.axioms.dedup();
    g
  }

  fn run(mut self) -> OwlListRules {
    for (pred, subject, list) in std::mem::take(&mut self.axioms) {
      let ids: Vec<&'static str> = match pred {
        owl::PROPERTY_CHAIN_AXIOM => vec![PRP_SPO2],
        owl::INTERSECTION_OF => vec![CLS_INT1, CLS_INT2, SCM_INT],
        owl::UNION_OF => vec![CLS_UNI, SCM_UNI],
        owl::ONE_OF => vec![CLS_OO],
        owl::HAS_KEY => vec![PRP_KEY],
        owl::MEMBERS => self.types.get(&subject).cloned().unwrap_or_default(),
        _ => vec![EQ_DIFF3], // owl:distinctMembers
      };
      let ids: Vec<_> = ids.into_iter().filter(|id| self.enabled.contains(id)).collect();
      if ids.is_empty() {
        continue;
      }
      let axiom =
        tp(c(&subject.clone().into()), PatternTerm::Concrete(oxrdf::NamedNode::new_unchecked(pred).into()), c(&list));
      let members = self.walk(&list);
      for id in ids {
        let base = self.base_name(id, &subject);
        let rules = members.as_ref().map_err(Clone::clone).and_then(|m| self.rules(id, &base, &subject, &axiom, m));
        match rules {
          Ok(rules) => self.out.rules.extend(rules),
          Err(fault) => {
            self.out.errors.push(ListAxiomError { rule: id, subject: subject.clone(), list: list.clone(), fault })
          }
        }
      }
    }
    debug_assert!(self.out.rules.iter().all(|r| r.name.contains(':')));
    self.out
  }

  /// `<id>:<subject>`, then `@k` for the k-th list of the same id and subject.
  fn base_name(&mut self, id: &'static str, subject: &NamedOrBlankNode) -> String {
    let base = format!("{id}:{subject}");
    let k = self.seen.entry((id, base.clone())).or_default();
    *k += 1;
    if *k == 1 { base } else { format!("{base}@{k}") }
  }

  /// The members of the list at `head`. Every node walked goes to `list_nodes`,
  /// the one it stopped at included. Bounded by `visited`: never loops.
  fn walk(&mut self, head: &Term) -> Result<Vec<Term>, ListFault> {
    let mut visited = HashSet::new();
    let mut members = Vec::new();
    let mut node = head.clone();
    loop {
      if matches!(&node, Term::NamedNode(n) if n.as_ref() == rdf::NIL) {
        return Ok(members);
      }
      if matches!(node, Term::Literal(_)) {
        return Err(ListFault::NoNil(node));
      }
      self.out.list_nodes.insert(node.clone());
      if !visited.insert(node.clone()) {
        return Err(ListFault::Cycle(node));
      }
      let Some((firsts, rests)) = self.cells.get(&node) else { return Err(ListFault::NoNil(node)) };
      if firsts.len() > 1 || rests.len() > 1 {
        return Err(ListFault::Branching(node));
      }
      let (Some(first), Some(rest)) = (firsts.first(), rests.first()) else { return Err(ListFault::NoNil(node)) };
      members.push(first.clone());
      node = rest.clone();
    }
  }

  fn rules(
    &self,
    id: &'static str,
    base: &str,
    subject: &NamedOrBlankNode,
    axiom: &TriplePattern,
    members: &[Term],
  ) -> Result<Vec<Rule>, ListFault> {
    let s: Term = subject.clone().into();
    if members.is_empty() && id != CLS_OO {
      return Err(ListFault::Empty);
    }
    // Class / individual members: anything but a literal.
    let not_literal = || {
      members.iter().find(|m| matches!(m, Term::Literal(_))).map_or(Ok(()), |m| Err(ListFault::BadMember(m.clone())))
    };
    let named = || {
      members.iter().find(|m| !matches!(m, Term::NamedNode(_))).map_or(Ok(()), |m| Err(ListFault::BadMember(m.clone())))
    };
    let build = |name: String, body: Vec<TriplePattern>, head: Vec<TriplePattern>| -> Result<Rule, ListFault> {
      let b = std::iter::once(axiom.clone()).chain(body).fold(RuleBuilder::named(name), RuleBuilder::when);
      head.into_iter().fold(b, RuleBuilder::then).build().map_err(ListFault::Refused)
    };
    let per_member = |f: &dyn Fn(&Term) -> (Vec<TriplePattern>, TriplePattern)| -> Result<Vec<Rule>, ListFault> {
      members
        .iter()
        .enumerate()
        .map(|(i, m)| {
          let (body, head) = f(m);
          build(format!("{base}#{}", i + 1), body, vec![head])
        })
        .collect()
    };
    let sub_class = |a: &Term, b: &Term| tp(c(a), pt(rdfs::SUB_CLASS_OF), c(b));
    match id {
      PRP_SPO2 => {
        let Term::NamedNode(p) = &s else { return Err(ListFault::BadMember(s)) };
        let body = members
          .iter()
          .enumerate()
          .map(|(i, m)| {
            let (a, b) = (var(&format!("x{i}")), var(&format!("x{}", i + 1)));
            match m {
              Term::NamedNode(_) => Ok(tp(a, c(m), b)),
              Term::BlankNode(_) => match self.inverse_of.get(m) {
                Some(q @ Term::NamedNode(_)) => Ok(tp(b, c(q), a)),
                _ => Err(ListFault::BadMember(m.clone())),
              },
              _ => Err(ListFault::BadMember(m.clone())),
            }
          })
          .collect::<Result<Vec<_>, _>>()?;
        let head = tp(var("x0"), pt(p.as_ref()), var(&format!("x{}", members.len())));
        Ok(vec![build(base.to_owned(), body, vec![head])?])
      }
      CLS_INT1 => {
        not_literal()?;
        Ok(vec![build(base.to_owned(), members.iter().map(|m| typed("x", m)).collect(), vec![typed("x", &s)])?])
      }
      CLS_INT2 => {
        not_literal()?;
        per_member(&|m| (vec![typed("x", &s)], typed("x", m)))
      }
      SCM_INT => {
        not_literal()?;
        per_member(&|m| (vec![], sub_class(&s, m)))
      }
      CLS_UNI => {
        not_literal()?;
        per_member(&|m| (vec![typed("x", m)], typed("x", &s)))
      }
      SCM_UNI => {
        not_literal()?;
        per_member(&|m| (vec![], sub_class(m, &s)))
      }
      // A literal member (DataOneOf) cannot be typed: skipped.
      CLS_OO => members
        .iter()
        .enumerate()
        .filter(|(_, m)| !matches!(m, Term::Literal(_)))
        .map(|(i, m)| build(format!("{base}#{}", i + 1), vec![], vec![tp(c(m), pt(rdf::TYPE), c(&s))]))
        .collect(),
      PRP_KEY => {
        named()?;
        // `?v` unifies by term equality: a data key matches only the
        // identical literal ("01"^^xsd:int ≠ "1"^^xsd:int).
        let mut body = vec![typed("x", &s), typed("y", &s)];
        for (i, k) in members.iter().enumerate() {
          let v = format!("v{i}");
          body.push(tp(var("x"), c(k), var(&v)));
          body.push(tp(var("y"), c(k), var(&v)));
        }
        body.push(distinct("?x", "?y"));
        Ok(vec![build(
          base.to_owned(),
          body,
          vec![tp(var("x"), pt(oxrdf::NamedNodeRef::new_unchecked(owl::SAME_AS)), var("y"))],
        )?])
      }
      PRP_ADP => {
        named()?;
        self.pairs(id, base, axiom, members, |a, b| {
          (vec![tp(var("u"), c(a), var("w")), tp(var("u"), c(b), var("w"))], vec![c(a), c(b), var("u"), var("w")])
        })
      }
      CAX_ADC => {
        not_literal()?;
        self.pairs(id, base, axiom, members, |a, b| (vec![typed("z", a), typed("z", b)], vec![c(a), c(b), var("z")]))
      }
      _ => {
        // EQ_DIFF2 / EQ_DIFF3
        not_literal()?;
        self.pairs(id, base, axiom, members, |a, b| {
          (vec![tp(c(a), pt(oxrdf::NamedNodeRef::new_unchecked(owl::SAME_AS)), c(b))], vec![c(a), c(b)])
        })
      }
    }
  }

  /// One report rule per member pair `i < j` (`{base}#i-j`), skipping equal
  /// members (a duplicate would report every instance).
  /// ponytail: n(n-1)/2 rules per axiom (100 members → 4950), never truncated;
  /// one rule per member with a membership index if it shows.
  fn pairs(
    &self,
    id: &'static str,
    base: &str,
    axiom: &TriplePattern,
    members: &[Term],
    f: impl Fn(&Term, &Term) -> (Vec<TriplePattern>, Vec<PatternTerm>),
  ) -> Result<Vec<Rule>, ListFault> {
    let arity = report_row(id).map_or(0, |r| r.terms.len());
    let n = members.len();
    Ok(
      (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|&(i, j)| members[i] != members[j])
        .map(|(i, j)| {
          let (body, terms) = f(&members[i], &members[j]);
          debug_assert_eq!(terms.len(), arity, "{id}");
          let body = std::iter::once(axiom.clone()).chain(body).map(Condition::from).collect();
          report_rule(&format!("{base}#{}-{}", i + 1, j + 1), id, body, terms)
        })
        .collect(),
    )
  }
}
