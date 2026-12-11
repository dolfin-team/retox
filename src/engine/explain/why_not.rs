//! Why-not: where every derivation of a non-derived ground fact dies.
//!
//! Post-hoc reconstruction, not a trace: `prove(goal)` runs untouched and
//! fills the memo table; each candidate rule body is then replayed against it
//! ([`replay`]) with the engine's own conjunct choice, and the branches are
//! grouped by the conjunct they died at.
//!
//! **Lazy and stateless.** Only the requested node is built; its children are
//! stubs. A child is addressed by its path of [`Step`]s from the root: each
//! call builds a fresh engine, walks the path (rebuilding the nodes on it) and
//! builds the target. Rules are sorted by name and rows by text, so a path
//! names the same node on every call. The walk keeps, per node, only what
//! rebuilds it (goal, rule body, bindings, the goals above it), never a
//! subtree. ponytail: each call re-proves the path; cache per session if a
//! client finds it slow.
//!
//! **Termination.** A goal already on the path from the root is a
//! [`FailKind::Circular`] leaf, so every path is finite.
//!
//! Wording: "not derivable from current data and rules", never "false".

mod replay;
pub mod types;

use std::collections::BTreeMap;

use oxrdf::{Term, Triple, vocab::rdf, vocab::rdfs};

pub use types::*;

use self::replay::{AggInfo, Branch, Death, Replayer, unbound_inputs};
use super::{ClosureKind, OracleProvenance, ground};
use crate::engine::backward_chain::{
  BackwardChainEngine, bind_head_to_goal, original_name, builtin_ready, lift_triple_builtins,
};
use crate::engine::forward_chain::EngineError;
use crate::engine::rete::builtin_filter::{CURRENT_TIME_IRI, compare_symbol};
use crate::model::dataset::Dataset;
use crate::model::pattern::Bindings;
use crate::rules::model::{BuiltinCall, Condition, PathCond};
use crate::{PatternTerm, Rule, TriplePattern, Variable, owl};

/// Example rows per group before "+k more".
pub const DEFAULT_EXAMPLES: usize = 3;
/// Near misses per pair of matching positions.
pub const DEFAULT_NEAR_MISSES: usize = 5;
/// Branches one rule replay records before it stops.
pub const DEFAULT_MAX_BRANCHES: usize = 10_000;
/// Terms a [`FailKind::ClosureMissing`] lists before "more".
const CLOSURE_CAP: usize = 20;
/// The summary's verdict, everywhere.
pub(crate) const NOT_DERIVABLE: &str = "is not derivable from current data and rules";
/// Note on a rule with an existential (Skolem) head: v1 gives it no blame analysis.
const EXISTENTIAL_SKIPPED: &str = "skipped: existential head not supported by why-not";

/// What the walk needs from the dataset besides the engine.
pub(crate) trait FailProvenance {
  /// Provenance for the positive proofs a [`FailKind::NegationBlocked`] embeds.
  fn proofs(&self) -> &dyn OracleProvenance;
  /// Stored facts (never derived ones) sharing exactly two positions with
  /// `fact`, at most `cap` per pair, through indexed lookups.
  fn near_misses(&self, fact: &Triple, cap: usize) -> Vec<NearMiss>;
  /// The terms the index of `kind` relates `of` to, `of` excluded:
  /// superclasses (SubClassOf), superproperties (SubPropertyOf), the
  /// sameAs class (SameAs), the inverse or equivalent properties (InverseOf).
  fn closure(&self, kind: ClosureKind, of: &Term) -> Vec<Term>;
}

/// A walk error: the engine's, or a path naming no child.
pub(crate) enum WalkError {
  Engine(EngineError),
  BadPath(String),
}

impl From<EngineError> for WalkError {
  fn from(e: EngineError) -> Self {
    WalkError::Engine(e)
  }
}

#[cfg(test)]
thread_local! {
  static NODES_BUILT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Nodes built by the last public call (its target only: the nodes on the
/// path are not counted). Laziness tests.
#[cfg(test)]
pub(crate) fn nodes_built() -> usize {
  NODES_BUILT.with(std::cell::Cell::get)
}

fn count_node() {
  #[cfg(test)]
  NODES_BUILT.with(|c| c.set(c.get() + 1));
}

fn reset_count() {
  #[cfg(test)]
  NODES_BUILT.with(|c| c.set(0));
}

/// What rebuilds a node.
#[derive(Clone)]
enum Loc {
  Goal {
    goal: TriplePattern,
    above: Vec<String>,
  },
  Stored {
    goal: TriplePattern,
  },
  Inverse {
    goal: TriplePattern,
  },
  NoRule {
    predicate: String,
  },
  Inapplicable {
    rules: Vec<String>,
  },
  Body {
    rule: String,
    conds: Vec<Condition>,
    seed: Bindings,
    mode: BlameMode,
    above: Vec<String>,
  },
  Group {
    group: Group,
    deaths: Vec<(usize, Death)>,
    above: Vec<String>,
  },
  Death {
    at: usize,
    death: Death,
  },
  /// An information-only line.
  Info,
}

/// One why-not walk over an engine whose oracle answers Sources 1–7.
pub(crate) struct Walker<'e, 'a, D: Dataset> {
  eng: &'e BackwardChainEngine<'a, D>,
  /// Engine of the embedded positive proofs: also holds the quantified rules
  /// when the oracle is saturated, as `ReasoningDataset::explain`.
  proof_eng: &'e BackwardChainEngine<'a, D>,
  /// Quantified strata rules: not in the engine (sound only over a saturated
  /// oracle), still candidates for their head predicate.
  extra: Vec<Rule>,
  prov: &'e dyn FailProvenance,
  opts: &'e WhyNotOptions,
}

impl<'e, 'a, D: Dataset> Walker<'e, 'a, D> {
  pub fn new(
    eng: &'e BackwardChainEngine<'a, D>,
    proof_eng: &'e BackwardChainEngine<'a, D>,
    mut extra: Vec<Rule>,
    prov: &'e dyn FailProvenance,
    opts: &'e WhyNotOptions,
  ) -> Self {
    extra
      .iter_mut()
      .for_each(|r| lift_triple_builtins(&mut r.conditions));
    Walker {
      eng,
      proof_eng,
      extra,
      prov,
      opts,
    }
  }

  /// The root of `triple`'s tree, or [`WhyNot::Derivable`].
  pub fn root(&self, triple: &Triple) -> Result<WhyNot, WalkError> {
    reset_count();
    Ok(match self.root_loc(&WhyNotQuery::Triple(triple.clone()))? {
      None => WhyNot::Derivable {
        triple: triple.to_string(),
      },
      Some(loc) => WhyNot::NotDerivable(self.build(&loc)?.0),
    })
  }

  /// The node at `path` from the root of `q`.
  pub fn expand(&self, q: &WhyNotQuery, path: &[Step]) -> Result<FailNode, WalkError> {
    let mut loc = self
      .root_loc(q)?
      .ok_or_else(|| WalkError::BadPath("derivable: use explain".into()))?;
    for (n, step) in path.iter().enumerate() {
      loc = match (step, loc) {
        (
          Step::AllFailing,
          Loc::Body {
            rule,
            conds,
            seed,
            above,
            ..
          },
        ) => Loc::Body {
          rule,
          conds,
          seed,
          mode: BlameMode::AllFailing,
          above,
        },
        (Step::AllFailing, _) => {
          return Err(WalkError::BadPath(format!(
            "step {n}: AllFailing needs a rule node"
          )));
        }
        (Step::Child(i), loc) => match self.build(&loc)?.1.into_iter().nth(*i) {
          Some(Loc::Info) | None => {
            return Err(WalkError::BadPath(format!(
              "step {n}: no expandable child {i}"
            )));
          }
          Some(child) => child,
        },
      };
    }
    reset_count();
    Ok(self.build(&loc)?.0)
  }

  /// `None` when the triple is derivable.
  fn root_loc(&self, q: &WhyNotQuery) -> Result<Option<Loc>, WalkError> {
    Ok(match q {
      WhyNotQuery::Triple(t) => {
        let goal = ground(t);
        if self.eng.prove(&goal)?.contains(t) {
          return Ok(None);
        }
        Some(Loc::Goal {
          goal,
          above: Vec::new(),
        })
      }
      WhyNotQuery::NoSolution { formula, bindings } => {
        let mut conds = formula.clone();
        lift_triple_builtins(&mut conds);
        let rule = "formula".to_string();
        Some(Loc::Body {
          rule,
          conds,
          seed: bindings.clone(),
          mode: BlameMode::FirstFailing,
          above: Vec::new(),
        })
      }
    })
  }

  /// A node and the locations of its children (one per stub).
  fn build(&self, loc: &Loc) -> Result<(FailNode, Vec<Loc>), WalkError> {
    count_node();
    let leaf = |summary: String, kind| {
      (
        FailNode {
          summary,
          kind,
          children: Vec::new(),
        },
        Vec::new(),
      )
    };
    Ok(match loc {
      Loc::Goal { goal, above } => self.goal_node(goal, above),
      Loc::Stored { goal } => self.stored_node(goal)?,
      Loc::Inverse { goal } => {
        let p = goal.predicate.clone();
        let (start, reached) = match &p {
          PatternTerm::Concrete(t) => (
            vec![t.clone()],
            self.prov.closure(ClosureKind::InverseOf, t),
          ),
          PatternTerm::Variable(_) => (Vec::new(), Vec::new()),
        };
        let summary = format!(
          "no inverse or equivalent form of {} holds either",
          pattern_text(goal)
        );
        leaf(
          summary,
          closure_kind(ClosureKind::InverseOf, &start, reached, pattern_text(goal)),
        )
      }
      Loc::NoRule { predicate } => leaf(
        format!("no rule concludes {predicate}"),
        FailKind::NoRule {
          predicate: predicate.clone(),
        },
      ),
      Loc::Inapplicable { rules } => leaf(
        format!(
          "{} rules not applicable: their head constants conflict with the goal",
          rules.len()
        ),
        FailKind::Inapplicable {
          rules: rules.clone(),
        },
      ),
      Loc::Body {
        rule,
        conds,
        seed,
        mode,
        above,
      } => self.body_node(rule, conds, seed, *mode, above)?,
      Loc::Group {
        group,
        deaths,
        above,
      } => {
        let summary = group_summary(group, group.examples.len());
        let children = group
          .examples
          .iter()
          .map(|r| ChildStub {
            label: row_text(r),
            expandable: true,
          })
          .collect();
        let locs = deaths
          .iter()
          .map(|(at, d)| death_loc(*at, d, above))
          .collect();
        (
          FailNode {
            summary,
            kind: FailKind::Group(group.clone()),
            children,
          },
          locs,
        )
      }
      Loc::Death { at, death } => (self.death_node(*at, death)?, Vec::new()),
      Loc::Info => unreachable!("information lines are never expanded"),
    })
  }

  fn goal_node(&self, goal: &TriplePattern, above: &[String]) -> (FailNode, Vec<Loc>) {
    let text = pattern_text(goal);
    let key = goal_key(goal);
    if above.contains(&key) {
      let summary =
        format!("{text} {NOT_DERIVABLE}: it depends only on itself (circular, no base case)");
      return (
        FailNode {
          summary,
          kind: FailKind::Circular { goal: text },
          children: Vec::new(),
        },
        Vec::new(),
      );
    }
    let mut below = above.to_vec();
    below.push(key);
    let (rules, inapplicable, skipped) = self.candidates(goal);
    let mut kids = vec![(stored_label(goal), Loc::Stored { goal: goal.clone() })];
    if rules.is_empty() && inapplicable.is_empty() && skipped.is_empty() {
      let predicate = show_pt(&goal.predicate);
      kids.push((
        format!("no rule concludes {predicate}"),
        Loc::NoRule { predicate },
      ));
    }
    for (rule, conds, seed) in rules {
      let label = format!("rule {rule}");
      kids.push((
        label,
        Loc::Body {
          rule,
          conds,
          seed,
          mode: BlameMode::FirstFailing,
          above: below.clone(),
        },
      ));
    }
    if !inapplicable.is_empty() {
      kids.push((
        format!("{} rules not applicable", inapplicable.len()),
        Loc::Inapplicable {
          rules: inapplicable,
        },
      ));
    }
    for name in skipped {
      kids.push((format!("rule {name} {EXISTENTIAL_SKIPPED}"), Loc::Info));
    }
    let children = kids
      .iter()
      .map(|(label, loc)| ChildStub {
        label: label.clone(),
        expandable: !matches!(loc, Loc::Info),
      })
      .collect();
    let summary = format!("{text} {NOT_DERIVABLE}");
    (
      FailNode {
        summary,
        kind: FailKind::Goal { goal: text },
        children,
      },
      kids.into_iter().map(|(_, l)| l).collect(),
    )
  }

  /// The candidate rules of `goal`, standardized apart with their head bound
  /// to it, sorted by name; the names of those whose head conflicts; and those
  /// skipped for their existential head (v1: no Skolem-aware blame).
  #[allow(clippy::type_complexity)]
  fn candidates(
    &self,
    goal: &TriplePattern,
  ) -> (Vec<(String, Vec<Condition>, Bindings)>, Vec<String>, Vec<String>) {
    let same_pred = |r: &&Rule| match (r.conclusions.first().map(|h| &h.predicate), &goal.predicate)
    {
      (Some(PatternTerm::Concrete(h)), PatternTerm::Concrete(g)) => h == g,
      (Some(_), _) => true,
      (None, _) => false,
    };
    let mut ok = Vec::new();
    let mut inapplicable = Vec::new();
    let mut skipped = Vec::new();
    for rule in self
      .eng
      .candidate_rules(goal)
      .into_iter()
      .chain(self.extra.iter().filter(same_pred))
    {
      // Before any Skolem work: `extra` rules have no `skolem_frontier` entry.
      if !rule.existentials.is_empty() {
        skipped.push(rule.name.clone());
        continue;
      }
      let renamed = self.eng.standardize_apart(rule);
      match renamed
        .conclusions
        .first()
        .and_then(|h| bind_head_to_goal(h, goal, &renamed.existentials))
      {
        Some(seed) => ok.push((rule.name.clone(), renamed.conditions, seed)),
        None => inapplicable.push(rule.name.clone()),
      }
    }
    ok.sort_by(|a, b| a.0.cmp(&b.0));
    inapplicable.sort();
    skipped.sort();
    skipped.dedup();
    (ok, inapplicable, skipped)
  }

  /// The stored-facts child: an index closure for the hierarchy predicates,
  /// else no stored fact, with near misses.
  fn stored_node(&self, goal: &TriplePattern) -> Result<(FailNode, Vec<Loc>), WalkError> {
    let leaf = |summary: String, kind| {
      Ok((
        FailNode {
          summary,
          kind,
          children: Vec::new(),
        },
        Vec::new(),
      ))
    };
    let text = pattern_text(goal);
    let (
      PatternTerm::Concrete(Term::NamedNode(p)),
      PatternTerm::Concrete(s),
      PatternTerm::Concrete(o),
    ) = (&goal.predicate, &goal.subject, &goal.object)
    else {
      // Near misses and closures need a ground goal.
      return leaf(
        format!("no stored fact matches {text}"),
        FailKind::NoFact {
          goal: text,
          near_misses: Vec::new(),
        },
      );
    };
    let edge = [
      (rdfs::SUB_CLASS_OF, ClosureKind::SubClassOf),
      (rdfs::SUB_PROPERTY_OF, ClosureKind::SubPropertyOf),
    ]
    .into_iter()
    .find(|(e, _)| *e == p.as_ref())
    .map(|(_, k)| k)
    .or_else(|| (p.as_str() == owl::SAME_AS).then_some(ClosureKind::SameAs));
    if p.as_ref() == rdf::TYPE {
      // The subject's most specific types and every superclass they reach.
      let any = PatternTerm::Variable(Variable::new("t"));
      let typed = TriplePattern::new(goal.subject.clone(), goal.predicate.clone(), any);
      let types: Vec<Term> = self
        .eng
        .prove(&typed)?
        .into_iter()
        .map(|t| t.object)
        .collect();
      let supers: Vec<Vec<Term>> = types
        .iter()
        .map(|t| self.prov.closure(ClosureKind::SubClassOf, t))
        .collect();
      let start: Vec<Term> = types
        .iter()
        .filter(|t| !supers.iter().any(|sup| sup.contains(t)))
        .cloned()
        .collect();
      let mut reached: Vec<Term> = Vec::new();
      for (t, sup) in types.iter().zip(&supers) {
        if start.contains(t) {
          for x in sup {
            if !reached.contains(x) {
              reached.push(x.clone());
            }
          }
        }
      }
      let kind = closure_kind(ClosureKind::TypeHierarchy, &start, reached, show(o));
      let FailKind::ClosureMissing {
        start: st,
        reached: re,
        ..
      } = &kind
      else {
        unreachable!()
      };
      let summary = format!(
        "{text} {NOT_DERIVABLE}: types of {}: {}; their superclasses: {}; none reaches {}",
        show(s),
        list_or_none(st),
        list_or_none(re),
        show(o)
      );
      return leaf(summary, kind);
    }
    if let Some(kind) = edge {
      let kind = closure_kind(
        kind,
        std::slice::from_ref(s),
        self.prov.closure(kind, s),
        show(o),
      );
      let FailKind::ClosureMissing { reached, .. } = &kind else {
        unreachable!()
      };
      let summary = format!(
        "{text} {NOT_DERIVABLE}: {} reaches {}; never {}",
        show(s),
        list_or_none(reached),
        show(o)
      );
      return leaf(summary, kind);
    }
    // A literal subject matches no stored fact, nor nearly.
    let near_misses = match s {
      Term::NamedNode(n) => self.prov.near_misses(
        &Triple::new(n.clone(), p.clone(), o.clone()),
        self.opts.near_misses,
      ),
      Term::BlankNode(b) => self.prov.near_misses(
        &Triple::new(b.clone(), p.clone(), o.clone()),
        self.opts.near_misses,
      ),
      _ => Vec::new(),
    };
    let summary = match near_misses.len() {
      0 => format!("no stored fact matches {text}"),
      n => format!("no stored fact matches {text} ({n} near misses)"),
    };
    let mut node = FailNode {
      summary,
      kind: FailKind::NoFact {
        goal: text,
        near_misses,
      },
      children: Vec::new(),
    };
    let mut locs = Vec::new();
    if !self
      .prov
      .closure(ClosureKind::InverseOf, &p.clone().into())
      .is_empty()
    {
      node.children.push(ChildStub {
        label: "inverse and equivalent properties".into(),
        expandable: true,
      });
      locs.push(Loc::Inverse { goal: goal.clone() });
    }
    Ok((node, locs))
  }

  fn body_node(
    &self,
    rule: &str,
    conds: &[Condition],
    seed: &Bindings,
    mode: BlameMode,
    above: &[String],
  ) -> Result<(FailNode, Vec<Loc>), WalkError> {
    let replayer = Replayer {
      eng: self.eng,
      max_branches: self.opts.max_branches,
    };
    let (branches, truncated, earlier) = match mode {
      BlameMode::FirstFailing => {
        let r = replayer.replay(conds, seed.clone())?;
        debug_assert!(
          r.solutions.is_empty() || rule == "formula",
          "rule {rule} replayed a solution prove missed"
        );
        let best = r.branches.iter().map(|b| b.done.len()).max().unwrap_or(0);
        let earlier = r.branches.iter().filter(|b| b.done.len() < best).count();
        let furthest: Vec<Branch> = r
          .branches
          .into_iter()
          .filter(|b| b.done.len() == best)
          .collect();
        (furthest, r.truncated, earlier)
      }
      BlameMode::AllFailing => {
        let mut out = Vec::new();
        let mut truncated = false;
        for (i, c) in conds.iter().enumerate() {
          let needs = outer_unbound(conds, i, seed);
          if !needs.is_empty()
            || matches!(c, Condition::Builtin(call) if !builtin_ready(call, seed))
          {
            let needs = match c {
              Condition::Builtin(call) => unbound_inputs(call, seed),
              _ => needs,
            };
            out.push(Branch {
              done: Vec::new(),
              bindings: seed.clone(),
              at: i,
              death: Death::Untestable { needs },
            });
            continue;
          }
          let r = replayer.replay(std::slice::from_ref(c), seed.clone())?;
          truncated |= r.truncated;
          if r.solutions.is_empty()
            && let Some(mut b) = r.branches.into_iter().next()
          {
            b.at = i;
            out.push(b);
          }
        }
        (out, truncated, 0)
      }
    };
    // Group by conjunct; rows deduplicated and sorted by text.
    let mut by: BTreeMap<usize, Vec<(Row, Death)>> = BTreeMap::new();
    for b in &branches {
      let vars = group_vars(&conds[b.at], &b.bindings, seed);
      let row = Row {
        bindings: vars
          .iter()
          .filter_map(|v| Some((var_name(v), show(b.bindings.get(v)?))))
          .collect(),
      };
      let rows = by.entry(b.at).or_default();
      if !rows.iter().any(|(r, _)| *r == row) {
        rows.push((row, b.death.clone()));
      }
    }
    let mut groups = Vec::new();
    let mut children = Vec::new();
    let mut locs = Vec::new();
    for (at, mut rows) in by {
      rows.sort_by_cached_key(|(r, _)| row_text(r));
      let first = branches
        .iter()
        .find(|b| b.at == at)
        .expect("grouped from branches");
      let all = Group {
        conjunct: at,
        conjunct_text: cond_text(&conds[at]),
        succeeded: first
          .done
          .iter()
          .map(|&i| (i, cond_text(&conds[i])))
          .collect(),
        vars: group_vars(&conds[at], &first.bindings, seed)
          .iter()
          .map(var_name)
          .collect(),
        examples: rows.iter().map(|(r, _)| r.clone()).collect(),
        more: 0,
      };
      let shown = rows.len().min(self.opts.examples);
      let mut group = all.clone();
      group.examples.truncate(shown);
      group.more = rows.len() - shown;
      for (row, death) in &rows[..shown] {
        children.push(ChildStub {
          label: row_label(at, row),
          expandable: true,
        });
        locs.push(death_loc(at, death, above));
      }
      if group.more > 0 {
        children.push(ChildStub {
          label: format!("+{} more", group.more),
          expandable: true,
        });
        let deaths = rows.into_iter().map(|(_, d)| (at, d)).collect();
        locs.push(Loc::Group {
          group: all,
          deaths,
          above: above.to_vec(),
        });
      }
      groups.push(group);
    }
    if earlier > 0 {
      children.push(ChildStub {
        label: format!("{earlier} branches died at earlier conjuncts"),
        expandable: false,
      });
      locs.push(Loc::Info);
    }
    let mut summary = format!("rule {rule}: body has no solution, so its head {NOT_DERIVABLE}");
    for g in &groups {
      summary.push_str("; ");
      summary.push_str(&group_summary(g, g.examples.len() + g.more));
    }
    if truncated {
      summary.push_str(&format!(
        " (stopped after {} branches)",
        self.opts.max_branches
      ));
    }
    let head_bindings = clean(seed);
    let kind = FailKind::RuleFailed {
      rule: rule.to_string(),
      head_bindings,
      mode,
      groups,
      earlier,
      truncated,
    };
    Ok((
      FailNode {
        summary,
        kind,
        children,
      },
      locs,
    ))
  }

  fn death_node(&self, at: usize, death: &Death) -> Result<FailNode, WalkError> {
    let leaf = |summary: String, kind| {
      Ok(FailNode {
        summary,
        kind,
        children: Vec::new(),
      })
    };
    match death {
      Death::Pattern(sub) => unreachable!("a dead pattern {} is a goal node", pattern_text(sub)),
      Death::Builtin {
        call,
        bindings,
        agg,
      } => {
        let args: Vec<String> = call.args.iter().map(|a| show_bound(a, bindings)).collect();
        let output = show_bound(&call.output, bindings);
        let text = builtin_text(call, &|a| show_bound(a, bindings));
        match agg {
          Some(AggInfo {
            op,
            value,
            set_size,
          }) => leaf(
            format!("{} = {}, needed {text}", op.n3_name(), show(value)),
            FailKind::AggregateFailed {
              op: op.n3_name().into(),
              value: Some(show(value)),
              set_size: *set_size,
              requirement: text.clone(),
              reason: format!(
                "{} = {}, does not satisfy {text}",
                op.n3_name(),
                show(value)
              ),
            },
          ),
          None => leaf(
            format!("{text} does not hold"),
            FailKind::BuiltinFalse {
              call: call.predicate.to_string(),
              args,
              output,
              text,
            },
          ),
        }
      }
      Death::Negation { formula, solution } => {
        let mut proofs = Vec::new();
        for c in formula {
          let Condition::Pattern(p) = c else { continue };
          let Some(t) = p.instantiate(solution) else {
            continue;
          };
          let mut it = self.proof_eng.explain_with(&t, Box::new(self.prov.proofs()), self.proof_eng.clock_names())?;
          proofs.extend(it.next());
          if let Some(e) = it.take_error() {
            return Err(e.into());
          }
        }
        let text = formula_text(formula);
        leaf(
          format!("log:notIncludes {text} is blocked: the formula has a solution"),
          FailKind::NegationBlocked {
            formula: text,
            solution: clean(solution),
            proofs,
          },
        )
      }
      Death::Aggregate {
        op,
        value,
        set_size,
        requirement,
        reason,
      } => leaf(
        format!("{} over {set_size} values: {reason}", op.n3_name()),
        FailKind::AggregateFailed {
          op: op.n3_name().into(),
          value: value.as_ref().map(show),
          set_size: *set_size,
          requirement: requirement.clone(),
          reason: reason.clone(),
        },
      ),
      Death::ForAll { row } => {
        let text = format!(
          "log:forAllIn: the domain row {} has no body solution",
          row_text(&Row {
            bindings: clean(row)
          })
        );
        leaf(text.clone(), FailKind::QuantifierFailed { text })
      }
      Death::Path {
        subject,
        path,
        object,
      } => leaf(
        format!("no {path} path from {subject} to {object}"),
        FailKind::PathFailed {
          subject: subject.clone(),
          path: path.clone(),
          object: object.clone(),
        },
      ),
      Death::Stuck { needs } => leaf(
        format!(
          "conjunct {} never runs: {} never bound",
          at + 1,
          needs.join(", ")
        ),
        FailKind::Stuck {
          conjunct: at,
          needs: needs.clone(),
        },
      ),
      Death::Untestable { needs } => leaf(
        format!(
          "conjunct {} cannot be tested alone: needs {}",
          at + 1,
          needs.join(", ")
        ),
        FailKind::Untestable {
          conjunct: at,
          needs: needs.clone(),
        },
      ),
    }
  }
}

/// A dead pattern is its subgoal's node; any other death its own leaf.
fn death_loc(at: usize, death: &Death, above: &[String]) -> Loc {
  match death {
    Death::Pattern(sub) => Loc::Goal {
      goal: sub.clone(),
      above: above.to_vec(),
    },
    d => Loc::Death {
      at,
      death: d.clone(),
    },
  }
}

fn closure_kind(
  kind: ClosureKind,
  start: &[Term],
  mut reached: Vec<Term>,
  target: String,
) -> FailKind {
  reached.sort_by_cached_key(Term::to_string);
  let more = reached.len().saturating_sub(CLOSURE_CAP);
  reached.truncate(CLOSURE_CAP);
  let mut start: Vec<String> = start.iter().map(show).collect();
  start.sort();
  FailKind::ClosureMissing {
    kind,
    start,
    reached: reached.iter().map(show).collect(),
    more,
    target,
  }
}

/// The failing conjunct's variables bound on the branch but not by the head.
fn group_vars(c: &Condition, b: &Bindings, seed: &Bindings) -> Vec<Variable> {
  let mut vars: Vec<Variable> = all_vars(c)
    .into_iter()
    .filter(|v| b.get(v).is_some() && seed.get(v).is_none())
    .collect();
  vars.sort_by_cached_key(var_name);
  vars.dedup();
  vars
}

/// For a quantified conjunct: the variables it shares with the other
/// conjuncts (outer ones) that `seed` leaves unbound.
fn outer_unbound(conds: &[Condition], i: usize, seed: &Bindings) -> Vec<String> {
  if !conds[i].is_quantified() {
    return Vec::new();
  }
  let others: Vec<Variable> = conds
    .iter()
    .enumerate()
    .filter(|(j, _)| *j != i)
    .flat_map(|(_, c)| all_vars(c))
    .collect();
  let mut needs: Vec<String> = all_vars(&conds[i])
    .into_iter()
    .filter(|v| others.contains(v) && seed.get(v).is_none())
    .map(|v| var_name(&v))
    .collect();
  needs.sort();
  needs.dedup();
  needs
}

/// Every variable of a condition, quantifier formulas included.
fn all_vars(c: &Condition) -> Vec<Variable> {
  // Formula vars first (ForAll: domain, then body), then `variables()`
  // (`Aggregate.out` for a quantifier; `select` stays out).
  let mut v: Vec<Variable> = c.sub_formulas().flatten().flat_map(all_vars).collect();
  v.extend(c.variables().into_iter().cloned());
  v
}

// -- Rendering ---------------------------------------------------------------

/// A term for display: a literal by its lexical value, else N-Triples.
pub(super) fn show(t: &Term) -> String {
  match t {
    Term::Literal(l) => l.value().to_string(),
    t => t.to_string(),
  }
}

/// A variable as written: `?y`, the `#n` standardize-apart suffix cut.
fn var_name(v: &Variable) -> String {
  let name = original_name(&v.0);
  if name.starts_with('?') {
    name.to_string()
  } else {
    format!("?{name}")
  }
}

fn show_pt(t: &PatternTerm) -> String {
  match t {
    PatternTerm::Concrete(c) => show(c),
    PatternTerm::Variable(v) => var_name(v),
  }
}

/// A term with its value under `b` when bound.
fn show_bound(t: &PatternTerm, b: &Bindings) -> String {
  match t {
    PatternTerm::Variable(v) => b.get(v).map_or_else(|| var_name(v), show),
    c => show_pt(c),
  }
}

fn pattern_text(p: &TriplePattern) -> String {
  pattern_text_by(p, &show_pt)
}

fn pattern_text_by(p: &TriplePattern, term: &dyn Fn(&PatternTerm) -> String) -> String {
  format!("{} {} {}", term(&p.subject), term(&p.predicate), term(&p.object))
}

/// A builtin as a condition: `?e ≤ ?t`, `?t = now()`, else `pred(args) = out`.
fn builtin_text(call: &BuiltinCall, term: &dyn Fn(&PatternTerm) -> String) -> String {
  let args: Vec<String> = call.args.iter().map(term).collect();
  let output = term(&call.output);
  if call.predicate.as_str() == CURRENT_TIME_IRI {
    return format!("{output} = now()");
  }
  match compare_symbol(call.predicate.as_str()) {
    Some(sym) => format!("{} {sym} {output}", args.join(", ")),
    None => format!("{}({}) = {output}", call.predicate, args.join(", ")),
  }
}

/// A negated formula for a proof leaf: its conditions with `b`'s values in,
/// builtins as conditions (`?e ≤ ?t`), joined by `and`. IRIs stay N-Triples.
pub(super) fn negation_text(f: &[Condition], b: &Bindings) -> String {
  let term = |t: &PatternTerm| show_bound(t, b);
  f.iter()
    .map(|c| cond_text_by(c, &term))
    .collect::<Vec<_>>()
    .join(" and ")
}

/// A goal's identity on the path: its constants (variable names do not matter).
fn goal_key(p: &TriplePattern) -> String {
  let k = |t: &PatternTerm| match t {
    PatternTerm::Concrete(c) => c.to_string(),
    PatternTerm::Variable(_) => "?".into(),
  };
  format!("{} {} {}", k(&p.subject), k(&p.predicate), k(&p.object))
}

fn path_text(p: &PathCond) -> String {
  p.expr.to_string()
}

fn formula_text(f: &[Condition]) -> String {
  format!(
    "{{ {} }}",
    f.iter().map(cond_text).collect::<Vec<_>>().join(" . ")
  )
}

fn cond_text(c: &Condition) -> String {
  cond_text_by(c, &show_pt)
}

/// [`cond_text`] with `term` rendering the top-level terms; nested formulas
/// still go through [`formula_text`] (no substitution).
fn cond_text_by(c: &Condition, term: &dyn Fn(&PatternTerm) -> String) -> String {
  match c {
    Condition::Pattern(p) => pattern_text_by(p, term),
    Condition::Builtin(call) => builtin_text(call, term),
    Condition::NotIncludes { formula } => format!("log:notIncludes {}", formula_text(formula)),
    Condition::Aggregate {
      op,
      select,
      formula,
      out,
    } => {
      format!(
        "{} of {} in {} = {}",
        op.n3_name(),
        var_name(select),
        formula_text(formula),
        term(out)
      )
    }
    Condition::ForAll { domain, body } => format!(
      "log:forAllIn {} {}",
      formula_text(domain),
      formula_text(body)
    ),
    Condition::Path {
      subject,
      path,
      object,
    } => {
      format!(
        "{} {} {}",
        term(subject),
        path_text(path),
        term(object)
      )
    }
  }
}

/// A solution's bindings, `#n` cut, sorted by name.
fn clean(b: &Bindings) -> Vec<(String, String)> {
  let mut out: Vec<(String, String)> = b
    .row_key()
    .into_iter()
    .map(|(k, v)| (var_name(&Variable::new(k)), show(v)))
    .collect();
  out.sort();
  out
}

fn row_text(r: &Row) -> String {
  r.bindings
    .iter()
    .map(|(k, v)| format!("{k} = {v}"))
    .collect::<Vec<_>>()
    .join(", ")
}

fn row_label(at: usize, r: &Row) -> String {
  match r.bindings.is_empty() {
    true => format!("conjunct {}", at + 1),
    false => format!("conjunct {} with {}", at + 1, row_text(r)),
  }
}

/// "conjunct 2 `?y :parentOf ?z` failed for all 5 values of ?y: :b, :c, :d, +2 more".
fn group_summary(g: &Group, total: usize) -> String {
  let head = format!("conjunct {} `{}` failed", g.conjunct + 1, g.conjunct_text);
  if g.vars.is_empty() {
    return head;
  }
  let values: Vec<String> = g
    .examples
    .iter()
    .map(|r| {
      r.bindings
        .iter()
        .map(|(_, v)| v.as_str())
        .collect::<Vec<_>>()
        .join("/")
    })
    .collect();
  let more = match total.saturating_sub(g.examples.len()) {
    0 => String::new(),
    k => format!(", +{k} more"),
  };
  format!(
    "{head} for all {total} values of {}: {}{more}",
    g.vars.join(", "),
    values.join(", ")
  )
}

fn stored_label(goal: &TriplePattern) -> String {
  format!("stored facts for {}", pattern_text(goal))
}

fn list_or_none(xs: &[String]) -> String {
  if xs.is_empty() {
    "none".into()
  } else {
    xs.join(", ")
  }
}
