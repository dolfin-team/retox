//! The serializable why-not tree. Terms are N-Triples strings (literals by
//! their lexical value), so the CLI `--json`, Agrafe and MCP render it as is.

use serde::{Deserialize, Serialize};

use crate::engine::explain::{ClosureKind, Proof};
use crate::engine::origin::Origin;
use crate::model::pattern::Bindings;
use crate::rules::model::Condition;
use oxrdf::Triple;

use super::{DEFAULT_EXAMPLES, DEFAULT_MAX_BRANCHES, DEFAULT_NEAR_MISSES};

/// The answer of [`why_not`](crate::model::reasoning_dataset::ReasoningDataset::why_not).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WhyNot {
  /// The triple is derivable: no failure tree, ask `explain(&triple)` for
  /// its proofs.
  Derivable { triple: String },
  /// The root of the failure tree.
  NotDerivable(FailNode),
}

/// One node of the failure tree. Its children are stubs: each is built only
/// by a further [`why_not_expand`](crate::model::reasoning_dataset::ReasoningDataset::why_not_expand)
/// with [`Step::Child`] of its index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailNode {
  /// One line, worded "not derivable from current data and rules".
  pub summary: String,
  pub kind: FailKind,
  pub children: Vec<ChildStub>,
}

/// A child not computed yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChildStub {
  pub label: String,
  /// `false` for an information-only line (branches that died earlier).
  pub expandable: bool,
}

/// One step of a path from the root.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Step {
  /// The child of that index.
  Child(usize),
  /// On a rule node: the same rule in [`BlameMode::AllFailing`].
  AllFailing,
}

/// Which conjuncts a rule node blames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlameMode {
  /// The engine's order: each branch blames the conjunct it died at.
  FirstFailing,
  /// Each conjunct tested alone under the head bindings.
  AllFailing,
}

/// Caps of a why-not walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhyNotOptions {
  /// Example rows shown per group before "+k more".
  pub examples: usize,
  /// Near misses per pair of matching positions.
  pub near_misses: usize,
  /// Branches one rule replay records before it stops (`truncated`).
  pub max_branches: usize,
}

impl Default for WhyNotOptions {
  fn default() -> Self {
    WhyNotOptions {
      examples: DEFAULT_EXAMPLES,
      near_misses: DEFAULT_NEAR_MISSES,
      max_branches: DEFAULT_MAX_BRANCHES,
    }
  }
}

/// What a walk starts from.
#[derive(Debug, Clone)]
pub enum WhyNotQuery {
  /// A ground triple.
  Triple(Triple),
  /// "`formula` has no solution under `bindings`": expands an `explain`
  /// [`NotIncludes`](crate::Justification::NotIncludes) leaf, by its rule's
  /// condition.
  NoSolution {
    formula: Vec<Condition>,
    bindings: Bindings,
  },
}

/// What a [`FailNode`] says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FailKind {
  /// A goal (an inner goal may hold variables): its children are the stored
  /// facts, one per candidate rule, and the inapplicable rules.
  Goal { goal: String },
  /// No stored fact matches. `near_misses`: stored facts sharing two of the
  /// three positions of a ground goal.
  NoFact {
    goal: String,
    near_misses: Vec<NearMiss>,
  },
  /// No rule concludes the predicate.
  NoRule { predicate: String },
  /// Rules whose head constants conflict with the goal.
  Inapplicable { rules: Vec<String> },
  /// A rule whose body has no solution. `groups`: the failing branches by
  /// the conjunct they died at (furthest progress only, in
  /// [`BlameMode::FirstFailing`]); `earlier`: branches that died before.
  RuleFailed {
    rule: String,
    head_bindings: Vec<(String, String)>,
    mode: BlameMode,
    groups: Vec<Group>,
    earlier: usize,
    truncated: bool,
  },
  /// A "+k more" line expanded: every row of the group, `more == 0`.
  Group(Group),
  /// A builtin check that does not hold, with its values.
  BuiltinFalse {
    call: String,
    args: Vec<String>,
    output: String,
    text: String,
  },
  /// `log:notIncludes { F }` blocked: `F` has the solution `solution`,
  /// proven by `proofs` (one per pattern of `F`).
  NegationBlocked {
    formula: String,
    solution: Vec<(String, String)>,
    proofs: Vec<Proof>,
  },
  /// An aggregate whose value does not meet the requirement, or has none.
  AggregateFailed {
    op: String,
    value: Option<String>,
    set_size: usize,
    requirement: String,
    reason: String,
  },
  /// The goal is an ancestor of itself: it depends only on itself.
  Circular { goal: String },
  /// An index closure from `start` reaches `reached` (`more` not listed),
  /// never `target`.
  ClosureMissing {
    kind: ClosureKind,
    start: Vec<String>,
    reached: Vec<String>,
    more: usize,
    target: String,
  },
  /// No walk of `path` from `subject` to `object`.
  PathFailed {
    subject: String,
    path: String,
    object: String,
  },
  /// A `log:forAllIn` with a domain row its body does not extend.
  QuantifierFailed { text: String },
  /// No conjunct could run: builtins whose inputs `needs` never bind.
  Stuck { conjunct: usize, needs: Vec<String> },
  /// [`BlameMode::AllFailing`]: the conjunct needs `needs`, bound only by
  /// other conjuncts.
  Untestable { conjunct: usize, needs: Vec<String> },
}

impl FailKind {
  /// Short kind word for a renderer's tag column.
  pub fn tag(&self) -> &'static str {
    match self {
      FailKind::Goal { .. } => "goal",
      FailKind::NoFact { .. } => "no stored fact",
      FailKind::NoRule { .. } => "no rule",
      FailKind::Inapplicable { .. } => "rules not applicable",
      FailKind::RuleFailed { .. } => "rule failed",
      FailKind::Group(_) => "group",
      FailKind::BuiltinFalse { .. } => "builtin false",
      FailKind::NegationBlocked { .. } => "negation blocked",
      FailKind::AggregateFailed { .. } => "aggregate",
      FailKind::Circular { .. } => "circular",
      FailKind::ClosureMissing { .. } => "closure",
      FailKind::PathFailed { .. } => "path",
      FailKind::QuantifierFailed { .. } => "quantifier",
      FailKind::Stuck { .. } => "stuck",
      FailKind::Untestable { .. } => "untestable",
    }
  }
}

/// A stored fact close to a missing one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearMiss {
  pub triple: String,
  /// Which of subject, predicate, object equal the goal's.
  pub matched: [bool; 3],
  /// [`Origin::fallback`] of its graph; relabel with
  /// [`GraphOrigins::relabel`](crate::GraphOrigins::relabel).
  pub origin: Origin,
}

/// Branches of a rule that died at the same conjunct.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Group {
  /// 0-based body index (summaries count from 1).
  pub conjunct: usize,
  pub conjunct_text: String,
  /// The conjuncts that held before, in engine order.
  pub succeeded: Vec<(usize, String)>,
  /// The failing conjunct's variables bound by earlier conjuncts.
  pub vars: Vec<String>,
  pub examples: Vec<Row>,
  pub more: usize,
}

/// The values of a group's `vars` on one branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
  pub bindings: Vec<(String, String)>,
}
