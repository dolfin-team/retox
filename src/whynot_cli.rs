//! `retox whynot` and the REPL `whynot` / `expand` / `more` / `allfail`: the
//! lazy why-not tree ([`why_not`](ReasoningDataset::why_not)) as numbered
//! text lines, laid out like `explain` proofs ([`crate::proof_render`]).
//!
//! ```text
//! ✗ :alice :canVote true                 is not derivable from current data and rules
//! ├─ 1 stored facts for :alice :canVote true    [expand 1]
//! └─ 2 rule voter                               rule failed
//!    │  rule voter: body has no solution, …
//!    │  ✓ ?x :age ?a
//!    └─ 2.1 conjunct 2 with ?a = 15             [expand 2.1]
//! ```
//!
//! A node is numbered by its 1-based path of child indices, 961's child order,
//! never re-sorted: a number names the same node before and after any
//! `expand`. Only opened nodes are computed (one `why_not_expand` each).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use oxrdf::Triple;
use serde_json::{Value, json};

use crate::engine::explain::why_not::NOT_DERIVABLE;
use crate::engine::origin::GraphOrigins;
use crate::model::dataset::Dataset;
use crate::model::prefix_map::PrefixMap;
use crate::model::reasoning_dataset::{ReasoningDataset, ReasoningError};
use crate::proof_render::{Line, align, branch, cont};
use crate::{
  FailKind, FailNode, Step, WhyNot, WhyNotOptions, WhyNotQuery, parse_triple_terms, render_proof,
};

/// 1-based child indices from the root; `[]` is the root.
pub type NodePath = Vec<usize>;

pub const CMD_WHYNOT: &str = "whynot";
pub const CMD_EXPAND: &str = "expand";
pub const CMD_MORE: &str = "more";
pub const CMD_ALLFAIL: &str = "allfail";
pub const COMMANDS: [&str; 4] = [CMD_WHYNOT, CMD_EXPAND, CMD_MORE, CMD_ALLFAIL];

/// `retox whynot --depth` default.
pub const DEFAULT_DEPTH: usize = 3;

/// REPL commands that never change the data a why-not tree was built from.
/// Any other command discards the tree (default-discard: a new mutating
/// command needs no registration).
pub const READONLY_CMDS: &[&str] = &[
  CMD_WHYNOT,
  CMD_EXPAND,
  CMD_MORE,
  CMD_ALLFAIL,
  "",
  "why",
  "query",
  "select",
  "ask",
  "dump",
  "d",
  "dump-inferred",
  "types",
  "t",
  "stats",
  "count",
  "prefixes",
  "help",
  "h",
  "?",
  "quit",
  "exit",
  "q",
];

const ROOT_MARK: &str = "✗";
const HELD_MARK: &str = "✓";

/// Whether REPL command `cmd` invalidates the current why-not tree.
pub fn should_discard(cmd: &str) -> bool {
  !READONLY_CMDS.contains(&cmd)
}

/// One-line REPL help for each command, aligned like `format_repl_help`.
pub fn repl_help() -> String {
  [
    (
      format!("{CMD_WHYNOT} <s> <p> <o>"),
      "Why a triple is not derived (failure tree)",
    ),
    (
      format!("{CMD_EXPAND} <path>"),
      "Open node <path> (e.g. 2.1) of the why-not tree",
    ),
    (
      format!("{CMD_MORE} <path>"),
      "Open a '+k more' line: every branch of the group",
    ),
    (
      format!("{CMD_ALLFAIL} <path>"),
      "Rule node <path>: list every failing conjunct",
    ),
  ]
  .iter()
  .map(|(c, h)| format!("    {c:<28}{h}"))
  .collect::<Vec<_>>()
  .join("\n")
}

/// `"2.1"` → `[2, 1]`.
pub fn parse_path(s: &str) -> Result<NodePath, String> {
  s.split('.')
    .map(|n| n.parse::<usize>().ok().filter(|&n| n > 0))
    .collect::<Option<_>>()
    .ok_or_else(|| format!("bad path '{s}': expected e.g. 2 or 2.1"))
}

fn num(p: &[usize]) -> String {
  p.iter().map(usize::to_string).collect::<Vec<_>>().join(".")
}

pub fn expand_hint(p: &[usize]) -> String {
  format!("[{CMD_EXPAND} {}]", num(p))
}

pub fn more_hint(p: &[usize]) -> String {
  format!("[{CMD_MORE} {}]", num(p))
}

/// The answer for a derivable triple, REPL and CLI alike.
pub fn derivable_msg(px: &PrefixMap, t: &Triple) -> String {
  format!("derivable — use: why {}", px.compact_triple(t))
}

pub fn derivable_json(px: &PrefixMap, t: &Triple) -> Value {
  json!({ "derivable": true, "use": format!("why {}", px.compact_triple(t)) })
}

/// 0-based indices of the "+k more" children of a rule node: 961 lists, per
/// group, its example rows then one "+k more" stub when `more > 0`.
fn more_slots(kind: &FailKind) -> Vec<usize> {
  let FailKind::RuleFailed { groups, .. } = kind else {
    return vec![];
  };
  let mut i = 0;
  let mut out = vec![];
  for g in groups {
    i += g.examples.len();
    if g.more > 0 {
      out.push(i);
      i += 1;
    }
  }
  out
}

/// A why-not tree and which of its nodes are open. Holds no engine: every
/// call that computes a node takes the dataset the tree was started on.
pub struct WhyNotSession {
  goal: Triple,
  query: WhyNotQuery,
  /// The computed (= open) nodes; the root is always there.
  nodes: BTreeMap<NodePath, FailNode>,
  /// Rule nodes switched to [`BlameMode::AllFailing`](crate::BlameMode::AllFailing).
  all_fail: BTreeSet<NodePath>,
}

impl WhyNotSession {
  /// The root of `goal`'s tree, or `None` when it is derivable. An engine
  /// error (`NoFixpoint`) stays `Err`, never "not derivable".
  pub fn start<D: Dataset>(
    eng: &ReasoningDataset<D>,
    goal: &Triple,
  ) -> Result<Option<Self>, ReasoningError<D::Error>> {
    Ok(match eng.why_not(goal)? {
      WhyNot::Derivable { .. } => None,
      WhyNot::NotDerivable(root) => Some(WhyNotSession {
        goal: goal.clone(),
        query: WhyNotQuery::Triple(goal.clone()),
        nodes: BTreeMap::from([(vec![], root)]),
        all_fail: BTreeSet::new(),
      }),
    })
  }

  /// 961's path to `p`, with `AllFailing` after each switched rule node.
  fn steps(&self, p: &[usize]) -> Vec<Step> {
    let mut out = vec![];
    for k in 1..=p.len() {
      out.push(Step::Child(p[k - 1] - 1));
      if self.all_fail.contains(&p[..k]) {
        out.push(Step::AllFailing);
      }
    }
    out
  }

  /// Computes `p` and its ancestors where not yet open.
  fn open<D: Dataset>(
    &mut self,
    eng: &ReasoningDataset<D>,
    p: &[usize],
  ) -> Result<&FailNode, String> {
    for k in 1..=p.len() {
      let here = &p[..k];
      if self.nodes.contains_key(here) {
        continue;
      }
      let parent = &p[..k - 1];
      let stubs = &self.nodes[parent].children;
      match stubs.get(p[k - 1] - 1) {
        None if stubs.is_empty() => {
          return Err(format!(
            "no node {} (node {} has no children)",
            num(here),
            num(parent)
          ));
        }
        None => {
          let (mut a, mut b) = (parent.to_vec(), parent.to_vec());
          a.push(1);
          b.push(stubs.len());
          return Err(format!(
            "no node {} (try one of: {}..{})",
            num(here),
            num(&a),
            num(&b)
          ));
        }
        Some(s) if !s.expandable => {
          return Err(format!("node {} has nothing to expand", num(here)));
        }
        Some(_) => {}
      }
      let n = eng
        .why_not_expand(&self.query, &self.steps(here), &WhyNotOptions::default())
        .map_err(|e| format!("Error: {e}"))?;
      self.nodes.insert(here.to_vec(), n);
    }
    Ok(&self.nodes[p])
  }

  pub fn expand<D: Dataset>(
    &mut self,
    eng: &ReasoningDataset<D>,
    p: &[usize],
  ) -> Result<(), String> {
    self.open(eng, p).map(|_| ())
  }

  /// Opens the "+k more" line `p`: the whole group.
  pub fn more<D: Dataset>(&mut self, eng: &ReasoningDataset<D>, p: &[usize]) -> Result<(), String> {
    let Some((&last, parent)) = p.split_last() else {
      return Err(format!("the root is not a '+k more' line"));
    };
    let parent = self.open(eng, parent)?;
    if !more_slots(&parent.kind).contains(&(last - 1)) {
      return Err(format!("node {} is not a '+k more' line", num(p)));
    }
    self.expand(eng, p)
  }

  /// Switches rule node `p` to "all that fail". Only nodes below `p` are
  /// dropped, so every other number keeps its node.
  pub fn all_fail<D: Dataset>(
    &mut self,
    eng: &ReasoningDataset<D>,
    p: &[usize],
  ) -> Result<(), String> {
    if !matches!(self.open(eng, p)?.kind, FailKind::RuleFailed { .. }) {
      return Err(format!(
        "node {} is not a rule node; {CMD_ALLFAIL} applies to rule nodes",
        num(p)
      ));
    }
    let below = |k: &NodePath| k.len() > p.len() && k.starts_with(p);
    self.nodes.retain(|k, _| !below(k) && k != p);
    self.all_fail.retain(|k| !below(k));
    self.all_fail.insert(p.to_vec());
    self.expand(eng, p)
  }

  /// Opens every node with `1 <= path.len() < depth` (depth 1 = top level
  /// only), never computing a deeper one. "+k more" lines stay closed.
  pub fn open_to_depth<D: Dataset>(
    &mut self,
    eng: &ReasoningDataset<D>,
    depth: usize,
    all_fail_everywhere: bool,
  ) -> Result<(), String> {
    let mut queue = VecDeque::from([vec![]]);
    while let Some(p) = queue.pop_front() {
      if p.len() + 1 >= depth {
        continue;
      }
      let n = &self.nodes[&p];
      let skip = more_slots(&n.kind);
      let kids: Vec<usize> = (0..n.children.len())
        .filter(|i| n.children[*i].expandable && !skip.contains(i))
        .map(|i| i + 1)
        .collect();
      for i in kids {
        let mut c = p.clone();
        c.push(i);
        // ponytail: a rule node is computed twice under --all-fail (its kind
        // is known only once built); pass the mode down if that shows up.
        if matches!(self.open(eng, &c)?.kind, FailKind::RuleFailed { .. }) && all_fail_everywhere {
          self.all_fail(eng, &c)?;
        }
        queue.push_back(c);
      }
    }
    Ok(())
  }

  /// One document: 961's root node, each open child's node under its stub's
  /// `"node"` key. Computes nothing.
  pub fn to_json(&self) -> Value {
    json!({ "goal": self.goal.to_string(), "tree": self.json_at(&vec![]) })
  }

  fn json_at(&self, p: &NodePath) -> Value {
    let mut v = serde_json::to_value(&self.nodes[p]).expect("FailNode serializes");
    if let Some(kids) = v["children"].as_array_mut() {
      for (i, k) in kids.iter_mut().enumerate() {
        let mut c = p.clone();
        c.push(i + 1);
        if self.nodes.contains_key(&c) {
          k["node"] = self.json_at(&c);
        }
      }
    }
    v
  }

  /// The whole tree (`at` = root) or the open subtree at `at`, numbers always
  /// absolute.
  pub fn render(&self, px: &PrefixMap, origins: &GraphOrigins, at: &[usize]) -> String {
    let mut out = vec![];
    match at.split_last() {
      None => {
        // 961's goal text: literals by their lexical value, like the lines below.
        let goal = match &self.nodes[at].kind {
          FailKind::Goal { goal } => px.compact_text(goal),
          _ => px.compact_triple(&self.goal),
        };
        out.push((format!("{ROOT_MARK} {goal}"), Some(NOT_DERIVABLE.into())));
        self.kids(px, origins, at, "", &mut out);
      }
      Some((&i, parent)) => {
        let head = format!(
          "{} {}",
          num(at),
          px.compact_text(&self.nodes[parent].children[i - 1].label)
        );
        self.emit(px, origins, at, head, "", "", &mut out);
      }
    }
    align(out)
  }

  /// Node `p`'s line(s): `pre` starts its first line, `sub` the lines below.
  fn emit(
    &self,
    px: &PrefixMap,
    origins: &GraphOrigins,
    p: &[usize],
    head: String,
    pre: &str,
    sub: &str,
    out: &mut Vec<Line>,
  ) {
    let Some(n) = self.nodes.get(p) else {
      out.push((format!("{pre}{head}"), self.hint(p)));
      return;
    };
    out.push((format!("{pre}{head}"), Some(n.kind.tag().into())));
    let ind = cont(sub, n.children.is_empty());
    for (text, tag) in details(n, px, origins) {
      out.push((format!("{ind}{text}"), tag));
    }
    self.kids(px, origins, p, sub, out);
  }

  fn kids(
    &self,
    px: &PrefixMap,
    origins: &GraphOrigins,
    p: &[usize],
    sub: &str,
    out: &mut Vec<Line>,
  ) {
    let stubs = &self.nodes[p].children;
    for (i, s) in stubs.iter().enumerate() {
      let last = i + 1 == stubs.len();
      let c = [p, &[i + 1]].concat();
      let head = format!("{} {}", num(&c), px.compact_text(&s.label));
      self.emit(
        px,
        origins,
        &c,
        head,
        &branch(sub, last),
        &cont(sub, last),
        out,
      );
    }
  }

  /// The tag of closed node `p`: how to open it, if it can be.
  fn hint(&self, p: &[usize]) -> Option<String> {
    let (&i, parent) = p.split_last()?;
    let parent = &self.nodes[parent];
    if more_slots(&parent.kind).contains(&(i - 1)) {
      Some(more_hint(p))
    } else {
      parent.children[i - 1].expandable.then(|| expand_hint(p))
    }
  }
}

/// The lines under an open node's head: 961's summary, then what its kind lists.
fn details(n: &FailNode, px: &PrefixMap, origins: &GraphOrigins) -> Vec<Line> {
  let mut v: Vec<Line> = vec![(px.compact_text(&n.summary), None)];
  match &n.kind {
    FailKind::NoFact { near_misses, .. } => v.extend(near_misses.iter().map(|m| {
      (
        format!("near miss: {}", px.compact_text(&m.triple)),
        Some(format!("[{}]", origins.relabel(&m.origin))),
      )
    })),
    FailKind::RuleFailed { groups, .. } => {
      let mut seen = BTreeSet::new();
      for (i, t) in groups.iter().flat_map(|g| &g.succeeded) {
        if seen.insert(*i) {
          v.push((format!("{HELD_MARK} {}", px.compact_text(t)), None));
        }
      }
    }
    FailKind::Inapplicable { rules } => v.extend(rules.iter().map(|r| (format!("rule {r}"), None))),
    FailKind::NegationBlocked { proofs, .. } => {
      for pr in proofs {
        v.extend(
          render_proof(pr, px, &|g| origins.origin(g))
            .lines()
            .map(|l| (l.to_string(), None)),
        );
      }
    }
    _ => {}
  }
  v
}

/// The REPL side: the current tree, dropped whenever the data may change.
#[derive(Default)]
pub struct WhyNotRepl {
  session: Option<WhyNotSession>,
  /// A tree was dropped by a data change (for the message).
  discarded: bool,
}

impl WhyNotRepl {
  /// Output of REPL command `cmd` with arguments `rest`, `None` if `cmd` is
  /// not a why-not command.
  pub fn handle<D: Dataset>(
    &mut self,
    cmd: &str,
    rest: &str,
    eng: &mut ReasoningDataset<D>,
    px: &PrefixMap,
  ) -> Option<String> {
    if !COMMANDS.contains(&cmd) {
      return None;
    }
    if cmd == CMD_WHYNOT {
      return Some(self.whynot(rest, eng, px));
    }
    let Some(s) = self.session.as_mut() else {
      return Some(if self.discarded {
        format!("why-not tree discarded (data changed): run '{CMD_WHYNOT} <s> <p> <o>' again")
      } else {
        format!("no why-not tree: run '{CMD_WHYNOT} <s> <p> <o>' first")
      });
    };
    let p = match parse_path(rest) {
      Ok(p) => p,
      Err(e) => return Some(e),
    };
    let r = match cmd {
      CMD_EXPAND => s.expand(eng, &p),
      CMD_MORE => s.more(eng, &p),
      _ => s.all_fail(eng, &p),
    };
    Some(match r {
      Ok(()) => s.render(px, &GraphOrigins::default(), &p),
      Err(m) => m,
    })
  }

  fn whynot<D: Dataset>(
    &mut self,
    rest: &str,
    eng: &mut ReasoningDataset<D>,
    px: &PrefixMap,
  ) -> String {
    if rest.is_empty() {
      return format!("Usage: {CMD_WHYNOT} <subject> <predicate> <object>");
    }
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let goal = match parse_triple_terms(&toks, px) {
      Ok(t) => t,
      Err(e) => return format!("Parse error: {e}"),
    };
    if !eng.indices_ready() {
      if let Err(e) = eng.prepare_indices() {
        return format!("Error: {e}");
      }
    }
    self.discarded = false;
    self.session = None;
    match WhyNotSession::start(eng, &goal) {
      Ok(None) => derivable_msg(px, &goal),
      Ok(Some(s)) => self
        .session
        .insert(s)
        .render(px, &GraphOrigins::default(), &[]),
      Err(e) => format!("Error: {e}"),
    }
  }

  /// Drops the tree (the data it was built from changed).
  pub fn discard(&mut self) {
    if self.session.take().is_some() {
      self.discarded = true;
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::engine::origin::Origin;
  use crate::model::dataset::InMemoryDataset;
  use crate::{BlameMode, ChildStub, Group, NearMiss, Row, load_files_as_graphs, load_n3_rules};
  use oxrdf::{Literal, NamedNode};

  const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/whynot/");

  fn fixture() -> (ReasoningDataset<InMemoryDataset>, PrefixMap) {
    let mut px = PrefixMap::new();
    let (ds, _) = load_files_as_graphs(&[format!("{FIX}people.ttl")], &mut px).unwrap();
    let (rules, _) = load_n3_rules(&format!("{FIX}rules.n3")).unwrap();
    let mut r = ReasoningDataset::new(ds).unwrap();
    r.add_rules(rules).unwrap();
    (r, px)
  }

  fn stub(label: &str) -> ChildStub {
    ChildStub {
      label: label.into(),
      expandable: true,
    }
  }

  fn node(summary: &str, kind: FailKind, children: Vec<ChildStub>) -> FailNode {
    FailNode {
      summary: summary.into(),
      kind,
      children,
    }
  }

  #[test]
  fn whynot_parse_path() {
    assert_eq!(parse_path("2.1").unwrap(), vec![2, 1]);
    for bad in ["", "0", "a", "2.", "2..1"] {
      assert!(
        parse_path(bad)
          .unwrap_err()
          .contains("expected e.g. 2 or 2.1"),
        "{bad}"
      );
    }
  }

  #[test]
  fn whynot_hints_use_cmd_consts() {
    assert_eq!(expand_hint(&[2, 1]), format!("[{CMD_EXPAND} 2.1]"));
    assert_eq!(more_hint(&[3]), format!("[{CMD_MORE} 3]"));
  }

  #[test]
  fn whynot_default_discard() {
    for c in [
      "assert",
      "add",
      "+",
      "reason",
      "run",
      "r",
      "materialize",
      "reset",
      "rule",
      "load",
      "scenario",
      "rdfs",
      "owl",
      "custom",
      "engine",
      "all",
      "somefuturecmd",
    ] {
      assert!(should_discard(c), "{c}");
    }
    for c in [
      "query", "select", "why", "dump", "help", "whynot", "expand", "more", "allfail", "",
    ] {
      assert!(!should_discard(c), "{c}");
    }
  }

  #[test]
  fn whynot_render_snapshot() {
    let mut px = PrefixMap::new();
    px.add("", "http://e/");
    let mut origins = GraphOrigins::default();
    origins.insert("urn:g:people", Origin::File("people.ttl".into()));
    let goal = Triple::new(
      NamedNode::new("http://e/alice").unwrap(),
      NamedNode::new("http://e/canVote").unwrap(),
      Literal::from(true),
    );
    let g = "<http://e/alice> <http://e/canVote> true";
    let root = node(
      &format!("{g} {NOT_DERIVABLE}"),
      FailKind::Goal { goal: g.into() },
      vec![
        stub(&format!("stored facts for {g}")),
        stub("rule voter"),
        stub("2 rules not applicable"),
      ],
    );
    let no_fact = node(
      &format!("no stored fact matches {g} (1 near misses)"),
      FailKind::NoFact {
        goal: g.into(),
        near_misses: vec![NearMiss {
          triple: "<http://e/alice> <http://e/canVote> false".into(),
          matched: [true, true, false],
          origin: Origin::Graph("urn:g:people".into()),
        }],
      },
      vec![],
    );
    let rule = node(
      "rule voter: body has no solution",
      FailKind::RuleFailed {
        rule: "voter".into(),
        head_bindings: vec![],
        mode: BlameMode::FirstFailing,
        groups: vec![Group {
          conjunct: 1,
          conjunct_text: "?a > 18".into(),
          succeeded: vec![(0, "?x <http://e/age> ?a".into())],
          vars: vec!["?a".into()],
          examples: vec![Row {
            bindings: vec![("?a".into(), "15".into())],
          }],
          more: 0,
        }],
        earlier: 0,
        truncated: false,
      },
      vec![stub("conjunct 2 with ?a = 15")],
    );
    let builtin = node(
      "15 > 18 does not hold",
      FailKind::BuiltinFalse {
        call: "math:greaterThan".into(),
        args: vec!["15".into()],
        output: "18".into(),
        text: "15 > 18".into(),
      },
      vec![],
    );
    let s = WhyNotSession {
      goal: goal.clone(),
      query: WhyNotQuery::Triple(goal),
      nodes: BTreeMap::from([
        (vec![], root),
        (vec![1], no_fact),
        (vec![2], rule),
        (vec![2, 1], builtin),
      ]),
      all_fail: BTreeSet::new(),
    };
    let out = s.render(&px, &origins, &[]);
    let expected = "\
✗ :alice :canVote true                      is not derivable from current data and rules
├─ 1 stored facts for :alice :canVote true  no stored fact
│     no stored fact matches :alice :canVote true (1 near misses)
│     near miss: :alice :canVote false      [file people.ttl]
├─ 2 rule voter                             rule failed
│  │  rule voter: body has no solution
│  │  ✓ ?x :age ?a
│  └─ 2.1 conjunct 2 with ?a = 15           builtin false
│        15 > 18 does not hold
└─ 3 2 rules not applicable                 [expand 3]";
    assert_eq!(out, expected, "\n{out}");
    // A subtree keeps absolute numbers.
    assert!(s.render(&px, &origins, &[2]).contains("└─ 2.1 conjunct 2"));
  }

  const ALICE: &str = ":alice :canVote true";

  fn alice(px: &PrefixMap) -> Triple {
    parse_triple_terms(&ALICE.split(' ').collect::<Vec<_>>(), px).unwrap()
  }

  fn started() -> (ReasoningDataset<InMemoryDataset>, PrefixMap, WhyNotSession) {
    let (mut r, px) = fixture();
    r.prepare_indices().unwrap();
    let s = WhyNotSession::start(&r, &alice(&px))
      .unwrap()
      .expect("not derivable");
    (r, px, s)
  }

  #[test]
  fn whynot_unknown_path_is_error() {
    let (r, _, mut s) = started();
    assert!(
      s.expand(&r, &[9])
        .unwrap_err()
        .contains("no node 9 (try one of: 1..3)")
    );
    assert!(s.expand(&r, &[2, 7]).unwrap_err().contains("no node 2.7"));
  }

  #[test]
  fn whynot_allfail_non_rule_is_error() {
    let (r, _, mut s) = started();
    assert!(
      s.all_fail(&r, &[1])
        .unwrap_err()
        .contains("not a rule node")
    );
    assert!(
      s.more(&r, &[1])
        .unwrap_err()
        .contains("not a '+k more' line")
    );
  }

  #[test]
  fn whynot_numbering_stable() {
    let (r, px, mut s) = started();
    let o = GraphOrigins::default();
    let line3 = |out: &str| {
      out
        .lines()
        .find(|l| l.contains("3 rule"))
        .map(|l| l.trim_end().to_string())
    };
    let before = line3(&s.render(&px, &o, &[]));
    s.expand(&r, &[2]).unwrap();
    assert!(before.is_some());
    assert_eq!(
      before.map(|l| l.split_whitespace().take(4).collect::<Vec<_>>().join(" ")),
      line3(&s.render(&px, &o, &[])).map(|l| l
        .split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" "))
    );
  }

  #[test]
  fn whynot_allfail_purges_below() {
    let (r, _, mut s) = started();
    s.expand(&r, &[3, 1]).unwrap();
    s.expand(&r, &[2, 1]).unwrap();
    s.all_fail(&r, &[3]).unwrap();
    assert!(!s.nodes.contains_key(&vec![3, 1]), "below 3 purged");
    assert!(s.nodes.contains_key(&vec![2, 1]), "elsewhere kept");
    assert!(s.all_fail.contains(&vec![3]));
    let FailKind::RuleFailed { mode, .. } = s.nodes[&vec![3]].kind else {
      panic!()
    };
    assert_eq!(mode, BlameMode::AllFailing);
  }

  #[test]
  fn whynot_depth_lazy() {
    let (r, _, mut s) = started();
    s.open_to_depth(&r, 1, false).unwrap();
    assert_eq!(s.nodes.len(), 1, "depth 1: root only");
    s.open_to_depth(&r, 2, false).unwrap();
    assert!(s.nodes.keys().all(|k| k.len() < 2), "{:?}", s.nodes.keys());
    assert!(s.nodes.len() > 1);
    // to_json computes nothing: closed children carry no "node".
    let n = s.nodes.len();
    let j = s.to_json();
    assert_eq!(s.nodes.len(), n);
    assert!(
      j["tree"]["children"][1]["node"]["children"][0]
        .get("node")
        .is_none()
    );
  }

  #[test]
  fn whynot_repl_expand() {
    let (mut r, px) = fixture();
    let mut repl = WhyNotRepl::default();
    let top = repl.handle(CMD_WHYNOT, ALICE, &mut r, &px).unwrap();
    assert!(top.contains("[expand 2]"), "{top}");
    assert!(!top.contains("15 > 18"));
    let out = repl.handle(CMD_EXPAND, "2.1", &mut r, &px).unwrap();
    assert!(out.contains("15 > 18"), "{out}");
    assert!(repl.handle("dump", "", &mut r, &px).is_none());
  }

  #[test]
  fn whynot_discarded_after_mutation() {
    let (mut r, px) = fixture();
    let mut repl = WhyNotRepl::default();
    assert!(
      repl
        .handle(CMD_EXPAND, "2", &mut r, &px)
        .unwrap()
        .contains("no why-not tree")
    );
    repl.handle(CMD_WHYNOT, ALICE, &mut r, &px);
    repl.discard();
    assert!(
      repl
        .handle(CMD_EXPAND, "2", &mut r, &px)
        .unwrap()
        .contains("discarded (data changed)")
    );
    repl.handle(CMD_WHYNOT, ALICE, &mut r, &px);
    assert!(
      repl
        .handle(CMD_EXPAND, "2", &mut r, &px)
        .unwrap()
        .contains("2 rule")
    );
  }

  #[test]
  fn whynot_derivable_message() {
    let (mut r, px) = fixture();
    let mut repl = WhyNotRepl::default();
    let out = repl
      .handle(CMD_WHYNOT, ":bob :canVote true", &mut r, &px)
      .unwrap();
    assert!(
      out.starts_with("derivable — use: why :bob :canVote"),
      "{out}"
    );
    assert!(repl.session.is_none());
  }

  #[test]
  fn whynot_engine_error_not_derivable() {
    // Without indices `why_not` errors; the error never reads "not derivable".
    let (r, px) = fixture();
    let Err(e) = WhyNotSession::start(&r, &alice(&px)) else {
      panic!("expected Err")
    };
    assert!(!e.to_string().contains("not derivable"), "{e}");
  }
}
