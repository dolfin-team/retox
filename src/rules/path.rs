//! SPARQL property paths (`p+`, `p*`, `p?`, `p1|p2`, `p1/p2`, `^p`, `!(p|^q)`)
//! and their Thompson automaton.
//!
//! A [`PropertyPath`] is compiled once into an [`Nfa`] whose edges are labelled
//! with single graph steps ([`Label`]). Evaluation walks `(node, state)` pairs;
//! the NFA itself is plain owned data so it can be shared behind an `Arc`.

use oxrdf::NamedNode;
use std::fmt;

/// A property path expression.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PropertyPath {
  /// A single predicate `p`.
  Iri(NamedNode),
  /// `^x`: `x` traversed object-to-subject.
  Inverse(Box<PropertyPath>),
  /// `x1/x2/…`; an empty sequence matches zero length.
  Seq(Vec<PropertyPath>),
  /// `x1|x2|…`; an empty alternative matches nothing.
  Alt(Vec<PropertyPath>),
  /// `x+`
  OneOrMore(Box<PropertyPath>),
  /// `x*`
  ZeroOrMore(Box<PropertyPath>),
  /// `x?`
  ZeroOrOne(Box<PropertyPath>),
  /// `!(p|^q|…)`: one step over any predicate not listed (see [`Label::matches`]).
  NegSet { fwd: Vec<NamedNode>, inv: Vec<NamedNode> },
}

impl PropertyPath {
  /// True when the path matches a zero-length walk (a node to itself).
  pub fn nullable(&self) -> bool {
    match self {
      PropertyPath::Iri(_) | PropertyPath::NegSet { .. } => false,
      PropertyPath::ZeroOrMore(_) | PropertyPath::ZeroOrOne(_) => true,
      PropertyPath::Inverse(x) | PropertyPath::OneOrMore(x) => x.nullable(),
      PropertyPath::Seq(parts) => parts.iter().all(PropertyPath::nullable),
      PropertyPath::Alt(parts) => parts.iter().any(PropertyPath::nullable),
    }
  }

  /// Every predicate IRI the path mentions, deduplicated in first-seen order.
  pub fn iris(&self) -> Vec<NamedNode> {
    fn walk(p: &PropertyPath, out: &mut Vec<NamedNode>) {
      let mut push = |n: &NamedNode| {
        if !out.contains(n) {
          out.push(n.clone());
        }
      };
      match p {
        PropertyPath::Iri(n) => push(n),
        PropertyPath::NegSet { fwd, inv } => fwd.iter().chain(inv).for_each(push),
        PropertyPath::Inverse(x)
        | PropertyPath::OneOrMore(x)
        | PropertyPath::ZeroOrMore(x)
        | PropertyPath::ZeroOrOne(x) => walk(x, out),
        PropertyPath::Seq(parts) | PropertyPath::Alt(parts) => {
          parts.iter().for_each(|x| walk(x, out))
        }
      }
    }
    let mut out = Vec::new();
    walk(self, &mut out);
    out
  }

  /// Thompson construction: one start and one accept state, ε-glued fragments.
  pub fn compile(&self) -> Nfa {
    let mut b = Builder { states: 0, edges: Vec::new() };
    let (start, accept) = b.build(self, false);
    Nfa { start, accept, edges: b.edges }
  }
}

// Binding levels, one per grammar non-terminal in rules/n3/n3.lalrpop
// (Path / Seq / Elt / PathPrim). A node prints bare iff its level >= the
// level its context requires; otherwise it is wrapped in `(…)`.
const ALT: u8 = 0; // Path = Seq ("|" Seq)*
const SEQ: u8 = 1; // Seq  = Elt ("/" Elt)*
const ELT: u8 = 2; // Elt  = PathPrim [+*?] | "^" Elt
const PRIM: u8 = 3; // PathPrim = IRI | "!" … | "(" Path ")"

/// SPARQL/N3 property-path text, IRIs as `<iri>`: `^<p>+`, `(<a>|<b>)/<c>`,
/// `!(<p>|^<q>)`. Parentheses only where the grammar's precedence needs them
/// (Alt < Seq < `^`/postfix < primary). Trees the parser builds parse back to
/// the same tree. Trees it never builds may not: a one-element `Seq`/`Alt`
/// prints as its element, an empty `Seq`/`Alt` prints `()` and an empty
/// `NegSet` prints `!()`, neither of which parses.
impl fmt::Display for PropertyPath {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    self.fmt_at(f, ALT)
  }
}

/// Writes `v` separated by `sep`, each item printed at level `min`.
fn join(f: &mut fmt::Formatter<'_>, v: &[PropertyPath], sep: &str, min: u8) -> fmt::Result {
  for (k, x) in v.iter().enumerate() {
    if k > 0 {
      f.write_str(sep)?;
    }
    x.fmt_at(f, min)?;
  }
  Ok(())
}

impl PropertyPath {
  /// Level at which this node binds.
  fn prec(&self) -> u8 {
    match self {
      PropertyPath::Seq(v) | PropertyPath::Alt(v) if v.len() == 1 => v[0].prec(),
      PropertyPath::Alt(v) if !v.is_empty() => ALT,
      PropertyPath::Seq(v) if !v.is_empty() => SEQ,
      PropertyPath::Inverse(_)
      | PropertyPath::OneOrMore(_)
      | PropertyPath::ZeroOrMore(_)
      | PropertyPath::ZeroOrOne(_) => ELT,
      // Iri, NegSet, and empty Seq/Alt (printed `()`).
      _ => PRIM,
    }
  }

  /// Prints `self`, parenthesised if it binds looser than `min`.
  fn fmt_at(&self, f: &mut fmt::Formatter<'_>, min: u8) -> fmt::Result {
    if self.prec() < min {
      f.write_str("(")?;
      self.fmt_at(f, ALT)?;
      return f.write_str(")");
    }
    match self {
      PropertyPath::Iri(n) => write!(f, "{n}"),
      PropertyPath::Seq(v) | PropertyPath::Alt(v) if v.is_empty() => f.write_str("()"),
      PropertyPath::Seq(v) | PropertyPath::Alt(v) if v.len() == 1 => v[0].fmt_at(f, min),
      // Nested Alt/Seq keep their parens: the parser flattens `a|b|c`.
      PropertyPath::Alt(v) => join(f, v, "|", SEQ),
      PropertyPath::Seq(v) => join(f, v, "/", ELT),
      // `^` takes a whole Elt; postfix operators take only a primary.
      PropertyPath::Inverse(x) => {
        f.write_str("^")?;
        x.fmt_at(f, ELT)
      }
      PropertyPath::OneOrMore(x) => {
        x.fmt_at(f, PRIM)?;
        f.write_str("+")
      }
      PropertyPath::ZeroOrMore(x) => {
        x.fmt_at(f, PRIM)?;
        f.write_str("*")
      }
      PropertyPath::ZeroOrOne(x) => {
        x.fmt_at(f, PRIM)?;
        f.write_str("?")
      }
      PropertyPath::NegSet { fwd, inv } => {
        let items: Vec<String> =
          fwd.iter().map(NamedNode::to_string).chain(inv.iter().map(|n| format!("^{n}"))).collect();
        write!(f, "!({})", items.join("|"))
      }
    }
  }
}

/// An NFA edge label: one graph step, or ε.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Label {
  /// Subject-to-object along `p`.
  Fwd(NamedNode),
  /// Object-to-subject along `p`.
  Inv(NamedNode),
  /// One step along any predicate outside the sets (SPARQL negated property set).
  Neg { fwd: Vec<NamedNode>, inv: Vec<NamedNode> },
  Eps,
}

impl Label {
  /// The same step taken in the other direction.
  pub fn flipped(&self) -> Label {
    match self {
      Label::Fwd(p) => Label::Inv(p.clone()),
      Label::Inv(p) => Label::Fwd(p.clone()),
      Label::Neg { fwd, inv } => Label::Neg { fwd: inv.clone(), inv: fwd.clone() },
      Label::Eps => Label::Eps,
    }
  }

  /// Whether this label matches a step along `pred`, taken backwards when
  /// `inverse`. `Eps` matches no step.
  ///
  /// `Neg` follows SPARQL: forward steps are allowed when `fwd` is non-empty
  /// or `inv` is empty (`!(p)`, `!(p|^q)`), inverse steps only when `inv` is
  /// non-empty (`!(^q)`, `!(p|^q)`).
  pub fn matches(&self, pred: &NamedNode, inverse: bool) -> bool {
    match self {
      Label::Fwd(p) => !inverse && p == pred,
      Label::Inv(p) => inverse && p == pred,
      Label::Neg { fwd, inv } if inverse => !inv.is_empty() && !inv.contains(pred),
      Label::Neg { fwd, inv } => (!fwd.is_empty() || inv.is_empty()) && !fwd.contains(pred),
      Label::Eps => false,
    }
  }
}

/// A flat NFA: states are `0..n`, edges are `(from, label, to)`.
#[derive(Debug, Clone)]
pub struct Nfa {
  pub start: usize,
  pub accept: usize,
  pub edges: Vec<(usize, Label, usize)>,
}

impl Nfa {
  /// The NFA of the inverse path: accepts each word of `self` read backwards
  /// with every step flipped. Used to evaluate from the object side.
  pub fn reversed(&self) -> Nfa {
    Nfa {
      start: self.accept,
      accept: self.start,
      edges: self.edges.iter().map(|(f, l, t)| (*t, l.flipped(), *f)).collect(),
    }
  }
}

struct Builder {
  states: usize,
  edges: Vec<(usize, Label, usize)>,
}

impl Builder {
  fn state(&mut self) -> usize {
    self.states += 1;
    self.states - 1
  }

  fn eps(&mut self, from: usize, to: usize) {
    self.edges.push((from, Label::Eps, to));
  }

  /// Builds a fragment for `p` and returns its `(start, accept)`. Under `flip`
  /// the fragment matches `^p`: steps are flipped and sequences reversed.
  fn build(&mut self, p: &PropertyPath, flip: bool) -> (usize, usize) {
    let step = |label: Label| if flip { label.flipped() } else { label };
    match p {
      PropertyPath::Iri(n) => {
        let (s, a) = (self.state(), self.state());
        self.edges.push((s, step(Label::Fwd(n.clone())), a));
        (s, a)
      }
      PropertyPath::NegSet { fwd, inv } => {
        let (s, a) = (self.state(), self.state());
        self.edges.push((s, step(Label::Neg { fwd: fwd.clone(), inv: inv.clone() }), a));
        (s, a)
      }
      PropertyPath::Inverse(x) => self.build(x, !flip),
      PropertyPath::Seq(parts) => {
        let s = self.state();
        let mut cur = s;
        let ordered: Box<dyn Iterator<Item = &PropertyPath>> =
          if flip { Box::new(parts.iter().rev()) } else { Box::new(parts.iter()) };
        for x in ordered {
          let (ps, pa) = self.build(x, flip);
          self.eps(cur, ps);
          cur = pa;
        }
        (s, cur)
      }
      PropertyPath::Alt(parts) => {
        let (s, a) = (self.state(), self.state());
        for x in parts {
          let (ps, pa) = self.build(x, flip);
          self.eps(s, ps);
          self.eps(pa, a);
        }
        (s, a)
      }
      PropertyPath::OneOrMore(x) | PropertyPath::ZeroOrMore(x) | PropertyPath::ZeroOrOne(x) => {
        let (s, a) = (self.state(), self.state());
        let (ps, pa) = self.build(x, flip);
        self.eps(s, ps);
        self.eps(pa, a);
        if !matches!(p, PropertyPath::ZeroOrOne(_)) {
          self.eps(pa, ps);
        }
        if !matches!(p, PropertyPath::OneOrMore(_)) {
          self.eps(s, a);
        }
        (s, a)
      }
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::collections::HashSet;
  use PropertyPath::*;

  const EX: &str = "http://example.org/";

  fn n(local: &str) -> NamedNode {
    NamedNode::new(format!("{EX}{local}")).unwrap()
  }
  fn i(local: &str) -> PropertyPath {
    Iri(n(local))
  }
  fn inv(x: PropertyPath) -> PropertyPath {
    Inverse(Box::new(x))
  }
  fn plus(x: PropertyPath) -> PropertyPath {
    OneOrMore(Box::new(x))
  }
  fn star(x: PropertyPath) -> PropertyPath {
    ZeroOrMore(Box::new(x))
  }
  fn opt(x: PropertyPath) -> PropertyPath {
    ZeroOrOne(Box::new(x))
  }
  fn neg(fwd: &[&str], inv: &[&str]) -> PropertyPath {
    NegSet { fwd: fwd.iter().map(|s| n(s)).collect(), inv: inv.iter().map(|s| n(s)).collect() }
  }

  #[test]
  fn display_sparql_form() {
    let p = |l: &str| format!("<{EX}{l}>");
    let (a, b, c) = (p("a"), p("b"), p("c"));
    for (path, want) in [
      (i("a"), a.clone()),
      (plus(i("a")), format!("{a}+")),
      (star(i("a")), format!("{a}*")),
      (opt(i("a")), format!("{a}?")),
      (inv(i("a")), format!("^{a}")),
      (Seq(vec![i("a"), i("b")]), format!("{a}/{b}")),
      (Alt(vec![i("a"), i("b")]), format!("{a}|{b}")),
      (neg(&["a"], &["b"]), format!("!({a}|^{b})")),
      (neg(&["a"], &[]), format!("!({a})")),
      (plus(Alt(vec![i("a"), i("b")])), format!("({a}|{b})+")),
      (star(Seq(vec![i("a"), i("b")])), format!("({a}/{b})*")),
      (Seq(vec![i("a"), Alt(vec![i("b"), i("c")])]), format!("{a}/({b}|{c})")),
      (Alt(vec![Seq(vec![i("a"), i("b")]), i("c")]), format!("{a}/{b}|{c}")),
      (inv(Seq(vec![i("a"), i("b")])), format!("^({a}/{b})")),
      (inv(plus(i("a"))), format!("^{a}+")),
      (plus(inv(i("a"))), format!("(^{a})+")),
      (plus(plus(i("a"))), format!("({a}+)+")),
      (Alt(vec![i("a"), Alt(vec![i("b"), i("c")])]), format!("{a}|({b}|{c})")),
      (Seq(vec![i("a")]), a.clone()),
      (plus(Seq(vec![i("a")])), format!("{a}+")),
      (Seq(vec![]), "()".into()),
      (Alt(vec![]), "()".into()),
      (plus(Alt(vec![])), "()+".into()),
    ] {
      assert_eq!(path.to_string(), want, "{path:?}");
    }
  }

  /// A word step: `(inverse, predicate)`.
  type Step = (bool, &'static str);
  const fn f(p: &'static str) -> Step {
    (false, p)
  }
  const fn r(p: &'static str) -> Step {
    (true, p)
  }

  fn closure(nfa: &Nfa, seed: impl IntoIterator<Item = usize>) -> HashSet<usize> {
    let mut seen = HashSet::new();
    let mut stack: Vec<usize> = seed.into_iter().collect();
    while let Some(s) = stack.pop() {
      if seen.insert(s) {
        stack.extend(nfa.edges.iter().filter(|(from, l, _)| *from == s && *l == Label::Eps).map(|e| e.2));
      }
    }
    seen
  }

  fn accepts(nfa: &Nfa, word: &[Step]) -> bool {
    let mut cur = closure(nfa, [nfa.start]);
    for &(inverse, p) in word {
      let p = n(p);
      let next: Vec<usize> = nfa
        .edges
        .iter()
        .filter(|(from, l, _)| cur.contains(from) && l.matches(&p, inverse))
        .map(|e| e.2)
        .collect();
      cur = closure(nfa, next);
    }
    cur.contains(&nfa.accept)
  }

  fn check(path: &PropertyPath, yes: &[&[Step]], no: &[&[Step]]) {
    let nfa = path.compile();
    for w in yes {
      assert!(accepts(&nfa, w), "{path:?} should accept {w:?}");
    }
    for w in no {
      assert!(!accepts(&nfa, w), "{path:?} should reject {w:?}");
    }
  }

  #[test]
  fn nullable_variants() {
    assert!(!i("p").nullable());
    assert!(!neg(&["p"], &[]).nullable());
    assert!(star(i("p")).nullable());
    assert!(opt(i("p")).nullable());
    assert!(!plus(i("p")).nullable());
    assert!(!inv(i("p")).nullable());
    assert!(inv(star(i("p"))).nullable());
    assert!(Seq(vec![]).nullable());
    assert!(Seq(vec![star(i("p")), opt(i("q"))]).nullable());
    assert!(!Seq(vec![star(i("p")), i("q")]).nullable());
    assert!(!Alt(vec![]).nullable());
    assert!(Alt(vec![i("p"), opt(i("q"))]).nullable());
    assert!(!Alt(vec![i("p"), i("q")]).nullable());
    // (p*)+ and (p|q?)/r
    assert!(plus(star(i("p"))).nullable());
    assert!(!Seq(vec![Alt(vec![i("p"), opt(i("q"))]), i("r")]).nullable());
  }

  #[test]
  fn iris_uncle_mixture_dedup() {
    let uncle = Alt(vec![
      Seq(vec![i("brotherOf"), Alt(vec![i("fatherOf"), i("motherOf")])]),
      Alt(vec![i("fatherOf"), i("cousinOf")]),
    ]);
    assert_eq!(uncle.iris(), vec![n("brotherOf"), n("fatherOf"), n("motherOf"), n("cousinOf")]);
    let mixed = Seq(vec![i("a"), neg(&["b", "a"], &["c"])]);
    assert_eq!(mixed.iris(), vec![n("a"), n("b"), n("c")]);
  }

  #[test]
  fn simulate_operators() {
    check(&plus(i("p")), &[&[f("p")], &[f("p"), f("p"), f("p")]], &[&[], &[f("q")], &[r("p")]]);
    check(&star(i("p")), &[&[], &[f("p")], &[f("p"), f("p")]], &[&[f("q")], &[f("p"), f("q")]]);
    check(&opt(i("p")), &[&[], &[f("p")]], &[&[f("p"), f("p")], &[f("q")]]);
    check(&Seq(vec![i("p"), i("q")]), &[&[f("p"), f("q")]], &[&[f("q"), f("p")], &[f("p")], &[]]);
    check(&Alt(vec![i("p"), i("q")]), &[&[f("p")], &[f("q")]], &[&[], &[f("p"), f("q")], &[f("r")]]);
    check(&inv(i("p")), &[&[r("p")]], &[&[f("p")], &[]]);
    check(
      &inv(Seq(vec![i("a"), i("b")])),
      &[&[r("b"), r("a")]],
      &[&[r("a"), r("b")], &[f("a"), f("b")]],
    );
    check(&inv(inv(Seq(vec![i("a"), i("b")]))), &[&[f("a"), f("b")]], &[&[r("b"), r("a")]]);
    check(&neg(&["p", "q"], &[]), &[&[f("r")]], &[&[f("p")], &[f("q")], &[r("r")], &[], &[f("r"), f("r")]]);
    check(&neg(&[], &["p"]), &[&[r("q")]], &[&[r("p")], &[f("q")]]);
    check(&neg(&["p"], &["q"]), &[&[f("q")], &[r("p")]], &[&[f("p")], &[r("q")]]);
    check(&inv(neg(&["p"], &[])), &[&[r("q")]], &[&[r("p")], &[f("q")]]);
    check(&plus(star(i("p"))), &[&[], &[f("p")], &[f("p"), f("p")]], &[&[f("q")]]);
    check(&star(star(Alt(vec![i("p"), i("q")]))), &[&[], &[f("q"), f("p"), f("q")]], &[&[f("r")]]);
    check(&Seq(vec![]), &[&[]], &[&[f("p")]]);
    check(&Seq(vec![i("p")]), &[&[f("p")]], &[&[]]);
    check(&Alt(vec![]), &[], &[&[], &[f("p")]]);
    check(&Alt(vec![i("p")]), &[&[f("p")]], &[&[]]);
  }

  /// For a path `P`, `P.compile().reversed()` accepts exactly the words of `P`
  /// read backwards with each step flipped (Fwd <-> Inv).
  #[test]
  fn reversed_accepts_flipped_reversed_words() {
    let p_q = Seq(vec![i("p"), i("q")]);
    check(&p_q, &[&[f("p"), f("q")]], &[]);
    let rev = p_q.compile().reversed();
    assert!(accepts(&rev, &[r("q"), r("p")]));
    assert!(!accepts(&rev, &[f("p"), f("q")]));
    assert!(!accepts(&rev, &[r("p"), r("q")]));

    let ip_q = Seq(vec![inv(i("p")), i("q")]);
    let rev = ip_q.compile().reversed();
    assert!(accepts(&ip_q.compile(), &[r("p"), f("q")]));
    assert!(accepts(&rev, &[r("q"), f("p")]));
    assert!(!accepts(&rev, &[r("p"), f("q")]));
    assert!(!accepts(&rev, &[f("p"), r("q")]));

    let pp_q = Seq(vec![plus(i("p")), i("q")]);
    let rev = pp_q.compile().reversed();
    assert!(accepts(&rev, &[r("q"), r("p")]));
    assert!(accepts(&rev, &[r("q"), r("p"), r("p"), r("p")]));
    assert!(!accepts(&rev, &[r("q")]));
    assert!(!accepts(&rev, &[r("p"), r("q")]));
    assert!(!accepts(&rev, &[f("p"), f("p"), f("q")]));

    // Neg sets swap too: !(p) reversed is a single inverse step not along p.
    let rev = neg(&["p"], &[]).compile().reversed();
    assert!(accepts(&rev, &[r("q")]));
    assert!(!accepts(&rev, &[f("q")]));
  }

  #[test]
  fn nfa_is_send_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Nfa>();
  }
}
