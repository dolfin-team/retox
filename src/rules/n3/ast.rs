#[derive(Debug, Clone, PartialEq)]
pub enum N3Statement {
  Prefix(String, String),
  Base(String),
  Triple(N3Triple),
  Rule(N3Rule),
}

#[derive(Debug, Clone, PartialEq)]
pub struct N3Triple {
  pub subject: N3Term,
  pub predicate: N3Term,
  pub object: N3Term,
}

#[derive(Debug, Clone, PartialEq)]
pub struct N3Rule {
  pub body: Vec<N3Triple>,
  pub head: Vec<N3Triple>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum N3Term {
  Iri(String),
  PrefixedName(String, String),
  Variable(String),
  StringLiteral(String),
  LangLiteral(String, String),
  TypedLiteral(String, String),
  TypedLiteralPN(String, String, String),
  IntegerLiteral(String),
  DecimalLiteral(String),
  /// A parenthesised list literal `( t0 t1 … )`. Used as an n-ary builtin's
  /// argument vector in subject position (`( ?x ?y ) math:sum ?z`); the loader
  /// turns it straight into `BuiltinCall.args` (no `rdf:first`/`rdf:rest`).
  Collection(Vec<N3Term>),
  /// A quoted formula `{ t1 . t2 }`, only meaningful inside the `log:`
  /// quantifier builtins (`log:notIncludes`, `log:forAllIn`, `log:collectAllIn`).
  Formula(Vec<N3Triple>),
  /// A property path in verb position (`ex:p+`, `^ex:p/ex:q`). Only valid as a
  /// rule-body predicate; the loader turns it into a `PropertyPath`.
  Path(N3Path),
}

/// Unresolved mirror of `PropertyPath`: leaves are `N3Term::Iri` or
/// `N3Term::PrefixedName`, since prefixes are resolved in the loader.
#[derive(Debug, Clone, PartialEq)]
pub enum N3Path {
  Iri(Box<N3Term>),
  Inverse(Box<N3Path>),
  Seq(Vec<N3Path>),
  Alt(Vec<N3Path>),
  OneOrMore(Box<N3Path>),
  ZeroOrMore(Box<N3Path>),
  ZeroOrOne(Box<N3Path>),
  NegSet { fwd: Vec<N3Term>, inv: Vec<N3Term> },
}
