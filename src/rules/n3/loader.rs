use std::collections::{HashMap, HashSet};
use std::fs;

use oxiri::Iri;
use oxrdf::NamedNode;
use oxrdf::{BlankNode, NamedOrBlankNode, Triple};

use crate::rules::n3::ast::*;
use crate::rules::n3::lexer::N3Lexer;
use crate::rules::path::PropertyPath;
use crate::rules::model::AggOp;
use crate::{BuiltinCall, Condition, PatternTerm, Rule, RuleBuilder, TriplePattern, Variable};

/// Load N3 rules from a file, returning compiled Rule objects
pub fn load_n3_rules(path: &str) -> Result<(Vec<Rule>, Vec<Triple>), Box<dyn std::error::Error>> {
  let input = fs::read_to_string(path)?;
  load_n3_rules_from_str(&input)
}

/// Parse N3 text to its statement AST, prefixes unresolved.
pub fn parse_n3(input: &str) -> Result<Vec<N3Statement>, Box<dyn std::error::Error>> {
  let lexer = N3Lexer::new(input);
  let tokens: Result<Vec<_>, _> = lexer.collect();
  let tokens = tokens.map_err(|e| format!("Lexer error: {}", e))?;

  let parser = crate::rules::n3::DocumentParser::new();
  let token_iter = tokens.into_iter().map(|t| Ok(t));
  Ok(parser.parse(token_iter).map_err(|e| format!("Parse error: {:?}", e))?)
}

pub fn load_n3_rules_from_str(
  input: &str,
) -> Result<(Vec<Rule>, Vec<Triple>), Box<dyn std::error::Error>> {
  let doc = parse_n3(input)?;

  // Collect prefixes
  let mut prefixes: HashMap<String, String> = HashMap::new();
  // Fact `_:label` -> node, scoped to this load: fresh per load (no clash with
  // another file), shared by every occurrence within it.
  let mut bnodes: HashMap<String, BlankNode> = HashMap::new();
  let mut facts = Vec::new();
  let mut rules = Vec::new();
  let mut rule_index = 0;
  // Current `@base`: relative IRIs (`<x>`, `@prefix : <#>`, a later `@base`)
  // resolve against it, as in Turtle. None until the first `@base`; a
  // relative IRI then stays as written and fails IRI validation below.
  let mut base: Option<Iri<String>> = None;

  for mut stmt in doc {
    if let Some(b) = &base {
      rebase_statement(&mut stmt, b)?;
    }
    match stmt {
      N3Statement::Prefix(label, iri) => {
        prefixes.insert(label.clone(), iri.clone());
      }
      N3Statement::Rule(n3_rule) => {
        rule_index += 1;
        let name = format!("n3_rule_{}", rule_index);
        let rule = convert_rule(&name, &n3_rule, &prefixes)?;
        rules.push(rule);
      }
      N3Statement::Base(iri) => {
        base = Some(Iri::parse(iri.clone()).map_err(|e| format!("Invalid @base <{iri}>: {e}"))?);
      }
      N3Statement::Triple(n3_triple) => {
        let triple = convert_triple(&n3_triple, &prefixes, &mut bnodes)?;
        facts.push(triple);
      }
    }
  }

  Ok((rules, facts))
}

/// Resolves every IRI written in `stmt` (terms, typed-literal datatypes, path
/// leaves, `@prefix` / `@base` targets) against `base`. Absolute IRIs are
/// unchanged; prefixed names are left to the loader, whose prefixes are
/// themselves already resolved.
fn rebase_statement(stmt: &mut N3Statement, base: &Iri<String>) -> Result<(), Box<dyn std::error::Error>> {
  match stmt {
    N3Statement::Prefix(_, iri) | N3Statement::Base(iri) => rebase_iri(iri, base),
    N3Statement::Triple(t) => rebase_triple(t, base),
    N3Statement::Rule(r) => r.body.iter_mut().chain(r.head.iter_mut()).try_for_each(|t| rebase_triple(t, base)),
  }
}

fn rebase_iri(iri: &mut String, base: &Iri<String>) -> Result<(), Box<dyn std::error::Error>> {
  let resolved = base.resolve(iri).map_err(|e| format!("Cannot resolve <{iri}> against @base <{base}>: {e}"))?;
  *iri = resolved.into_inner();
  Ok(())
}

fn rebase_triple(t: &mut N3Triple, base: &Iri<String>) -> Result<(), Box<dyn std::error::Error>> {
  rebase_term(&mut t.subject, base)?;
  rebase_term(&mut t.predicate, base)?;
  rebase_term(&mut t.object, base)
}

fn rebase_term(term: &mut N3Term, base: &Iri<String>) -> Result<(), Box<dyn std::error::Error>> {
  match term {
    N3Term::Iri(iri) | N3Term::TypedLiteral(_, iri) => rebase_iri(iri, base),
    N3Term::Collection(items) => items.iter_mut().try_for_each(|t| rebase_term(t, base)),
    N3Term::Formula(triples) => triples.iter_mut().try_for_each(|t| rebase_triple(t, base)),
    N3Term::Path(path) => rebase_path(path, base),
    N3Term::PrefixedName(..)
    | N3Term::Variable(_)
    | N3Term::StringLiteral(_)
    | N3Term::LangLiteral(..)
    | N3Term::TypedLiteralPN(..)
    | N3Term::IntegerLiteral(_)
    | N3Term::DecimalLiteral(_) => Ok(()),
  }
}

fn rebase_path(path: &mut N3Path, base: &Iri<String>) -> Result<(), Box<dyn std::error::Error>> {
  match path {
    N3Path::Iri(t) => rebase_term(t, base),
    N3Path::Inverse(p) | N3Path::OneOrMore(p) | N3Path::ZeroOrMore(p) | N3Path::ZeroOrOne(p) => rebase_path(p, base),
    N3Path::Seq(ps) | N3Path::Alt(ps) => ps.iter_mut().try_for_each(|p| rebase_path(p, base)),
    N3Path::NegSet { fwd, inv } => fwd.iter_mut().chain(inv.iter_mut()).try_for_each(|t| rebase_term(t, base)),
  }
}

/// Variable-name prefix for a rule-scoped `_:label`. `-` can't appear in a lexed
/// `?var` (lexer.rs, `[alnum_]` only), so this never collides with a user
/// variable. Not `#`: explain / why-not strip everything after `#`.
const BNODE_VAR_PREFIX: &str = "bn-";

/// Label of a blank-node term `_:label`, else None.
fn blank_label(t: &N3Term) -> Option<&str> {
  match t {
    N3Term::PrefixedName(p, local) if p == "_" => Some(local),
    _ => None,
  }
}

/// In a rule, `_:label` is a rule-wide variable `?bn-label` (N3: body labels
/// are universals, head-only ones existentials, see `convert_rule`). v1 caveat:
/// inside a nested formula (`log:notIncludes`, `forAllIn`, `collectAllIn`) it
/// is rule-wide, not formula-scoped, and not bound by the body; if it also
/// appears in the head it is treated as existential.
fn resolve_term(
  term: &N3Term,
  prefixes: &HashMap<String, String>,
) -> Result<PatternTerm, Box<dyn std::error::Error>> {
  match term {
    N3Term::Iri(iri) => Ok(PatternTerm::Concrete(NamedNode::new(iri)?.into())),
    N3Term::PrefixedName(prefix, local) => {
      if let Some(label) = blank_label(term) {
        Ok(PatternTerm::Variable(Variable(format!("{BNODE_VAR_PREFIX}{label}"))))
      } else {
        let base = prefixes
          .get(prefix)
          .ok_or_else(|| format!("Unknown prefix: '{}:'", prefix))?;
        let full = format!("{}{}", base, local);
        Ok(PatternTerm::Concrete(NamedNode::new(&full)?.into()))
      }
    }
    N3Term::Variable(name) => Ok(PatternTerm::Variable(Variable(name.clone()))),
    N3Term::IntegerLiteral(n) => {
      use oxrdf::Literal;
      let val: i64 = n.parse().map_err(|e| format!("Invalid integer: {}", e))?;
      Ok(PatternTerm::Concrete(Literal::from(val).into()))
    }
    N3Term::DecimalLiteral(n) => {
      use oxrdf::{Literal, vocab::xsd};
      Ok(PatternTerm::Concrete(Literal::new_typed_literal(n, xsd::DECIMAL).into()))
    }
    N3Term::StringLiteral(s) => {
      use oxrdf::Literal;
      Ok(PatternTerm::Concrete(Literal::new_simple_literal(s).into()))
    }
    N3Term::LangLiteral(s, lang) => {
      use oxrdf::Literal;
      Ok(PatternTerm::Concrete(
        Literal::new_language_tagged_literal(s, lang)
          .map_err(|e| format!("Invalid lang tag: {}", e))?
          .into(),
      ))
    }
    N3Term::TypedLiteral(s, dt_iri) => {
      use oxrdf::Literal;
      let dt = NamedNode::new(dt_iri)?;
      Ok(PatternTerm::Concrete(
        Literal::new_typed_literal(s, dt).into(),
      ))
    }
    N3Term::TypedLiteralPN(s, prefix, local) => {
      use oxrdf::Literal;
      let base = prefixes
        .get(prefix)
        .ok_or_else(|| format!("Unknown prefix: '{}:'", prefix))?;
      let dt = NamedNode::new(format!("{}{}", base, local))?;
      Ok(PatternTerm::Concrete(
        Literal::new_typed_literal(s, dt).into(),
      ))
    }
    // A list literal is not a single term: it only makes sense as the subject of
    // an n-ary builtin call, which `convert_condition` handles before reaching
    // here. Anywhere else it is a syntax error.
    N3Term::Collection(_) => {
      Err("list literal '( … )' is only valid as a builtin call's subject".into())
    }
    // Likewise a formula only appears inside a `log:` quantifier, which
    // `convert_body` consumes before resolving terms.
    N3Term::Formula(_) => {
      Err("formula '{ … }' is only valid in log:notIncludes / log:forAllIn / log:collectAllIn".into())
    }
    // `convert_condition` turns a body path into a `Condition::Path` first.
    N3Term::Path(p) => Err(format!("property path {p:?} is only valid as a rule-body predicate").into()),
  }
}

/// Resolve the prefixes of an [`N3Path`] into a [`PropertyPath`].
fn resolve_path(
  path: &N3Path,
  prefixes: &HashMap<String, String>,
) -> Result<PropertyPath, Box<dyn std::error::Error>> {
  let iri = |t: &N3Term| -> Result<NamedNode, Box<dyn std::error::Error>> {
    match resolve_term(t, prefixes)? {
      PatternTerm::Concrete(oxrdf::Term::NamedNode(nn)) => Ok(nn),
      other => Err(format!("property path step must be an IRI, got: {other:?}").into()),
    }
  };
  let sub = |p: &N3Path| resolve_path(p, prefixes).map(Box::new);
  let all = |ps: &[N3Path]| ps.iter().map(|p| resolve_path(p, prefixes)).collect::<Result<Vec<_>, _>>();
  Ok(match path {
    N3Path::Iri(t) => PropertyPath::Iri(iri(t)?),
    N3Path::Inverse(p) => PropertyPath::Inverse(sub(p)?),
    N3Path::Seq(ps) => PropertyPath::Seq(all(ps)?),
    N3Path::Alt(ps) => PropertyPath::Alt(all(ps)?),
    N3Path::OneOrMore(p) => PropertyPath::OneOrMore(sub(p)?),
    N3Path::ZeroOrMore(p) => PropertyPath::ZeroOrMore(sub(p)?),
    N3Path::ZeroOrOne(p) => PropertyPath::ZeroOrOne(sub(p)?),
    N3Path::NegSet { fwd, inv } => PropertyPath::NegSet {
      fwd: fwd.iter().map(&iri).collect::<Result<_, _>>()?,
      inv: inv.iter().map(&iri).collect::<Result<_, _>>()?,
    },
  })
}

fn convert_pattern(
  pat: &N3Triple,
  prefixes: &HashMap<String, String>,
) -> Result<TriplePattern, Box<dyn std::error::Error>> {
  let s = resolve_term(&pat.subject, prefixes)?;
  let p = resolve_term(&pat.predicate, prefixes)?;
  let o = resolve_term(&pat.object, prefixes)?;

  // Predicate must resolve to a NamedNode or Variable
  let pred = match &p {
    PatternTerm::Variable(v) => PatternTerm::Variable(v.clone()),
    PatternTerm::Concrete(term) => match term {
      oxrdf::Term::NamedNode(nn) => PatternTerm::Concrete(nn.clone().into()),
      _ => return Err(format!("Predicate must be an IRI, got: {:?}", term).into()),
    },
  };

  Ok(TriplePattern {
    subject: s,
    predicate: pred,
    object: o,
  })
}

/// A fact term; `_:x` maps to one node per label for the whole load (never
/// `BlankNode::new(label)`: that would collide across files).
fn fact_term(
  term: &N3Term,
  prefixes: &HashMap<String, String>,
  bnodes: &mut HashMap<String, BlankNode>,
) -> Result<PatternTerm, Box<dyn std::error::Error>> {
  match blank_label(term) {
    Some(l) => Ok(PatternTerm::Concrete(bnodes.entry(l.to_owned()).or_default().clone().into())),
    None => resolve_term(term, prefixes),
  }
}

fn convert_triple(
  pat: &N3Triple,
  prefixes: &HashMap<String, String>,
  bnodes: &mut HashMap<String, BlankNode>,
) -> Result<Triple, Box<dyn std::error::Error>> {
  let s = fact_term(&pat.subject, prefixes, bnodes)?;
  // `_:p` predicate resolves to a rule variable here and is rejected below.
  let p = resolve_term(&pat.predicate, prefixes)?;
  let o = fact_term(&pat.object, prefixes, bnodes)?;

  let subj = match &s {
    PatternTerm::Concrete(term) => match term {
      oxrdf::Term::NamedNode(nn) => NamedOrBlankNode::NamedNode(nn.clone()),
      oxrdf::Term::BlankNode(b) => NamedOrBlankNode::BlankNode(b.clone()),
      _ => return Err(format!("Subject must be an IRI or blank node, got: {:?}", term).into()),
    },
    _ => return Err(format!("Subject must be an IRI or blank node, got: {:?}", s).into()),
  };

  // Predicate must resolve to a NamedNode or Variable
  let pred = match &p {
    PatternTerm::Concrete(term) => match term {
      oxrdf::Term::NamedNode(nn) => nn.clone(),
      _ => return Err(format!("Predicate must be an IRI, got: {:?}", term).into()),
    },
    _ => return Err(format!("Predicate must be an IRI, got: {:?}", p).into()),
  };

  let obj = match o {
    PatternTerm::Concrete(term) => term,
    other => return Err(format!("Object must be concrete, got: {:?}", other).into()),
  };

  Ok(Triple {
    subject: subj,
    predicate: pred,
    object: obj,
  })
}

/// Convert a body triple into a rule [`Condition`].
///
/// A list-subject triple (`( ?x ?y ) math:sum ?z`) becomes a
/// [`Condition::Builtin`]: the collection elements are the argument vector, the
/// predicate is the builtin IRI, and the object is the output. Every other
/// triple is an ordinary [`Condition::Pattern`], or a [`Condition::Path`] when
/// its predicate is a property path.
fn convert_condition(
  pat: &N3Triple,
  prefixes: &HashMap<String, String>,
) -> Result<Condition, Box<dyn std::error::Error>> {
  if let N3Term::Collection(elems) = &pat.subject {
    let args = elems
      .iter()
      .map(|e| resolve_term(e, prefixes))
      .collect::<Result<Vec<_>, _>>()?;

    // The predicate must resolve to a concrete IRI.
    let predicate = match resolve_term(&pat.predicate, prefixes)? {
      PatternTerm::Concrete(oxrdf::Term::NamedNode(nn)) => nn,
      other => return Err(format!("Builtin predicate must be an IRI, got: {:?}", other).into()),
    };

    let output = resolve_term(&pat.object, prefixes)?;

    Ok(Condition::Builtin(BuiltinCall {
      predicate,
      args,
      output,
    }))
  } else if let N3Term::Path(path) = &pat.predicate {
    Ok(Condition::from_path(
      resolve_term(&pat.subject, prefixes)?,
      resolve_path(path, prefixes)?,
      resolve_term(&pat.object, prefixes)?,
    ))
  } else {
    Ok(Condition::Pattern(convert_pattern(pat, prefixes)?))
  }
}

use crate::engine::rete::builtin_filter::LOG_NS;

/// The full IRI of a term that names one (`log:notIncludes` → its IRI).
fn iri_of(term: &N3Term, prefixes: &HashMap<String, String>) -> Option<String> {
  match term {
    N3Term::Iri(i) => Some(i.clone()),
    N3Term::PrefixedName(p, l) => prefixes.get(p).map(|base| format!("{base}{l}")),
    _ => None,
  }
}

/// The scope of a `log:` quantifier. v1 accepts only an unbound variable
/// ("the saturated knowledge base"); its name is recorded so `convert_rule`
/// can reject a scope that is used anywhere else.
fn scope_var(term: &N3Term, scopes: &mut Vec<String>) -> Result<(), Box<dyn std::error::Error>> {
  match term {
    N3Term::Variable(v) => {
      scopes.push(v.clone());
      Ok(())
    }
    other => Err(format!("log: quantifier scope must be an unbound variable, got {other:?}").into()),
  }
}

fn formula<'t>(term: &'t N3Term, what: &str) -> Result<&'t [N3Triple], Box<dyn std::error::Error>> {
  match term {
    N3Term::Formula(f) => Ok(f),
    other => Err(format!("{what}: expected a formula '{{ … }}', got {other:?}").into()),
  }
}

/// Convert a rule body (or a formula inside one) into conditions.
///
/// Recognises the dolfin quantifier shapes: `log:notIncludes`, `log:forAllIn`,
/// and `log:collectAllIn` fused with the one aggregate reading its list
/// (`list:length`, `math:sum`, `math:min`, `math:max` or `math:avg`, see [`AggOp`]).
/// The list variable may not be used anywhere else: lists are not values yet.
/// `math:sum` etc. on anything but such a list stay ordinary builtins.
fn convert_body(
  triples: &[N3Triple],
  prefixes: &HashMap<String, String>,
  scopes: &mut Vec<String>,
) -> Result<Vec<Condition>, Box<dyn std::error::Error>> {
  // List variables produced by a `( ?sel { F } ?l ) log:collectAllIn` here:
  // only on them is `math:sum` / `min` / `max` / `avg` an aggregate, not a builtin.
  let lists: HashSet<&str> = triples
    .iter()
    .filter(|t| iri_of(&t.predicate, prefixes).as_deref() == Some(&format!("{LOG_NS}collectAllIn")))
    .filter_map(|t| match &t.subject {
      N3Term::Collection(parts) => match parts.as_slice() {
        [_, _, N3Term::Variable(l)] => Some(l.as_str()),
        _ => None,
      },
      _ => None,
    })
    .collect();

  // `?L <reader> ?out` triples, keyed by list variable; each is consumed by
  // exactly one `collectAllIn` below.
  let mut aggs: HashMap<&str, (AggOp, &N3Term)> = HashMap::new();
  let mut consumed: HashSet<usize> = HashSet::new();
  for (i, t) in triples.iter().enumerate() {
    let Some(op) = iri_of(&t.predicate, prefixes).as_deref().and_then(AggOp::from_iri) else { continue };
    let l = match (&t.subject, op) {
      (N3Term::Variable(l), AggOp::Count) => l.as_str(),
      (_, AggOp::Count) => {
        return Err(format!("list:length subject must be a collectAllIn list variable, got {:?}", t.subject).into());
      }
      (N3Term::Variable(l), _) if lists.contains(l.as_str()) => l.as_str(),
      _ => continue,
    };
    if aggs.insert(l, (op, &t.object)).is_some() {
      return Err(format!("list ?{l}: more than one aggregate (list:length / math:sum / math:min / math:max / math:avg)").into());
    }
    consumed.insert(i);
  }

  let mut conds = Vec::new();
  let mut fused: Vec<&str> = Vec::new();
  for (i, t) in triples.iter().enumerate() {
    let pred = iri_of(&t.predicate, prefixes);
    let local = pred.as_deref().and_then(|p| p.strip_prefix(LOG_NS));
    match local {
      _ if consumed.contains(&i) => {}
      Some("notIncludes") => {
        scope_var(&t.subject, scopes)?;
        let f = formula(&t.object, "log:notIncludes object")?;
        conds.push(Condition::NotIncludes { formula: convert_body(f, prefixes, scopes)? });
      }
      Some("forAllIn") => {
        scope_var(&t.object, scopes)?;
        let N3Term::Collection(parts) = &t.subject else {
          return Err("log:forAllIn subject must be ( { domain } { body } )".into());
        };
        let [d, b] = parts.as_slice() else {
          return Err("log:forAllIn subject must be ( { domain } { body } )".into());
        };
        conds.push(Condition::ForAll {
          domain: convert_body(formula(d, "log:forAllIn domain")?, prefixes, scopes)?,
          body: convert_body(formula(b, "log:forAllIn body")?, prefixes, scopes)?,
        });
      }
      Some("collectAllIn") => {
        scope_var(&t.object, scopes)?;
        let shape = "log:collectAllIn subject must be ( ?select { formula } ?list )";
        let N3Term::Collection(parts) = &t.subject else { return Err(shape.into()) };
        let [N3Term::Variable(sel), f, N3Term::Variable(l)] = parts.as_slice() else {
          return Err(shape.into());
        };
        let (op, out) = aggs.get(l.as_str()).ok_or_else(|| {
          format!("collectAllIn list ?{l} needs exactly one of '?{l} list:length|math:sum|math:min|math:max|math:avg ?out'")
        })?;
        fused.push(l);
        conds.push(Condition::Aggregate {
          op: *op,
          select: Variable(sel.clone()),
          formula: convert_body(formula(f, "log:collectAllIn formula")?, prefixes, scopes)?,
          out: resolve_term(out, prefixes)?,
        });
      }
      _ => conds.push(convert_condition(t, prefixes)?),
    }
  }

  if let Some(l) = aggs.keys().find(|l| !fused.contains(l)) {
    return Err(format!("list:length on ?{l}, which no log:collectAllIn produces").into());
  }
  // A fused list variable exists only between collectAllIn and its reader.
  for l in &fused {
    let v = Variable(l.to_string());
    if conds.iter().any(|c| c.variables().contains(&&v)) {
      return Err(format!("list ?{l} may only be read by one aggregate (list:length / math:sum / math:min / math:max / math:avg) (list values are not supported)").into());
    }
  }
  Ok(conds)
}

fn convert_rule(
  name: &str,
  n3_rule: &N3Rule,
  prefixes: &HashMap<String, String>,
) -> Result<Rule, Box<dyn std::error::Error>> {
  let mut scopes = Vec::new();
  let mut builder = RuleBuilder::new(name);

  let body = convert_body(&n3_rule.body, prefixes, &mut scopes)?;
  let body_vars: std::collections::HashSet<Variable> =
    body.iter().flat_map(|c| c.variables()).cloned().collect();
  for condition in body {
    builder = builder.when(condition);
  }

  for head_pat in &n3_rule.head {
    if let N3Term::Path(p) = &head_pat.predicate {
      return Err(format!("rule '{name}': property path not allowed in rule head: {p:?}").into());
    }
    let pattern = convert_pattern(head_pat, prefixes)?;
    // Head-only `_:` labels are existential; one also in the body is bound there.
    for v in pattern.variables() {
      if v.0.starts_with(BNODE_VAR_PREFIX) && !body_vars.contains(v) {
        builder = builder.exists(v.clone());
      }
    }
    builder = builder.then(pattern);
  }

  let rule = builder.build()?;
  // A scope used elsewhere would be bound, i.e. an explicit formula: v1 only
  // supports the unbound "whole knowledge base" scope.
  let used: Vec<&Variable> = rule
    .conditions
    .iter()
    .flat_map(|c| c.variables())
    .chain(rule.conclusions.iter().flat_map(|c| c.variables()))
    .collect();
  if let Some(s) = scopes.iter().find(|s| used.iter().any(|v| &v.0 == *s)) {
    return Err(format!("rule '{name}': log: scope ?{s} must be unbound (used elsewhere in the rule)").into());
  }
  Ok(rule)
}

#[cfg(test)]
mod tests {
  use super::load_n3_rules_from_str;
  use oxrdf::Term;
  use oxrdf::{NamedOrBlankNode, Triple};

  const P: &str = "@prefix : <http://ex/> .\n";

  fn facts(s: &str) -> Vec<Triple> {
    load_n3_rules_from_str(&format!("{P}{s}")).unwrap().1
  }

  #[test]
  fn bnode_subject_shared() {
    let f = facts("_:a :p 1 . _:a :q 2 .");
    assert_eq!(f.len(), 2);
    assert!(matches!(f[0].subject, NamedOrBlankNode::BlankNode(_)));
    assert_eq!(f[0].subject, f[1].subject);
  }

  #[test]
  fn bnode_object_shared() {
    let f = facts(":s :p _:a . :s :q _:a .");
    assert!(matches!(f[0].object, Term::BlankNode(_)));
    assert_eq!(f[0].object, f[1].object);
  }

  #[test]
  fn distinct_labels_distinct_nodes() {
    let f = facts("_:a :p _:b .");
    assert_ne!(Term::from(f[0].subject.clone()), f[0].object);
  }

  #[test]
  fn bad_subjects_rejected() {
    assert!(load_n3_rules_from_str(&format!("{P}\"x\" :p 1 .")).is_err());
    assert!(load_n3_rules_from_str(&format!("{P}?x :p 1 .")).is_err());
  }

  #[test]
  fn bnode_predicate_rejected() {
    assert!(load_n3_rules_from_str(&format!("{P}:s _:p 1 .")).is_err());
  }

  #[test]
  fn loads_do_not_share_bnodes() {
    let a = facts("_:a :p 1 .");
    let b = facts("_:a :p 1 .");
    assert_ne!(a[0].subject, b[0].subject);
  }

  #[test]
  fn rule_bnode_unchanged() {
    // `_:` in body only, clear of the existential-head work.
    let (rules, f) =
      load_n3_rules_from_str(&format!("{P}{{ ?x :p _:y }} => {{ ?x :q 1 }} .")).unwrap();
    assert_eq!(rules.len(), 1);
    assert!(f.is_empty());
  }

  // ── @base ──────────────────────────────────────────────────────────

  fn iri(s: &str) -> oxrdf::NamedNode {
    oxrdf::NamedNode::new(s).unwrap()
  }

  #[test]
  fn base_resolves_relative_iris_in_facts() {
    let (_, f) = load_n3_rules_from_str("@base <http://ex/dir/> .\n<a> <p> <../b> .").unwrap();
    assert_eq!(f, vec![Triple::new(iri("http://ex/dir/a"), iri("http://ex/dir/p"), iri("http://ex/b"))]);
  }

  #[test]
  fn base_resolves_prefixes_datatypes_and_later_bases() {
    let n3 = "@base <http://ex/> .\n@prefix : <ns#> .\n@base <sub/> .\n:a <p> \"1\"^^<dt> .";
    let (_, f) = load_n3_rules_from_str(n3).unwrap();
    assert_eq!(f[0].subject, iri("http://ex/ns#a").into());
    assert_eq!(f[0].predicate, iri("http://ex/sub/p"));
    assert_eq!(f[0].object, Term::from(oxrdf::Literal::new_typed_literal("1", iri("http://ex/sub/dt"))));
  }

  #[test]
  fn base_resolves_iris_in_rules_formulas_and_paths() {
    let n3 = "@base <http://ex/> .\n\
      { ?x <p>+ ?y . ?_s log:notIncludes { ?y <q> <c> } } => { ?x <r> ?y } .";
    let n3 = format!("@prefix log: <http://www.w3.org/2000/10/swap/log#> .\n{n3}");
    let (rules, _) = load_n3_rules_from_str(&n3).unwrap();
    let text = format!("{:?}", rules[0]);
    for want in ["http://ex/p", "http://ex/q", "http://ex/c", "http://ex/r"] {
      assert!(text.contains(want), "{want} missing from {text}");
    }
  }

  #[test]
  fn invalid_base_is_an_error_not_a_panic() {
    assert!(load_n3_rules_from_str("@base <not an iri> .\n").is_err());
  }

  #[test]
  fn relative_iri_without_base_is_an_error() {
    assert!(load_n3_rules_from_str("<a> <p> <b> .").is_err());
  }
}
