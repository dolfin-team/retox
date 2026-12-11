use oxrdf::{Literal, Term, Triple};

use crate::{PatternTerm, PrefixMap, Rule, TriplePattern, Variable};

impl PatternTerm {
  // ─────────────────────────────────────────────
  // Term parsing
  // ─────────────────────────────────────────────

  pub fn parse(token: &str, prefixes: &PrefixMap) -> Result<PatternTerm, String> {
    if token.starts_with('?') {
      Ok(PatternTerm::Variable(Variable::new(&token[1..])))
    } else if token.starts_with('"') {
      // Simple string literal
      let content = token.trim_matches('"');
      Ok(PatternTerm::Concrete(Term::from(
        Literal::new_simple_literal(content),
      )))
    } else {
      let nn = prefixes.expand_to_named_node(token)?;
      Ok(PatternTerm::Concrete(Term::from(nn)))
    }
  }
}

impl TriplePattern {
  /// Parse comma-separated triple patterns: "?x rdf:type ?C, ?C rdfs:subClassOf ?D"
  pub fn parse(input: &str, prefixes: &PrefixMap) -> Result<Vec<TriplePattern>, String> {
    let mut patterns = Vec::new();

    for pattern_str in input.split(',') {
      let pattern_str = pattern_str.trim();
      if pattern_str.is_empty() {
        continue;
      }

      let tokens: Vec<&str> = pattern_str.split_whitespace().collect();
      if tokens.len() != 3 {
        return Err(format!(
          "Each pattern needs exactly 3 terms, got {} in '{}'",
          tokens.len(),
          pattern_str
        ));
      }

      let s = PatternTerm::parse(tokens[0], prefixes)?;
      let p = PatternTerm::parse(tokens[1], prefixes)?;
      let o = PatternTerm::parse(tokens[2], prefixes)?;

      patterns.push(TriplePattern::new(s, p, o));
    }

    Ok(patterns)
  }
}

impl Rule {
  /// Parse a rule definition string like:
  ///   uncle: ?x :parent ?y, ?y :brother ?z -> ?x :uncle ?z
  pub fn parse(input: &str, prefixes: &PrefixMap) -> Result<Rule, String> {
    // Split name from body
    let (name, body) = if let Some(colon_pos) = input.find(':') {
      // Check it's a name colon, not a prefix colon
      // Name colon has no prefix-like pattern before it
      let before = input[..colon_pos].trim();
      if !before.contains(' ') && !before.contains('?') && !before.starts_with('<') {
        (
          before.to_string(),
          input[colon_pos + 1..].trim().to_string(),
        )
      } else {
        ("anonymous".to_string(), input.to_string())
      }
    } else {
      ("anonymous".to_string(), input.to_string())
    };

    // Split on ->
    let parts: Vec<&str> = body.split("->").collect();
    if parts.len() != 2 {
      return Err(
        "Rule must contain exactly one '->' separating conditions from consequences".to_string(),
      );
    }

    let conditions_str = parts[0].trim();
    let consequences_str = parts[1].trim();

    let conditions = TriplePattern::parse(conditions_str, prefixes)?;
    let conclusions = TriplePattern::parse(consequences_str, prefixes)?;

    if conditions.is_empty() {
      return Err("Rule must have at least one condition".to_string());
    }
    if conclusions.is_empty() {
      return Err("Rule must have at least one consequence".to_string());
    }

    Ok(Rule::new(&name, conditions, conclusions))
  }
}

pub fn parse_triple_terms(tokens: &[&str], prefixes: &PrefixMap) -> Result<Triple, String> {
  if tokens.len() < 3 {
    return Err("Need at least 3 terms: <subject> <predicate> <object>".to_string());
  }
  let s = prefixes.expand_to_named_node(tokens[0])?;
  let p = prefixes.expand_to_named_node(tokens[1])?;
  Ok(Triple::new(s, p, parse_object(tokens[2], prefixes)?))
}

/// An object term, Turtle shorthands included: `"v"^^dt`, `"v"`, `true` /
/// `false`, integers; anything else is an IRI.
fn parse_object(tok: &str, prefixes: &PrefixMap) -> Result<Term, String> {
  if let Some((v, dt)) = tok.strip_prefix('"').and_then(|t| t.split_once("\"^^")) {
    return Ok(Literal::new_typed_literal(v, prefixes.expand_to_named_node(dt)?).into());
  }
  if tok.starts_with('"') {
    return Ok(Literal::new_simple_literal(tok.trim_matches('"')).into());
  }
  if let Ok(b) = tok.parse::<bool>() {
    return Ok(Literal::from(b).into());
  }
  if let Ok(i) = tok.parse::<i64>() {
    return Ok(Literal::from(i).into());
  }
  Ok(prefixes.expand_to_named_node(tok)?.into())
}
