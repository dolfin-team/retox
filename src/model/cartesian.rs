//! Refuse cartesian products before evaluation.
//!
//! spareval checks a `CancellationToken` only when it pulls quads from the
//! dataset. A join of patterns sharing no variable (`?a ?b ?c . ?d ?e ?f`)
//! materializes each side once and then combines them in memory, so a
//! cancelled token never stops it and memory grows with the product. Request
//! paths (`sparql_query_cancellable`) refuse such joins up front instead.

use std::collections::HashSet;

use spargebra::{Query, algebra::GraphPattern};

/// `Err` when some group pattern joins parts that share no variable (or
/// blank node), counting the variables of an enclosing `FILTER` as links.
/// `VALUES` blocks and ground patterns are bounded, so they may stand apart.
pub(crate) fn check(query: &Query) -> Result<(), String> {
  let pattern = match query {
    Query::Select { pattern, .. }
    | Query::Construct { pattern, .. }
    | Query::Describe { pattern, .. }
    | Query::Ask { pattern, .. } => pattern,
  };
  walk(pattern, &[])
}

const REFUSAL: &str =
  "query joins patterns that share no variable (a cartesian product); link them through a variable";

/// The `?var` / `_:bnode` tokens of `p`'s algebra text: the terms a join
/// can share. Over-approximates (inner, unprojected variables count), which
/// only makes the check more permissive.
fn terms(p: &impl std::fmt::Display) -> HashSet<String> {
  let s = p.to_string();
  let mut out = HashSet::new();
  let b = s.as_bytes();
  let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
  let mut i = 0;
  while i < b.len() {
    let start = match (b[i], b.get(i + 1)) {
      (b'?' | b'$', _) => i + 1,
      (b'_', Some(b':')) => i + 2,
      _ => {
        i += 1;
        continue;
      }
    };
    let mut j = start;
    while j < b.len() && ident(b[j]) {
      j += 1;
    }
    if j > start {
      out.insert(s[start..j].to_owned());
    }
    i = j.max(i + 1);
  }
  out
}

/// The factors of a conjunction: triple patterns, paths and any other
/// sub-pattern, with the `FILTER` expressions over them.
fn factors<'a>(p: &'a GraphPattern, out: &mut Vec<&'a GraphPattern>, filters: &mut Vec<HashSet<String>>) {
  match p {
    GraphPattern::Join { left, right } => {
      factors(left, out, filters);
      factors(right, out, filters);
    }
    GraphPattern::Filter { expr, inner } => {
      filters.push(terms(expr));
      factors(inner, out, filters);
    }
    other => out.push(other),
  }
}

fn walk(p: &GraphPattern, outer_filters: &[HashSet<String>]) -> Result<(), String> {
  use GraphPattern as G;
  match p {
    G::Bgp { patterns } => {
      let sets: Vec<HashSet<String>> = patterns.iter().map(terms).collect();
      connected(sets, outer_filters)
    }
    G::Join { .. } | G::Filter { .. } => {
      let (mut parts, mut filters) = (Vec::new(), outer_filters.to_vec());
      factors(p, &mut parts, &mut filters);
      let mut sets = Vec::new();
      for part in parts {
        match part {
          G::Bgp { patterns } => sets.extend(patterns.iter().map(terms)),
          _ => {
            walk(part, &filters)?;
            if !matches!(part, G::Values { .. }) {
              sets.push(terms(part));
            }
          }
        }
      }
      connected(sets, &filters)
    }
    G::LeftJoin { left, right, expression } => {
      walk(left, outer_filters)?;
      walk(right, outer_filters)?;
      let mut sets = vec![terms(left.as_ref()), terms(right.as_ref())];
      sets.retain(|s| !s.is_empty());
      let filters: Vec<_> = expression.iter().map(terms).chain(outer_filters.iter().cloned()).collect();
      connected(sets, &filters)
    }
    G::Union { left, right } | G::Minus { left, right } => {
      walk(left, outer_filters)?;
      walk(right, outer_filters)
    }
    G::Graph { inner, .. }
    | G::Extend { inner, .. }
    | G::OrderBy { inner, .. }
    | G::Project { inner, .. }
    | G::Distinct { inner }
    | G::Reduced { inner }
    | G::Slice { inner, .. }
    | G::Group { inner, .. }
    | G::Service { inner, .. } => walk(inner, outer_filters),
    // Paths, VALUES, and anything newer (LATERAL): no join of their own here.
    _ => Ok(()),
  }
}

/// `Err` when the non-empty `sets` fall into more than one group once sets
/// sharing a term, or both meeting one filter, are merged.
fn connected(sets: Vec<HashSet<String>>, filters: &[HashSet<String>]) -> Result<(), String> {
  let linked = |a: &HashSet<String>, b: &HashSet<String>| {
    !a.is_disjoint(b) || filters.iter().any(|f| !f.is_disjoint(a) && !f.is_disjoint(b))
  };
  let mut groups: Vec<HashSet<String>> = sets.into_iter().filter(|s| !s.is_empty()).collect();
  // Merge linked groups until no pass merges any.
  loop {
    let n = groups.len();
    let mut next: Vec<HashSet<String>> = Vec::new();
    for g in groups {
      match next.iter_mut().find(|h| linked(h, &g)) {
        Some(h) => h.extend(g),
        None => next.push(g),
      }
    }
    groups = next;
    if groups.len() == n {
      break;
    }
  }
  if groups.len() > 1 { Err(REFUSAL.to_owned()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
  use spargebra::SparqlParser;

  fn ok(q: &str) -> bool {
    super::check(&SparqlParser::new().parse_query(q).unwrap()).is_ok()
  }

  #[test]
  fn refuses_disconnected_joins() {
    assert!(!ok("SELECT * WHERE { ?a ?b ?c . ?d ?e ?f }"));
    assert!(!ok("SELECT (COUNT(*) AS ?n) WHERE { ?a ?b ?c . ?d ?e ?f . ?g ?h ?i }"));
    assert!(!ok("SELECT * WHERE { ?a ?b ?c OPTIONAL { ?d ?e ?f } }"));
    assert!(!ok("SELECT * WHERE { { SELECT ?a WHERE { ?a ?b ?c } } ?d ?e ?f }"));
  }

  #[test]
  fn keeps_connected_and_bounded_queries() {
    assert!(ok("SELECT * WHERE { ?s ?p ?o }"));
    assert!(ok("SELECT * WHERE { ?s a <urn:A> ; <urn:p> ?o . ?o <urn:q> ?x }"));
    assert!(ok("SELECT * WHERE { ?a <urn:p> ?x . ?b <urn:q> ?y FILTER(?x = ?y) }"));
    assert!(ok("SELECT * WHERE { VALUES ?k { 1 2 } ?s ?p ?o }"));
    assert!(ok("SELECT * WHERE { _:b <urn:p> ?x . _:b <urn:q> ?y }"));
    assert!(ok("ASK { <urn:a> <urn:p> <urn:b> . ?s ?p ?o }"));
    assert!(ok("SELECT * WHERE { { ?s a <urn:A> } UNION { ?t a <urn:B> } }"));
    assert!(ok("SELECT * WHERE { ?s <urn:p> ?o OPTIONAL { ?o <urn:q> ?x } }"));
  }
}
