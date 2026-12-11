//! Reserved vocabulary for OWL 2 RL inconsistency reports (rules whose W3C head
//! is `false`), plus the single definition of the retox namespace literals.
//!
//! A violation is one Skolem node per (rule, offending terms):
//! `_:sk incons:rule "<W3C id>" ; incons:term1 t1 ; incons:term2 t2 …`.
//! No `rdf:type` on purpose: type triples feed the class index and every
//! `?x a ?c` rule body.

/// The only place the `http://retox.dev/ns#` literal is written.
macro_rules! retox_ns {
  () => {
    "http://retox.dev/ns#"
  };
}
/// The only place the report namespace literal is written.
macro_rules! inconsistency_ns {
  () => {
    "http://retox.dev/ns/inconsistency#"
  };
}
pub(crate) use retox_ns;

/// retox's own namespace (asserted-graph bookkeeping, builtins).
pub const RETOX_NS: &str = retox_ns!();
/// Report namespace: every predicate here is a report predicate.
pub const NS: &str = inconsistency_ns!();
/// `_:sk incons:rule "<W3C id>"`: the marker triple of a report.
pub const RULE: &str = concat!(inconsistency_ns!(), "rule");
const TERM: &str = concat!(inconsistency_ns!(), "term");

/// 1-based `incons:term{n}`.
pub fn term(n: usize) -> oxrdf::NamedNode {
  oxrdf::NamedNode::new_unchecked(format!("{TERM}{n}"))
}

/// Inverse of [`term`]: `Some(n)` for `…#term{n}`, else `None`.
pub fn term_index(p: &str) -> Option<usize> {
  p.strip_prefix(TERM)?.parse().ok()
}

/// Whether `p` is a report predicate (hidden from wildcard queries).
pub fn is_report_predicate(p: &str) -> bool {
  p.starts_with(NS)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::engine::rete::builtin_filter::ILL_TYPED_IRI;
  use crate::model::reasoning_dataset::{
    ASSERTED_FROM_IRI, ASSERTED_META_IRI, DEFAULT_ASSERTED_IRI, DEFAULT_SCOPE_IRI,
  };

  #[test]
  fn namespaces_consistent() {
    for iri in [
      ILL_TYPED_IRI,
      ASSERTED_FROM_IRI,
      ASSERTED_META_IRI,
      DEFAULT_ASSERTED_IRI,
      DEFAULT_SCOPE_IRI,
    ] {
      assert!(iri.starts_with(RETOX_NS), "{iri}");
    }
    assert!(is_report_predicate(RULE));
    assert!(!is_report_predicate(ILL_TYPED_IRI));
    assert_eq!(term_index(term(3).as_str()), Some(3));
    assert_eq!(term_index(RULE), None);
  }
}
