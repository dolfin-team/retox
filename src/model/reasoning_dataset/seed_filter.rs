//! Seed filter of a layer over an already materialized base (a clock layer):
//! the layer seeds its Rete only with the stated quads its Rete rules can
//! read, and inherits the base's indices instead of rebuilding them.
//!
//! Exact when the layer's rules write no schema or identity key (the caller
//! refuses that split), so its indices equal the base's:
//! - A quad is kept when its key [`fact_feeds`] some read key of the layer's
//!   Rete rules (closed under sub-class, sub-property and inverse / equivalent
//!   rewriting, as the engine lifts and rewrites seeds). A `Key::Any` read
//!   keeps everything but inconsistency reports, which `Any` reads skip.
//! - The T-box is always kept: it is small, `hierarchy_of` needs every edge
//!   for the rdfs9 / rdfs7 / scm seeds, and the schema the layer stratifies
//!   with is read from it.
//! - `owl:sameAs` / `owl:equivalentProperty` quads are not T-box and may be
//!   dropped: the inherited `same_as_index` / `inverse_index` hold them, and
//!   `entailed_declarations()` re-seeds the inverse declarations from the
//!   installed index. The engine does not merge `sameAs` itself; base rules
//!   do, and their results are in the base's entailed set.
//! - Only Rete seeding is filtered. Stratum, backward and explain reads go
//!   through the layer's base unfiltered.
//!
//! Memory: the base's indices, this copy and the copy installed per run, so
//! about 3x the index size (T-box and identity sized). Accepted.

use std::collections::{HashMap, HashSet};

use oxrdf::{Quad, Triple};
use rdfs_hierarchy::SubsumptionIndex;

use crate::{
  index::{inverse_of::InverseIndex, same_as::SameAsIndex},
  model::dataset::Dataset,
  rules::stratify::{Key, fact_feeds, fact_key, is_tbox_quad},
};

use super::ReasoningDataset;

/// Read keys and inherited indices of a layer (module doc).
pub(super) struct SeedFilter {
  reads: Vec<Key>,
  pub(super) class_index: SubsumptionIndex,
  pub(super) property_index: SubsumptionIndex,
  pub(super) same_as_index: SameAsIndex,
  pub(super) inverse_index: InverseIndex,
  pub(super) reports: HashSet<Triple>,
}

impl SeedFilter {
  /// `reads`: the read keys of the layer's Rete rules, with the schema
  /// instantiated (`rule_reads`). The indices are copied from `from`, the
  /// materialized base the layer reads.
  pub(super) fn new<D: Dataset>(reads: Vec<Key>, from: &ReasoningDataset<D>) -> Self {
    Self {
      reads,
      class_index: from.class_index.clone(),
      property_index: from.property_index.clone(),
      same_as_index: from.same_as_index.clone(),
      inverse_index: from.inverse_index.clone(),
      reports: from.reports.clone(),
    }
  }

  /// Keep predicate for one run. The decision depends on the quad's
  /// `fact_key` only (`is_tbox_quad` reads `p`, and `o` for `rdf:type`), so
  /// it is memoised per key.
  pub(super) fn keeper(&self) -> impl FnMut(&Quad) -> bool + '_ {
    let mut memo: HashMap<Key, bool> = HashMap::new();
    move |q| {
      *memo.entry(fact_key(&q.predicate, &q.object)).or_insert_with(|| {
        is_tbox_quad(q)
          || self.reads.iter().any(|r| {
            fact_feeds(&q.predicate, &q.object, r, &self.class_index, &self.property_index, &self.inverse_index)
          })
      })
    }
  }
}

#[cfg(test)]
mod tests {
  use oxrdf::{GraphName, NamedNode, Term, vocab::rdf};

  use super::*;
  use crate::model::dataset::InMemoryDataset;

  fn iri(s: &str) -> NamedNode {
    NamedNode::new(format!("http://ex/{s}")).unwrap()
  }

  fn q(s: &str, p: NamedNode, o: NamedNode) -> Quad {
    Quad::new(iri(s), p, o, GraphName::DefaultGraph)
  }

  #[test]
  fn keeper_keeps_reads_and_tbox_drops_rest() {
    let sub_class = q("Adult", oxrdf::vocab::rdfs::SUB_CLASS_OF.into_owned(), iri("Person"));
    let quads = vec![
      sub_class.clone(),
      q("hasKid", oxrdf::vocab::rdfs::SUB_PROPERTY_OF.into_owned(), iri("hasChild")),
      q("parentOf", NamedNode::new(crate::model::vocab::owl::INVERSE_OF).unwrap(), iri("childOf")),
    ];
    let mut base = ReasoningDataset::new(InMemoryDataset::from_quads(quads)).unwrap();
    base.materialize().unwrap();
    let reads = ["Person", "hasChild", "childOf"]
      .map(|n| if n == "Person" { Key::Class(Term::from(iri(n))) } else { Key::Prop(Term::from(iri(n))) });
    let f = SeedFilter::new(reads.to_vec(), &base);
    let mut keep = f.keeper();
    let adult = q("p", rdf::TYPE.into_owned(), iri("Adult"));
    for kept in [&adult, &q("p", iri("hasKid"), iri("c")), &q("p", iri("parentOf"), iri("e")), &sub_class] {
      assert!(keep(kept), "{kept}");
    }
    for dropped in [&q("z", rdf::TYPE.into_owned(), iri("Other")), &q("z", iri("unrelated"), iri("y"))] {
      assert!(!keep(dropped), "{dropped}");
    }
    assert!(keep(&adult), "memo gives the same answer");
  }
}
