//! The core abstraction for the reasoning and query stack.
//!
//! [`Dataset`] represents a virtual RDF dataset that can resolve quad patterns.
//! Every layer in the architecture—physical storage, RDFS reasoning, OWL
//! entailment, domain-specific rules—implements this single trait.
//!
//! The SPARQL evaluator ([`crate::sparql`]) is generic over `Dataset`, and
//! reasoning layers wrap an inner `Dataset`, so they compose naturally:
//!
//! ```text
//!     ┌───────────────────────┐
//!     │  ReasoningDataset<D>  │  implements Dataset
//!     │  (OWL RL rules)       │
//!     ├───────────────────────┤
//!     │  ReasoningDataset<D>  │  implements Dataset
//!     │  (RDFS rules)         │
//!     ├───────────────────────┤
//!     │  OxigraphDataset      │  implements Dataset
//!     │  (physical store)     │
//!     └───────────────────────┘
//! ```
//!
//! A SPARQL query evaluated against the top layer will, when resolving BGPs,
//! call [`Dataset::quads_matching`] on that layer, which in turn calls through
//! to the layers below—each adding its own entailments.
//!
//! # Implementing `Dataset`
//!
//! The only required method is [`Dataset::quads_matching`]. All other methods
//! have default implementations built on top of it. Override them when a more
//! efficient implementation is available (e.g., the base store can check
//! containment via an index lookup rather than iterating).
//!
//! # Example
//!
//! ```rust,ignore
//! use oxrdf::*;
//! use my_crate::dataset::Dataset;
//!
//! fn count_types<D: Dataset>(dataset: &D, subject: NamedOrBlankNodeRef<'_>) -> Result<usize, D::Error> {
//!     let rdf_type = NamedNodeRef::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap();
//!     let count = dataset
//!         .quads_matching(Some(subject), Some(rdf_type), None, None)
//!         .filter_map(|r| r.ok())
//!         .count();
//!     Ok(count)
//! }
//! ```

use oxrdf::{
  GraphName, GraphNameRef, NamedNode, NamedNodeRef, NamedOrBlankNode, NamedOrBlankNodeRef, Quad,
  QuadRef, Term, TermRef,
};

/// A virtual RDF dataset that can resolve quad patterns.
///
/// This is the fundamental abstraction of the system. A quad pattern is a
/// four-tuple `(subject?, predicate?, object?, graph?)` where each component
/// is either a concrete RDF term or a wildcard (`None`). The dataset returns
/// all quads that match the pattern.
///
/// # Contract
///
/// - `quads_matching` with all-`None` arguments returns every quad in the dataset.
/// - `quads_matching` with all-`Some` arguments returns at most one distinct quad
///   (though duplicates are permitted; consumers should handle deduplication if needed).
/// - The iterator may yield errors at any point (e.g., storage I/O failures).
///   Consumers must check each `Result`.
/// - The order of results is unspecified.
/// - The iterator borrows `&self` for lifetime `'a`. Implementations must not
///   require `&mut self` for reads—this allows concurrent queries.
pub trait Dataset {
  /// The error type for operations on this dataset.
  ///
  /// Use [`std::convert::Infallible`] for in-memory datasets that cannot fail.
  type Error: std::error::Error + Send + Sync + 'static;

  /// Returns an iterator over all quads matching the given pattern.
  ///
  /// `None` in any position is a wildcard that matches any value.
  ///
  /// # Arguments
  ///
  /// * `subject`    — Match quads with this subject, or any subject if `None`.
  /// * `predicate`  — Match quads with this predicate, or any predicate if `None`.
  /// * `object`     — Match quads with this object, or any object if `None`.
  /// * `graph_name` — Match quads in this graph, or in any graph if `None`.
  ///                   Use `Some(GraphNameRef::DefaultGraph)` to query only
  ///                   the default graph.
  ///
  /// # Errors
  ///
  /// Individual items in the iterator may be errors (e.g., I/O failures in
  /// the backing store). The iterator itself is infallible to construct.
  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_>;

  /// Checks whether the dataset contains at least one quad matching the pattern.
  ///
  /// This is semantically equivalent to checking if [`quads_matching`](Self::quads_matching)
  /// returns a non-empty iterator, but implementations may override it with
  /// a more efficient check (e.g., an index probe that avoids allocating an iterator).
  ///
  /// # Arguments
  ///
  /// Same as [`quads_matching`](Self::quads_matching), but all positions are concrete
  /// (no wildcards). To check for the existence of *any* match with wildcards,
  /// use `quads_matching(...).next().is_some()`.
  fn contains(&self, quad: QuadRef) -> Result<bool, Self::Error> {
    let mut iter = self.quads_matching(
      Some(quad.subject),
      Some(quad.predicate),
      Some(quad.object),
      Some(quad.graph_name),
    );
    match iter.next() {
      Some(Ok(_)) => Ok(true),
      Some(Err(e)) => Err(e),
      None => Ok(false),
    }
  }

  /// Returns the number of quads matching the pattern.
  ///
  /// The default implementation exhausts the iterator from [`quads_matching`](Self::quads_matching).
  /// Override if the backing store can answer count queries more efficiently.
  ///
  /// # Errors
  ///
  /// Returns the first error encountered while iterating, if any.
  fn count_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Result<usize, Self::Error> {
    let mut count = 0usize;
    for result in self.quads_matching(subject, predicate, object, graph_name) {
      result?; // propagate errors
      count += 1;
    }
    Ok(count)
  }

  /// Checks whether the dataset is empty (contains no quads).
  ///
  /// The default implementation checks if the all-wildcard pattern returns any results.
  fn is_empty(&self) -> Result<bool, Self::Error> {
    let mut iter = self.quads_matching(None, None, None, None);
    match iter.next() {
      Some(Ok(_)) => Ok(false),
      Some(Err(e)) => Err(e),
      None => Ok(true),
    }
  }

  /// Provenance only: the quads matching the pattern (any graph) that were
  /// stated rather than derived, the leaves of proofs over this dataset. Do
  /// not override it to mean anything else. Default: every matching quad.
  fn stored_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    self.quads_matching(subject, predicate, object, None)
  }
}

/// Blanket implementation: a reference to a Dataset is itself a Dataset.
///
/// This is important for ergonomics — functions can take `&impl Dataset`
/// and we can pass `&&OxigraphDataset` without issues.
impl<D: Dataset> Dataset for &D {
  type Error = D::Error;

  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    (**self).quads_matching(subject, predicate, object, graph_name)
  }

  fn contains(&self, quad: QuadRef) -> Result<bool, Self::Error> {
    (**self).contains(quad)
  }

  fn count_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Result<usize, Self::Error> {
    (**self).count_matching(subject, predicate, object, graph_name)
  }

  fn is_empty(&self) -> Result<bool, Self::Error> {
    (**self).is_empty()
  }

  fn stored_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    (**self).stored_matching(subject, predicate, object)
  }
}

// ─── In-Memory Dataset for Testing ──────────────────────────────────────────

/// A simple in-memory dataset backed by a `Vec<Quad>`.
///
/// This is primarily intended for testing and for reasoning layers that need
/// to store entailed quads. It performs linear scans for pattern matching,
/// which is acceptable for small datasets but not suitable for large-scale use.
///
/// # Example
///
/// ```rust,ignore
/// use oxrdf::*;
/// use my_crate::dataset::{Dataset, InMemoryDataset};
///
/// let mut dataset = InMemoryDataset::new();
/// dataset.insert(Quad::new(
///     NamedNode::new("http://example.org/alice").unwrap(),
///     NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap(),
///     NamedNode::new("http://example.org/Person").unwrap(),
///     GraphName::DefaultGraph,
/// ));
///
/// assert!(!dataset.is_empty().unwrap());
/// assert_eq!(dataset.count_matching(None, None, None, None).unwrap(), 1);
/// ```
#[derive(Debug, Clone, Default)]
pub struct InMemoryDataset {
  quads: Vec<Quad>,
}

impl InMemoryDataset {
  /// Creates an empty in-memory dataset.
  pub fn new() -> Self {
    Self { quads: Vec::new() }
  }

  /// Creates an in-memory dataset from an existing collection of quads.
  pub fn from_quads(quads: Vec<Quad>) -> Self {
    Self { quads }
  }

  /// Inserts a quad into the dataset.
  ///
  /// Does not check for duplicates — call [`dedup`](Self::dedup) if needed.
  pub fn insert(&mut self, quad: Quad) -> &mut Self {
    self.quads.push(quad);
    self
  }

  /// Inserts many quads from an Iter, into the dataset.
  ///
  pub fn insert_many<I>(&mut self, quads: I) -> &mut Self
  where
    I: IntoIterator<Item = Quad>,
  {
    for quad in quads {
      self.quads.push(quad);
    }
    self
  }

  /// Removes duplicate quads.
  pub fn dedup(&mut self) {
    self
      .quads
      .sort_by(|a, b| quad_sort_key(a).cmp(&quad_sort_key(b)));
    self.quads.dedup();
  }

  /// Returns the number of quads (including duplicates).
  pub fn len(&self) -> usize {
    self.quads.len()
  }

  /// Returns a reference to the underlying quads.
  pub fn quads(&self) -> &[Quad] {
    &self.quads
  }
}

/// Produces a sort key for a quad. We use the `ToString` representations
/// which is not the most efficient approach but is correct and simple
/// for a test/utility structure.
fn quad_sort_key(q: &Quad) -> (String, String, String, String) {
  (
    q.subject.to_string(),
    q.predicate.to_string(),
    q.object.to_string(),
    q.graph_name.to_string(),
  )
}

impl Dataset for InMemoryDataset {
  type Error = std::convert::Infallible;

  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    // Convert to owned for the filter closure
    let subject_owned = subject.map(NamedOrBlankNode::from);
    let predicate_owned = predicate.map(NamedNode::from);
    let object_owned = object.map(Term::from);
    let graph_name_owned = graph_name.map(GraphName::from);

    Box::new(
      self
        .quads
        .iter()
        .filter(move |q| {
          subject_owned.as_ref().map_or(true, |s| q.subject == *s)
            && predicate_owned.as_ref().map_or(true, |p| q.predicate == *p)
            && object_owned.as_ref().map_or(true, |o| q.object == *o)
            && graph_name_owned
              .as_ref()
              .map_or(true, |g| q.graph_name == *g)
        })
        .cloned()
        .map(Ok),
    )
  }

  fn count_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Result<usize, Self::Error> {
    // Convert to owned for the filter closure
    let subject_owned = subject.map(NamedOrBlankNode::from);
    let predicate_owned = predicate.map(NamedNode::from);
    let object_owned = object.map(Term::from);
    let graph_name_owned = graph_name.map(GraphName::from);

    Ok(
      self
        .quads
        .iter()
        .filter(|q| {
          subject_owned.as_ref().map_or(true, |s| q.subject == *s)
            && predicate_owned.as_ref().map_or(true, |p| q.predicate == *p)
            && object_owned.as_ref().map_or(true, |o| q.object == *o)
            && graph_name_owned
              .as_ref()
              .map_or(true, |g| q.graph_name == *g)
        })
        .count(),
    )
  }

  fn is_empty(&self) -> Result<bool, Self::Error> {
    Ok(self.quads.is_empty())
  }
}

// ─── Pattern Matching Utility ───────────────────────────────────────────────

/// Tests whether a quad matches a quad pattern.
///
/// This is the core matching logic used by both `InMemoryDataset` and
/// `ReasoningDataset` (for filtering entailed quads). It is intentionally
/// a free function so it can be reused across modules.
///
/// `None` in any position matches anything. `Some(term)` matches only
/// if the quad's corresponding component equals `term`.
pub fn matches_pattern(
  quad: &Quad,
  subject: Option<NamedOrBlankNodeRef<'_>>,
  predicate: Option<NamedNodeRef<'_>>,
  object: Option<TermRef<'_>>,
  graph_name: Option<GraphNameRef<'_>>,
) -> bool {
  if let Some(s) = subject {
    if quad.subject.as_ref() != s {
      return false;
    }
  }
  if let Some(p) = predicate {
    if quad.predicate.as_ref() != p {
      return false;
    }
  }
  if let Some(o) = object {
    if quad.object.as_ref() != o {
      return false;
    }
  }
  if let Some(g) = graph_name {
    if quad.graph_name.as_ref() != g {
      return false;
    }
  }
  true
}
