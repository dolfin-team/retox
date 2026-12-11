//!
//! This module provides [`OxigraphDataset`], the **base layer** of any reasoning stack.
//!
//! It wraps an Oxigraph [`Store`] and implements the [`Dataset`] trait, bridging
//! Oxigraph's native quad-pattern lookup API with our unified `Dataset` abstraction.
//!
//! ## Position in the Stack
//!
//! ```text
//!    SPARQL Query
//!        │
//!        ▼
//! ┌---------------------┐
//! │  ReasoningDataset   │  ← implements Dataset, wraps OxigraphDataset
//! ├---------------------┤
//! │  OxigraphDataset    │  ← THIS FILE — implements Dataset
//! ├---------------------┤
//! │  Oxigraph Store     │  ← physical storage (memory or RocksDB)
//! └---------------------┘
//! ```
//!
//! ## Design Rationale
//!
//! Oxigraph's [`Store`] already exposes a `quads_for_pattern` method that accepts
//! `Option<SubjectRef>`, `Option<NamedNodeRef>`, `Option<TermRef>`, and
//! `Option<GraphNameRef>` — an almost perfect match for our `Dataset::quads_matching`
//! signature. This wrapper is therefore intentionally thin: it delegates directly
//! without copying or buffering quads.
//!
//! ### Why not use `oxigraph::store::Store` directly?
//!
//! `Store` is a concrete type tied to Oxigraph's internal storage pipeline.
//! Reasoning layers above need a **trait object** or generic bound so they can be
//! stacked (e.g., `ReasoningDataset<OxigraphDataset>`). The wrapper provides that
//! indirection while keeping zero-cost access to the store for administrative
//! operations (loading data, SPARQL updates, etc.).
//!
//! ## Usage
//!
//! ```rust,ignore
//! use oxigraph::store::Store;
//! use crate::oxigraph_dataset::OxigraphDataset;
//! use crate::dataset::Dataset;
//!
//! let store = Store::new().unwrap();
//! // ... load triples into store ...
//! let dataset = OxigraphDataset::new(store);
//!
//! // Use directly as a Dataset
//! let quads: Vec<_> = dataset
//!     .quads_matching(None, None, None, None)
//!     .collect();
//! ```

use oxigraph::store::{StorageError, Store};
use oxrdf::{GraphNameRef, NamedNodeRef, NamedOrBlankNodeRef, Quad, QuadRef, TermRef};

use crate::model::dataset::Dataset;

// -----------------------------------------------------------------------------
// OxigraphDataset
// -----------------------------------------------------------------------------

/// A [`Dataset`] implementation backed by an Oxigraph [`Store`].
///
/// This is the **bottom layer** of any reasoning stack. All other layers
/// delegate to this (directly or transitively) for physical quad lookup.
///
/// ## Thread Safety
///
/// [`Store`] is `Clone + Send + Sync` — cloning is cheap (it shares the
/// underlying storage). [`OxigraphDataset`] inherits these properties.
///
/// ## Error Type
///
/// Uses [`StorageError`], Oxigraph's native I/O error type, as the associated
/// `Dataset::Error`. Layers above must either propagate this error or map it
/// into their own error type.
///
/// ## Example
///
/// ```rust,ignore
/// let store = Store::new()?;
/// let dataset = OxigraphDataset::new(store);
///
/// // Access the inner store for administrative operations
/// dataset.store().load_from_file("data.ttl")?;
///
/// // Query via the Dataset trait
/// let quads: Vec<_> = dataset
///     .quads_matching(None, None, None, None)
///     .collect::<Result<_, _>>()?;
/// ```
#[derive(Clone)]
pub struct OxigraphDataset {
  /// The underlying Oxigraph store.
  ///
  /// Kept private so callers go through `Dataset` for reads, and through
  /// `store()` / `store_mut()` only when they explicitly need Oxigraph-
  /// specific operations (bulk loading, SPARQL Update, transactions, etc.).
  store: Store,
}

impl OxigraphDataset {
  // -- Constructors ----------------------------------------------------------

  /// Create an [`OxigraphDataset`] wrapping the given [`Store`].
  ///
  /// The store is **not** reset or modified; any existing triples remain
  /// accessible immediately through the [`Dataset`] interface.
  ///
  /// # Example
  ///
  /// ```rust,ignore
  /// let store = Store::new()?;
  /// let dataset = OxigraphDataset::new(store);
  /// ```
  pub fn new(store: Store) -> Self {
    Self { store }
  }

  /// Create an [`OxigraphDataset`] backed by a **new, empty in-memory store**.
  ///
  /// Convenience constructor for tests and ephemeral reasoning sessions where
  /// persistence is not required.
  ///
  /// # Errors
  ///
  /// Returns [`StorageError`] if Oxigraph cannot allocate the store (rare in
  /// the in-memory case, but the API is fallible for consistency).
  ///
  /// # Example
  ///
  /// ```rust,ignore
  /// let dataset = OxigraphDataset::new_in_memory()?;
  /// ```
  pub fn new_in_memory() -> Result<Self, StorageError> {
    Ok(Self::new(Store::new()?))
  }

  // -- Store access ----------------------------------------------------------

  /// Immutable reference to the underlying [`Store`].
  ///
  /// Use this for Oxigraph-specific read operations that are not exposed
  /// through the [`Dataset`] trait (e.g., named-graph enumeration,
  /// statistics, SPARQL Update execution).
  ///
  /// # Example
  ///
  /// ```rust,ignore
  /// let quad_count = dataset.store().len()?;
  /// ```
  pub fn store(&self) -> &Store {
    &self.store
  }

  /// Mutable reference to the underlying [`Store`].
  ///
  /// Use this for write operations: inserting quads, loading files,
  /// running SPARQL Update, etc.
  ///
  /// Prefer loading data **before** wrapping the store in reasoning layers
  /// so that materialize() sees a complete base dataset.
  ///
  /// # Example
  ///
  /// ```rust,ignore
  /// dataset.store_mut().insert(&quad)?;
  /// ```
  pub fn store_mut(&mut self) -> &mut Store {
    &mut self.store
  }

  /// Consume this wrapper and return the inner [`Store`].
  ///
  /// Useful when you need to move the store out of the dataset, e.g. to
  /// pass it to another subsystem after reasoning is complete.
  pub fn into_store(self) -> Store {
    self.store
  }
}

// -----------------------------------------------------------------------------
// Dataset implementation
// -----------------------------------------------------------------------------

impl Dataset for OxigraphDataset {
  /// Oxigraph's own storage error — propagated without wrapping.
  type Error = oxigraph::store::StorageError;

  /// Resolve a quad pattern against the Oxigraph store.
  ///
  /// Delegates directly to [`Store::quads_for_pattern`], which uses
  /// Oxigraph's internal indices (SPOG, POSG, OSPG, GSPO, …) to evaluate
  /// each combination of bound/wildcard positions efficiently.
  ///
  /// # Wildcard Semantics
  ///
  /// `None` in any position is a wildcard matching all values:
  ///
  /// | `subject` | `predicate` | `object` | `graph_name` | Oxigraph index used |
  /// |-----------|-------------|----------|--------------|---------------------|
  /// | Some      | Some        | Some     | Some         | SPOG (exact lookup) |
  /// | Some      | Some        | None     | None         | SP__ |
  /// | None      | Some        | None     | None         | _P__ |
  /// | None      | None        | None     | None         | full scan |
  ///
  /// # Lifetime
  ///
  /// The returned iterator borrows `self` for its entire lifetime, so the
  /// dataset must outlive the iterator. Collect into a `Vec` if you need to
  /// release the borrow early.
  ///
  /// # Errors
  ///
  /// Each item in the iterator is `Result<Quad, StorageError>`. Storage errors
  /// are rare in the in-memory backend but can occur with the RocksDB backend
  /// under disk or I/O failure.
  fn quads_matching(
    &self,
    subject: Option<NamedOrBlankNodeRef<'_>>,
    predicate: Option<NamedNodeRef<'_>>,
    object: Option<TermRef<'_>>,
    graph_name: Option<GraphNameRef<'_>>,
  ) -> Box<dyn Iterator<Item = Result<Quad, Self::Error>> + '_> {
    Box::new(
      self
        .store
        .quads_for_pattern(subject, predicate, object, graph_name),
    )
  }

  /// Check whether a specific quad exists in the store.
  ///
  /// # Override Rationale
  ///
  /// The default [`Dataset::contains`] implementation calls `quads_matching`
  /// and checks `next().is_some()`. Oxigraph provides a dedicated
  /// [`Store::contains`] method that uses a direct index lookup without
  /// constructing an iterator, making this override meaningful for
  /// performance-sensitive code paths (e.g., rule firing checks in the
  /// reasoner).
  ///
  /// # Errors
  ///
  /// Propagates [`StorageError`] from the underlying store.
  fn contains(&self, quad: QuadRef) -> Result<bool, Self::Error> {
    self.store.contains(quad)
  }
}

// -----------------------------------------------------------------------------
// std::fmt::Debug
// -----------------------------------------------------------------------------

impl std::fmt::Debug for OxigraphDataset {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    // Store does not expose a quad count without a Result, so we keep
    // the Debug output simple to avoid panicking in fmt.
    f.debug_struct("OxigraphDataset")
      .field("store", &"<oxigraph::store::Store>")
      .finish()
  }
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
  use super::*;
  use oxrdf::{BlankNode, GraphName, Literal, NamedNode, NamedOrBlankNode, Quad, Term, vocab::rdf};

  // -- Helpers ---------------------------------------------------------------

  /// Build an in-memory OxigraphDataset pre-loaded with a small fixture graph.
  ///
  /// Fixture quads (all in the default graph):
  ///
  /// ```text
  /// :alice  rdf:type        :Person .
  /// :alice  :name           "Alice" .
  /// :bob    rdf:type        :Person .
  /// :bob    :name           "Bob" .
  /// :carol  rdf:type        :Agent .
  /// :carol  :name           "Carol" .
  /// :alice  :knows          :bob .
  /// :bob    :knows          :carol .
  /// ```
  fn fixture() -> OxigraphDataset {
    let ds = OxigraphDataset::new_in_memory().expect("store alloc");

    let alice = NamedNode::new_unchecked("http://example.org/alice");
    let bob = NamedNode::new_unchecked("http://example.org/bob");
    let carol = NamedNode::new_unchecked("http://example.org/carol");
    let person = NamedNode::new_unchecked("http://example.org/Person");
    let agent = NamedNode::new_unchecked("http://example.org/Agent");
    let name = NamedNode::new_unchecked("http://example.org/name");
    let knows = NamedNode::new_unchecked("http://example.org/knows");
    let rdf_type = rdf::TYPE;

    let quads = vec![
      Quad::new(
        NamedOrBlankNode::NamedNode(alice.clone()),
        rdf_type,
        Term::NamedNode(person.clone()),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(alice.clone()),
        name.clone(),
        Term::Literal(Literal::new_simple_literal("Alice")),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(bob.clone()),
        rdf_type,
        Term::NamedNode(person.clone()),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(bob.clone()),
        name.clone(),
        Term::Literal(Literal::new_simple_literal("Bob")),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(carol.clone()),
        rdf_type,
        Term::NamedNode(agent.clone()),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(carol.clone()),
        name.clone(),
        Term::Literal(Literal::new_simple_literal("Carol")),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(alice.clone()),
        knows.clone(),
        Term::NamedNode(bob.clone()),
        GraphName::DefaultGraph,
      ),
      Quad::new(
        NamedOrBlankNode::NamedNode(bob.clone()),
        knows.clone(),
        Term::NamedNode(carol.clone()),
        GraphName::DefaultGraph,
      ),
    ];

    for q in quads {
      ds.store().insert(&q).expect("insert");
    }

    ds
  }

  fn nn(s: &str) -> NamedNode {
    NamedNode::new_unchecked(format!("http://example.org/{s}"))
  }

  // -- Constructor tests -----------------------------------------------------

  /// new_in_memory() returns an empty dataset.
  #[test]
  fn test_new_in_memory_is_empty() {
    let ds = OxigraphDataset::new_in_memory().unwrap();
    let quads: Vec<_> = ds
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert!(quads.is_empty(), "Fresh store should be empty");
  }

  /// new() wraps an existing Store without modifying it.
  #[test]
  fn test_new_preserves_existing_store() {
    let store = Store::new().unwrap();
    let quad = Quad::new(
      NamedOrBlankNode::NamedNode(nn("s")),
      nn("p"),
      Term::NamedNode(nn("o")),
      GraphName::DefaultGraph,
    );
    store.insert(&quad).unwrap();

    let ds = OxigraphDataset::new(store);
    let quads: Vec<_> = ds
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(
      quads.len(),
      1,
      "Existing quad should be visible after wrapping"
    );
  }

  // -- quads_matching wildcard combinations ----------------------------------

  /// Full wildcard returns every quad in the default graph.
  #[test]
  fn test_full_wildcard_returns_all_quads() {
    let ds = fixture();
    let quads: Vec<_> = ds
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(quads.len(), 8);
  }

  /// Binding subject to :alice returns only her quads.
  #[test]
  fn test_subject_bound_filters_correctly() {
    let ds = fixture();
    let alice = nn("alice");
    let quads: Vec<_> = ds
      .quads_matching(
        Some(NamedOrBlankNodeRef::NamedNode(alice.as_ref())),
        None,
        None,
        None,
      )
      .collect::<Result<_, _>>()
      .unwrap();
    // alice has: rdf:type, name, knows  → 3 quads
    assert_eq!(quads.len(), 3);
    for q in &quads {
      assert_eq!(q.subject, NamedOrBlankNode::NamedNode(alice.clone()));
    }
  }

  /// Binding predicate to rdf:type returns all type assertions.
  #[test]
  fn test_predicate_bound_rdf_type() {
    let ds = fixture();
    let quads: Vec<_> = ds
      .quads_matching(None, Some(rdf::TYPE), None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    // alice→Person, bob→Person, carol→Agent  → 3 quads
    assert_eq!(quads.len(), 3);
    for q in &quads {
      assert_eq!(q.predicate, rdf::TYPE.into_owned());
    }
  }

  /// Binding object to :Person returns alice and bob's type triples.
  #[test]
  fn test_object_bound_named_node() {
    let ds = fixture();
    let person = nn("Person");
    let quads: Vec<_> = ds
      .quads_matching(None, None, Some(TermRef::NamedNode(person.as_ref())), None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(quads.len(), 2);
    for q in &quads {
      assert_eq!(q.object, Term::NamedNode(person.clone()));
    }
  }

  /// Binding subject AND predicate narrows to a single value.
  #[test]
  fn test_subject_and_predicate_bound() {
    let ds = fixture();
    let alice = nn("alice");
    let knows = nn("knows");
    let quads: Vec<_> = ds
      .quads_matching(
        Some(NamedOrBlankNodeRef::NamedNode(alice.as_ref())),
        Some(knows.as_ref()),
        None,
        None,
      )
      .collect::<Result<_, _>>()
      .unwrap();
    // alice knows bob → 1 quad
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].subject, NamedOrBlankNode::NamedNode(alice));
    assert_eq!(quads[0].predicate, knows);
  }

  /// Binding all four positions — exact quad lookup.
  #[test]
  fn test_all_positions_bound_existing_quad() {
    let ds = fixture();
    let alice = nn("alice");
    let bob = nn("bob");
    let knows = nn("knows");
    let quads: Vec<_> = ds
      .quads_matching(
        Some(NamedOrBlankNodeRef::NamedNode(alice.as_ref())),
        Some(knows.as_ref()),
        Some(TermRef::NamedNode(bob.as_ref())),
        Some(GraphNameRef::DefaultGraph),
      )
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(quads.len(), 1);
  }

  /// All positions bound but quad does not exist → empty result.
  #[test]
  fn test_all_positions_bound_missing_quad() {
    let ds = fixture();
    let alice = nn("alice");
    let carol = nn("carol");
    let knows = nn("knows");
    let quads: Vec<_> = ds
      .quads_matching(
        Some(NamedOrBlankNodeRef::NamedNode(alice.as_ref())),
        Some(knows.as_ref()),
        Some(TermRef::NamedNode(carol.as_ref())), // alice does NOT know carol
        Some(GraphNameRef::DefaultGraph),
      )
      .collect::<Result<_, _>>()
      .unwrap();
    assert!(quads.is_empty());
  }

  /// Object bound to a literal value.
  #[test]
  fn test_object_bound_literal() {
    let ds = fixture();
    let alice_lit = Literal::new_simple_literal("Alice");
    let quads: Vec<_> = ds
      .quads_matching(None, None, Some(TermRef::Literal(alice_lit.as_ref())), None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].object, Term::Literal(alice_lit));
  }

  // -- contains() override ---------------------------------------------------

  /// contains() returns true for an existing quad.
  #[test]
  fn test_contains_existing_quad() {
    let ds = fixture();
    let alice = nn("alice");
    let bob = nn("bob");
    let knows = nn("knows");
    let result = ds
      .contains(QuadRef::new(
        NamedOrBlankNodeRef::NamedNode(alice.as_ref()),
        knows.as_ref(),
        TermRef::NamedNode(bob.as_ref()),
        GraphNameRef::DefaultGraph,
      ))
      .unwrap();
    assert!(result);
  }

  /// contains() returns false for a missing quad.
  #[test]
  fn test_contains_missing_quad() {
    let ds = fixture();
    let alice = nn("alice");
    let carol = nn("carol");
    let knows = nn("knows");
    let result = ds
      .contains(QuadRef::new(
        NamedOrBlankNodeRef::NamedNode(alice.as_ref()),
        knows.as_ref(),
        TermRef::NamedNode(carol.as_ref()),
        GraphNameRef::DefaultGraph,
      ))
      .unwrap();
    assert!(!result);
  }

  /// contains() default-impl path via quads_matching produces the same
  /// answer as the overridden path.
  #[test]
  fn test_contains_consistent_with_quads_matching() {
    let ds = fixture();
    let alice = nn("alice");
    let rdf_type = rdf::TYPE;
    let person = nn("Person");

    let via_contains = ds
      .contains(QuadRef::new(
        NamedOrBlankNodeRef::NamedNode(alice.as_ref()),
        rdf_type,
        TermRef::NamedNode(person.as_ref()),
        GraphNameRef::DefaultGraph,
      ))
      .unwrap();

    let via_matching = ds
      .quads_matching(
        Some(NamedOrBlankNodeRef::NamedNode(alice.as_ref())),
        Some(rdf_type),
        Some(TermRef::NamedNode(person.as_ref())),
        Some(GraphNameRef::DefaultGraph),
      )
      .next()
      .is_some();

    assert_eq!(via_contains, via_matching);
  }

  // -- Store accessor tests --------------------------------------------------

  /// store() gives read access to the underlying store.
  #[test]
  fn test_store_accessor_read() {
    let ds = fixture();
    // Store::len() returns the number of quads (including named graphs).
    // We just check it does not panic and returns a positive number.
    let len = ds.store().len().unwrap();
    assert!(len >= 8, "Fixture has 8 quads, got {len}");
  }

  /// store_mut() allows inserting new quads that become visible via quads_matching.
  #[test]
  fn test_store_mut_insert_visible_via_dataset() {
    let mut ds = OxigraphDataset::new_in_memory().unwrap();
    let quad = Quad::new(
      NamedOrBlankNode::NamedNode(nn("s")),
      nn("p"),
      Term::NamedNode(nn("o")),
      GraphName::DefaultGraph,
    );
    ds.store_mut().insert(&quad).unwrap();

    let quads: Vec<_> = ds
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(quads.len(), 1);
  }

  /// into_store() consumes the wrapper and returns the store.
  #[test]
  fn test_into_store_returns_store() {
    let store = Store::new().unwrap();
    let quad = Quad::new(
      NamedOrBlankNode::NamedNode(nn("s")),
      nn("p"),
      Term::NamedNode(nn("o")),
      GraphName::DefaultGraph,
    );
    store.insert(&quad).unwrap();

    let ds = OxigraphDataset::new(store);
    let recovered = ds.into_store();
    // The quad should still be there.
    let count = recovered.len().unwrap();
    assert_eq!(count, 1);
  }

  // -- Named graph tests -----------------------------------------------------

  /// Quads in named graphs are visible when graph_name is None (wildcard)
  /// or when explicitly bound to that graph.
  #[test]
  fn test_named_graph_visibility() {
    let ds = OxigraphDataset::new_in_memory().unwrap();
    let named_graph = GraphName::NamedNode(nn("g1"));
    let quad = Quad::new(
      NamedOrBlankNode::NamedNode(nn("s")),
      nn("p"),
      Term::NamedNode(nn("o")),
      named_graph.clone(),
    );
    ds.store().insert(&quad).unwrap();

    // Wildcard graph: visible
    let all: Vec<_> = ds
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(all.len(), 1);

    // Explicit named graph: visible
    let by_graph: Vec<_> = ds
      .quads_matching(
        None,
        None,
        None,
        Some(GraphNameRef::NamedNode(nn("g1").as_ref())),
      )
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(by_graph.len(), 1);

    // Default graph: NOT visible
    let in_default: Vec<_> = ds
      .quads_matching(None, None, None, Some(GraphNameRef::DefaultGraph))
      .collect::<Result<_, _>>()
      .unwrap();
    assert!(in_default.is_empty());
  }

  // -- Blank node subject tests ----------------------------------------------

  /// Blank nodes as subjects are stored and retrieved correctly.
  #[test]
  fn test_blank_node_subject_roundtrip() {
    let ds = OxigraphDataset::new_in_memory().unwrap();
    let bnode = BlankNode::new_unchecked("b0");
    let quad = Quad::new(
      NamedOrBlankNode::BlankNode(bnode.clone()),
      nn("p"),
      Term::NamedNode(nn("o")),
      GraphName::DefaultGraph,
    );
    ds.store().insert(&quad).unwrap();

    let quads: Vec<_> = ds
      .quads_matching(
        Some(NamedOrBlankNodeRef::BlankNode(bnode.as_ref())),
        None,
        None,
        None,
      )
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(quads.len(), 1);
    assert_eq!(quads[0].subject, NamedOrBlankNode::BlankNode(bnode));
  }

  // -- Clone behaviour -------------------------------------------------------

  /// Cloning shares the underlying store: a quad inserted via one handle
  /// is visible through the other.
  #[test]
  fn test_clone_shares_store() {
    let ds1 = OxigraphDataset::new_in_memory().unwrap();
    let ds2 = ds1.clone();

    let quad = Quad::new(
      NamedOrBlankNode::NamedNode(nn("s")),
      nn("p"),
      Term::NamedNode(nn("o")),
      GraphName::DefaultGraph,
    );
    ds1.store().insert(&quad).unwrap();

    let quads: Vec<_> = ds2
      .quads_matching(None, None, None, None)
      .collect::<Result<_, _>>()
      .unwrap();
    assert_eq!(
      quads.len(),
      1,
      "Clone should share the same underlying store"
    );
  }

  // -- Debug format ----------------------------------------------------------

  #[test]
  fn test_debug_does_not_panic() {
    let ds = fixture();
    let s = format!("{ds:?}");
    assert!(s.contains("OxigraphDataset"));
  }
}
