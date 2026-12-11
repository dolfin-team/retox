use oxrdf::Triple;
use smallvec::SmallVec;

use crate::{
  Bindings, TriplePattern,
  engine::rete::{NodeId, beta::Memory},
};

/// An alpha node — performs single-triple pattern matching.
///
/// Alpha nodes are the leaf nodes of the Rete network. Each alpha node
/// tests a single triple against a triple pattern. They maintain an
/// "alpha memory" of all triples that have matched the pattern.
///
/// # Alpha Memory
///
/// The alpha memory stores tuples of (triple, bindings) representing
/// all triples that have passed the pattern test. This memory allows
/// the network to efficiently handle retract operations and avoid
/// re-testing existing triples.
#[derive(Debug, Clone)]
pub struct AlphaNode {
  /// Unique identifier for this node in the network.
  pub id: NodeId,
  /// The triple pattern this node tests against.
  pub pattern: TriplePattern,
  /// Triples that have passed this test (alpha memory).
  ///
  /// Stores pairs of the matching triple and any variable bindings
  /// extracted during the match.
  pub memory: Memory<(Triple, Bindings)>,
  /// Beta nodes that receive output from this alpha node.
  ///
  /// Multiple beta nodes may depend on this alpha's output for
  /// different rule conditions.
  pub children: SmallVec<[NodeId; 4]>,
}

impl AlphaNode {
  pub fn new(pattern: TriplePattern) -> Self {
    Self {
      id: NodeId(0), // assigned by the network when registered
      pattern,
      memory: Memory::default(),
      children: SmallVec::new(),
    }
  }

  /// Tests whether a triple matches this node's pattern.
  pub fn test(&self, triple: &Triple) -> Option<Bindings> {
    self.pattern.matches(triple)
  }
}
