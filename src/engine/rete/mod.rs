pub mod alpha;
pub mod beta;
pub mod builtin_filter;
pub mod network;
pub mod terminal;

/// A unique identifier for nodes in the Rete network.
///
/// Each node in the network (alpha, beta, or terminal) receives a unique
/// ID used for referencing and linking nodes together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(u32);
