use oxrdf::Triple;

use crate::{Bindings, TriplePattern, Variable, engine::rete::NodeId, rules::model::skolemize};

/// Terminal node — fires a rule when all conditions are satisfied.
///
/// Terminal nodes represent the end of a rule's network path. When
/// a binding reaches a terminal node, all conditions of the rule
/// have been satisfied. The terminal node is responsible for
/// instantiating the rule's conclusions with the matched bindings.
///
/// # Rule Firing
///
/// When a binding reaches the terminal node, the conclusion patterns
/// are instantiated using the variable bindings. The resulting triples
/// are the derived facts from the rule firing.
#[derive(Debug, Clone)]
pub struct TerminalNode {
  /// Unique identifier for this node in the network.
  pub id: NodeId,
  /// The name of the rule that this terminal represents.
  pub rule_name: String,
  /// The conclusion (head) patterns of the rule.
  ///
  /// These patterns are instantiated with concrete terms using
  /// the bindings from the matched conditions.
  pub conclusions: Vec<TriplePattern>,
  /// Rule's existentials, bound per firing by `skolemize`.
  pub existentials: Vec<Variable>,
  /// Sorted body∩head vars (excl. existentials): the Skolem key.
  pub frontier: Vec<Variable>,
  /// The parent beta node that feeds into this terminal.
  pub parent: NodeId,
}

impl TerminalNode {
  /// Instantiates conclusion patterns with concrete bindings.
  ///
  /// Takes a set of bindings from matched conditions and produces
  /// the resulting RDF triples by substituting variables with their
  /// bound values in each conclusion pattern.
  ///
  /// # Returns
  ///
  /// A vector of triples representing the derived facts from this
  /// rule firing.
  ///
  /// # Notes
  ///
  /// - Subject positions can only be NamedNodes or BlankNodes
  /// - Predicate positions can only be NamedNodes (IRIs)
  /// - Object positions can be NamedNodes, BlankNodes, or Literals
  pub fn instantiate(&self, bindings: &Bindings) -> Vec<Triple> {
    let b = skolemize(&self.rule_name, &self.existentials, &self.frontier, bindings);
    self.conclusions.iter().filter_map(|pattern| pattern.instantiate(&b)).collect()
  }
}
