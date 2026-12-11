use log::{debug, info};
use oxrdf::{Term, Triple};
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use smallvec::smallvec;

use crate::{
  Bindings, Condition, PatternTerm, Rule, Variable,
  engine::backward_chain::{lift_triple_builtins, static_order},
  engine::forward_chain::EngineError,
  engine::rete::{
    NodeId,
    alpha::AlphaNode,
    beta::{BetaNode, JoinIndex, Memory, triple_hash},
    builtin_filter::{BuiltinFilterNode, Now, UnitMeta, is_builtin_predicate, is_function_predicate},
    terminal::TerminalNode,
  },
};

/// A builtin condition flattened to the fields the Rete node needs, regardless
/// of whether it arrived as a plain triple (unary / comparison) or a list-subject
/// `BuiltinCall` (n-ary).
struct BuiltinCond {
  predicate: String,
  args: SmallVec<[PatternTerm; 2]>,
  output: PatternTerm,
}

/// Chain order for `rule`'s body: the order backward chaining would pick
/// (`static_order` over the triple-form-lifted conditions, the same
/// `is_builtin_predicate` test as the classification in `add_rule`). A builtin
/// listed before the pattern binding its inputs moves after it.
fn compile_order(rule: &Rule) -> Result<Vec<usize>, EngineError> {
  let mut conds = rule.conditions.clone();
  lift_triple_builtins(&mut conds);
  static_order(&conds).map_err(|unbound| {
    let names: Vec<String> = unbound.iter().map(|v| format!("?{}", v.0)).collect();
    EngineError::RuleCompilation(format!(
      "rule '{}': builtin inputs never bound by another condition: {}",
      rule.name,
      if names.is_empty() { "(unknown builtin predicate)".to_string() } else { names.join(", ") }
    ))
  })
}

// Represents what a condition compiles to
enum ConditionType {
  AlphaPattern(NodeId),
  Builtin(BuiltinCond),
}

/// The Rete Network — a directed acyclic graph for forward-chaining inference.
///
/// The Rete algorithm is a efficient pattern matching algorithm for
/// production rule systems. This network compiles rules into a DAG
/// where:
/// - Alpha nodes test individual triples against patterns
/// - Beta nodes join partial matches from parent nodes
/// - Terminal nodes fire rules when all conditions match
///
/// # Predicate Indexing
///
/// The network maintains a predicate index for efficient candidate
/// selection. When a triple is added, only alpha nodes with matching
/// (or variable) predicates need to be tested.
pub struct ReteNetwork {
  /// Counter for generating unique node IDs.
  next_id: u32,
  /// All alpha nodes in the network, keyed by NodeId.
  alpha_nodes: FxHashMap<NodeId, AlphaNode>,
  /// All beta nodes in the network, keyed by NodeId.
  beta_nodes: FxHashMap<NodeId, BetaNode>,
  /// All terminal nodes in the network, keyed by NodeId.
  terminal_nodes: FxHashMap<NodeId, TerminalNode>,
  /// Quick lookup: which alpha nodes could be affected by a triple?
  ///
  /// Keyed by predicate IRI for fast candidate selection.
  /// The predicate is typically the most selective component of a
  /// triple pattern.
  predicate_index: FxHashMap<Option<String>, Vec<NodeId>>,
  pub builtin_nodes: FxHashMap<NodeId, BuiltinFilterNode>,
  /// Hash index over each beta's left input memory (parent beta or builtin),
  /// keyed by beta id. A removal updates it in place
  /// ([`JoinIndex::remove_entry`]); `clear_tokens` and a memory compaction drop it.
  left_join_indexes: FxHashMap<NodeId, JoinIndex>,
  /// Same, over each beta's right (alpha) memory.
  right_join_indexes: FxHashMap<NodeId, JoinIndex>,
  /// The instant `time:currentTime` evaluates to (see [`Now`]).
  pub now: Now,
  /// `qudt:` descriptions of the seeded unit datatypes (see [`UnitMeta`]).
  pub units: UnitMeta,
}

impl ReteNetwork {
  /// Creates a new empty Rete network.
  pub fn new() -> Self {
    Self {
      next_id: 0,
      alpha_nodes: FxHashMap::default(),
      beta_nodes: FxHashMap::default(),
      terminal_nodes: FxHashMap::default(),
      predicate_index: FxHashMap::default(),
      builtin_nodes: FxHashMap::default(),
      left_join_indexes: FxHashMap::default(),
      right_join_indexes: FxHashMap::default(),
      now: Now::default(),
      units: UnitMeta::default(),
    }
  }

  /// Generates the next unique node ID.
  fn next_id(&mut self) -> NodeId {
    let id = NodeId(self.next_id);
    self.next_id += 1;
    id
  }

  /// Compiles a rule into the Rete network.
  ///
  /// This transforms a rule into a network path:
  /// 1. Creates an alpha node for each condition (triple pattern)
  /// 2. Creates beta nodes to join conditions together
  /// 3. Creates a terminal node to fire the rule
  ///
  /// # Alpha Node Creation
  ///
  /// For each condition in the rule, an alpha node is created that
  /// tests triples against that pattern. Alpha nodes are indexed
  /// by their predicate for efficient lookup.
  ///
  /// # Beta Node Chaining
  ///
  /// Beta nodes are created to join successive conditions. The
  /// join variables are computed by finding variables that appear
  /// in both the accumulated conditions and the new condition.
  ///
  /// # Empty Conditions
  ///
  /// If a rule has no conditions, it is not added to the network
  /// (such rules would fire unconditionally).
  pub fn add_rule(&mut self, rule: &Rule) -> Result<(), EngineError> {
    if rule.conditions.is_empty() {
      return Ok(());
    }
    // Before any node is created, so a rejected rule leaves the network untouched.
    let order = compile_order(rule)?;

    // Classify each condition as either a standard alpha pattern or a builtin.
    //
    // A plain triple is a builtin iff its predicate is a recognized builtin IRI
    // (comparisons + unary functions); its single subject becomes the lone arg.
    // A `Condition::Builtin` (list subject) is always a builtin: its argument
    // vector carries directly.
    let classified: Vec<ConditionType> = order
      .iter()
      .map(|&i| &rule.conditions[i])
      .map(|condition| match condition {
        Condition::Pattern(pattern) => {
          if let Some(builtin_pred) = is_builtin_predicate(pattern) {
            ConditionType::Builtin(BuiltinCond {
              predicate: builtin_pred,
              args: smallvec![pattern.subject.clone()],
              output: pattern.object.clone(),
            })
          } else {
            // Standard alpha node
            let id = self.next_id();

            let pred_key = match &pattern.predicate {
              PatternTerm::Concrete(Term::NamedNode(n)) => Some(n.as_str().to_string()),
              _ => None,
            };
            self.predicate_index.entry(pred_key).or_default().push(id);

            self.alpha_nodes.insert(
              id,
              AlphaNode {
                id,
                pattern: pattern.clone(),
                memory: Memory::default(),
                children: SmallVec::new(),
              },
            );
            ConditionType::AlphaPattern(id)
          }
        }
        Condition::Builtin(call) => ConditionType::Builtin(BuiltinCond {
          predicate: call.predicate.as_str().to_string(),
          args: call.args.iter().cloned().collect(),
          output: call.output.clone(),
        }),
        // Retraction (`retract_triple`) only undoes monotonic matches, so the
        // Rete cannot evaluate a non-monotonic condition; `ForwardChainEngine`
        // rejects such rules before this point.
        _ => unreachable!("rule '{}': quantified or path condition reached the Rete network", rule.name),
      })
      .collect();

    // Build the beta/filter chain
    // We track the "current tip" of the network, could be a beta node or a filter node
    let mut current_tip: Option<NodeId> = None;
    let mut accumulated_vars: FxHashSet<String> = FxHashSet::default();

    for condition in &classified {
      match condition {
        ConditionType::AlphaPattern(alpha_id) => {
          let alpha = &self.alpha_nodes[alpha_id];
          let pattern_vars: Vec<Variable> =
            alpha.pattern.variables().into_iter().cloned().collect();

          let join_vars: Vec<Variable> = pattern_vars
            .iter()
            .filter(|v| accumulated_vars.contains(&v.0))
            .cloned()
            .collect();

          for v in &pattern_vars {
            accumulated_vars.insert(v.0.clone());
          }

          let beta_id = self.next_id();
          let beta = BetaNode {
            id: beta_id,
            left_parent: current_tip,
            right_parent: *alpha_id,
            join_variables: join_vars,
            memory: Memory::default(),
            children: SmallVec::new(),
          };

          // Link alpha → beta
          self
            .alpha_nodes
            .get_mut(alpha_id)
            .unwrap()
            .children
            .push(beta_id);

          // Link previous tip -> this beta
          if let Some(prev_id) = current_tip {
            self.push_child(prev_id, beta_id);
          }

          self.beta_nodes.insert(beta_id, beta);
          current_tip = Some(beta_id);
        }
        ConditionType::Builtin(cond) => {
          // After `compile_order`, only a body with no pattern at all gets
          // here without a parent: nothing to hang the filter on.
          let Some(parent_id) = current_tip else {
            return Err(EngineError::RuleCompilation(format!(
              "rule '{}': builtin '{}' has no upstream pattern",
              rule.name, cond.predicate
            )));
          };

          // Decide filter vs function mode (see BuiltinFilterNode docs).
          // A function predicate (unary or n-ary) runs in *function mode* when
          // its output position is an as-yet-unbound variable: it computes the
          // value and binds that variable. If the output is a constant or an
          // already-accumulated variable, it stays a *filter* (compute & check).
          let function_mode = is_function_predicate(&cond.predicate)
            && match &cond.output {
              PatternTerm::Variable(v) => !accumulated_vars.contains(&v.0),
              PatternTerm::Concrete(_) => false,
            };

          let filter_id = self.next_id();
          let filter = BuiltinFilterNode {
            id: filter_id,
            parent: parent_id,
            predicate: cond.predicate.clone(),
            args: cond.args.clone(),
            output: cond.output.clone(),
            function_mode,
            memory: Memory::default(),
            children: SmallVec::new(),
          };

          // In function mode the output variable becomes available to later
          // conditions and the head — register it. This reverses the old
          // invariant ("builtins don't introduce new variables"): a
          // value-producing builtin DOES, which is also why function nodes
          // carry their own memory: a downstream right activation joins
          // against it (see BuiltinFilterNode).
          if function_mode {
            if let PatternTerm::Variable(v) = &cond.output {
              accumulated_vars.insert(v.0.clone());
            }
          }

          // Link previous tip -> this filter
          self.push_child(parent_id, filter_id);

          self.builtin_nodes.insert(filter_id, filter);
          current_tip = Some(filter_id);
        }
      }
    }

    // Terminal node at the end of the chain (non-empty body, so a tip exists).
    let Some(tip) = current_tip else {
      return Err(EngineError::RuleCompilation(format!("rule '{}': empty Rete chain", rule.name)));
    };
    let terminal_id = self.next_id();
    let terminal = TerminalNode {
      id: terminal_id,
      rule_name: rule.name.clone(),
      conclusions: rule.conclusions.clone(),
      existentials: rule.existentials.clone(),
      frontier: rule.frontier(),
      parent: tip,
    };

    self.push_child(tip, terminal_id);
    self.terminal_nodes.insert(terminal_id, terminal);
    Ok(())
  }

  /// Helper: push a child onto whichever node type owns `parent_id`
  fn push_child(&mut self, parent_id: NodeId, child_id: NodeId) {
    if let Some(beta) = self.beta_nodes.get_mut(&parent_id) {
      beta.children.push(child_id);
    } else if let Some(builtin) = self.builtin_nodes.get_mut(&parent_id) {
      builtin.children.push(child_id);
    } else {
      panic!("push_child: unknown parent node {}", parent_id);
    }
  }

  /// Gets alpha nodes that might match a triple (by predicate index).
  ///
  /// This is the first step in the matching process. Given a triple,
  /// the predicate index quickly identifies which alpha nodes could
  /// possibly match, avoiding unnecessary pattern tests.
  ///
  /// # Returns
  ///
  /// A vector of NodeIds for alpha nodes that should be tested against
  /// the given triple. This includes:
  /// - Alpha nodes with exact predicate matches
  /// - Alpha nodes with variable predicates (None key)
  fn candidate_alphas(&self, triple: &Triple) -> Vec<NodeId> {
    let pred_key = Some(triple.predicate.as_str().to_string());
    let mut candidates = Vec::new();

    // Exact predicate match
    if let Some(nodes) = self.predicate_index.get(&pred_key) {
      candidates.extend(nodes);
    }
    // Variable predicate patterns (None key)
    if let Some(nodes) = self.predicate_index.get(&None) {
      candidates.extend(nodes);
    }

    candidates
  }

  /// Processes a single triple through the Rete network.
  ///
  /// This is the core matching algorithm:
  /// 1. Find candidate alpha nodes using the predicate index
  /// 2. Test the triple against each candidate alpha node
  /// 3. Store matches in alpha memory
  /// 4. Propagate bindings to child beta nodes
  ///
  /// # Arguments
  ///
  /// * `triple` - The triple to process
  ///
  /// # Returns
  ///
  /// A vector of inferred triples from rules firing as a result of
  /// this triple matching in the network.
  pub fn process_triple_attributed(
    &mut self,
    triple: &Triple,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    let mut results = Vec::new();

    // Find candidate alpha nodes
    let candidates = self.candidate_alphas(triple);

    for alpha_id in candidates {
      // Test against alpha node
      let match_result = {
        let alpha = self.alpha_nodes.get(&alpha_id).unwrap();
        alpha.test(triple)
      };

      if let Some(bindings) = match_result {
        // Store in alpha memory
        let alpha = self.alpha_nodes.get_mut(&alpha_id).unwrap();
        alpha.memory.push((triple.clone(), bindings.clone()));

        // Propagate to beta nodes
        let children: SmallVec<[NodeId; 4]> = self.alpha_nodes[&alpha_id].children.clone();

        for beta_id in children {
          results.extend(self.activate_beta_right(beta_id, &bindings, rules_fired));
        }
      }
    }

    results
  }

  /// Activates a beta node from the right (alpha) side.
  ///
  /// This is called when a new match arrives from an alpha node.
  /// The right-side bindings are joined with existing left-side tokens
  /// from the beta node's memory.
  ///
  /// # Arguments
  ///
  /// * `beta_id` - The beta node to activate
  /// * `right_bindings` - The new bindings from the alpha node
  ///
  /// # Returns
  ///
  /// Inferred triples from any rules that fire as a result of this join.
  fn activate_beta_right(
    &mut self,
    beta_id: NodeId,
    right_bindings: &Bindings,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    let new_tokens = self.join_right(beta_id, right_bindings);
    self.propagate_tokens(beta_id, new_tokens, rules_fired)
  }

  /// The tokens `beta_id` makes from the right (alpha) entry `right_bindings`
  /// joined against its left parent's memory; stores nothing. Shared by
  /// activation and [`retract_triple`](Self::retract_triple).
  fn join_right(&mut self, beta_id: NodeId, right_bindings: &Bindings) -> Vec<Bindings> {
    // Join against the left parent's memory (existing tokens), borrowed: a
    // clone of the whole memory per activation dominated deep rules.
    let beta = &self.beta_nodes[&beta_id];
    let left_tokens: &[Option<Bindings>] = match beta.left_parent {
      // First beta in chain: left input is "empty" (single-condition match)
      None => return vec![right_bindings.clone()],
      Some(left_id) => {
        if let Some(left_beta) = self.beta_nodes.get(&left_id) {
          left_beta.memory.slots()
        } else if let Some(left_builtin) = self.builtin_nodes.get(&left_id) {
          left_builtin.memory.slots()
        } else {
          return vec![right_bindings.clone()];
        }
      }
    };
    let mut new_tokens = Vec::new();
    self.left_join_indexes.entry(beta_id).or_default().for_each_candidate(
      &beta.join_variables,
      left_tokens,
      |b| b,
      right_bindings,
      |left| new_tokens.extend(beta.join(left, right_bindings)),
    );
    new_tokens
  }

  /// Store each new token of `beta_id` in its memory and pass it to the children.
  fn propagate_tokens(
    &mut self,
    beta_id: NodeId,
    new_tokens: Vec<Bindings>,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    let mut results = Vec::new();
    // Store new tokens and propagate
    let children: SmallVec<[NodeId; 4]> = self.beta_nodes[&beta_id].children.clone();

    for token in &new_tokens {
      self.beta_nodes.get_mut(&beta_id).unwrap().memory.push(token.clone());

      // When propagating to children:
      for &child_id in &children {
        results.extend(self.activate_child(child_id, token, rules_fired));
      }
    }

    results
  }

  /// Activates a beta node from the left (parent beta) side.
  ///
  /// This is called when a new token arrives from a parent beta node.
  /// The left-side bindings are joined with existing right-side matches
  /// from the alpha node's memory.
  ///
  /// # Arguments
  ///
  /// * `beta_id` - The beta node to activate
  /// * `left_bindings` - The new bindings from the parent beta node
  ///
  /// # Returns
  ///
  /// Inferred triples from any rules that fire as a result of this join.
  fn activate_beta_left(
    &mut self,
    beta_id: NodeId,
    left_bindings: &Bindings,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    let new_tokens = self.join_left(beta_id, left_bindings);
    self.propagate_tokens(beta_id, new_tokens, rules_fired)
  }

  /// The tokens `beta_id` makes from the left token `left_bindings` joined
  /// against its right parent's alpha memory (borrowed); stores nothing.
  fn join_left(&mut self, beta_id: NodeId, left_bindings: &Bindings) -> Vec<Bindings> {
    let beta = &self.beta_nodes[&beta_id];
    let alpha = &self.alpha_nodes[&beta.right_parent];
    let mut new_tokens = Vec::new();
    self.right_join_indexes.entry(beta_id).or_default().for_each_candidate(
      &beta.join_variables,
      alpha.memory.slots(),
      |(_, b)| b,
      left_bindings,
      |(_, right)| new_tokens.extend(beta.join(left_bindings, right)),
    );
    new_tokens
  }

  /// Dispatch a token to a child node, whatever its type.
  fn activate_child(
    &mut self,
    child_id: NodeId,
    token: &Bindings,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    if self.terminal_nodes.contains_key(&child_id) {
      self.activate_terminal(child_id, token, rules_fired)
    } else if self.builtin_nodes.contains_key(&child_id) {
      self.activate_builtin(child_id, token, rules_fired)
    } else if self.beta_nodes.contains_key(&child_id) {
      self.activate_beta_left(child_id, token, rules_fired)
    } else {
      Vec::new()
    }
  }

  /// Fire a terminal node and return inferred triples.
  fn activate_terminal(
    &mut self,
    terminal_id: NodeId,
    token: &Bindings,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    let terminal = self.terminal_nodes.get(&terminal_id).unwrap();
    let inferred = terminal.instantiate(token);
    *rules_fired += 1;
    let rule_name = terminal.rule_name.clone();
    debug!(
      "Rule '{}' fired, produced {} triples",
      rule_name,
      inferred.len()
    );
    inferred
      .into_iter()
      .map(|t| (t, rule_name.clone()))
      .collect()
  }

  /// Activate a builtin node on a live token.
  ///
  /// - **Function mode**: compute the value, bind it to the output variable to
  ///   form the augmented token, store that token in the node's own memory
  ///   (the left input of a downstream beta), then propagate it.
  /// - **Filter mode**: evaluate; on pass, propagate the token unchanged.
  fn activate_builtin(
    &mut self,
    builtin_id: NodeId,
    token: &Bindings,
    rules_fired: &mut u64,
  ) -> Vec<(Triple, String)> {
    let mut results = Vec::new();

    let propagated = self.builtin_output(builtin_id, token);

    if let Some(out_token) = propagated {
      // Every builtin keeps the tokens it passed, like a beta node, so a
      // downstream right activation joins against them directly.
      self.builtin_nodes.get_mut(&builtin_id).unwrap().memory.push(out_token.clone());

      let children: SmallVec<[NodeId; 4]> = self.builtin_nodes[&builtin_id].children.clone();
      for &child_id in &children {
        results.extend(self.activate_child(child_id, &out_token, rules_fired));
      }
    }
    // else: token filtered out / could not compute, stop propagation

    results
  }

  /// The token builtin `builtin_id` passes on for `token`, stored nowhere. In
  /// function mode the augmented token (input + output binding); in filter mode
  /// the original token iff it passes evaluation.
  fn builtin_output(&self, builtin_id: NodeId, token: &Bindings) -> Option<Bindings> {
    let filter = &self.builtin_nodes[&builtin_id];
    if filter.function_mode {
      match (filter.compute_value(token, &self.now), filter.output_var()) {
        (Some(value), Some(out)) => {
          let mut augmented = token.clone();
          // bind() returns false on conflict (output var already bound to a
          // different value) — drop the token in that case.
          augmented.bind(out, value).then_some(augmented)
        }
        // Missing input / non-numeric / constant output: nothing to bind.
        _ => None,
      }
    } else if filter.evaluate(token, &self.now, &self.units) {
      Some(token.clone())
    } else {
      None
    }
  }

  pub fn info_stats(&self) {
    info!(
      "Rete network: {} alpha nodes, {} beta nodes, {} terminal nodes",
      self.alpha_nodes.len(),
      self.beta_nodes.len(),
      self.terminal_nodes.len(),
    );
  }

  pub fn clear_tokens(&mut self) {
    for (_, alpha_node) in &mut self.alpha_nodes {
      alpha_node.memory.clear();
    }
    for (_, beta_node) in &mut self.beta_nodes {
      beta_node.memory.clear();
    }
    // Function builtins keep their own augmented-token memory; clear it too so
    // stale tokens can't survive a re-materialize (reset → clear_tokens).
    for (_, builtin_node) in &mut self.builtin_nodes {
      builtin_node.memory.clear();
    }
    // Indexes point into the memories cleared above; stale positions would
    // silently drop or invent matches.
    self.left_join_indexes.clear();
    self.right_join_indexes.clear();
  }
}

// -- Retraction ---------------------------------------------------------------

impl ReteNetwork {
  /// Remove `t` (already in reference form) from every alpha memory holding it
  /// and every beta / builtin token built from it. Returns, per token that dies
  /// at a terminal, `(rule name, instantiated heads)`: one rule instance that no
  /// longer fires. The caller keeps the derivation counts; nothing cascades here.
  ///
  /// Tokens store only their `Bindings`, not the triples behind them. Rather
  /// than grow every token with supporting triple ids, the dying tokens are
  /// re-derived (option b): along each chain, the dying left tokens are joined
  /// against the right alpha memory (still holding `t`) and `t`'s alpha entry
  /// against the surviving left tokens, with the same `join_left` /
  /// `join_right` the activations use. A token is one tuple of triples (its
  /// bindings fix every matched triple), so memories are sets and this finds
  /// exactly the stored tokens that contain `t`.
  ///
  /// Builtins: a filter passes its token unchanged, so a dying parent token
  /// stored there is the dying token (no re-evaluation). A function builtin
  /// recomputes its output with the run's pinned `now`; `units` (read by
  /// filters only) is not consulted. `units.observe` has no inverse: `units`
  /// is left as is (unit metadata only grows).
  ///
  /// Cost: the tokens the removal touches. Memories remove in O(1) (tombstones,
  /// see [`Memory`]) and update their `JoinIndex` in place, plus an amortized
  /// compaction that drops the index.
  pub fn retract_triple(&mut self, t: &Triple) -> Vec<(String, Vec<Triple>)> {
    let mut touched: FxHashMap<NodeId, Bindings> = FxHashMap::default();
    for a in self.candidate_alphas(t) {
      if let Some((_, b)) = self.alpha_nodes.get_mut(&a).unwrap().memory.find(triple_hash(t), |(x, _)| x == t) {
        touched.insert(a, b.clone());
      }
    }
    // Nodes are never shared between rules and each rule is one linear chain
    // `beta → (beta | builtin)* → terminal`: walk each touched chain from its root.
    let mut roots: Vec<NodeId> = Vec::new();
    for a in touched.keys() {
      debug_assert_eq!(self.alpha_nodes[a].children.len(), 1);
      let mut node = self.alpha_nodes[a].children[0];
      while let Some(p) = self.parent_of(node) {
        node = p;
      }
      if !roots.contains(&node) {
        roots.push(node);
      }
    }
    let mut lost = Vec::new();
    for root in roots {
      let mut dying: Vec<Bindings> = Vec::new();
      let mut node = root;
      loop {
        let candidates: FxHashSet<Bindings> = if let Some(beta) = self.beta_nodes.get(&node) {
          let right = touched.get(&beta.right_parent).cloned();
          let mut c: FxHashSet<Bindings> = FxHashSet::default();
          for d in &dying {
            c.extend(self.join_left(node, d));
          }
          if let Some(b) = right {
            // The left memory (and its index) already lost its dying tokens.
            c.extend(self.join_right(node, &b));
          }
          c
        } else if let Some(f) = self.builtin_nodes.get(&node) {
          if f.function_mode {
            dying.iter().filter_map(|d| self.builtin_output(node, d)).collect()
          } else {
            dying.drain(..).collect()
          }
        } else if let Some(term) = self.terminal_nodes.get(&node) {
          lost.extend(dying.iter().map(|d| (term.rule_name.clone(), term.instantiate(d))));
          break;
        } else {
          break;
        };
        dying = self.drop_tokens(node, &candidates);
        let children = self.children_of(node);
        debug_assert_eq!(children.len(), 1, "Rete chain node {node} must have one child");
        node = children[0];
      }
    }
    for (a, _) in touched {
      let alpha = self.alpha_nodes.get_mut(&a).unwrap();
      let (pos, (_, b)) = alpha.memory.remove(triple_hash(t), |(x, _)| x == t).unwrap();
      let compacted = alpha.memory.compact();
      for c in alpha.children.clone() {
        if compacted {
          self.right_join_indexes.remove(&c);
        } else if let Some(ix) = self.right_join_indexes.get_mut(&c) {
          ix.remove_entry(&self.beta_nodes[&c].join_variables, &b, pos);
        }
      }
    }
    lost
  }

  /// Remove `candidates` from the memory of beta / builtin `id`; returns the
  /// tokens actually removed, in memory order, and updates (or, on compaction,
  /// drops) the join index of its child beta over that memory.
  fn drop_tokens(&mut self, id: NodeId, candidates: &FxHashSet<Bindings>) -> Vec<Bindings> {
    if candidates.is_empty() {
      return Vec::new();
    }
    let memory = match self.beta_nodes.get_mut(&id) {
      Some(b) => &mut b.memory,
      None => &mut self.builtin_nodes.get_mut(&id).unwrap().memory,
    };
    let mut removed: Vec<(usize, Bindings)> =
      candidates.iter().filter_map(|c| memory.remove(c.mem_hash(), |x| x == c)).collect();
    removed.sort_unstable_by_key(|&(pos, _)| pos);
    let compacted = memory.compact();
    for c in self.children_of(id) {
      if compacted {
        self.left_join_indexes.remove(&c);
      } else if let (Some(ix), Some(beta)) = (self.left_join_indexes.get_mut(&c), self.beta_nodes.get(&c)) {
        for (pos, tok) in &removed {
          ix.remove_entry(&beta.join_variables, tok, *pos);
        }
      }
    }
    removed.into_iter().map(|(_, tok)| tok).collect()
  }

  /// Left parent of a beta, or parent of a builtin.
  fn parent_of(&self, id: NodeId) -> Option<NodeId> {
    match self.beta_nodes.get(&id) {
      Some(b) => b.left_parent,
      None => self.builtin_nodes.get(&id).map(|f| f.parent),
    }
  }

  fn children_of(&self, id: NodeId) -> SmallVec<[NodeId; 4]> {
    match self.beta_nodes.get(&id) {
      Some(b) => b.children.clone(),
      None => self.builtin_nodes.get(&id).map(|f| f.children.clone()).unwrap_or_default(),
    }
  }

  /// Work counters of this thread's memories and join indexes.
  #[cfg(test)]
  pub(crate) fn work() -> super::beta::WorkStats {
    super::beta::WORK.with(|w| w.get())
  }

  /// Total alpha, beta and builtin memory sizes: a fresh run and an
  /// incrementally maintained one must agree.
  #[cfg(test)]
  pub(crate) fn token_totals(&self) -> (usize, usize, usize) {
    (
      self.alpha_nodes.values().map(|a| a.memory.len()).sum(),
      self.beta_nodes.values().map(|b| b.memory.len()).sum(),
      self.builtin_nodes.values().map(|f| f.memory.len()).sum(),
    )
  }
}

impl Default for ReteNetwork {
  fn default() -> Self {
    Self::new()
  }
}

/// Not a plain clone, for dataset copies (`ReasoningDataset::clone_onto`):
/// nodes, memories, indices and units are copied; the join indexes are left
/// empty (`JoinIndex` is not `Clone`; `for_each_candidate` rebuilds them lazily
/// through `or_default`, so a copy's first incremental edit pays that); the
/// clock is detached ([`Now::detached`]), so nothing mutable is shared.
impl Clone for ReteNetwork {
  fn clone(&self) -> Self {
    // Exhaustive: a new field must break the build, not be silently dropped.
    let Self {
      next_id,
      alpha_nodes,
      beta_nodes,
      terminal_nodes,
      predicate_index,
      builtin_nodes,
      left_join_indexes: _,
      right_join_indexes: _,
      now,
      units,
    } = self;
    Self {
      next_id: *next_id,
      alpha_nodes: alpha_nodes.clone(),
      beta_nodes: beta_nodes.clone(),
      terminal_nodes: terminal_nodes.clone(),
      predicate_index: predicate_index.clone(),
      builtin_nodes: builtin_nodes.clone(),
      left_join_indexes: FxHashMap::default(),
      right_join_indexes: FxHashMap::default(),
      now: now.detached(),
      units: units.clone(),
    }
  }
}

impl std::fmt::Display for NodeId {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "Node:{}", self.0)
  }
}
