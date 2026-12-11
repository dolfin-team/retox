// src/lib.rs
//! Retox: A forward-chaining RDFS/OWL reasoner built on Oxigraph.

//> // ── internal modules ──────────────────────────────────────────────

mod engine;
mod index;
pub mod model;
mod parse;
mod proof_render;
mod rules;
/// `retox whynot` and the REPL why-not commands.
pub mod whynot_cli;

//> // ── public re-exports ─────────────────────────────────────────────

// Engine
pub use engine::backward_chain::BackwardChainEngine;
pub use engine::explain::{ClosureKind, Explanations, Justification, OUTCOME_BOUND_PREFIX, OUTCOME_HELD, Proof};
pub use engine::explain::why_not::{
  BlameMode, ChildStub, FailKind, FailNode, Group, NearMiss, Row, Step, WhyNot, WhyNotOptions, WhyNotQuery,
};
pub use engine::origin::{DEFAULT_GRAPH_LABEL, GraphOrigins, Origin, fact_leaves, label, load_files_as_graphs};
pub use engine::forward_chain::{DEFAULT_MAX_DERIVED, DEFAULT_MAX_ROUNDS, EngineError, EngineStats, ForwardChainEngine};
pub use engine::presets::{custom_reasoner, owl_reasoner, rdfs_reasoner};
pub use engine::rete::builtin_filter::{Now, integer_range, is_well_formed};

// Rules
pub use rules::builtins::{
  DOMAIN_RANGE_RULES, OWL_LIST_RULES, SAME_AS_RULES, VALUE_TYPING_RULES, inconsistency_rule, owl_inconsistency_rules, owl_rl_rules,
  owl_simple_rules, profile_flags, rdfs_rules, rule_kept, symmetric_roles,
};
pub use rules::file::{RuleFile, RuleTest};
pub use rules::owl_lists::{ListAxiomError, ListFault, OwlListRules, OwlListState};
pub use rules::model::{AggOp, BuiltinCall, Condition, Rule, RuleBuilder};
pub use rules::n3::ast::{N3Path, N3Rule, N3Statement, N3Term, N3Triple};
pub use rules::n3::lexer::{LexError, N3Lexer, Token};
pub use rules::n3::loader::{load_n3_rules, load_n3_rules_from_str, parse_n3};
// Stratification, reused by the shacl crate for SHACL-AF rules.
pub use rules::clock::{ClockDeps, clock_dependent, clock_dependent_with, clock_overlay_with};
pub use rules::placement::{Placed, Placement, ServerReason, rule_placement};
pub use rules::stratify::{
  Key as RuleKey, Schema, Strata, StratifyError, check_jointly_acyclic, cycle_text, head_already_premise, is_tbox_quad,
  stratify,
};
// Stratify-only verdict over a T-box (the Dolfin editor), and the profile built-ins.
pub use model::reasoning_dataset::{Inconsistency, RuleProfile, StratifyTboxError, builtin_rules, stratify_tbox};
// Clock-free materialization + per-request clock overlay (`rules::clock`).
pub use model::reasoning_dataset::{ClockFree, ClockFreeError, ClockSplit, Overlay};

// Model / patterns
pub use model::pattern::{Bindings, PatternTerm, TriplePattern, Variable};
pub use model::prefix_map::PrefixMap;
pub use model::vocab::{inconsistency, owl};
pub use model::vocab::{owl_prefix, rdf_prefix, rdfs_prefix, xsd_prefix};

// Parsing
pub use parse::parse_triple_terms;

// Proof rendering (`retox explain`, REPL `why`)
pub use proof_render::{CLOCK_TAG, render_proof};

mod tests;
