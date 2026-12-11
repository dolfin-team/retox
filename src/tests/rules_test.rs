use oxrdf::{NamedNode, NamedOrBlankNode, Term};

use oxrdf::Triple;
use spareval::QueryResults;

use crate::model::dataset::Dataset;
use crate::model::reasoning_dataset::ReasoningDataset;

// ─────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────

// Check whether a triple exists in the engine's store
fn has_triple<D: Dataset>(
  engine: &ReasoningDataset<D>,
  subject: NamedNode,
  predicate: NamedNode,
  object: impl Into<Term>,
) -> bool {
  if let Ok(QueryResults::Boolean(value)) =
    engine.sparql_query(format!("ASK {{ {} {} {} }}", subject, predicate, object.into()).as_str())
  {
    value
  } else {
    false
  }
}

/// Count SPARQL results
fn count_results<D: Dataset>(engine: &ReasoningDataset<D>, sparql: &str) -> usize {
  match engine.sparql_query(sparql) {
    Ok(oxigraph::sparql::QueryResults::Solutions(solutions)) => solutions.count(),
    Ok(oxigraph::sparql::QueryResults::Boolean(b)) => {
      if b {
        1
      } else {
        0
      }
    }
    _ => panic!("Unexpected query result type"),
  }
}

fn ex(local: &str) -> NamedNode {
  NamedNode::new(format!("http://example.org/{}", local)).unwrap()
}

fn rdf(local: &str) -> NamedNode {
  NamedNode::new(format!(
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#{}",
    local
  ))
  .unwrap()
}

fn rdfs_ns(local: &str) -> NamedNode {
  NamedNode::new(format!("http://www.w3.org/2000/01/rdf-schema#{}", local)).unwrap()
}

fn owl(local: &str) -> NamedNode {
  NamedNode::new(format!("http://www.w3.org/2002/07/owl#{}", local)).unwrap()
}

// ═════════════════════════════════════════════
// SECTION 1: Triple Pattern Matching
// ═════════════════════════════════════════════

#[cfg(test)]
mod pattern_matching {
  use crate::{PatternTerm, TriplePattern, Variable};

  use super::*;

  #[test]
  fn test_concrete_pattern_matches_exact_triple() {
    let pattern = TriplePattern::new(
      PatternTerm::Concrete(ex("fido").into()),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Concrete(ex("Dog").into()),
    );

    let triple = Triple::new(ex("fido"), rdf("type"), ex("Dog"));
    let bindings = pattern.matches(&triple);
    assert!(
      bindings.is_some(),
      "Exact pattern should match exact triple"
    );

    let wrong = Triple::new(ex("fido"), rdf("type"), ex("Cat"));
    assert!(
      pattern.matches(&wrong).is_none(),
      "Should not match different object"
    );
  }

  #[test]
  fn test_variable_pattern_captures_binding() {
    let pattern = TriplePattern::new(
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Concrete(ex("Dog").into()),
    );

    let triple = Triple::new(ex("fido"), rdf("type"), ex("Dog"));
    let bindings = pattern.matches(&triple).unwrap();

    assert_eq!(
      bindings.get(&Variable::new("x")),
      Some(&Term::from(ex("fido")))
    );
  }

  #[test]
  fn test_multiple_variables_captured() {
    let pattern = TriplePattern::new(
      PatternTerm::Variable(Variable::new("s")),
      PatternTerm::Variable(Variable::new("p")),
      PatternTerm::Variable(Variable::new("o")),
    );

    let triple = Triple::new(ex("a"), ex("b"), ex("c"));
    let bindings = pattern.matches(&triple).unwrap();

    assert_eq!(
      bindings.get(&Variable::new("s")),
      Some(&Term::from(ex("a")))
    );
    assert_eq!(
      bindings.get(&Variable::new("p")),
      Some(&Term::from(ex("b")))
    );
    assert_eq!(
      bindings.get(&Variable::new("o")),
      Some(&Term::from(ex("c")))
    );
  }

  #[test]
  fn test_same_variable_used_twice_must_unify() {
    // ?x :p ?x — subject and object must be the same
    let pattern = TriplePattern::new(
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(ex("p").into()),
      PatternTerm::Variable(Variable::new("x")),
    );

    let same = Triple::new(ex("a"), ex("p"), ex("a"));
    assert!(
      pattern.matches(&same).is_some(),
      "Same variable should unify when values match"
    );

    let different = Triple::new(ex("a"), ex("p"), ex("b"));
    assert!(
      pattern.matches(&different).is_none(),
      "Same variable should fail when values differ"
    );
  }

  #[test]
  fn test_pattern_variable_extraction() {
    let pattern = TriplePattern::new(
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Variable(Variable::new("C")),
    );

    let vars = pattern.variables();
    assert_eq!(vars.len(), 2);
    assert!(vars.contains(&&Variable::new("x")));
    assert!(vars.contains(&&Variable::new("C")));
  }
}

// ═════════════════════════════════════════════
// SECTION 2: Rule Construction
// ═════════════════════════════════════════════

#[cfg(test)]
mod rule_construction {

  use crate::{PatternTerm, Rule, TriplePattern, Variable};

  use super::*;

  #[test]
  fn test_basic_rule_creation() {
    let rule = Rule::new(
      "test_rule",
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(rdf("type").into()),
        PatternTerm::Variable(Variable::new("C")),
      )],
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(ex("is_a").into()),
        PatternTerm::Variable(Variable::new("C")),
      )],
    );

    assert_eq!(rule.name, "test_rule");
    assert_eq!(rule.conditions.len(), 1);
    assert_eq!(rule.conclusions.len(), 1);
  }
}

// ═════════════════════════════════════════════
// SECTION 3: Binding Operations
// ═════════════════════════════════════════════

#[cfg(test)]
mod bindings {

  use crate::{Bindings, PatternTerm, TriplePattern, Variable};

  use super::*;

  #[test]
  fn test_binding_merge_compatible() {
    let mut b1 = Bindings::new();
    b1.bind(&Variable::new("x"), ex("fido").into());

    let mut b2 = Bindings::new();
    b2.bind(&Variable::new("y"), ex("Dog").into());

    let merged = b1.merge(&b2);
    assert!(merged.is_some());

    let m = merged.unwrap();
    assert_eq!(m.get(&Variable::new("x")), Some(&Term::from(ex("fido"))));
    assert_eq!(m.get(&Variable::new("y")), Some(&Term::from(ex("Dog"))));
  }

  #[test]
  fn test_binding_merge_compatible_overlap() {
    let mut b1 = Bindings::new();
    b1.bind(&Variable::new("x"), ex("fido").into());

    let mut b2 = Bindings::new();
    b2.bind(&Variable::new("x"), ex("fido").into()); // same value
    b2.bind(&Variable::new("y"), ex("Dog").into());

    let merged = b1.merge(&b2);
    assert!(
      merged.is_some(),
      "Same variable with same value should merge"
    );
  }

  #[test]
  fn test_binding_merge_incompatible() {
    let mut b1 = Bindings::new();
    b1.bind(&Variable::new("x"), ex("fido").into());

    let mut b2 = Bindings::new();
    b2.bind(&Variable::new("x"), ex("rex").into()); // different value!

    let merged = b1.merge(&b2);
    assert!(
      merged.is_none(),
      "Same variable with different values should fail to merge"
    );
  }

  #[test]
  fn test_binding_apply_to_pattern() {
    let mut bindings = Bindings::new();
    bindings.bind(&Variable::new("x"), ex("fido").into());
    bindings.bind(&Variable::new("C"), ex("Mammal").into());

    let pattern = TriplePattern::new(
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Variable(Variable::new("C")),
    );

    let triple = pattern.instantiate(&bindings);
    assert!(triple.is_some());

    let t = triple.unwrap();
    assert_eq!(t.subject, NamedOrBlankNode::from(ex("fido")));
    assert_eq!(t.predicate, rdf("type"));
    assert_eq!(t.object, Term::from(ex("Mammal")));
  }

  #[test]
  fn test_binding_apply_incomplete_fails() {
    let mut bindings = Bindings::new();
    bindings.bind(&Variable::new("x"), ex("fido").into());
    // Missing ?C

    let pattern = TriplePattern::new(
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Variable(Variable::new("C")),
    );

    let triple = pattern.instantiate(&bindings);
    assert!(
      triple.is_none(),
      "Incomplete bindings should not produce a triple"
    );
  }
}

// ═════════════════════════════════════════════
// SECTION 4: RDFS Subclass Reasoning
// ═════════════════════════════════════════════

#[cfg(test)]
mod rdfs_subclass {
  use std::{
    collections::VecDeque,
    time::{SystemTime, UNIX_EPOCH},
  };

  use oxrdf::{GraphName, GraphNameRef, Quad};

  use crate::{model::dataset::InMemoryDataset, rdfs_rules};

  use super::*;

  #[test]
  fn test_subclass_type_inference_named_graph() {
    // Facts in a file graph: `fido a Dog` lifts to the default graph.
    let g = NamedNode::new("urn:retox:file:0").unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Mammal"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(g.clone())),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();
    let (fido, ty, animal) = (ex("fido"), rdf("type"), ex("Animal"));
    let lifted = Quad::new(fido.clone(), ty.clone(), animal.clone(), GraphName::DefaultGraph);
    let check = |r: &ReasoningDataset<InMemoryDataset>| {
      assert!(has_triple(r, ex("fido"), rdf("type"), ex("Mammal")));
      assert!(has_triple(r, ex("fido"), rdf("type"), ex("Animal")));
      let found: Vec<Quad> = r
        .quads_matching(Some(fido.as_ref().into()), Some(ty.as_ref()), Some(animal.as_ref().into()), None)
        .map(Result::unwrap)
        .collect();
      assert!(found.contains(&lifted), "{found:?}");
    };
    check(&reasoner);
    // A query pinned to the file graph gets nothing from the expansion.
    let mammal = ex("Mammal");
    let pinned = reasoner
      .quads_matching(
        Some(fido.as_ref().into()),
        Some(ty.as_ref()),
        Some(mammal.as_ref().into()),
        Some(GraphNameRef::NamedNode(g.as_ref())),
      )
      .count();
    assert_eq!(pinned, 0);
    reasoner.prepare_indices().unwrap();
    check(&reasoner);
  }

  #[test]
  fn test_subclass_type_inference_asserted_facts() {
    // The REPL `assert` + `reason` path: facts land in the minted asserted graph.
    let mut reasoner = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    for t in [
      Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
    ] {
      reasoner.add_quad(t.in_graph(GraphName::DefaultGraph)).unwrap();
    }
    reasoner.materialize().unwrap();
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Mammal")));
    let (fido, ty, mammal) = (ex("fido"), rdf("type"), ex("Mammal"));
    let n = reasoner
      .quads_matching(Some(fido.as_ref().into()), Some(ty.as_ref()), Some(mammal.as_ref().into()), None)
      .count();
    assert!(n > 0);
  }

  #[test]
  fn test_direct_subclass_type_inference() {
    // Dog subClassOf Mammal, fido a Dog → fido a Mammal
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("fido"), rdf("type"), ex("Mammal")),
      "fido should be inferred as Mammal via subClassOf"
    );
  }

  #[test]
  fn test_transitive_subclass() {
    // Dog < Mammal < Animal < LivingThing
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Mammal"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("Animal"), rdfs_ns("subClassOf"), ex("LivingThing")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    // Transitive subclass chain
    assert!(
      has_triple(&reasoner, ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
      "Dog subClassOf Animal (transitive)"
    );
    assert!(
      has_triple(
        &reasoner,
        ex("Dog"),
        rdfs_ns("subClassOf"),
        ex("LivingThing")
      ),
      "Dog subClassOf LivingThing (transitive)"
    );
    assert!(
      has_triple(
        &reasoner,
        ex("Mammal"),
        rdfs_ns("subClassOf"),
        ex("LivingThing")
      ),
      "Mammal subClassOf LivingThing (transitive)"
    );

    // Type inference through transitive chain
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Dog")));
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Mammal")));
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")));
    assert!(has_triple(
      &reasoner,
      ex("fido"),
      rdf("type"),
      ex("LivingThing")
    ));
  }

  #[test]
  fn test_tree_subclass() {
    let mut ccs = VecDeque::from([
      "clazzA".to_string(),
      "clazzB".to_string(),
      "clazzC".to_string(),
    ]);
    let mut i = 3;
    let mut dataset = InMemoryDataset::new();

    while i < 20000 {
      let this_c = ccs.pop_front().unwrap().to_string();
      let super_c = format!("{}A", this_c);
      ccs.push_back(super_c.clone());
      dataset.insert(
        Triple::new(ex(this_c.as_str()), rdfs_ns("subClassOf"), ex(&super_c))
          .in_graph(GraphName::DefaultGraph),
      );
      let super_c = format!("{}B", this_c);
      ccs.push_back(super_c.clone());
      dataset.insert(
        Triple::new(ex(this_c.as_str()), rdfs_ns("subClassOf"), ex(&super_c))
          .in_graph(GraphName::DefaultGraph),
      );
      let super_c = format!("{}C", this_c);
      ccs.push_back(super_c.clone());
      dataset.insert(
        Triple::new(ex(this_c.as_str()), rdfs_ns("subClassOf"), ex(&super_c))
          .in_graph(GraphName::DefaultGraph),
      );
      i += 3;
    }
    // The ternary fan-out above only generates the all-B spine to ~depth 8
    // before the 20000-node budget runs out (3^d explosion). The assertions
    // below walk that spine past depth 10, so build it explicitly to depth 12
    // — otherwise we'd be asserting edges the builder never creates.
    let mut spine = "clazzB".to_string();
    for _ in 0..12 {
      let super_c = format!("{}B", spine);
      dataset.insert(
        Triple::new(ex(spine.as_str()), rdfs_ns("subClassOf"), ex(&super_c))
          .in_graph(GraphName::DefaultGraph),
      );
      spine = super_c;
    }
    dataset
      .insert(Triple::new(ex("fido"), rdf("type"), ex("clazzB")).in_graph(GraphName::DefaultGraph));

    let start = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    let middle = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    // Transitive subclass chain
    println!("Compiled in {:?}", middle - start);
    i = 0;
    let mut class_b = "clazzB".to_string();
    while i < 10 {
      class_b += "B";
      let middle = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();

      assert!(
        has_triple(&reasoner, ex("fido"), rdf("type"), ex(class_b.as_str())),
        "Dog subClassOf Animal (transitive)"
      );
      let timing = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
      println!("Class length {i} found in {:?}", timing - middle);
      i += 1;
    }
  }

  #[test]
  fn test_multiple_instances_same_class() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
        Triple::new(ex("rex"), rdf("type"), ex("Dog")),
        Triple::new(ex("spot"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Mammal")));
    assert!(has_triple(&reasoner, ex("rex"), rdf("type"), ex("Mammal")));
    assert!(has_triple(&reasoner, ex("spot"), rdf("type"), ex("Mammal")));
  }

  #[test]
  fn test_diamond_subclass() {
    //        Animal
    //       /      \
    //   FlyingThing  Mammal
    //       \      /
    //         Bat
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Bat"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Bat"), rdfs_ns("subClassOf"), ex("FlyingThing")),
        Triple::new(ex("Mammal"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("FlyingThing"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("bruce"), rdf("type"), ex("Bat")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );

    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("bruce"), rdf("type"), ex("Bat")));
    assert!(has_triple(
      &reasoner,
      ex("bruce"),
      rdf("type"),
      ex("Mammal")
    ));
    assert!(has_triple(
      &reasoner,
      ex("bruce"),
      rdf("type"),
      ex("FlyingThing")
    ));
    assert!(has_triple(
      &reasoner,
      ex("bruce"),
      rdf("type"),
      ex("Animal")
    ));

    // Should NOT have duplicate Animal inference (just one copy)
    let count = count_results(
      &reasoner,
      "SELECT ?t WHERE { <http://example.org/bruce> a <http://example.org/Animal> }",
    );
    assert_eq!(count, 1, "Should not have duplicate Animal type assertion");
  }

  #[test]
  fn test_no_spurious_subclass_inference() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Cat"), rdfs_ns("subClassOf"), ex("Mammal")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    // Dog is NOT a subclass of Cat or vice versa
    assert!(!has_triple(
      &reasoner,
      ex("Dog"),
      rdfs_ns("subClassOf"),
      ex("Cat")
    ));
    assert!(!has_triple(
      &reasoner,
      ex("Cat"),
      rdfs_ns("subClassOf"),
      ex("Dog")
    ));
  }
}

// ═════════════════════════════════════════════
// SECTION 5: RDFS SubProperty Reasoning
// ═════════════════════════════════════════════

#[cfg(test)]
mod rdfs_subproperty {
  use oxrdf::GraphName;

  use crate::{model::dataset::InMemoryDataset, rdfs_rules};

  use super::*;

  #[test]
  fn test_direct_subproperty() {
    // hasPet subPropertyOf knows
    // alice hasPet fido → alice knows fido
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("hasPet"), rdfs_ns("subPropertyOf"), ex("knows")),
        Triple::new(ex("alice"), ex("hasPet"), ex("fido")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("alice"), ex("knows"), ex("fido")),
      "alice should know fido via subPropertyOf"
    );
  }

  #[test]
  fn test_transitive_subproperty() {
    // hasDog subPropertyOf hasPet subPropertyOf hasRelationTo
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("hasDog"), rdfs_ns("subPropertyOf"), ex("hasPet")),
        Triple::new(ex("hasPet"), rdfs_ns("subPropertyOf"), ex("hasRelationTo")),
        Triple::new(ex("alice"), ex("hasDog"), ex("fido")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("alice"), ex("hasPet"), ex("fido")));
    assert!(has_triple(
      &reasoner,
      ex("alice"),
      ex("hasRelationTo"),
      ex("fido")
    ));
  }

  // -- rdfs7 parity with subClassOf --------------------------------

  use oxrdf::{Literal, Quad};
  use std::collections::HashSet;

  fn alice() -> Literal {
    Literal::new_simple_literal("Alice")
  }

  /// `name ⊑ rdfs:label`, `rdfs:label domain Labelled`, `alice name "Alice"`.
  fn alice_fixture() -> Vec<Triple> {
    vec![
      Triple::new(ex("name"), rdfs_ns("subPropertyOf"), rdfs_ns("label")),
      Triple::new(rdfs_ns("label"), rdfs_ns("domain"), ex("Labelled")),
      Triple::new(ex("alice"), ex("name"), alice()),
    ]
  }

  /// `ts` in the default graph, with the RDFS rules, not materialized.
  fn reasoner_of(ts: Vec<Triple>) -> ReasoningDataset<InMemoryDataset> {
    let mut ds = InMemoryDataset::new();
    ds.insert_many(ts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut r = ReasoningDataset::new(ds).unwrap();
    r.add_rules(rdfs_rules()).unwrap();
    r
  }

  /// `quads_matching(s, p, o, *)` as a set of N-Triples-ish strings.
  fn spo(
    r: &ReasoningDataset<InMemoryDataset>,
    s: Option<&NamedNode>,
    p: Option<&NamedNode>,
    o: Option<&Term>,
  ) -> HashSet<(String, String, String)> {
    r.quads_matching(
      s.map(|s| s.as_ref().into()),
      p.map(NamedNode::as_ref),
      o.map(Term::as_ref),
      None,
    )
    .map(Result::unwrap)
    .map(|q| {
      (
        q.subject.to_string(),
        q.predicate.to_string(),
        q.object.to_string(),
      )
    })
    .collect()
  }

  fn holds(
    r: &ReasoningDataset<InMemoryDataset>,
    s: NamedNode,
    p: NamedNode,
    o: impl Into<Term>,
  ) -> bool {
    r.contains(Quad::new(s, p, o.into(), GraphName::DefaultGraph).as_ref())
      .unwrap()
  }

  #[test]
  fn literal_object_to_rdfs_label() {
    let mut r = reasoner_of(alice_fixture());
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("alice"), rdfs_ns("label"), alice()));
    assert_eq!(
      spo(&r, Some(&ex("alice")), Some(&rdfs_ns("label")), None).len(),
      1
    );
    assert_eq!(
      count_results(
        &r,
        "SELECT ?o { <http://example.org/alice> <http://www.w3.org/2000/01/rdf-schema#label> ?o }"
      ),
      1
    );
    assert!(holds(&r, ex("alice"), rdfs_ns("label"), alice()));
  }

  #[test]
  fn chain_enumerates_all_supers() {
    let mut r = reasoner_of(vec![
      Triple::new(ex("a"), rdfs_ns("subPropertyOf"), ex("b")),
      Triple::new(ex("b"), rdfs_ns("subPropertyOf"), ex("c")),
      Triple::new(ex("x"), ex("a"), ex("y")),
    ]);
    r.materialize().unwrap();
    let y = Term::from(ex("y"));
    assert!(has_triple(&r, ex("x"), ex("b"), ex("y")));
    assert!(has_triple(&r, ex("x"), ex("c"), ex("y")));
    assert_eq!(spo(&r, None, Some(&ex("c")), None).len(), 1);
    assert_eq!(spo(&r, Some(&ex("x")), None, Some(&y)).len(), 3);
  }

  #[test]
  fn order_independent() {
    let schema = Triple::new(ex("name"), rdfs_ns("subPropertyOf"), rdfs_ns("label"));
    let data = Triple::new(ex("alice"), ex("name"), alice());
    let check = |r: &ReasoningDataset<InMemoryDataset>, case: &str| {
      assert!(
        has_triple(r, ex("alice"), rdfs_ns("label"), alice()),
        "ASK {case}"
      );
      assert_eq!(
        spo(r, Some(&ex("alice")), Some(&rdfs_ns("label")), None).len(),
        1,
        "SELECT {case}"
      );
    };
    for (i, ts) in [
      vec![schema.clone(), data.clone()],
      vec![data.clone(), schema.clone()],
    ]
    .into_iter()
    .enumerate()
    {
      let mut r = reasoner_of(ts);
      r.materialize().unwrap();
      check(&r, &format!("order {i}"));
    }
    let mut r = reasoner_of(vec![schema.clone()]);
    r.materialize().unwrap();
    r.add_quad(data.clone().in_graph(GraphName::DefaultGraph))
      .unwrap();
    check(&r, "data added after schema");
    let mut r = reasoner_of(vec![data.clone()]);
    r.materialize().unwrap();
    r.add_quad(schema.clone().in_graph(GraphName::DefaultGraph))
      .unwrap();
    check(&r, "schema added after data");
  }

  #[test]
  fn forward_and_lazy_agree() {
    let mut fwd = reasoner_of(alice_fixture());
    fwd.materialize().unwrap();
    // No Clone on ReasoningDataset: a second reasoner from the same triples.
    let mut lazy = reasoner_of(alice_fixture());
    lazy.prepare_indices().unwrap();
    let lit = Term::from(alice());
    assert!(
      has_triple(&fwd, ex("alice"), rdf("type"), ex("Labelled")),
      "forward domain"
    );
    assert!(
      has_triple(&lazy, ex("alice"), rdf("type"), ex("Labelled")),
      "lazy domain"
    );
    let label = rdfs_ns("label");
    let pats = [
      (Some(ex("alice")), None, Some(lit.clone())),
      (Some(ex("alice")), Some(label.clone()), None),
      (None, Some(label.clone()), None),
      (Some(ex("alice")), Some(label.clone()), Some(lit.clone())),
    ];
    for (s, p, o) in &pats {
      let f = spo(&fwd, s.as_ref(), p.as_ref(), o.as_ref());
      let l = spo(&lazy, s.as_ref(), p.as_ref(), o.as_ref());
      assert_eq!(f, l, "forward != lazy for {s:?} {p:?} {o:?}");
      assert!(
        f.iter()
          .any(|(_, p, o)| p == &label.to_string() && o == &lit.to_string()),
        "no alice label \"Alice\" for {s:?} {p:?} {o:?}"
      );
    }
    let ps: HashSet<String> = spo(&fwd, Some(&ex("alice")), None, Some(&lit))
      .into_iter()
      .map(|t| t.1)
      .collect();
    assert_eq!(
      ps,
      HashSet::from([ex("name").to_string(), label.to_string()])
    );
  }

  #[test]
  fn subproperty_cycles_terminate() {
    let sub = || rdfs_ns("subPropertyOf");
    let y = Term::from(ex("y"));
    let mut r = reasoner_of(vec![
      Triple::new(ex("p"), sub(), ex("q")),
      Triple::new(ex("q"), sub(), ex("p")),
      Triple::new(ex("x"), ex("p"), ex("y")),
    ]);
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("x"), ex("q"), ex("y")));
    assert_eq!(spo(&r, Some(&ex("x")), None, Some(&y)).len(), 2);
    // 3-cycle, each node as the data property (defeats hash order).
    for data_p in ["a", "b", "c"] {
      let mut r = reasoner_of(vec![
        Triple::new(ex("a"), sub(), ex("b")),
        Triple::new(ex("b"), sub(), ex("c")),
        Triple::new(ex("c"), sub(), ex("a")),
        Triple::new(ex("x"), ex(data_p), ex("y")),
      ]);
      r.materialize().unwrap();
      for p in ["a", "b", "c"] {
        assert!(
          has_triple(&r, ex("x"), ex(p), ex("y")),
          "data {data_p} -> {p}"
        );
      }
    }
    // Cycle + sameAs: must return, not overflow the stack.
    let mut r = reasoner_of(vec![
      Triple::new(ex("p"), sub(), ex("q")),
      Triple::new(ex("q"), sub(), ex("p")),
      Triple::new(ex("a"), owl("sameAs"), ex("b")),
      Triple::new(ex("a"), ex("p"), ex("o")),
    ]);
    r.materialize().unwrap();
    for s in ["a", "b"] {
      assert!(holds(&r, ex(s), ex("q"), ex("o")), "{s} q o");
    }
    assert!(!holds(&r, ex("o"), ex("q"), ex("a")));
    assert!(!spo(&r, None, Some(&ex("q")), Some(&Term::from(ex("o")))).is_empty());
  }

  #[test]
  fn no_stale_after_retraction() {
    let mut r = reasoner_of(vec![]);
    r.materialize().unwrap();
    for t in alice_fixture() {
      r.add_quad(t.in_graph(GraphName::DefaultGraph)).unwrap();
    }
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("alice"), rdfs_ns("label"), alice()));
    assert!(has_triple(&r, ex("alice"), rdf("type"), ex("Labelled")));
    r.clear_asserted();
    r.materialize().unwrap();
    assert!(!has_triple(&r, ex("alice"), rdfs_ns("label"), alice()));
    assert!(!has_triple(&r, ex("alice"), rdf("type"), ex("Labelled")));
    assert!(spo(&r, Some(&ex("alice")), Some(&rdfs_ns("label")), None).is_empty());
    r.prepare_indices().unwrap();
    assert!(!has_triple(&r, ex("alice"), rdfs_ns("label"), alice()));
    assert!(!has_triple(&r, ex("alice"), rdf("type"), ex("Labelled")));
  }
}
// ═════════════════════════════════════════════
// SECTION 6: RDFS Domain & Range
// ═════════════════════════════════════════════

#[cfg(test)]
mod rdfs_domain_range {
  use oxrdf::GraphName;

  use crate::{model::dataset::InMemoryDataset, rdfs_rules};

  use super::*;

  #[test]
  fn test_domain_inference() {
    // hasPet domain Person
    // alice hasPet fido → alice a Person
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
        Triple::new(ex("alice"), ex("hasPet"), ex("fido")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("alice"), rdf("type"), ex("Person")),
      "alice should be inferred as Person via domain"
    );
  }

  #[test]
  fn test_range_inference() {
    // hasPet range Animal
    // alice hasPet fido → fido a Animal
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("hasPet"), rdfs_ns("range"), ex("Animal")),
        Triple::new(ex("alice"), ex("hasPet"), ex("fido")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")),
      "fido should be inferred as Animal via range"
    );
  }

  #[test]
  fn test_domain_range_combined_with_subclass() {
    // hasPet domain Person, range Animal
    // Dog subClassOf Animal
    // fido a Dog
    // alice hasPet fido
    // → alice a Person, fido a Animal (via range)
    // fido already a Dog, Dog < Animal → fido a Animal (also via subclass)
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
        Triple::new(ex("hasPet"), rdfs_ns("range"), ex("Animal")),
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
        Triple::new(ex("alice"), ex("hasPet"), ex("fido")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(
      &reasoner,
      ex("alice"),
      rdf("type"),
      ex("Person")
    ));
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")));
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Dog")));
  }

  #[test]
  fn test_domain_type_flows_up_subclass() {
    // hasPet domain Person, range Animal; Person ⊑ Agent; alice hasPet fido
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
        Triple::new(ex("hasPet"), rdfs_ns("range"), ex("Animal")),
        Triple::new(ex("Person"), rdfs_ns("subClassOf"), ex("Agent")),
        Triple::new(ex("alice"), ex("hasPet"), ex("fido")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();
    assert!(has_triple(
      &reasoner,
      ex("alice"),
      rdf("type"),
      ex("Person")
    ));
    assert!(
      has_triple(&reasoner, ex("alice"), rdf("type"), ex("Agent")),
      "domain + subClassOf"
    );
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")));
  }
}
// ═════════════════════════════════════════════
// SECTION 7: OWL Simple Rules (if loaded)
// ═════════════════════════════════════════════

#[cfg(test)]
mod owl_simple {
  use oxrdf::GraphName;

  use crate::{model::dataset::InMemoryDataset, owl_simple_rules, rdfs_rules};

  use super::*;

  #[test]
  fn test_symmetric_property() {
    // friendOf a owl:SymmetricProperty
    // alice friendOf bob → bob friendOf alice
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("friendOf"), rdf("type"), owl("SymmetricProperty")),
        Triple::new(ex("alice"), ex("friendOf"), ex("bob")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("bob"), ex("friendOf"), ex("alice")),
      "friendOf should be symmetric"
    );
  }

  #[test]
  fn test_transitive_property() {
    // ancestor a owl:TransitiveProperty
    // a ancestor b, b ancestor c → a ancestor c
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("ancestor"), rdf("type"), owl("TransitiveProperty")),
        Triple::new(ex("alice"), ex("ancestor"), ex("bob")),
        Triple::new(ex("bob"), ex("ancestor"), ex("charlie")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("alice"), ex("ancestor"), ex("charlie")),
      "ancestor should be transitive"
    );
  }

  #[test]
  fn test_transitive_property_chain() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("ancestor"), rdf("type"), owl("TransitiveProperty")),
        Triple::new(ex("a"), ex("ancestor"), ex("b")),
        Triple::new(ex("b"), ex("ancestor"), ex("c")),
        Triple::new(ex("c"), ex("ancestor"), ex("d")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("a"), ex("ancestor"), ex("c")));
    assert!(has_triple(&reasoner, ex("a"), ex("ancestor"), ex("d")));
    assert!(has_triple(&reasoner, ex("b"), ex("ancestor"), ex("d")));
  }

  #[test]
  fn test_inverse_of() {
    // parentOf owl:inverseOf childOf
    // alice parentOf bob → bob childOf alice
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("parentOf"), owl("inverseOf"), ex("childOf")),
        Triple::new(ex("alice"), ex("parentOf"), ex("bob")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("bob"), ex("childOf"), ex("alice")),
      "inverseOf should generate inverse triple"
    );
  }

  #[test]
  fn test_same_as_propagation() {
    // a owl:sameAs b, a :p :o → b :p :o
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("alice"), owl("sameAs"), ex("alice2")),
        Triple::new(ex("alice"), rdf("type"), ex("Person")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("alice2"), rdf("type"), ex("Person")),
      "sameAs should propagate type"
    );
  }
}
// ═════════════════════════════════════════════
// SECTION 8: Custom Rules
// ═════════════════════════════════════════════

#[cfg(test)]
mod custom_rules {
  use oxrdf::{GraphName, Literal};

  use crate::{PatternTerm, Rule, TriplePattern, Variable, model::dataset::InMemoryDataset};

  use super::*;

  #[test]
  fn test_single_condition_rule() {
    // If ?x a :Mortal then ?x :will :die
    let rule = Rule::new(
      "mortals_die",
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(rdf("type").into()),
        PatternTerm::Concrete(ex("Mortal").into()),
      )],
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(ex("will").into()),
        PatternTerm::Concrete(ex("die").into()),
      )],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![Triple::new(ex("socrates"), rdf("type"), ex("Mortal"))]
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("socrates"), ex("will"), ex("die")));
  }

  #[test]
  fn test_two_condition_join() {
    // ?x :worksAt ?co, ?co :locatedIn ?city → ?x :livesNear ?city
    let rule = Rule::new(
      "work_location",
      vec![
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("worksAt").into()),
          PatternTerm::Variable(Variable::new("co")),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("co")),
          PatternTerm::Concrete(ex("locatedIn").into()),
          PatternTerm::Variable(Variable::new("city")),
        ),
      ],
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(ex("livesNear").into()),
        PatternTerm::Variable(Variable::new("city")),
      )],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("alice"), ex("worksAt"), ex("Acme")),
        Triple::new(ex("Acme"), ex("locatedIn"), ex("Springfield")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(
      &reasoner,
      ex("alice"),
      ex("livesNear"),
      ex("Springfield")
    ));
  }

  #[test]
  fn test_three_condition_chain() {
    // ?x :parent ?y, ?y :parent ?z, ?z :parent ?w → ?x :greatGrandparent ?w
    let rule = Rule::new(
      "great_grandparent",
      vec![
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("parent").into()),
          PatternTerm::Variable(Variable::new("y")),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("y")),
          PatternTerm::Concrete(ex("parent").into()),
          PatternTerm::Variable(Variable::new("z")),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("z")),
          PatternTerm::Concrete(ex("parent").into()),
          PatternTerm::Variable(Variable::new("w")),
        ),
      ],
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(ex("greatGrandparent").into()),
        PatternTerm::Variable(Variable::new("w")),
      )],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("a"), ex("parent"), ex("b")),
        Triple::new(ex("b"), ex("parent"), ex("c")),
        Triple::new(ex("c"), ex("parent"), ex("d")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(
      &reasoner,
      ex("a"),
      ex("greatGrandparent"),
      ex("d")
    ));
    // b→c→d is only two hops, should NOT produce greatGrandparent
    assert!(!has_triple(
      &reasoner,
      ex("b"),
      ex("greatGrandparent"),
      ex("d")
    ));
  }

  #[test]
  fn test_multiple_consequents() {
    // ?x a :Employee → ?x a :Person, ?x :hasStatus "active"
    let rule = Rule::new(
      "employee_is_person",
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(rdf("type").into()),
        PatternTerm::Concrete(ex("Employee").into()),
      )],
      vec![
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(rdf("type").into()),
          PatternTerm::Concrete(ex("Person").into()),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("hasStatus").into()),
          PatternTerm::Concrete(Literal::new_simple_literal("active").into()),
        ),
      ],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![Triple::new(ex("alice"), rdf("type"), ex("Employee"))]
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(
      &reasoner,
      ex("alice"),
      rdf("type"),
      ex("Person")
    ));
    assert!(has_triple(
      &reasoner,
      ex("alice"),
      ex("hasStatus"),
      Literal::new_simple_literal("active")
    ));
  }
}
// ═════════════════════════════════════════════
// SECTION 9: Engine Behavior
// ═════════════════════════════════════════════

#[cfg(test)]
mod engine_behavior {
  use oxrdf::GraphName;

  use crate::{model::dataset::InMemoryDataset, rdfs_rules};

  use super::*;

  #[test]
  fn test_fixpoint_termination() {
    // Engine should reach fixpoint and stop
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("A"), rdfs_ns("subClassOf"), ex("B")),
        Triple::new(ex("B"), rdfs_ns("subClassOf"), ex("C")),
        Triple::new(ex("x"), rdf("type"), ex("A")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();
    let entailed_after_first = reasoner.entailed_count();

    // Running again should produce no new inferences
    reasoner.materialize().unwrap();
    let entailed_after_second = reasoner.entailed_count();

    assert_eq!(
      entailed_after_first, entailed_after_second,
      "Second run should produce no new inferences (fixpoint reached)"
    );
  }

  #[test]
  fn test_no_infinite_loop_on_cycles() {
    // A subClassOf B, B subClassOf A — should not loop forever
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("A"), rdfs_ns("subClassOf"), ex("B")),
        Triple::new(ex("B"), rdfs_ns("subClassOf"), ex("A")),
        Triple::new(ex("x"), rdf("type"), ex("A")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    // This should complete without hanging
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("x"), rdf("type"), ex("A")));
    assert!(has_triple(&reasoner, ex("x"), rdf("type"), ex("B")));
  }

  #[test]
  fn test_self_subclass_cycle() {
    // A subClassOf A — degenerate but shouldn't break
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("A"), rdfs_ns("subClassOf"), ex("A")),
        Triple::new(ex("x"), rdf("type"), ex("A")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(&reasoner, ex("x"), rdf("type"), ex("A")));
  }

  #[test]
  fn test_empty_store_no_crash() {
    let dataset = InMemoryDataset::new();
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();
    assert_eq!(reasoner.stats().triples_inferred, 0);
  }

  #[test]
  fn test_no_rules_no_crash() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![Triple::new(ex("a"), ex("b"), ex("c"))]
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.materialize().unwrap();
    assert_eq!(reasoner.stats().triples_inferred, 0);
  }

  #[test]
  fn test_stats_accuracy() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(reasoner.stats().triples_processed > 0);
    assert!(reasoner.stats().rules_fired == 0);
    assert!(reasoner.stats().triples_inferred == 0);
    assert!(reasoner.stats().iterations >= 1);
  }

  /// A rule re-deriving a seed still counts as inferred, but the Rete only
  /// processes the triple once (a second copy doubled every join).
  #[test]
  fn rederived_seed_is_not_processed_twice() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("p"), rdfs_ns("domain"), ex("A")),
        Triple::new(ex("x"), ex("p"), ex("y")),
        Triple::new(ex("x"), rdf("type"), ex("A")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert_eq!(reasoner.stats().triples_inferred, 1);
    assert_eq!(reasoner.stats().iterations, 3, "the re-derived `x a A` was fed again");
  }

  /// The `CycleLimit` backstop is per `run_to_fixpoint_with_sink` call: many
  /// small incremental runs on a long-lived engine must not add up to it.
  #[test]
  fn forward_chain_cycle_limit_is_per_call() {
    use crate::engine::forward_chain::EngineError;
    let nn = |s: &str| oxrdf::NamedNode::new_unchecked(format!("http://example.org/{s}"));
    let mut engine = crate::ForwardChainEngine::new().unwrap();
    engine.set_max_iterations(5);
    for i in 0..10 {
      engine.assert_triple(oxrdf::Triple::new(nn(&format!("s{i}")), nn("p"), nn("o")));
      // cumulative 10 > 5: fails on the 6th call before the fix
      engine.run_to_fixpoint().unwrap();
    }
    assert_eq!(engine.stats.iterations, 10, "stat stays cumulative");
    // one single call over the limit still trips the backstop
    for i in 0..6 {
      engine.assert_triple(oxrdf::Triple::new(nn(&format!("t{i}")), nn("p"), nn("o")));
    }
    assert!(matches!(engine.run_to_fixpoint(), Err(EngineError::CycleLimit(5))));
  }
}
// ═════════════════════════════════════════════
// SECTION 10: Rete Network Structure
// ═════════════════════════════════════════════

#[cfg(test)]
mod rete_network {
  use std::collections::HashSet;

  use oxrdf::{Literal, vocab::xsd};

  use crate::{
    Bindings, PatternTerm, Rule, TriplePattern, Variable,
    engine::rete::{alpha::AlphaNode, network::ReteNetwork},
  };

  use super::*;

  fn pv(n: &str) -> PatternTerm {
    PatternTerm::Variable(Variable::new(n))
  }

  fn pc(n: &str) -> PatternTerm {
    PatternTerm::Concrete(ex(n).into())
  }

  fn pat(s: PatternTerm, p: &str, o: PatternTerm) -> TriplePattern {
    TriplePattern::new(s, pc(p), o)
  }

  fn hash_join_net() -> ReteNetwork {
    let mut net = ReteNetwork::new();
    let rules = vec![
      Rule::new(
        "r1",
        vec![pat(pv("a"), "p", pv("b")), pat(pv("b"), "q", pv("c"))],
        vec![pat(pv("a"), "r", pv("c"))],
      ),
      Rule::new(
        "r2",
        vec![
          pat(pv("a"), "p", pv("b")),
          pat(pv("b"), "q", pv("c")),
          pat(pv("c"), "s", pv("d")),
        ],
        vec![pat(pv("a"), "t", pv("d"))],
      ),
      // Cross product: no shared variables, so `join_variables` is empty.
      Rule::new(
        "r3",
        vec![pat(pv("x"), "k", pv("y")), pat(pv("u"), "m", pv("v"))],
        vec![pat(pv("x"), "n", pv("v"))],
      ),
      // Literal join: a different lexical form or datatype must NOT join.
      Rule::new(
        "r4",
        vec![pat(pv("a"), "v", pv("n")), pat(pv("c"), "w", pv("n"))],
        vec![pat(pv("a"), "eq", pv("c"))],
      ),
    ];
    for r in &rules {
      net.add_rule(r).unwrap();
    }
    net
  }

  /// Input triples split by side (first / later conditions) to build interleavings.
  fn hash_join_inputs() -> (Vec<Triple>, Vec<Triple>) {
    let int = |s: &str| Literal::new_typed_literal(s, xsd::INTEGER);
    let left = vec![
      Triple::new(ex("a1"), ex("p"), ex("b1")),
      Triple::new(ex("a2"), ex("p"), ex("b1")), // duplicate join value b1
      Triple::new(ex("a3"), ex("p"), ex("b2")),
      Triple::new(ex("x1"), ex("k"), ex("y1")),
      Triple::new(ex("x2"), ex("k"), ex("y2")),
      Triple::new(ex("a4"), ex("v"), int("1")),
    ];
    let right = vec![
      Triple::new(ex("b1"), ex("q"), ex("c1")),
      Triple::new(ex("b1"), ex("q"), ex("c2")),
      Triple::new(ex("b3"), ex("q"), ex("c3")),
      Triple::new(ex("c1"), ex("s"), ex("d1")),
      Triple::new(ex("u1"), ex("m"), ex("v1")),
      Triple::new(ex("c4"), ex("w"), int("01")),
      Triple::new(ex("c5"), ex("w"), int("1")),
      Triple::new(ex("c6"), ex("w"), Literal::new_simple_literal("1")),
    ];
    (left, right)
  }

  fn run_order(net: &mut ReteNetwork, order: &[Triple]) -> Vec<Triple> {
    let mut fired = 0u64;
    order
      .iter()
      .flat_map(|t| {
        net
          .process_triple_attributed(t, &mut fired)
          .into_iter()
          .map(|r| r.0)
      })
      .collect()
  }

  fn spo(s: &str, p: &str, o: &str) -> Triple {
    Triple::new(ex(s), ex(p), ex(o))
  }

  fn hash_join_expected() -> HashSet<Triple> {
    [
      ("a1", "r", "c1"),
      ("a1", "r", "c2"),
      ("a2", "r", "c1"),
      ("a2", "r", "c2"),
      ("a1", "t", "d1"),
      ("a2", "t", "d1"),
      ("x1", "n", "v1"),
      ("x2", "n", "v1"),
      ("a4", "eq", "c5"),
    ]
    .iter()
    .map(|(s, p, o)| spo(s, p, o))
    .collect()
  }

  fn interleavings() -> Vec<(&'static str, Vec<Triple>)> {
    let (l, r) = hash_join_inputs();
    let lf: Vec<Triple> = l.iter().chain(&r).cloned().collect();
    let rf: Vec<Triple> = r.iter().chain(&l).cloned().collect();
    let mut alt = Vec::new();
    for i in 0..l.len().max(r.len()) {
      alt.extend(r.get(i).cloned());
      alt.extend(l.get(i).cloned());
    }
    let rev: Vec<Triple> = lf.iter().rev().cloned().collect();
    vec![
      ("left_first", lf),
      ("right_first", rf),
      ("alternating", alt),
      ("reversed", rev),
    ]
  }

  #[test]
  fn rete_hash_join_matches_nested_loop() {
    let expected = hash_join_expected();
    for (name, order) in interleavings() {
      let mut net = hash_join_net();
      let got = run_order(&mut net, &order);
      assert_eq!(
        got.len(),
        expected.len(),
        "{name}: duplicate or missing emissions: {got:#?}"
      );
      assert_eq!(got.into_iter().collect::<HashSet<_>>(), expected, "{name}");
    }
  }

  #[test]
  fn rete_hash_join_order_pinned() {
    // Recorded on the nested-loop engine: the hash join must keep the emission order.
    let pinned = |name: &str| -> Vec<Triple> {
      let seq: &[(&str, &str, &str)] = match name {
        "alternating" => &[
          ("a1", "r", "c1"),
          ("a1", "r", "c2"),
          ("a2", "r", "c1"),
          ("a2", "r", "c2"),
          ("a1", "t", "d1"),
          ("a2", "t", "d1"),
          ("x1", "n", "v1"),
          ("x2", "n", "v1"),
          ("a4", "eq", "c5"),
        ],
        "right_first" => &[
          ("a1", "r", "c1"),
          ("a1", "r", "c2"),
          ("a1", "t", "d1"),
          ("a2", "r", "c1"),
          ("a2", "r", "c2"),
          ("a2", "t", "d1"),
          ("x1", "n", "v1"),
          ("x2", "n", "v1"),
          ("a4", "eq", "c5"),
        ],
        _ => unreachable!(),
      };
      seq.iter().map(|(s, p, o)| spo(s, p, o)).collect()
    };
    for (name, order) in interleavings() {
      if name == "alternating" || name == "right_first" {
        let mut net = hash_join_net();
        assert_eq!(run_order(&mut net, &order), pinned(name), "{name}");
      }
    }
  }

  #[test]
  fn rete_hash_join_reset_clears_indexes() {
    let ils = interleavings();
    let mut fresh = hash_join_net();
    let want = run_order(&mut fresh, &ils[1].1);
    let mut net = hash_join_net();
    run_order(&mut net, &ils[0].1);
    net.clear_tokens();
    assert_eq!(
      run_order(&mut net, &ils[1].1),
      want,
      "stale index after clear_tokens"
    );
  }

  #[test]
  fn test_alpha_node_filters_correctly() {
    let alpha = AlphaNode::new(TriplePattern::new(
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Concrete(ex("Dog").into()),
    ));

    let matching = Triple::new(ex("fido"), rdf("type"), ex("Dog"));
    assert!(alpha.test(&matching).is_some());

    let non_matching = Triple::new(ex("fido"), rdf("type"), ex("Cat"));
    assert!(alpha.test(&non_matching).is_none());

    let wrong_pred = Triple::new(ex("fido"), ex("likes"), ex("Dog"));
    assert!(alpha.test(&wrong_pred).is_none());
  }

  #[test]
  fn test_beta_join_produces_correct_bindings() {
    // Simulating: ?x a ?C, ?C subClassOf ?D
    // Left: {x=fido, C=Dog}
    // Right alpha matches: Dog subClassOf Mammal → {C=Dog, D=Mammal}
    // Join on ?C should produce: {x=fido, C=Dog, D=Mammal}

    let left_bindings = {
      let mut b = Bindings::new();
      b.bind(&Variable::new("x"), ex("fido").into());
      b.bind(&Variable::new("C"), ex("Dog").into());
      b
    };

    let right_bindings = {
      let mut b = Bindings::new();
      b.bind(&Variable::new("C"), ex("Dog").into());
      b.bind(&Variable::new("D"), ex("Mammal").into());
      b
    };

    let merged = left_bindings.merge(&right_bindings);
    assert!(merged.is_some());

    let m = merged.unwrap();
    assert_eq!(m.get(&Variable::new("x")), Some(&Term::from(ex("fido"))));
    assert_eq!(m.get(&Variable::new("C")), Some(&Term::from(ex("Dog"))));
    assert_eq!(m.get(&Variable::new("D")), Some(&Term::from(ex("Mammal"))));
  }

  #[test]
  fn test_beta_join_rejects_incompatible() {
    let left = {
      let mut b = Bindings::new();
      b.bind(&Variable::new("C"), ex("Dog").into());
      b
    };

    let right = {
      let mut b = Bindings::new();
      b.bind(&Variable::new("C"), ex("Cat").into()); // Different!
      b
    };

    assert!(left.merge(&right).is_none());
  }
}
// ═════════════════════════════════════════════
// SECTION 11: Integration / Scenario Tests
// ═════════════════════════════════════════════

#[cfg(test)]
mod integration {
  use oxrdf::{GraphName, GraphNameRef};

  use crate::{model::dataset::InMemoryDataset, owl_simple_rules, rdfs_rules};

  use super::*;

  #[test]
  fn test_full_ontology_scenario() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        // TBox (schema)
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Cat"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Mammal"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("Animal"), rdfs_ns("subClassOf"), ex("LivingThing")),
        Triple::new(ex("hasPet"), rdfs_ns("subPropertyOf"), ex("knows")),
        Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
        Triple::new(ex("hasPet"), rdfs_ns("range"), ex("Animal")),
        Triple::new(ex("friendOf"), rdf("type"), owl("SymmetricProperty")),
        // ABox (data)
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
        Triple::new(ex("whiskers"), rdf("type"), ex("Cat")),
        Triple::new(ex("alice"), ex("hasPet"), ex("fido")),
        Triple::new(ex("alice"), ex("friendOf"), ex("bob")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.materialize().unwrap();

    // alice types via domain
    assert!(has_triple(
      &reasoner,
      ex("alice"),
      rdf("type"),
      ex("Person")
    ));

    // fido Animal via range
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")));

    // symmetric: bob friendOf alice
    assert!(has_triple(
      &reasoner,
      ex("bob"),
      ex("friendOf"),
      ex("alice")
    ));

    // Dog should NOT be a Cat
    assert!(!has_triple(&reasoner, ex("fido"), rdf("type"), ex("Cat")));
    assert!(!has_triple(
      &reasoner,
      ex("whiskers"),
      rdf("type"),
      ex("Dog")
    ));
  }

  #[test]
  fn test_incremental_assertion_then_reason() {
    // First batch
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    // Second batch — add more data and re-materialize
    // This can't work, the dataset inside the reasonner is locked unmutable for everyone.
    // We must find a way to share it with the outside world, and let
    reasoner
      .add_quad(
        Triple::new(ex("Animal"), rdfs_ns("subClassOf"), ex("LivingThing"))
          .in_graph(GraphName::DefaultGraph),
      )
      .unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("fido"), rdf("type"), ex("LivingThing")),
      "New inference should be made after incremental assertion"
    );
  }

  #[test]
  fn test_add_quad_after_materialize_infers_without_rerun() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();
    assert!(has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")));

    reasoner
      .add_quad(
        Triple::new(ex("Animal"), rdfs_ns("subClassOf"), ex("LivingThing"))
          .in_graph(GraphName::DefaultGraph),
      )
      .unwrap();
    // No second materialize(): add_quad must propagate on its own.
    assert!(has_triple(
      &reasoner,
      ex("fido"),
      rdf("type"),
      ex("LivingThing")
    ));
  }

  /// Spec B1: `materialize_graph(g)` seeds the engine with only graph `g`'s
  /// quads, so rules fire *only* against that subgraph. Identical TBox+ABox
  /// lives in two named graphs; after scoping to graph A, the rdfs2-domain
  /// rule derives A's type but not B's.
  #[test]
  fn test_materialize_scoped_to_subgraph() {
    let graph_a = ex("graphA");
    let graph_b = ex("graphB");

    let mut dataset = InMemoryDataset::new();
    // Graph A: knows.domain = Person, alice knows bob  ⇒  alice a Person
    dataset.insert(
      Triple::new(ex("knows"), rdfs_ns("domain"), ex("Person"))
        .in_graph(GraphName::NamedNode(graph_a.clone())),
    );
    dataset.insert(
      Triple::new(ex("alice"), ex("knows"), ex("bob"))
        .in_graph(GraphName::NamedNode(graph_a.clone())),
    );
    // Graph B: likes.domain = Cat, carol likes felix  ⇒  carol a Cat
    dataset.insert(
      Triple::new(ex("likes"), rdfs_ns("domain"), ex("Cat"))
        .in_graph(GraphName::NamedNode(graph_b.clone())),
    );
    dataset.insert(
      Triple::new(ex("carol"), ex("likes"), ex("felix"))
        .in_graph(GraphName::NamedNode(graph_b.clone())),
    );

    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();

    // Scope reasoning to graph A only.
    reasoner
      .materialize_graph(GraphNameRef::NamedNode(graph_a.as_ref()))
      .unwrap();

    // A's entailment fires…
    assert!(
      has_triple(&reasoner, ex("alice"), rdf("type"), ex("Person")),
      "rdfs2-domain should fire on graph A (in scope)"
    );
    // …but B never entered the engine, so its entailment is absent.
    assert!(
      !has_triple(&reasoner, ex("carol"), rdf("type"), ex("Cat")),
      "graph B is out of scope; its rule must not fire"
    );

    // Sanity: a full materialize() (all graphs) derives both.
    reasoner.materialize().unwrap();
    assert!(has_triple(
      &reasoner,
      ex("alice"),
      rdf("type"),
      ex("Person")
    ));
    assert!(has_triple(&reasoner, ex("carol"), rdf("type"), ex("Cat")));
  }

  /// Spec A: `add_quad` under a scope persists the fact into a minted
  /// `<scope/asserted>` graph plus a `retox:assertedFrom` link, and the fact
  /// survives `reset()`/re-materialize (where the old code dropped it).
  #[test]
  fn test_asserted_facts_persist_in_minted_graph() {
    let graph_a = ex("graphA");
    let asserted_a = ex("graphA/asserted"); // minted: "<G>/asserted"
    let asserted_from = NamedNode::new(crate::model::reasoning_dataset::ASSERTED_FROM_IRI).unwrap();
    let meta_graph = NamedNode::new(crate::model::reasoning_dataset::ASSERTED_META_IRI).unwrap();

    let mut dataset = InMemoryDataset::new();
    // Graph A: knows.domain = Person, alice knows bob.
    dataset.insert(
      Triple::new(ex("knows"), rdfs_ns("domain"), ex("Person"))
        .in_graph(GraphName::NamedNode(graph_a.clone())),
    );
    dataset.insert(
      Triple::new(ex("alice"), ex("knows"), ex("bob"))
        .in_graph(GraphName::NamedNode(graph_a.clone())),
    );

    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner
      .materialize_graph(GraphNameRef::NamedNode(graph_a.as_ref()))
      .unwrap();
    assert!(has_triple(
      &reasoner,
      ex("alice"),
      rdf("type"),
      ex("Person")
    ));

    // Assert a new fact while scoped to graph A.
    reasoner
      .add_quad(Triple::new(ex("bob"), ex("knows"), ex("carol")).in_graph(GraphName::DefaultGraph))
      .unwrap();

    // Fact landed in the minted asserted graph, with a provenance link.
    let asserted: Vec<_> = reasoner.asserted_quads().cloned().collect();
    assert!(
      asserted.iter().any(|q| q.subject == ex("bob").into()
        && q.predicate == ex("knows")
        && q.object == ex("carol").into()
        && q.graph_name == GraphName::NamedNode(asserted_a.clone())),
      "fact must be tagged with the minted <G/asserted> graph"
    );
    assert!(
      asserted
        .iter()
        .any(|q| q.subject == asserted_a.clone().into()
          && q.predicate == asserted_from
          && q.object == graph_a.clone().into()
          && q.graph_name == GraphName::NamedNode(meta_graph.clone())),
      "provenance link must live in the dedicated meta graph, not default"
    );
    // The provenance metadata must NOT leak into unscoped/default-graph queries.
    assert!(
      !has_triple(
        &reasoner,
        asserted_a.clone(),
        asserted_from.clone(),
        graph_a.clone()
      ),
      "assertedFrom link must not surface in a default-graph ASK"
    );

    // Persistence: re-materialize the scope; the asserted fact survives the
    // reset, so rdfs2-domain now also types bob (bob knows carol).
    reasoner
      .materialize_graph(GraphNameRef::NamedNode(graph_a.as_ref()))
      .unwrap();
    assert!(
      has_triple(&reasoner, ex("bob"), rdf("type"), ex("Person")),
      "asserted fact must survive re-materialize and drive new inference"
    );

    // Retraction: clear, re-materialize, the entailment is gone.
    reasoner.clear_asserted();
    reasoner
      .materialize_graph(GraphNameRef::NamedNode(graph_a.as_ref()))
      .unwrap();
    assert!(reasoner.asserted_quads().next().is_none());
    assert!(!has_triple(&reasoner, ex("bob"), rdf("type"), ex("Person")));
  }

  #[test]
  fn test_large_ish_class_hierarchy() {
    // Build a chain: C0 < C1 < C2 < ... < C19
    let mut dataset = InMemoryDataset::new();
    for i in 0..19 {
      dataset.insert(
        Triple::new(
          ex(&format!("C{}", i)),
          rdfs_ns("subClassOf"),
          ex(&format!("C{}", i + 1)),
        )
        .in_graph(GraphName::DefaultGraph),
      );
    }
    dataset
      .insert(Triple::new(ex("instance"), rdf("type"), ex("C0")).in_graph(GraphName::DefaultGraph));
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    // instance should have all 20 types
    for i in 0..20 {
      assert!(
        has_triple(
          &reasoner,
          ex("instance"),
          rdf("type"),
          ex(&format!("C{}", i))
        ),
        "instance should be a C{}",
        i
      );
    }
  }

  #[test]
  fn test_wide_class_hierarchy() {
    // 50 classes all subClassOf Animal
    let mut dataset = InMemoryDataset::new();
    for i in 0..50 {
      dataset.insert(
        Triple::new(
          ex(&format!("Species{}", i)),
          rdfs_ns("subClassOf"),
          ex("Animal"),
        )
        .in_graph(GraphName::DefaultGraph),
      );
      dataset.insert(
        Triple::new(
          ex(&format!("ind{}", i)),
          rdf("type"),
          ex(&format!("Species{}", i)),
        )
        .in_graph(GraphName::DefaultGraph),
      );
    }
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    for i in 0..50 {
      assert!(
        has_triple(
          &reasoner,
          ex(&format!("ind{}", i)),
          rdf("type"),
          ex("Animal")
        ),
        "Triple <<ind{} a Animal>> not found",
        i
      );
    }
  }
}
// ═════════════════════════════════════════════
// SECTION 11b: Math value-producing builtins (Tier 1, unary)
// ═════════════════════════════════════════════

#[cfg(test)]
mod math_builtins {
  use oxrdf::{GraphName, Literal};

  use crate::{PatternTerm, Rule, TriplePattern, Variable, model::dataset::InMemoryDataset};

  use super::*;

  /// Base IRI for the W3C SWAP math builtins.
  fn math(local: &str) -> NamedNode {
    NamedNode::new(format!("http://www.w3.org/2000/10/swap/math#{}", local)).unwrap()
  }

  /// `{ ?x :temp ?t. ?t math:negation ?n } => { ?x :negTemp ?n }`
  /// Pure function-mode test: the builtin binds a *new* variable `?n`
  /// that the head then uses. Integer input ⇒ integer output (Trap D).
  #[test]
  fn test_unary_negation_binds_output() {
    let rule = Rule::new(
      "negate_temp",
      vec![
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("temp").into()),
          PatternTerm::Variable(Variable::new("t")),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("t")),
          PatternTerm::Concrete(math("negation").into()),
          PatternTerm::Variable(Variable::new("n")),
        ),
      ],
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(ex("negTemp").into()),
        PatternTerm::Variable(Variable::new("n")),
      )],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![Triple::new(ex("a"), ex("temp"), Literal::from(5i64))]
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("a"), ex("negTemp"), Literal::from(-5i64)),
      "negation should bind ?n = -5 (integer-preserving)"
    );
  }

  /// absoluteValue, floor, ceiling, rounded — one rule each, integer inputs.
  #[test]
  fn test_unary_functions_compute_correct_values() {
    let cases: Vec<(&str, i64, i64)> = vec![
      ("absoluteValue", -7, 7),
      ("floor", 4, 4),
      ("ceiling", 4, 4),
      ("rounded", 9, 9),
    ];

    for (op, input, expected) in cases {
      let rule = Rule::new(
        format!("apply_{}", op),
        vec![
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("x")),
            PatternTerm::Concrete(ex("in").into()),
            PatternTerm::Variable(Variable::new("v")),
          ),
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("v")),
            PatternTerm::Concrete(math(op).into()),
            PatternTerm::Variable(Variable::new("r")),
          ),
        ],
        vec![TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("out").into()),
          PatternTerm::Variable(Variable::new("r")),
        )],
      );

      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        vec![Triple::new(ex("a"), ex("in"), Literal::from(input))]
          .into_iter()
          .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![rule]).unwrap();
      reasoner.materialize().unwrap();

      assert!(
        has_triple(&reasoner, ex("a"), ex("out"), Literal::from(expected)),
        "{}({}) should be {}",
        op,
        input,
        expected
      );
    }
  }

  /// Trap D: a non-integer (xsd:double) input yields an xsd:double output.
  /// We build the *expected* literal with the same `Literal::from(f64)`
  /// constructor the engine emits with, so both sides canonicalize alike.
  #[test]
  fn test_double_input_yields_double_output() {
    let rule = Rule::new(
      "floor_double",
      vec![
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("in").into()),
          PatternTerm::Variable(Variable::new("v")),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable::new("v")),
          PatternTerm::Concrete(math("floor").into()),
          PatternTerm::Variable(Variable::new("r")),
        ),
      ],
      vec![TriplePattern::new(
        PatternTerm::Variable(Variable::new("x")),
        PatternTerm::Concrete(ex("out").into()),
        PatternTerm::Variable(Variable::new("r")),
      )],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![Triple::new(ex("a"), ex("in"), Literal::from(2.7f64))]
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("a"), ex("out"), Literal::from(2.0f64)),
      "floor(2.7) should be the double 2.0 (datatype follows input)"
    );
  }

  /// Filter mode: the output position is a *constant*. The builtin computes
  /// from `left_arg` and checks equality against the resolved `right_arg`
  /// (Trap D's exact-`Term`-equality path). Passing case fires, failing
  /// case does not.
  #[test]
  fn test_unary_filter_mode_constant_output() {
    let make_rule = |expected: i64| {
      Rule::new(
        "check_negation",
        vec![
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("x")),
            PatternTerm::Concrete(ex("temp").into()),
            PatternTerm::Variable(Variable::new("t")),
          ),
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("t")),
            PatternTerm::Concrete(math("negation").into()),
            PatternTerm::Concrete(Literal::from(expected).into()),
          ),
        ],
        vec![TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(rdf("type").into()),
          PatternTerm::Concrete(ex("Matched").into()),
        )],
      )
    };

    // negation(5) == -5 → passes
    {
      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        vec![Triple::new(ex("a"), ex("temp"), Literal::from(5i64))]
          .into_iter()
          .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![make_rule(-5)]).unwrap();
      reasoner.materialize().unwrap();
      assert!(
        has_triple(&reasoner, ex("a"), rdf("type"), ex("Matched")),
        "negation(5) == -5 should pass the filter"
      );
    }

    // negation(5) == 99 → fails
    {
      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        vec![Triple::new(ex("a"), ex("temp"), Literal::from(5i64))]
          .into_iter()
          .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![make_rule(99)]).unwrap();
      reasoner.materialize().unwrap();
      assert!(
        !has_triple(&reasoner, ex("a"), rdf("type"), ex("Matched")),
        "negation(5) != 99 should fail the filter"
      );
    }
  }

  /// Trap A — the memory-replay divergence. A downstream alpha (`:marker`)
  /// sits *after* the function builtin in the chain. When the marker triple
  /// arrives, the join walks up through the builtin and must re-derive the
  /// augmented token (with `?n` bound). Asserting BOTH insertion orders is
  /// what discriminates: the input-first order forces the replay path that
  /// the old pass-through `.filter` got wrong.
  ///
  /// Rule: `{ ?x :temp ?t. ?t math:negation ?n. ?x :marker ?m } => { ?x :result ?n }`
  #[test]
  fn test_order_sensitivity_trap_a() {
    let make_rule = || {
      Rule::new(
        "negate_with_marker",
        vec![
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("x")),
            PatternTerm::Concrete(ex("temp").into()),
            PatternTerm::Variable(Variable::new("t")),
          ),
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("t")),
            PatternTerm::Concrete(math("negation").into()),
            PatternTerm::Variable(Variable::new("n")),
          ),
          TriplePattern::new(
            PatternTerm::Variable(Variable::new("x")),
            PatternTerm::Concrete(ex("marker").into()),
            PatternTerm::Variable(Variable::new("m")),
          ),
        ],
        vec![TriplePattern::new(
          PatternTerm::Variable(Variable::new("x")),
          PatternTerm::Concrete(ex("result").into()),
          PatternTerm::Variable(Variable::new("n")),
        )],
      )
    };

    let temp = Triple::new(ex("a"), ex("temp"), Literal::from(5i64));
    let marker = Triple::new(ex("a"), ex("marker"), Literal::from(1i64));

    // Order 1: temp (fires builtin) FIRST, then marker (replay path).
    {
      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        vec![temp.clone(), marker.clone()]
          .into_iter()
          .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![make_rule()]).unwrap();
      reasoner.materialize().unwrap();
      assert!(
        has_triple(&reasoner, ex("a"), ex("result"), Literal::from(-5i64)),
        "input-first order must still bind ?n via the replay path (Trap A)"
      );
    }

    // Order 2: marker FIRST, then temp (live path).
    {
      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        vec![marker.clone(), temp.clone()]
          .into_iter()
          .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![make_rule()]).unwrap();
      reasoner.materialize().unwrap();
      assert!(
        has_triple(&reasoner, ex("a"), ex("result"), Literal::from(-5i64)),
        "marker-first order binds ?n via the live path"
      );
    }
  }
}

// ═════════════════════════════════════════════
// SECTION 11b: Math builtins — Tier 2 (n-ary, list-subject)
// ═════════════════════════════════════════════

/// Tier 2 lifts builtins from unary (`?in pred ?out`, which fits a plain triple)
/// to n-ary (`( ?a ?b ) pred ?out`). The list subject has no slot in a
/// `TriplePattern`, so a condition becomes a `Condition::Builtin(BuiltinCall)`
/// carrying an argument vector. These tests cover the engine path
/// (`BuiltinCall` constructed directly) and the parser path (N3 `( )` syntax),
/// plus the Trap-A order-sensitivity that the own-memory replay must honor for
/// n args exactly as it did for unary.
#[cfg(test)]
mod math_builtins_tier2 {
  use oxrdf::{GraphName, Literal};

  use crate::{
    BuiltinCall, Condition, PatternTerm, Rule, TriplePattern, Variable, load_n3_rules_from_str,
    model::dataset::InMemoryDataset,
  };

  use super::*;

  fn math(local: &str) -> NamedNode {
    NamedNode::new(format!("http://www.w3.org/2000/10/swap/math#{}", local)).unwrap()
  }

  fn var(name: &str) -> PatternTerm {
    PatternTerm::Variable(Variable::new(name))
  }

  fn con(term: impl Into<Term>) -> PatternTerm {
    PatternTerm::Concrete(term.into())
  }

  /// `{ :a :x ?x. :a :y ?y. ( ?x ?y ) math:sum ?z } => { :a :total ?z }`
  /// Engine-level (no parser): an n-ary `BuiltinCall` folds two integer inputs.
  /// Integer inputs ⇒ integer output (Trap D), so 2 + 3 = the integer 5.
  #[test]
  fn tier2_sum_integer_engine() {
    let rule = Rule::new(
      "sum_xy",
      vec![
        Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("x")), var("x"))),
        Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("y")), var("y"))),
        Condition::Builtin(BuiltinCall {
          predicate: math("sum"),
          args: vec![var("x"), var("y")],
          output: var("z"),
        }),
      ],
      vec![TriplePattern::new(con(ex("a")), con(ex("total")), var("z"))],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("a"), ex("x"), Literal::from(2i64)),
        Triple::new(ex("a"), ex("y"), Literal::from(3i64)),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("a"), ex("total"), Literal::from(5i64)),
      "sum(2,3) should bind ?z = 5 (integer-preserving)"
    );
  }

  /// Trap D for n-ary: any non-integer input promotes the whole result to
  /// xsd:double. 2 + 3.5 = the double 5.5.
  #[test]
  fn tier2_mixed_yields_double_engine() {
    let rule = Rule::new(
      "sum_mixed",
      vec![
        Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("x")), var("x"))),
        Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("y")), var("y"))),
        Condition::Builtin(BuiltinCall {
          predicate: math("sum"),
          args: vec![var("x"), var("y")],
          output: var("z"),
        }),
      ],
      vec![TriplePattern::new(con(ex("a")), con(ex("total")), var("z"))],
    );

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("a"), ex("x"), Literal::from(2i64)),
        Triple::new(ex("a"), ex("y"), Literal::from(3.5f64)),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(vec![rule]).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("a"), ex("total"), Literal::from(5.5f64)),
      "sum(2,3.5) should bind ?z = 5.5 (double, datatype follows the mixed input)"
    );
  }

  /// `product` and `quotient` share the fold path with `sum`/`difference` but
  /// deserve their own pin — `quotient` especially, whose all-integer result is
  /// **truncated** (`7 / 2 → 3`, not `3.5`) because integer inputs emit
  /// xsd:integer (Trap D). A future change to that rule should fail here.
  #[test]
  fn tier2_product_and_quotient_engine() {
    let cases: Vec<(&str, i64, i64, i64)> = vec![
      ("product", 4, 5, 20),
      ("quotient", 7, 2, 3), // integer inputs ⇒ integer (truncating) output
    ];

    for (op, x, y, expected) in cases {
      let rule = Rule::new(
        format!("fold_{op}"),
        vec![
          Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("x")), var("x"))),
          Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("y")), var("y"))),
          Condition::Builtin(BuiltinCall {
            predicate: math(op),
            args: vec![var("x"), var("y")],
            output: var("z"),
          }),
        ],
        vec![TriplePattern::new(con(ex("a")), con(ex("total")), var("z"))],
      );

      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        vec![
          Triple::new(ex("a"), ex("x"), Literal::from(x)),
          Triple::new(ex("a"), ex("y"), Literal::from(y)),
        ]
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![rule]).unwrap();
      reasoner.materialize().unwrap();

      assert!(
        has_triple(&reasoner, ex("a"), ex("total"), Literal::from(expected)),
        "{op}({x},{y}) should bind ?z = {expected}"
      );
    }
  }

  /// Trap A (n-ary): a downstream alpha (`:marker`) fires *after* the n-ary
  /// builtin in the chain, forcing the replay path through the builtin's own
  /// memory. Both insertion orders must bind `?z`.
  /// Rule: `{ :a :x ?x. :a :y ?y. ( ?x ?y ) math:sum ?z. :a :marker ?m } => { :a :total ?z }`
  #[test]
  fn tier2_order_sensitivity() {
    let make_rule = || {
      Rule::new(
        "sum_with_marker",
        vec![
          Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("x")), var("x"))),
          Condition::Pattern(TriplePattern::new(con(ex("a")), con(ex("y")), var("y"))),
          Condition::Builtin(BuiltinCall {
            predicate: math("sum"),
            args: vec![var("x"), var("y")],
            output: var("z"),
          }),
          Condition::Pattern(TriplePattern::new(
            con(ex("a")),
            con(ex("marker")),
            var("m"),
          )),
        ],
        vec![TriplePattern::new(con(ex("a")), con(ex("total")), var("z"))],
      )
    };

    let x = Triple::new(ex("a"), ex("x"), Literal::from(2i64));
    let y = Triple::new(ex("a"), ex("y"), Literal::from(3i64));
    let marker = Triple::new(ex("a"), ex("marker"), Literal::from(1i64));

    for (label, order) in [
      (
        "inputs-first (replay path)",
        vec![x.clone(), y.clone(), marker.clone()],
      ),
      (
        "marker-first (live path)",
        vec![marker.clone(), x.clone(), y.clone()],
      ),
    ] {
      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(
        order
          .into_iter()
          .map(|t| t.in_graph(GraphName::DefaultGraph)),
      );
      let mut reasoner = ReasoningDataset::new(dataset).unwrap();
      reasoner.add_rules(vec![make_rule()]).unwrap();
      reasoner.materialize().unwrap();
      assert!(
        has_triple(&reasoner, ex("a"), ex("total"), Literal::from(5i64)),
        "order {label}: n-ary sum must bind ?z = 5",
      );
    }
  }

  /// Parser path: the N3 `( ?x ?y ) math:sum ?z` list-literal subject must
  /// lex, parse, and load into a `Condition::Builtin`. End-to-end through the
  /// loader proves lexer + grammar + loader, not just the engine.
  #[test]
  fn tier2_e2e_sum_parses() {
    let src = r#"
      @prefix : <http://example.org/> .
      @prefix math: <http://www.w3.org/2000/10/swap/math#> .
      :a :x 2 .
      :a :y 3 .
      { :a :x ?x. :a :y ?y. ( ?x ?y ) math:sum ?z. } => { :a :total ?z. } .
    "#;
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      facts
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("a"), ex("total"), Literal::from(5i64)),
      "parsed ( ?x ?y ) math:sum ?z should bind ?z = 5"
    );
  }

  /// Chained arithmetic through the parser: the output of one n-ary builtin is
  /// an input list element of the next. 10 + 5 = 15, then 15 - 1 = 14.
  #[test]
  fn tier2_e2e_chained() {
    let src = r#"
      @prefix : <http://example.org/> .
      @prefix math: <http://www.w3.org/2000/10/swap/math#> .
      :a :x 10 .
      :a :y 5 .
      { :a :x ?x. :a :y ?y. ( ?x ?y ) math:sum ?s. ( ?s 1 ) math:difference ?d. } => { :a :diff ?d. } .
    "#;
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();

    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      facts
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("a"), ex("diff"), Literal::from(14i64)),
      "chained (10+5)-1 should bind ?d = 14"
    );
  }
}

// ═════════════════════════════════════════════
// SECTION 11b: Temporal comparison builtins
// ═════════════════════════════════════════════

/// `math:greaterThan` / `lessThan` / … over `xsd:date` and `xsd:dateTime`
/// literals. Covers the full path: N3 lexer/parser tokenizes `"…"^^xsd:date`,
/// the loader carries the datatype through, and the comparison builtin orders
/// the temporal values instead of failing the `f64` parse.
#[cfg(test)]
mod comparison_temporal {
  use oxrdf::{GraphName, Term, vocab::xsd};

  use crate::{load_n3_rules_from_str, model::dataset::InMemoryDataset};

  use super::*;

  /// Materialize N3 `src` and return the reasoner for querying.
  fn run(src: &str) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      facts
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();
    reasoner
  }

  const HEADER: &str = r#"
    @prefix : <http://example.org/> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
  "#;

  /// Transfer: a `"…"^^xsd:date` object literal survives lexer → parser →
  /// loader with its `xsd:date` datatype intact (the precondition for the
  /// comparison to dispatch temporally at all).
  #[test]
  fn date_literal_transfers_from_n3() {
    let src = format!("{HEADER}\n:e1 :date \"2021-06-01\"^^xsd:date .\n");
    let (_rules, facts) = load_n3_rules_from_str(&src).unwrap();
    let obj = facts
      .iter()
      .find(|t| t.subject == ex("e1").into())
      .map(|t| &t.object)
      .expect("fact :e1 :date … present");
    match obj {
      Term::Literal(l) => {
        assert_eq!(l.datatype(), xsd::DATE, "datatype must be xsd:date");
        assert_eq!(l.value(), "2021-06-01");
      }
      other => panic!("expected date literal, got {other:?}"),
    }
  }

  /// `2021-06-01 > 2020-01-01` ⇒ rule fires.
  #[test]
  fn date_greater_than_fires() {
    let src = format!(
      "{HEADER}
       :e1 :date \"2021-06-01\"^^xsd:date .
       :e2 :date \"2020-01-01\"^^xsd:date .
       {{ :e1 :date ?d1. :e2 :date ?d2. ?d1 math:greaterThan ?d2. }} => {{ :e1 :after :e2. }} ."
    );
    let r = run(&src);
    assert!(
      has_triple(&r, ex("e1"), ex("after"), ex("e2")),
      "2021-06-01 > 2020-01-01 should fire"
    );
  }

  /// The reverse comparison is false ⇒ no inference (proves it is a real
  /// ordering, not an always-pass).
  #[test]
  fn date_greater_than_reversed_no_fire() {
    let src = format!(
      "{HEADER}
       :e1 :date \"2020-01-01\"^^xsd:date .
       :e2 :date \"2021-06-01\"^^xsd:date .
       {{ :e1 :date ?d1. :e2 :date ?d2. ?d1 math:greaterThan ?d2. }} => {{ :e1 :after :e2. }} ."
    );
    let r = run(&src);
    assert!(
      !has_triple(&r, ex("e1"), ex("after"), ex("e2")),
      "2020-01-01 > 2021-06-01 must not fire"
    );
  }

  /// `xsd:dateTime` orders on the instant, not lexically.
  #[test]
  fn datetime_less_than_fires() {
    let src = format!(
      "{HEADER}
       :e1 :ts \"2020-01-01T08:00:00Z\"^^xsd:dateTime .
       :e2 :ts \"2020-01-01T09:30:00Z\"^^xsd:dateTime .
       {{ :e1 :ts ?a. :e2 :ts ?b. ?a math:lessThan ?b. }} => {{ :e1 :before :e2. }} ."
    );
    let r = run(&src);
    assert!(
      has_triple(&r, ex("e1"), ex("before"), ex("e2")),
      "08:00Z < 09:30Z should fire"
    );
  }

  /// Cross-type (date vs dateTime) is a type error ⇒ the filter drops the
  /// token, no inference.
  #[test]
  fn date_vs_datetime_no_fire() {
    let src = format!(
      "{HEADER}
       :e1 :d \"2021-01-01\"^^xsd:date .
       :e2 :d \"2020-01-01T00:00:00Z\"^^xsd:dateTime .
       {{ :e1 :d ?a. :e2 :d ?b. ?a math:greaterThan ?b. }} => {{ :e1 :mismatch :e2. }} ."
    );
    let r = run(&src);
    assert!(
      !has_triple(&r, ex("e1"), ex("mismatch"), ex("e2")),
      "date vs dateTime must not compare"
    );
  }

  /// Whether `a <op> b` holds, via a rule over two N3 literals (`a`/`b` are
  /// full N3 literal syntax, e.g. `"10:00:00"^^xsd:time`).
  fn holds(a: &str, op: &str, b: &str) -> bool {
    let src = format!(
      "{HEADER}
       :e1 :v {a} .
       :e2 :v {b} .
       {{ :e1 :v ?a. :e2 :v ?b. ?a math:{op} ?b. }} => {{ :e1 :ok :e2. }} ."
    );
    has_triple(&run(&src), ex("e1"), ex("ok"), ex("e2"))
  }

  /// `xsd:time` and the duration types order within their kind; every
  /// cross-kind pair is a type error and fails every operator (incl. notEqualTo).
  #[test]
  fn time_and_duration_comparisons() {
    let t1 = r#""08:00:00"^^xsd:time"#;
    let t2 = r#""09:30:00"^^xsd:time"#;
    let d1 = r#""PT1H"^^xsd:dayTimeDuration"#;
    let d2 = r#""P1D"^^xsd:dayTimeDuration"#;
    let ym = r#""P1Y"^^xsd:yearMonthDuration"#;
    let dur = r#""P13M"^^xsd:duration"#;
    let date = r#""2021-01-01"^^xsd:date"#;
    let dt = r#""2021-01-01T00:00:00Z"^^xsd:dateTime"#;

    for (a, op, b, want) in [
      (t1, "lessThan", t2, true),
      (t2, "lessThan", t1, false),
      (t1, "equalTo", t1, true),
      (t1, "notGreaterThan", t1, true),
      (d1, "lessThan", d2, true),
      (d2, "greaterThan", d1, true),
      (d1, "equalTo", r#""PT60M"^^xsd:dayTimeDuration"#, true),
      (ym, "lessThan", dur, true),
      (ym, "equalTo", r#""P12M"^^xsd:duration"#, true),
      (d2, "lessThan", ym, true),
      // P1M vs P30D is indeterminate ⇒ incomparable
      (r#""P1M"^^xsd:yearMonthDuration"#, "notEqualTo", r#""P30D"^^xsd:dayTimeDuration"#, false),
      // cross-kind: never comparable
      (date, "lessThan", t1, false),
      (date, "notEqualTo", t1, false),
      (t1, "notEqualTo", dt, false),
      (date, "greaterThan", d1, false),
      (dt, "notEqualTo", d1, false),
      (t1, "greaterThan", d1, false),
      (d1, "notEqualTo", "3600", false),
      (t1, "notEqualTo", "8", false),
    ] {
      assert_eq!(holds(a, op, b), want, "{a} math:{op} {b}");
    }
  }
}

// ═════════════════════════════════════════════
// SECTION 11c: Temporal arithmetic builtins
// ═════════════════════════════════════════════

/// `math:sum` / `math:difference` over temporal operands, per XPath `op:add-*`
/// / `op:subtract-*` semantics:
///
/// - instant + duration(s)      ⇒ same instant type
/// - duration(s) only           ⇒ duration
/// - instant + instant (sum)    ⇒ type error, filter drops the token
/// - instant − instant (diff)   ⇒ `xsd:dayTimeDuration`
/// - duration − duration        ⇒ duration
///
/// Durations are any of `xsd:duration`, `xsd:dayTimeDuration` and
/// `xsd:yearMonthDuration`; a duration result takes the narrowest of these
/// types (mixed year/month + day/time ⇒ `xsd:duration`, beyond XPath).
#[cfg(test)]
mod arithmetic_temporal {
  use std::str::FromStr;

  use oxrdf::{GraphName, Literal, NamedNode, vocab::xsd};
  use oxsdatatypes::{Date, DateTime, DayTimeDuration, Duration, YearMonthDuration};

  use crate::{load_n3_rules_from_str, model::dataset::InMemoryDataset};

  use super::*;

  /// Materialize N3 `src` and return the reasoner for querying.
  fn run(src: &str) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      facts
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();
    reasoner
  }

  const HEADER: &str = r#"
    @prefix : <http://example.org/> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
  "#;

  /// Expected literal built from the library's own canonical `Display`, so the
  /// assertion pins semantics without hard-coding a lexical form.
  fn typed(value: String, dt: NamedNode) -> Literal {
    Literal::new_typed_literal(value, dt)
  }

  fn datetime_lit(s: &str) -> Literal {
    typed(DateTime::from_str(s).unwrap().to_string(), xsd::DATE_TIME.into_owned())
  }

  fn date_lit(s: &str) -> Literal {
    typed(Date::from_str(s).unwrap().to_string(), xsd::DATE.into_owned())
  }

  fn duration_lit(s: &str) -> Literal {
    typed(DayTimeDuration::from_str(s).unwrap().to_string(), xsd::DAY_TIME_DURATION.into_owned())
  }

  fn ym_lit(s: &str) -> Literal {
    typed(YearMonthDuration::from_str(s).unwrap().to_string(), xsd::YEAR_MONTH_DURATION.into_owned())
  }

  fn gen_dur_lit(s: &str) -> Literal {
    typed(Duration::from_str(s).unwrap().to_string(), xsd::DURATION.into_owned())
  }

  /// Whether the rule under test derived any `:e :out ?r`.
  fn out<D: Dataset>(r: &ReasoningDataset<D>) -> bool {
    r.quads_matching(None, Some(ex("out").as_ref()), None, None).next().is_some()
  }

  /// instant + duration ⇒ the shifted instant (same instant type).
  #[test]
  fn sum_datetime_plus_duration() {
    let src = format!(
      "{HEADER}
       :e :start \"2020-01-01T00:00:00Z\"^^xsd:dateTime .
       :e :len \"PT90M\"^^xsd:dayTimeDuration .
       {{ :e :start ?s. :e :len ?d. ( ?s ?d ) math:sum ?end. }} => {{ :e :end ?end. }} ."
    );
    let r = run(&src);
    assert!(
      has_triple(&r, ex("e"), ex("end"), datetime_lit("2020-01-01T01:30:00Z")),
      "2020-01-01T00:00Z + PT90M = 01:30Z"
    );
  }

  /// date + duration ⇒ date.
  #[test]
  fn sum_date_plus_duration() {
    let src = format!(
      "{HEADER}
       :e :day \"2020-02-28\"^^xsd:date .
       :e :len \"P2D\"^^xsd:dayTimeDuration .
       {{ :e :day ?s. :e :len ?d. ( ?s ?d ) math:sum ?end. }} => {{ :e :end ?end. }} ."
    );
    let r = run(&src);
    assert!(
      has_triple(&r, ex("e"), ex("end"), date_lit("2020-03-01")),
      "2020-02-28 + P2D = 2020-03-01 (leap year)"
    );
  }

  /// durations only ⇒ the duration total.
  #[test]
  fn sum_of_durations() {
    let src = format!(
      "{HEADER}
       :e :a \"PT1H\"^^xsd:dayTimeDuration .
       :e :b \"PT30M\"^^xsd:dayTimeDuration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?t. }} => {{ :e :total ?t. }} ."
    );
    let r = run(&src);
    assert!(has_triple(&r, ex("e"), ex("total"), duration_lit("PT1H30M")));
  }

  /// instant + instant has no XPath meaning ⇒ type error, nothing derived.
  #[test]
  fn sum_of_two_instants_no_fire() {
    let src = format!(
      "{HEADER}
       :e :a \"2020-01-01T00:00:00Z\"^^xsd:dateTime .
       :e :b \"2020-01-01T01:00:00Z\"^^xsd:dateTime .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?t. }} => {{ :e :fired :yes. }} ."
    );
    let r = run(&src);
    assert!(!has_triple(&r, ex("e"), ex("fired"), ex("yes")));
  }

  /// instant − instant ⇒ `xsd:dayTimeDuration`.
  #[test]
  fn difference_of_datetimes() {
    let src = format!(
      "{HEADER}
       :e :a \"2020-01-01T00:00:00Z\"^^xsd:dateTime .
       :e :b \"2020-01-01T01:00:00Z\"^^xsd:dateTime .
       {{ :e :a ?a. :e :b ?b. ( ?b ?a ) math:difference ?d. }} => {{ :e :elapsed ?d. }} ."
    );
    let r = run(&src);
    assert!(has_triple(&r, ex("e"), ex("elapsed"), duration_lit("PT1H")));
  }

  /// date − date ⇒ `xsd:dayTimeDuration`.
  #[test]
  fn difference_of_dates() {
    let src = format!(
      "{HEADER}
       :e :a \"2020-01-01\"^^xsd:date .
       :e :b \"2020-01-31\"^^xsd:date .
       {{ :e :a ?a. :e :b ?b. ( ?b ?a ) math:difference ?d. }} => {{ :e :elapsed ?d. }} ."
    );
    let r = run(&src);
    assert!(has_triple(&r, ex("e"), ex("elapsed"), duration_lit("P30D")));
  }

  /// instant − duration ⇒ the shifted instant.
  #[test]
  fn difference_datetime_minus_duration() {
    let src = format!(
      "{HEADER}
       :e :end \"2020-01-01T01:00:00Z\"^^xsd:dateTime .
       :e :len \"PT15M\"^^xsd:dayTimeDuration .
       {{ :e :end ?x. :e :len ?d. ( ?x ?d ) math:difference ?s. }} => {{ :e :start ?s. }} ."
    );
    let r = run(&src);
    assert!(has_triple(&r, ex("e"), ex("start"), datetime_lit("2020-01-01T00:45:00Z")));
  }

  /// duration − duration ⇒ duration.
  #[test]
  fn difference_of_durations() {
    let src = format!(
      "{HEADER}
       :e :a \"PT2H\"^^xsd:dayTimeDuration .
       :e :b \"PT30M\"^^xsd:dayTimeDuration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:difference ?d. }} => {{ :e :left ?d. }} ."
    );
    let r = run(&src);
    assert!(has_triple(&r, ex("e"), ex("left"), duration_lit("PT1H30M")));
  }

  /// A number mixed into a temporal computation is a type error.
  #[test]
  fn temporal_and_numeric_mix_no_fire() {
    let src = format!(
      "{HEADER}
       :e :a \"2020-01-01T00:00:00Z\"^^xsd:dateTime .
       :e :b 3 .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?t. }} => {{ :e :fired :yes. }} ."
    );
    let r = run(&src);
    assert!(!has_triple(&r, ex("e"), ex("fired"), ex("yes")));
  }

  /// The numeric path is untouched: integers still sum to an integer.
  #[test]
  fn numeric_sum_unchanged() {
    let src = format!(
      "{HEADER}
       :e :a 2 .
       :e :b 3 .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?t. }} => {{ :e :total ?t. }} ."
    );
    let r = run(&src);
    assert!(has_triple(&r, ex("e"), ex("total"), Literal::from(5_i64)));
  }

  /// A Dolfin `(18y)` duration (`xsd:duration`) shifts a date by calendar years.
  #[test]
  fn sum_date_plus_general_duration_years() {
    let src = format!(
      "{HEADER} :e :b \"2000-03-15\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"P18Y\"^^xsd:duration ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), date_lit("2018-03-15")));
  }

  /// Month-end clamping follows the library: 01-31 + P1M = 02-29 (leap year).
  #[test]
  fn sum_month_end_clamps() {
    let src = format!(
      "{HEADER} :e :b \"2024-01-31\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"P1M\"^^xsd:yearMonthDuration ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), date_lit("2024-02-29")));
  }

  /// Durations fold first, then apply once: 01-31 + P1M + P1M = 01-31 + P2M
  /// = 03-31, not a twice-clamped 03-29.
  #[test]
  fn sum_months_fold_before_apply() {
    let src = format!(
      "{HEADER} :e :b \"2024-01-31\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"P1M\"^^xsd:yearMonthDuration \"P1M\"^^xsd:yearMonthDuration ) math:sum ?r. }}
       => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), date_lit("2024-03-31")));
  }

  #[test]
  fn difference_datetime_minus_general_duration() {
    let src = format!(
      "{HEADER} :e :b \"2020-03-02T12:00:00Z\"^^xsd:dateTime .
       {{ :e :b ?b. ( ?b \"P1DT2H\"^^xsd:duration ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), datetime_lit("2020-03-01T10:00:00Z")));
  }

  #[test]
  fn difference_date_minus_months() {
    let src = format!(
      "{HEADER} :e :b \"2024-03-31\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"P1M\"^^xsd:yearMonthDuration ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), date_lit("2024-02-29")));
  }

  #[test]
  fn sum_year_month_durations() {
    let src = format!(
      "{HEADER} :e :a \"P1Y\"^^xsd:yearMonthDuration . :e :b \"P2M\"^^xsd:yearMonthDuration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), ym_lit("P1Y2M")));
  }

  /// Mixed year/month + day/time ⇒ `xsd:duration` (an extension: XPath rejects it).
  #[test]
  fn sum_mixed_durations() {
    let src = format!(
      "{HEADER} :e :a \"P1Y\"^^xsd:yearMonthDuration . :e :b \"PT1H\"^^xsd:dayTimeDuration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), gen_dur_lit("P1YT1H")));
  }

  /// Two `xsd:duration` operands with no month part narrow to dayTimeDuration.
  #[test]
  fn general_durations_narrow() {
    let src = format!(
      "{HEADER} :e :a \"P1D\"^^xsd:duration . :e :b \"PT1H\"^^xsd:duration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), duration_lit("P1DT1H")));
  }

  /// An all-zero result keeps the operands' common type, else `xsd:duration`.
  #[test]
  fn zero_result_follows_operands() {
    let a = format!(
      "{HEADER} :e :a \"P1Y\"^^xsd:yearMonthDuration .
       {{ :e :a ?a. ( ?a ?a ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&a), ex("e"), ex("out"), ym_lit("P0M")));
    let b = format!(
      "{HEADER} :e :a \"P0D\"^^xsd:duration . :e :b \"PT0S\"^^xsd:duration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&b), ex("e"), ex("out"), gen_dur_lit("PT0S")));
  }

  #[test]
  fn negative_general_duration() {
    let src = format!(
      "{HEADER} :e :b \"2020-01-10\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"-P2D\"^^xsd:duration ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&src), ex("e"), ex("out"), date_lit("2020-01-08")));
  }

  /// `xsd:date` ± a duration with a time part stays a date, time truncated
  /// (XPath: the date is read as T00:00:00, the result's time dropped).
  #[test]
  fn date_plus_time_part_stays_date() {
    let a = format!(
      "{HEADER} :e :b \"2024-01-01\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"P1DT23H\"^^xsd:duration ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&a), ex("e"), ex("out"), date_lit("2024-01-02")));
    let b = format!(
      "{HEADER} :e :b \"2024-01-02\"^^xsd:date .
       {{ :e :b ?b. ( ?b \"PT1H\"^^xsd:duration ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(has_triple(&run(&b), ex("e"), ex("out"), date_lit("2024-01-01")));
  }

  /// P1Y and -PT1H (or P1Y − PT1H) have opposite-signed parts: not
  /// representable in XSD, so nothing is derived.
  #[test]
  fn opposite_sign_durations_no_fire() {
    let a = format!(
      "{HEADER} :e :a \"P1Y\"^^xsd:duration . :e :b \"-PT1H\"^^xsd:duration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(!out(&run(&a)));
    let b = format!(
      "{HEADER} :e :a \"P1Y\"^^xsd:duration . :e :b \"PT1H\"^^xsd:duration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(!out(&run(&b)));
  }

  #[test]
  fn duration_minus_instant_no_fire() {
    let src = format!(
      "{HEADER} :e :b \"2020-01-01\"^^xsd:date .
       {{ :e :b ?b. ( \"P1D\"^^xsd:duration ?b ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(!out(&run(&src)));
  }

  #[test]
  fn sum_two_instants_with_duration_no_fire() {
    let src = format!(
      "{HEADER} :e :a \"2020-01-01\"^^xsd:date . :e :b \"2021-01-01\"^^xsd:date .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b \"P1Y\"^^xsd:duration ) math:sum ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(!out(&run(&src)));
  }

  #[test]
  fn product_of_durations_no_fire() {
    let src = format!(
      "{HEADER} :e :a \"P1Y\"^^xsd:yearMonthDuration . :e :b \"P2M\"^^xsd:yearMonthDuration .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:product ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(!out(&run(&src)));
  }

  #[test]
  fn crossing_date_datetime_no_fire() {
    let src = format!(
      "{HEADER} :e :a \"2020-01-02\"^^xsd:date . :e :b \"2020-01-01T00:00:00Z\"^^xsd:dateTime .
       {{ :e :a ?a. :e :b ?b. ( ?a ?b \"P1D\"^^xsd:duration ) math:difference ?r. }} => {{ :e :out ?r. }} ."
    );
    assert!(!out(&run(&src)));
  }
}

// ═════════════════════════════════════════════
// SECTION 11d: `time:currentTime` — one instant per materialization
// ═════════════════════════════════════════════

#[cfg(test)]
mod current_time {
  use std::str::FromStr;

  use oxrdf::{GraphName, Literal, vocab::xsd};
  use oxsdatatypes::DateTime;

  use crate::{
    BackwardChainEngine, BuiltinCall, Condition, Now, PatternTerm, Rule, TriplePattern, Variable,
    load_n3_rules_from_str, model::dataset::InMemoryDataset,
  };

  use super::*;

  const HEADER: &str = r#"
    @prefix : <http://example.org/> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .
    @prefix time: <http://www.w3.org/2000/10/swap/time#> .
    @prefix log: <http://www.w3.org/2000/10/swap/log#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
  "#;

  /// s0 is stamped with the current time (function mode), then each round
  /// passes the stamp on only if `time:currentTime` still equals it (filter
  /// mode): s3 gets stamped iff rounds 1–3 all see the same instant.
  const CHAIN: &str = r#"
    :s0 a :Start . :s0 :next :s1 . :s1 :next :s2 . :s2 :next :s3 .
    { ?x a :Start . ?unused time:currentTime ?t . } => { ?x :stamp ?t . } .
    { ?x :stamp ?t . ?x :next ?y . "" time:currentTime ?t . } => { ?y :stamp ?t . } .
  "#;

  fn reasoner(src: &str, at: Option<&str>) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(&format!("{HEADER}{src}")).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.pin_clock(at.map(|s| DateTime::from_str(s).unwrap()));
    reasoner.materialize().unwrap();
    reasoner
  }

  fn dt(s: &str) -> Literal {
    Literal::new_typed_literal(DateTime::from_str(s).unwrap().to_string(), xsd::DATE_TIME)
  }

  fn stamps<D: Dataset>(r: &ReasoningDataset<D>) -> Vec<Term> {
    r.quads_matching(None, Some(ex("stamp").as_ref()), None, None)
      .map(|q| q.unwrap().object)
      .collect()
  }

  /// Engine-level `BuiltinCall`: a pinned clock lands verbatim in the head.
  #[test]
  fn pinned_clock_in_derived_triple() {
    let var = |n: &str| PatternTerm::Variable(Variable::new(n));
    let rule = Rule::new(
      "stamp",
      vec![
        Condition::Pattern(TriplePattern::new(var("x"), PatternTerm::Concrete(ex("p").into()), var("v"))),
        Condition::Builtin(BuiltinCall {
          predicate: NamedNode::new("http://www.w3.org/2000/10/swap/time#currentTime").unwrap(),
          args: vec![var("x")],
          output: var("t"),
        }),
      ],
      vec![TriplePattern::new(var("x"), PatternTerm::Concrete(ex("at").into()), var("t"))],
    );
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(std::iter::once(
      Triple::new(ex("a"), ex("p"), Literal::from(1i64)).in_graph(GraphName::DefaultGraph),
    ));
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(vec![rule]).unwrap();
    r.pin_clock(Some(DateTime::from_str("2026-10-30T12:34:56Z").unwrap()));
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("a"), ex("at"), dt("2026-10-30T12:34:56Z")));
  }

  /// Unpinned system clock: still one instant across all Rete rounds.
  #[test]
  fn same_instant_in_every_round() {
    let r = reasoner(CHAIN, None);
    let stamps = stamps(&r);
    assert_eq!(stamps.len(), 4, "s0..s3 all stamped: {stamps:?}");
    assert!(stamps.iter().all(|s| s == &stamps[0]), "{stamps:?}");
  }

  /// A quantified (stratum ≥ 1) rule compares the Rete's stamp with its own
  /// `time:currentTime`: equal only if both read the run's instant.
  #[test]
  fn same_instant_in_quantified_stratum() {
    let src = format!(
      "{CHAIN}
       {{ ?x :stamp ?t . ?_scope log:notIncludes {{ ?x a :Stale . }} . ?x time:currentTime ?t . }}
         => {{ ?x a :Fresh . }} ."
    );
    let r = reasoner(&src, None);
    for s in ["s0", "s1", "s2", "s3"] {
      assert!(has_triple(&r, ex(s), rdf("type"), ex("Fresh")), "{s} Fresh");
    }
  }

  /// Backward engine: proving s3's stamp recurses through the chain, each
  /// step re-evaluating `time:currentTime` (an unbound subject must not block it).
  #[test]
  fn same_instant_in_backward_chaining() {
    let (rules, facts) = load_n3_rules_from_str(&format!("{HEADER}{CHAIN}")).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let goal = TriplePattern::new(
      PatternTerm::Concrete(ex("s3").into()),
      PatternTerm::Concrete(ex("stamp").into()),
      PatternTerm::Variable(Variable::new("t")),
    );

    let unpinned = BackwardChainEngine::new(rules.clone(), &dataset);
    assert_eq!(unpinned.prove(&goal).unwrap().len(), 1);

    let pinned = BackwardChainEngine::new(rules, &dataset)
      .with_now(Now::pinned(DateTime::from_str("2026-10-30T00:00:00Z").unwrap()));
    let proved = pinned.prove(&goal).unwrap();
    assert_eq!(proved.len(), 1);
    assert_eq!(proved[0].object, dt("2026-10-30T00:00:00Z").into());
  }

  /// Birthday boundary: `birth + P6575D` (18 years incl. 5 leap days) ≤ now.
  #[test]
  fn condition_flips_with_pinned_clock() {
    let src = r#"
      :p :birth "2000-01-01T00:00:00Z"^^xsd:dateTime .
      { ?p :birth ?b . ( ?b "P6575D"^^xsd:dayTimeDuration ) math:sum ?d .
        ?p time:currentTime ?now . ?d math:notGreaterThan ?now . } => { ?p a :Adult . } .
    "#;
    let adult = |at| has_triple(&reasoner(src, Some(at)), ex("p"), rdf("type"), ex("Adult"));
    assert!(adult("2018-01-01T00:00:00Z"));
    assert!(!adult("2017-12-31T23:59:59Z"));
  }

  /// The age rule with a Dolfin `(18y)` duration: fires on the 18th
  /// anniversary exactly.
  #[test]
  fn adult_at_18_years_with_pinned_clock() {
    let src = r#"
      :p :birth "2000-01-01T00:00:00Z"^^xsd:dateTime .
      { ?p :birth ?b . ( ?b "P18Y"^^xsd:duration ) math:sum ?d .
        ?p time:currentTime ?now . ?d math:notGreaterThan ?now . } => { ?p a :Adult . } .
    "#;
    let adult = |at| has_triple(&reasoner(src, Some(at)), ex("p"), rdf("type"), ex("Adult"));
    assert!(adult("2018-01-01T00:00:00Z"));
    assert!(!adult("2017-12-31T23:59:59Z"));
  }

  /// 2000-02-29 + P18Y clamps to 2018-02-28. NOTE: `dt:years` ages Feb-29
  /// people on Mar 1 instead; the two disagree for one day.
  #[test]
  fn leap_day_birth_with_pinned_clock() {
    let src = r#"
      :p :birth "2000-02-29T00:00:00Z"^^xsd:dateTime .
      { ?p :birth ?b . ( ?b "P18Y"^^xsd:duration ) math:sum ?d .
        ?p time:currentTime ?now . ?d math:notGreaterThan ?now . } => { ?p a :Adult . } .
    "#;
    let adult = |at| has_triple(&reasoner(src, Some(at)), ex("p"), rdf("type"), ex("Adult"));
    assert!(adult("2018-02-28T00:00:00Z"));
    assert!(!adult("2018-02-27T23:59:59Z"));
  }

  /// A date result compares with today's date (`dtime:date`), not with the
  /// dateTime `now` directly.
  #[test]
  fn date_birth_compares_with_today() {
    let src = r#"
      @prefix dtime: <https://dolfin.dev/time#> .
      :p :birth "2000-01-01"^^xsd:date .
      { ?p :birth ?b . ( ?b "P18Y"^^xsd:duration ) math:sum ?d .
        ?p time:currentTime ?now . ?now dtime:date ?today . ?d math:notGreaterThan ?today . }
      => { ?p a :Adult . } .
    "#;
    let adult = |at| has_triple(&reasoner(src, Some(at)), ex("p"), rdf("type"), ex("Adult"));
    assert!(adult("2018-01-01T00:00:00Z"));
    assert!(!adult("2017-12-31T23:59:59Z"));
  }

  /// Backward chaining shares `compute_builtin_value` and agrees with forward.
  #[test]
  fn duration_sum_in_backward_chaining() {
    let src = format!(
      "{HEADER}
       :p :birth \"2000-01-01T00:00:00Z\"^^xsd:dateTime .
       {{ ?p :birth ?b . ( ?b \"P18Y\"^^xsd:duration ) math:sum ?d .
         ?p time:currentTime ?now . ?d math:notGreaterThan ?now . }} => {{ ?p a :Adult . }} ."
    );
    let (rules, facts) = load_n3_rules_from_str(&src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let goal = TriplePattern::new(
      PatternTerm::Concrete(ex("p").into()),
      PatternTerm::Concrete(rdf("type").into()),
      PatternTerm::Concrete(ex("Adult").into()),
    );
    let at = |s: &str| {
      BackwardChainEngine::new(rules.clone(), &dataset).with_now(Now::pinned(DateTime::from_str(s).unwrap()))
    };
    assert_eq!(at("2018-01-01T00:00:00Z").prove(&goal).unwrap().len(), 1);
    assert_eq!(at("2017-12-31T23:59:59Z").prove(&goal).unwrap().len(), 0);
  }

  /// A second `materialize` under a new pin takes the new instant and keeps no
  /// function-mode token from the first run.
  #[test]
  fn rematerialize_takes_new_instant() {
    let mut r = reasoner(CHAIN, Some("2026-01-01T00:00:00Z"));
    assert_eq!(stamps(&r), vec![Term::from(dt("2026-01-01T00:00:00Z")); 4]);
    r.pin_clock(Some(DateTime::from_str("2027-01-01T00:00:00Z").unwrap()));
    r.materialize().unwrap();
    assert_eq!(stamps(&r), vec![Term::from(dt("2027-01-01T00:00:00Z")); 4]);
  }
}

// ═════════════════════════════════════════════
// SECTION 12: SPARQL Query Integration
// ═════════════════════════════════════════════

#[cfg(test)]
mod sparql_integration {

  use oxrdf::{
    GraphName,
    vocab::{rdf, rdfs},
  };

  use crate::{
    model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset},
    rdfs_rules,
  };

  use super::*;

  #[test]
  fn test_sparql_over_inferred_data() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs::SUB_CLASS_OF, ex("Mammal")),
        Triple::new(ex("fido"), rdf::TYPE, ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.materialize().unwrap();

    assert!(has_triple(
      &reasoner,
      ex("Dog"),
      rdfs::SUB_CLASS_OF.into(),
      ex("Mammal")
    ));
    assert!(has_triple(
      &reasoner,
      ex("fido"),
      rdf::TYPE.into(),
      ex("Dog")
    ));
    assert!(has_triple(
      &reasoner,
      ex("fido"),
      rdf::TYPE.into(),
      ex("Mammal")
    ));

    // let count = count_results(
    //   &reasoner,
    //   "SELECT ?x WHERE { ?x a <http://example.org/Animal> }",
    // );
    // assert_eq!(count, 2, "Should find 2 animals via SPARQL");
  }
  /*
  #[test]
  fn test_sparql_ask_over_inferences() {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(vec![
      Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
      Triple::new(ex("fido"), rdf("type"), ex("Dog"))
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );

    let result = count_results(
      &engine,
      "ASK { <http://example.org/fido> a <http://example.org/Animal> }",
    );
    assert_eq!(result, 1, "ASK should return true for inferred triple");
  }
  */
}

// ═════════════════════════════════════════════
// SECTION: prepare_indices() decoupled from materialize
// ═════════════════════════════════════════════
//
// `prepare_indices()` builds the SubsumptionIndex / SameAsIndex *without*
// populating the `entailed` set. It is the prerequisite for routing the
// backward-chaining oracle through the query-layer indices:
// the indices must be available to answer index-driven goals even when no
// forward materialization has been run.
//
// Contract under test (NOT full materialize-parity — that is P4b's job):
//   - indices hold the transitive closures (class / property / sameAs),
//   - `entailed_count() == 0` and `!is_materialized()` afterwards,
//   - index-driven queries (subClassOf transitivity, type-expansion where the
//     base type fact exists) succeed,
//   - entailed-only facts (e.g. rdfs2-domain derived `rdf:type`) are *not*
//     queryable — they live in `entailed`, which prepare_indices skips.
#[cfg(test)]
mod prepare_indices_p4a {
  use oxrdf::{GraphName, Term};

  use crate::{model::dataset::InMemoryDataset, owl_simple_rules, rdfs_rules};

  use super::*;

  fn dog_mammal_animal() -> ReasoningDataset<InMemoryDataset> {
    // Dog ⊑ Mammal ⊑ Animal, and fido a Dog (the type fact lives in `base`).
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("Dog"), rdfs_ns("subClassOf"), ex("Mammal")),
        Triple::new(ex("Mammal"), rdfs_ns("subClassOf"), ex("Animal")),
        Triple::new(ex("fido"), rdf("type"), ex("Dog")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner
  }

  #[test]
  fn test_prepare_indices_builds_class_closure() {
    let mut reasoner = dog_mammal_animal();
    reasoner.prepare_indices().unwrap();

    // descendants(Animal) = its subclasses (transitive) = {Dog, Mammal}.
    let subclasses = reasoner
      .class_index()
      .descendants(&Term::from(ex("Animal")))
      .expect("Animal should be a node in the class index");
    assert!(
      subclasses.contains(&Term::from(ex("Dog"))),
      "Dog ⊑ Animal must be in the transitive class closure"
    );
    assert!(
      subclasses.contains(&Term::from(ex("Mammal"))),
      "Mammal ⊑ Animal must be in the transitive class closure"
    );
  }

  #[test]
  fn test_prepare_indices_does_not_populate_entailed() {
    let mut reasoner = dog_mammal_animal();
    reasoner.prepare_indices().unwrap();

    assert_eq!(
      reasoner.entailed_count(),
      0,
      "prepare_indices must NOT populate the entailed set"
    );
    assert!(
      !reasoner.is_materialized(),
      "prepare_indices is not a materialization — is_materialized() stays false"
    );
  }

  #[test]
  fn test_prepare_indices_type_expansion_query() {
    // `fido a Dog` is a base fact; Dog ⊑ Mammal ⊑ Animal. The query-layer
    // type-expansion (Source 3) resolves `fido a Animal` against the index +
    // the base witness, with no entailed set.
    let mut reasoner = dog_mammal_animal();
    reasoner.prepare_indices().unwrap();

    assert!(
      has_triple(&reasoner, ex("fido"), rdf("type"), ex("Animal")),
      "fido a Animal must resolve via the index + base witness after prepare_indices"
    );
  }

  #[test]
  fn test_prepare_indices_subclassof_transitive_query() {
    let mut reasoner = dog_mammal_animal();
    reasoner.prepare_indices().unwrap();

    assert!(
      has_triple(&reasoner, ex("Dog"), rdfs_ns("subClassOf"), ex("Animal")),
      "Dog ⊑ Animal (transitive) must resolve via the index after prepare_indices"
    );
  }

  #[test]
  fn test_prepare_indices_same_as_equivalence() {
    // alice sameAs bob sameAs carol → one equivalence class of size 3.
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("alice"), owl("sameAs"), ex("bob")),
        Triple::new(ex("bob"), owl("sameAs"), ex("carol")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner.prepare_indices().unwrap();

    let class = reasoner
      .same_as_index()
      .equivalence_class(&Term::from(ex("alice")));
    assert_eq!(
      class.len(),
      3,
      "alice/bob/carol must form one sameAs equivalence class"
    );
    assert_eq!(
      reasoner.entailed_count(),
      0,
      "sameAs closure lives in the index, not in entailed"
    );
  }

  #[test]
  fn test_prepare_indices_skips_domain_derived_type() {
    // rdfs2-domain: `foo domain Person` + `x foo y` ⟹ `x a Person`. That
    // derived type lives ONLY in `entailed`, so the core (Sources 1–7) does not
    // answer it after prepare_indices; the public query path
    // does, through Source 8 (lazy backward chaining).
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      vec![
        Triple::new(ex("foo"), rdfs_ns("domain"), ex("Person")),
        Triple::new(ex("x"), ex("foo"), ex("y")),
      ]
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.prepare_indices().unwrap();

    let derived = Triple::new(ex("x"), rdf("type"), ex("Person")).in_graph(GraphName::DefaultGraph);
    assert_eq!(reasoner.entailed_count(), 0, "prepare_indices fills no entailed set");
    let core = crate::model::reasoning_dataset::BackwardOracle(&reasoner);
    assert!(
      !core.contains(derived.as_ref()).unwrap(),
      "domain-derived type is entailed-only; the core must not surface it"
    );
    assert!(
      has_triple(&reasoner, ex("x"), rdf("type"), ex("Person")),
      "Source 8 derives it on demand"
    );

    // Sanity: a full materialize DOES surface it — confirms the fact is real
    // and the difference is purely the entailed-set decoupling.
    reasoner.materialize().unwrap();
    assert!(
      has_triple(&reasoner, ex("x"), rdf("type"), ex("Person")),
      "materialize() surfaces the domain-derived type"
    );
  }
}

// ═════════════════════════════════════════════
// SECTION: backward engine construction + rule source
// ═════════════════════════════════════════════
//
// D3 decides two things and exposes two `pub(crate)` helpers on
// `ReasoningDataset`:
//
//   - `backward_rules()` — rule *provenance*: the rules loaded on this dataset
//     (`self.rules()`), NOT a hardcoded `rdfs_rules()+owl_simple_rules()`
//     preset. This is what makes the parity gate hold by construction:
//     backward and forward reason over the *same* rule set.
//   - `backward_engine(oracle)` — engine *lifecycle*: a fresh
//     `BackwardChainEngine` built per call over a caller-supplied oracle and the
//     loaded rules. Generic over the oracle so it stays independent of the
//     `BackwardOracle` view; `quads_matching` passes the recursion-safe oracle here.
//
// These tests verify the *decisions*, not the wiring into `quads_matching`
// (tested below). The discriminating test loads a rule distinct from every
// preset, so it fails if `backward_rules()` ever returns a fixed preset.
#[cfg(test)]
mod d3_backward_engine {
  use oxrdf::{GraphName, Triple};

  use crate::model::dataset::InMemoryDataset;
  use crate::{PatternTerm, Rule, TriplePattern, Variable, owl_simple_rules, rdfs_rules};

  use super::*;

  fn var(name: &str) -> PatternTerm {
    PatternTerm::Variable(Variable::new(name))
  }

  fn con(n: NamedNode) -> PatternTerm {
    PatternTerm::Concrete(Term::from(n))
  }

  /// A custom rule that is NOT in any preset: `?x :knows ?y ⇒ ?x :linked ?y`.
  /// Range-restricted (head vars ⊆ body vars), no builtin conjunct.
  fn knows_linked_rule() -> Rule {
    Rule::new(
      "d3-knows-linked",
      vec![TriplePattern::new(var("x"), con(ex("knows")), var("y"))],
      vec![TriplePattern::new(var("x"), con(ex("linked")), var("y"))],
    )
  }

  /// Provenance: with a single custom rule loaded, `backward_rules()` returns
  /// exactly that rule — not a preset. This is the discriminating test: a
  /// hardcoded `rdfs_rules()` would return 2 rules named `rdfs2-*`/`rdfs3-*`,
  /// and `owl_simple_rules()` would return 5 — neither matches `len()==1` with
  /// the custom name.
  #[test]
  fn backward_rules_are_the_loaded_rules_not_a_preset() {
    let mut reasoner = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
    reasoner.add_rule(knows_linked_rule()).unwrap();

    let rules = reasoner.backward_rules();
    assert_eq!(rules.len(), 1, "exactly the one loaded rule, no preset");
    assert_eq!(rules[0].name, "d3-knows-linked");
  }

  /// `backward_rules()` mirrors `self.rules()` one-to-one (same source of
  /// truth), for the real preset set used by the parity gate.
  #[test]
  fn backward_rules_mirror_self_rules() {
    let mut reasoner = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
    reasoner
      .add_rules(rdfs_rules().into_iter().chain(owl_simple_rules()))
      .unwrap();

    let from_backward: Vec<String> = reasoner
      .backward_rules()
      .iter()
      .map(|r| r.name.clone())
      .collect();
    let from_rules: Vec<String> = reasoner.rules().map(|r| r.name.clone()).collect();

    assert_eq!(from_backward, from_rules);
    assert_eq!(reasoner.backward_rules().len(), reasoner.rule_count());
  }

  /// rdfs7 lifts: one synthetic rule per (rule head, strict ancestor); a
  /// variable-head rule lifts every indexed edge.
  #[test]
  fn backward_rules_add_one_lift_per_head_ancestor_pair() {
    let lifts = |n3: &str| {
      let src = format!(
        "@prefix : <http://example.org/> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . {n3}"
      );
      let (rules, facts) = crate::load_n3_rules_from_str(&src).unwrap();
      let mut base = InMemoryDataset::new();
      base.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
      let mut r = ReasoningDataset::new(base).unwrap();
      r.add_rules(rules).unwrap();
      r.prepare_indices().unwrap();
      let all = r.backward_rules();
      assert!(all.iter().filter(|x| !x.synthetic).all(|x| !x.name.starts_with("rdfs7-lift:")));
      let mut got: Vec<String> = all
        .iter()
        .filter(|x| x.synthetic)
        .map(|x| x.name.replace("http://example.org/", ""))
        .collect();
      got.sort();
      (all.iter().filter(|x| !x.synthetic).count(), got)
    };
    let chain = ":p rdfs:subPropertyOf :q . :q rdfs:subPropertyOf :r . ";
    assert_eq!(
      lifts(&format!("{chain} {{ ?x :k ?y }} => {{ ?x :p ?y }} .")),
      (1, vec!["rdfs7-lift:p->q".into(), "rdfs7-lift:p->r".into()])
    );
    assert_eq!(
      lifts(":p rdfs:subPropertyOf :q . :q rdfs:subPropertyOf :p . { ?x :k ?y } => { ?x :p ?y } ."),
      (1, vec!["rdfs7-lift:p->q".into()])
    );
    assert_eq!(
      lifts(&format!("{chain} :s rdfs:subPropertyOf :t . {{ ?x :k ?y }} => {{ ?x :p ?y . ?x :s ?y }} .")),
      (1, vec!["rdfs7-lift:p->q".into(), "rdfs7-lift:p->r".into(), "rdfs7-lift:s->t".into()])
    );
    assert_eq!(
      lifts(&format!("{chain} {{ ?m :via ?pr . ?m :a ?o }} => {{ ?o ?pr ?m }} .")),
      (1, vec!["rdfs7-lift:p->q".into(), "rdfs7-lift:p->r".into(), "rdfs7-lift:q->r".into()])
    );
  }

  /// With no rules loaded, provenance is empty (the oracle-only backward mode).
  #[test]
  fn backward_rules_empty_when_no_rules_loaded() {
    let reasoner = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
    assert!(reasoner.backward_rules().is_empty());
  }

  /// Lifecycle: `backward_engine(oracle)` builds an engine that proves over the
  /// dataset's loaded rules against the supplied oracle. Exercises the whole
  /// D3 surface end-to-end — rules sourced from the dataset, engine constructed
  /// per call, `prove` derives via the rule step.
  ///
  /// The oracle is a standalone `InMemoryDataset` holding the base fact
  /// `:a :knows :b`; the rule `?x :knows ?y ⇒ ?x :linked ?y` must derive
  /// `:a :linked :b` for the goal `? :linked ?`.
  #[test]
  fn backward_engine_proves_over_loaded_rule_and_given_oracle() {
    let mut oracle = InMemoryDataset::new();
    oracle.insert(Triple::new(ex("a"), ex("knows"), ex("b")).in_graph(GraphName::DefaultGraph));

    let mut reasoner = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
    reasoner.add_rule(knows_linked_rule()).unwrap();

    let engine = reasoner.backward_engine(&oracle);
    let goal = TriplePattern::new(var("s"), con(ex("linked")), var("o"));
    let answers = engine.prove(&goal).unwrap();

    assert!(
      answers.contains(&Triple::new(ex("a"), ex("linked"), ex("b"))),
      "backward_engine must prove :a :linked :b via the loaded rule; got {answers:?}"
    );
  }

  /// Two engines built from the same dataset are independent instances (per-call
  /// lifecycle, no shared cached engine): each carries its own memo table, so a
  /// `prove` on one does not leak state into the other.
  #[test]
  fn backward_engine_is_constructed_per_call() {
    let oracle = InMemoryDataset::new();
    let mut reasoner = ReasoningDataset::new(InMemoryDataset::new()).unwrap();
    reasoner.add_rule(knows_linked_rule()).unwrap();

    // Each call yields a usable, independently-built engine over the same rules.
    let goal = TriplePattern::new(var("s"), con(ex("linked")), var("o"));
    let e1 = reasoner.backward_engine(&oracle);
    let e2 = reasoner.backward_engine(&oracle);
    // Empty oracle + the one rule ⇒ no base `:knows` fact ⇒ nothing derivable.
    assert!(e1.prove(&goal).unwrap().is_empty());
    assert!(e2.prove(&goal).unwrap().is_empty());
  }
}

// ═════════════════════════════════════════════
// SECTION: Source 8 wiring in `quads_matching`
// ═════════════════════════════════════════════
//
// This layers lazy backward chaining (Source 8) onto `quads_matching`. The
// acceptance shape: a query over a dataset prepared with
// `prepare_indices()` — NOT materialized — must return the same triple set a
// forward `materialize()` produces, over the same rules. These tests pin that
// parity for an rdfs2-domain derivation and an owl-transitive closure (the two
// derivation flavours the entailed-set decouple drops), and verify the
// `IndicesReady`-only gate: Source 8 stays inert in `Never` and is redundant
// (no double-count) in `Current`.
#[cfg(test)]
mod d4_source8_wiring {
  use std::collections::HashSet;

  use oxrdf::{GraphName, Quad, Triple};

  use crate::model::dataset::InMemoryDataset;
  use crate::{owl_simple_rules, rdfs_rules};

  use super::*;

  /// Every quad the dataset answers for the all-wildcard pattern.
  fn all_quads<Dq: Dataset>(d: &Dq) -> HashSet<Quad> {
    d.quads_matching(None, None, None, None)
      .filter_map(|r| r.ok())
      .collect()
  }

  /// Build a reasoner over `facts` (default graph) with `rules` loaded, not yet
  /// materialized.
  fn reasoner_with(
    facts: Vec<Triple>,
    rules: Vec<crate::Rule>,
  ) -> ReasoningDataset<InMemoryDataset> {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      facts
        .into_iter()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner
  }

  /// rdfs2-domain parity: `prepare_indices` + Source 8 must answer the same full
  /// triple set as a forward `materialize`, including the entailed-only derived
  /// type `:x a :Person`.
  #[test]
  fn source8_parity_rdfs_domain() {
    let facts = vec![
      Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
      Triple::new(ex("x"), ex("hasPet"), ex("rex")),
    ];
    let mut forward = reasoner_with(facts.clone(), rdfs_rules());
    forward.materialize().unwrap();
    let want = all_quads(&forward);
    let derived = Quad::new(ex("x"), rdf("type"), ex("Person"), GraphName::DefaultGraph);
    assert!(want.contains(&derived), "forward derives :x a :Person");

    let mut lazy = reasoner_with(facts, rdfs_rules());
    lazy.prepare_indices().unwrap();
    assert_eq!(all_quads(&lazy), want, "Source 8 must match materialize()");
  }

  /// owl-transitive parity: the recursive closure (3 hops) comes out of
  /// Source 8 exactly as forward chaining produces it.
  #[test]
  fn source8_parity_owl_transitive() {
    let facts = vec![
      Triple::new(ex("ancestor"), rdf("type"), owl("TransitiveProperty")),
      Triple::new(ex("a"), ex("ancestor"), ex("b")),
      Triple::new(ex("b"), ex("ancestor"), ex("c")),
      Triple::new(ex("c"), ex("ancestor"), ex("d")),
    ];
    let mut forward = reasoner_with(facts.clone(), owl_simple_rules());
    forward.materialize().unwrap();
    let want = all_quads(&forward);
    let derived = Quad::new(ex("a"), ex("ancestor"), ex("d"), GraphName::DefaultGraph);
    assert!(want.contains(&derived), "forward closes a ⇝ d");

    let mut lazy = reasoner_with(facts, owl_simple_rules());
    lazy.prepare_indices().unwrap();
    assert_eq!(all_quads(&lazy), want, "Source 8 must match materialize()");
  }

  /// `Never`: nothing prepared, nothing materialized — Source 8 stays inert and
  /// only the base facts answer.
  #[test]
  fn source8_inert_in_never_state() {
    let facts = vec![
      Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
      Triple::new(ex("x"), ex("hasPet"), ex("rex")),
    ];
    let base: HashSet<Quad> = facts
      .iter()
      .cloned()
      .map(|t| t.in_graph(GraphName::DefaultGraph))
      .collect();
    let reasoner = reasoner_with(facts, rdfs_rules());
    assert_eq!(all_quads(&reasoner), base);
    assert!(!has_triple(&reasoner, ex("x"), rdf("type"), ex("Person")));
  }

  /// `Current`: forward already materialized everything, so Source 8 is off and
  /// nothing is answered twice.
  #[test]
  fn source8_gated_off_in_current_state() {
    let facts = vec![
      Triple::new(ex("ancestor"), rdf("type"), owl("TransitiveProperty")),
      Triple::new(ex("a"), ex("ancestor"), ex("b")),
      Triple::new(ex("b"), ex("ancestor"), ex("c")),
    ];
    let mut reasoner = reasoner_with(facts, owl_simple_rules());
    reasoner.materialize().unwrap();
    let listed: Vec<Quad> = reasoner
      .quads_matching(None, None, None, None)
      .filter_map(|r| r.ok())
      .collect();
    let distinct: HashSet<Quad> = listed.iter().cloned().collect();
    assert_eq!(listed.len(), distinct.len(), "no answer is produced twice");
    assert!(distinct.contains(&Quad::new(ex("a"), ex("ancestor"), ex("c"), GraphName::DefaultGraph)));
  }

  /// Source 8 derives into the default graph only: a pattern pinned to a named
  /// graph gets no Source 8 answers, the default graph does.
  #[test]
  fn source8_skips_non_default_graph() {
    let facts = vec![
      Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
      Triple::new(ex("x"), ex("hasPet"), ex("rex")),
    ];
    let mut lazy = reasoner_with(facts, rdfs_rules());
    lazy.prepare_indices().unwrap();
    let ty = rdf("type");
    let person = Term::from(ex("Person"));
    let g = ex("g");
    let named: Vec<Quad> = lazy
      .quads_matching(None, Some(ty.as_ref()), Some(person.as_ref()), Some(g.as_ref().into()))
      .filter_map(|r| r.ok())
      .collect();
    assert!(named.is_empty(), "named graph gets no Source 8 answers: {named:?}");
    let default: Vec<Quad> = lazy
      .quads_matching(
        None,
        Some(ty.as_ref()),
        Some(person.as_ref()),
        Some(GraphName::DefaultGraph.as_ref()),
      )
      .filter_map(|r| r.ok())
      .collect();
    assert_eq!(default.len(), 1, "default graph gets the derived type");
  }
}

// ═════════════════════════════════════════════
// SECTION: preset parity
// ═════════════════════════════════════════════
//
// D7: over the *combined* `rdfs_rules()` + `owl_simple_rules()` presets, a
// dataset prepared with `prepare_indices()` answers exactly what `materialize()`
// does, including derivations that need rules from both presets.
#[cfg(test)]
mod d7_preset_parity {
  use std::collections::HashSet;

  use oxrdf::{GraphName, Quad, Triple};

  use crate::model::dataset::InMemoryDataset;
  use crate::{owl_simple_rules, rdfs_rules};

  use super::*;

  fn all_quads<Dq: Dataset>(d: &Dq) -> HashSet<Quad> {
    d.quads_matching(None, None, None, None)
      .filter_map(|r| r.ok())
      .collect()
  }

  fn reasoner(facts: &[Triple]) -> ReasoningDataset<InMemoryDataset> {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(
      facts
        .iter()
        .cloned()
        .map(|t| t.in_graph(GraphName::DefaultGraph)),
    );
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rdfs_rules()).unwrap();
    reasoner.add_rules(owl_simple_rules()).unwrap();
    reasoner
  }

  /// Forward and lazy answer sets over `facts`; asserts they are equal (with
  /// the symmetric difference on failure) and returns the forward one.
  fn assert_parity(facts: &[Triple]) -> HashSet<Quad> {
    let mut forward = reasoner(facts);
    forward.materialize().unwrap();
    let mut lazy = reasoner(facts);
    lazy.prepare_indices().unwrap();
    let (f, b) = (all_quads(&forward), all_quads(&lazy));
    assert!(
      f == b,
      "parity broken\n  forward-only: {:?}\n  backward-only: {:?}",
      f.difference(&b).collect::<Vec<_>>(),
      b.difference(&f).collect::<Vec<_>>()
    );
    f
  }

  /// Every active rule of both presets fires at least once.
  #[test]
  fn combined_preset_full_parity() {
    let facts = vec![
      Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
      Triple::new(ex("hasPet"), rdfs_ns("range"), ex("Animal")),
      Triple::new(ex("alice"), ex("hasPet"), ex("rex")),
      Triple::new(ex("ancestor"), rdf("type"), owl("TransitiveProperty")),
      Triple::new(ex("a"), ex("ancestor"), ex("b")),
      Triple::new(ex("b"), ex("ancestor"), ex("c")),
      Triple::new(ex("knows"), rdf("type"), owl("SymmetricProperty")),
      Triple::new(ex("alice"), ex("knows"), ex("bob")),
      Triple::new(ex("parentOf"), owl("inverseOf"), ex("childOf")),
      Triple::new(ex("carol"), ex("parentOf"), ex("dave")),
    ];
    let closure = assert_parity(&facts);
    for (s, p, o) in [
      ("alice", rdf("type"), "Person"),
      ("rex", rdf("type"), "Animal"),
      ("a", ex("ancestor"), "c"),
      ("bob", ex("knows"), "alice"),
      ("dave", ex("childOf"), "carol"),
    ] {
      let q = Quad::new(ex(s), p.clone(), ex(o), GraphName::DefaultGraph);
      assert!(closure.contains(&q), "missing {q}");
    }
  }

  /// owl:sameAs and rdfs2-domain interact (the domain-typed individual has an
  /// alias); parity must still hold.
  #[test]
  fn sameas_domain_interaction_parity() {
    let facts = vec![
      Triple::new(ex("hasPet"), rdfs_ns("domain"), ex("Person")),
      Triple::new(ex("alice"), owl("sameAs"), ex("ally")),
      Triple::new(ex("ally"), ex("hasPet"), ex("rex")),
    ];
    let closure = assert_parity(&facts);
    let ty = Quad::new(ex("ally"), rdf("type"), ex("Person"), GraphName::DefaultGraph);
    assert!(closure.contains(&ty), "missing {ty}");
  }
  // ═════════════════════════════════════════════
  // SECTION: unit-aware quantity comparison (dq:)
  // ═════════════════════════════════════════════

  /// `dq:greaterThan` compares physical quantities by SI magnitude across units:
  /// 100 km/h (27.8 m/s) and 20 m/s (72 km/h) both exceed 60 km/h (16.7 m/s);
  /// 5 m/s (18 km/h) does not.
  #[test]
  fn dq_cross_unit_comparison_fires_by_si_magnitude() {
    use crate::model::dataset::InMemoryDataset;
    use crate::rules::n3::loader::load_n3_rules_from_str;
    use oxrdf::GraphName;

    let src = r#"
      @prefix : <http://example.org/> .
      @prefix dq: <https://dolfin.dev/quantity#> .
      :fast_a :speed "100"^^<https://dolfin.dev/unit/km.h-1> .
      :fast_b :speed "20"^^<https://dolfin.dev/unit/m.s-1> .
      :slow   :speed "5"^^<https://dolfin.dev/unit/m.s-1> .
      { ?c :speed ?s. ?s dq:greaterThan "60"^^<https://dolfin.dev/unit/km.h-1>. } => { ?c a :Fast. } .
    "#;
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      has_triple(&reasoner, ex("fast_a"), rdf("type"), ex("Fast")),
      "100 km/h > 60 km/h should fire"
    );
    assert!(
      has_triple(&reasoner, ex("fast_b"), rdf("type"), ex("Fast")),
      "20 m/s > 60 km/h (cross-unit) should fire"
    );
    assert!(
      !has_triple(&reasoner, ex("slow"), rdf("type"), ex("Fast")),
      "5 m/s < 60 km/h should NOT fire"
    );
  }

  /// A dimension mismatch (mass vs velocity) drops the row — the rule never fires.
  #[test]
  fn dq_dimension_mismatch_does_not_fire() {
    use crate::model::dataset::InMemoryDataset;
    use crate::rules::n3::loader::load_n3_rules_from_str;
    use oxrdf::GraphName;

    let src = r#"
      @prefix : <http://example.org/> .
      @prefix dq: <https://dolfin.dev/quantity#> .
      :block :mass "5"^^<https://dolfin.dev/unit/kg> .
      { ?x :mass ?m. ?m dq:greaterThan "60"^^<https://dolfin.dev/unit/km.h-1>. } => { ?x a :Flagged. } .
    "#;
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();

    assert!(
      !has_triple(&reasoner, ex("block"), rdf("type"), ex("Flagged")),
      "mass compared to a velocity must not fire"
    );
  }

  /// Load `body` (facts and rules, with `:`, `dq:`, `math:`, `unit:`, `qudt:`,
  /// `qkdv:` and `xsd:` prefixes), materialize, and return which of `cases`
  /// got `:hit :yes`.
  fn dq_hits(body: &str, cases: &[&str]) -> Vec<bool> {
    use crate::model::dataset::InMemoryDataset;
    use crate::rules::n3::loader::load_n3_rules_from_str;
    use oxrdf::GraphName;

    let src = format!(
      r#"
      @prefix : <http://example.org/> .
      @prefix dq: <https://dolfin.dev/quantity#> .
      @prefix math: <http://www.w3.org/2000/10/swap/math#> .
      @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
      @prefix qudt: <http://qudt.org/schema/qudt/> .
      {body}
    "#
    );
    let (rules, facts) = load_n3_rules_from_str(&src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();
    cases.iter().map(|c| has_triple(&reasoner, ex(c), ex("hit"), ex("yes"))).collect()
  }

  /// QUDT unit IRIs as datatypes (quantity-datatypes-plan.md, Decision 3):
  /// cross-unit by SI magnitude, a dimension mismatch dropped, °C / °F against K.
  /// An unknown QUDT unit fails the filter instead of comparing as a number,
  /// and the legacy `dolfin.dev/unit/` datatypes still compare with QUDT ones.
  #[test]
  fn dq_qudt_unit_datatypes() {
    let body = r#"
      :fast :a "100"^^<http://qudt.org/vocab/unit/KiloM-PER-HR> ; :b "20"^^<http://qudt.org/vocab/unit/M-PER-SEC> .
      :slow :a "50"^^<http://qudt.org/vocab/unit/KiloM-PER-HR> ; :b "20"^^<http://qudt.org/vocab/unit/M-PER-SEC> .
      :mass :a "100"^^<http://qudt.org/vocab/unit/KiloGM> ; :b "20"^^<http://qudt.org/vocab/unit/M-PER-SEC> .
      :hot  :a "30"^^<http://qudt.org/vocab/unit/DEG_C> ; :b "300"^^<http://qudt.org/vocab/unit/K> .
      :cold :a "20"^^<http://qudt.org/vocab/unit/DEG_C> ; :b "300"^^<http://qudt.org/vocab/unit/K> .
      :hotF :a "90"^^<http://qudt.org/vocab/unit/DEG_F> ; :b "300"^^<http://qudt.org/vocab/unit/K> .
      :nope :a "500"^^<http://qudt.org/vocab/unit/NOT_A_UNIT> ; :b "5"^^xsd:integer .
      :legacy :a "100"^^<https://dolfin.dev/unit/km.h-1> ; :b "20"^^<http://qudt.org/vocab/unit/M-PER-SEC> .
      { ?c :a ?x . ?c :b ?y . ?x dq:greaterThan ?y . } => { ?c :hit :yes . } .
      { ?c :a ?x . ?c :b ?y . ?x math:greaterThan ?y . } => { ?c :hit :yes . } .
      :f :c "86"^^<http://qudt.org/vocab/unit/DEG_F> ; :d "30"^^<http://qudt.org/vocab/unit/DEG_C> .
      { :f :c ?x ; :d ?y . ?x dq:equalTo ?y . } => { :fEq :hit :yes . } .
    "#;
    let cases = ["fast", "slow", "mass", "hot", "cold", "hotF", "nope", "legacy", "fEq"];
    assert_eq!(dq_hits(body, &cases), [true, false, false, true, false, true, false, true, true]);
  }

  /// QA (quantity-datatypes-plan step 18): prefixed QUDT local names,
  /// `-` included (`unit:KiloM-PER-HR`), parse as datatypes in the N3 lexer
  /// and compare like the full IRIs.
  #[test]
  fn dq_prefixed_qudt_unit_datatypes() {
    let body = r#"
      @prefix unit: <http://qudt.org/vocab/unit/> .
      :fast :a "100"^^unit:KiloM-PER-HR ; :b "20"^^unit:M-PER-SEC .
      :slow :a "50"^^unit:KiloM-PER-HR ; :b "20"^^unit:M-PER-SEC .
      :kg :a "1"^^unit:KiloGM ; :b "250"^^unit:GM .
      { ?c :a ?x . ?c :b ?y . ?x dq:greaterThan ?y . } => { ?c :hit :yes . } .
    "#;
    assert_eq!(dq_hits(body, &["fast", "slow", "kg"]), [true, false, true]);
  }

  /// A unit datatype outside the built-in table (a project-namespace unit,
  /// Decision 3) resolves through its own `qudt:` triples in the data,
  /// including `qudt:conversionOffset`. Without the triples it compares as nothing.
  #[test]
  fn dq_project_unit_datatype_from_qudt_metadata() {
    let body = r#"
      <http://example.org/unit/furlong> qudt:conversionMultiplier "201.168"^^xsd:double ;
        qudt:hasDimensionVector <http://qudt.org/vocab/dimensionvector/A0E0L1I0M0H0T0D0> .
      <http://example.org/myDegC> qudt:conversionMultiplier 1.0 ; qudt:conversionOffset 273.15 ;
        qudt:hasDimensionVector <http://qudt.org/vocab/dimensionvector/A0E0L0I0M0H1T0D0> .
      <http://example.org/halfDescribed> qudt:conversionMultiplier 2.0 .
      :long  :a "1"^^<http://example.org/unit/furlong> ; :b "200"^^<http://qudt.org/vocab/unit/M> .
      :short :a "0.5"^^<http://example.org/unit/furlong> ; :b "200"^^<http://qudt.org/vocab/unit/M> .
      :wrong :a "1"^^<http://example.org/unit/furlong> ; :b "1"^^<http://qudt.org/vocab/unit/SEC> .
      :warm  :a "20.5"^^<http://example.org/myDegC> ; :b "293"^^<http://qudt.org/vocab/unit/K> .
      :half  :a "200"^^<http://example.org/halfDescribed> ; :b "1"^^<http://qudt.org/vocab/unit/M> .
      { ?c :a ?x . ?c :b ?y . ?x dq:greaterThan ?y . } => { ?c :hit :yes . } .
    "#;
    assert_eq!(dq_hits(body, &["long", "short", "wrong", "warm", "half"]), [true, false, false, true, false]);
  }

  /// `xsd:dayTimeDuration` (and a day/time-only `xsd:duration`) is a T¹
  /// quantity in seconds (Decision 5), on either side; a calendar duration
  /// (`xsd:yearMonthDuration`, or `P1M` as `xsd:duration`) never is, even `P0M`.
  #[test]
  fn dq_day_time_duration_as_time_quantity() {
    let body = r#"
      :eq    :a "PT20M"^^xsd:dayTimeDuration ; :b "20"^^<http://qudt.org/vocab/unit/MIN> ; :op :eq .
      :ne    :a "PT20M"^^xsd:dayTimeDuration ; :b "1201"^^<http://qudt.org/vocab/unit/SEC> ; :op :eq .
      :gt    :a "PT25M"^^xsd:dayTimeDuration ; :b "1200"^^<http://qudt.org/vocab/unit/SEC> ; :op :gt .
      :ngt   :a "PT20M"^^xsd:dayTimeDuration ; :b "1500"^^<http://qudt.org/vocab/unit/SEC> ; :op :gt .
      :rev   :a "20"^^<http://qudt.org/vocab/unit/MIN> ; :b "PT1H"^^xsd:dayTimeDuration ; :op :lt .
      :dur   :a "P1DT1H"^^xsd:duration ; :b "1"^^<http://qudt.org/vocab/unit/DAY> ; :op :gt .
      :legacy :a "PT20M"^^xsd:dayTimeDuration ; :b "1200"^^<https://dolfin.dev/unit/s> ; :op :eq .
      :mass  :a "PT20M"^^xsd:dayTimeDuration ; :b "1"^^<http://qudt.org/vocab/unit/KiloGM> ; :op :gt .
      :ym    :a "P1M"^^xsd:yearMonthDuration ; :b "1"^^<http://qudt.org/vocab/unit/SEC> ; :op :gt .
      :ym0   :a "P0M"^^xsd:yearMonthDuration ; :b "1"^^<http://qudt.org/vocab/unit/SEC> ; :op :lt .
      :cal   :a "P1M"^^xsd:duration ; :b "1"^^<http://qudt.org/vocab/unit/SEC> ; :op :gt .
      :calRev :a "1"^^<http://qudt.org/vocab/unit/SEC> ; :b "P1Y"^^xsd:yearMonthDuration ; :op :lt .
      :dGt15 :a "P1M"^^xsd:duration ; :b "PT15M"^^xsd:dayTimeDuration ; :op :gt .
      :dGt30 :a "P1M"^^xsd:duration ; :b "PT30M"^^xsd:dayTimeDuration ; :op :gt .
      :dLt15 :a "P1M"^^xsd:duration ; :b "PT15M"^^xsd:dayTimeDuration ; :op :lt .
      :dNe   :a "P1M"^^xsd:duration ; :b "PT15M"^^xsd:dayTimeDuration ; :op :ne .
      :dYm   :a "P1Y"^^xsd:yearMonthDuration ; :b "P6M"^^xsd:yearMonthDuration ; :op :gt .
      :dDt   :a "PT20M"^^xsd:dayTimeDuration ; :b "PT15M"^^xsd:dayTimeDuration ; :op :gt .
      :dDur  :a "P1DT1H"^^xsd:duration ; :b "PT15M"^^xsd:dayTimeDuration ; :op :gt .
      :dEq   :a "PT60M"^^xsd:dayTimeDuration ; :b "PT1H"^^xsd:dayTimeDuration ; :op :eq .
      { ?c :op :eq ; :a ?x ; :b ?y . ?x dq:equalTo ?y . } => { ?c :hit :yes . } .
      { ?c :op :gt ; :a ?x ; :b ?y . ?x dq:greaterThan ?y . } => { ?c :hit :yes . } .
      { ?c :op :lt ; :a ?x ; :b ?y . ?x dq:lessThan ?y . } => { ?c :hit :yes . } .
      { ?c :op :ne ; :a ?x ; :b ?y . ?x dq:notEqualTo ?y . } => { ?c :hit :yes . } .
    "#;
    // `d*`: duration vs duration under `dq:` (a calendar side never compares,
    // unlike the `math:` XSD order, see `time_and_duration_comparisons`).
    let cases = [
      "eq", "ne", "gt", "ngt", "rev", "dur", "legacy", "mass", "ym", "ym0", "cal", "calRev", "dGt15", "dGt30", "dLt15",
      "dNe", "dYm", "dDt", "dDur", "dEq",
    ];
    assert_eq!(
      dq_hits(body, &cases),
      [
        true, false, true, false, true, true, true, false, false, false, false, false, false, false, false, false, false,
        true, true, true
      ]
    );
  }
}

/// `log:equalTo` / `log:notEqualTo` in a rule antecedent: RDF term identity.
#[cfg(test)]
mod log_term_equality {
  use oxrdf::{GraphName, Literal};

  use crate::{load_n3_rules_from_str, model::dataset::InMemoryDataset};

  use super::*;

  fn run(src: &str) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut reasoner = ReasoningDataset::new(dataset).unwrap();
    reasoner.add_rules(rules).unwrap();
    reasoner.materialize().unwrap();
    reasoner
  }

  fn src(builtin: &str) -> String {
    format!(
      r#"
      @prefix : <http://example.org/> .
      @prefix log: <http://www.w3.org/2000/10/swap/log#> .
      @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
      :bob :name "Bob" .
      :alice :name "Alice" .
      :bobEn :name "Bob"@en .
      {{ ?p :name ?n . ?n {builtin} "Bob" . }} => {{ ?p :ok "true"^^xsd:boolean . }} .
      "#
    )
  }

  #[test]
  fn equal_to_fires_only_for_bob() {
    let r = run(&src("log:equalTo"));
    assert!(has_triple(&r, ex("bob"), ex("ok"), Literal::from(true)));
    assert!(!has_triple(&r, ex("alice"), ex("ok"), Literal::from(true)));
    assert!(!has_triple(&r, ex("bobEn"), ex("ok"), Literal::from(true)));
  }

  #[test]
  fn not_equal_to_fires_for_everyone_else() {
    let r = run(&src("log:notEqualTo"));
    assert!(!has_triple(&r, ex("bob"), ex("ok"), Literal::from(true)));
    assert!(has_triple(&r, ex("alice"), ex("ok"), Literal::from(true)));
    assert!(has_triple(&r, ex("bobEn"), ex("ok"), Literal::from(true)));
  }

  /// Variable-vs-variable join, and IRIs on both sides.
  #[test]
  fn variable_join_on_iris() {
    let r = run(
      r#"
      @prefix : <http://example.org/> .
      @prefix log: <http://www.w3.org/2000/10/swap/log#> .
      :a :likes :x . :b :likes :x . :c :likes :y .
      { ?p :likes ?t . ?q :likes ?u . ?t log:equalTo ?u . ?p log:notEqualTo ?q . } => { ?p :sameTaste ?q . } .
      "#,
    );
    assert!(has_triple(&r, ex("a"), ex("sameTaste"), ex("b")));
    assert!(has_triple(&r, ex("b"), ex("sameTaste"), ex("a")));
    assert!(!has_triple(&r, ex("a"), ex("sameTaste"), ex("a")));
    assert!(!has_triple(&r, ex("a"), ex("sameTaste"), ex("c")));
  }
}

// ═════════════════════════════════════════════
// SECTION: Property paths (backward BFS)
// ═════════════════════════════════════════════

#[cfg(test)]
pub(crate) mod property_paths {
  use std::collections::HashSet;
  use std::sync::Arc;
  use std::time::Duration;

  use oxrdf::{GraphName, Quad, Term, Triple};

  use super::{ex, rdf};
  use crate::model::dataset::InMemoryDataset;
  use crate::rules::model::PathCond;
  use crate::rules::path::PropertyPath;
  use crate::{BackwardChainEngine, Condition, PatternTerm, Rule, RuleBuilder, TriplePattern, Variable};

  fn p(local: &str) -> PropertyPath {
    PropertyPath::Iri(ex(local))
  }
  fn plus(x: PropertyPath) -> PropertyPath {
    PropertyPath::OneOrMore(Box::new(x))
  }
  fn star(x: PropertyPath) -> PropertyPath {
    PropertyPath::ZeroOrMore(Box::new(x))
  }
  fn v(name: &str) -> PatternTerm {
    PatternTerm::Variable(Variable::new(name))
  }
  fn c(local: &str) -> PatternTerm {
    PatternTerm::Concrete(ex(local).into())
  }
  fn path(s: PatternTerm, expr: PropertyPath, o: PatternTerm) -> Condition {
    Condition::Path { subject: s, path: Arc::new(PathCond::new(expr)), object: o }
  }

  fn dataset(facts: &[(&str, &str, &str)]) -> InMemoryDataset {
    let mut ds = InMemoryDataset::new();
    for (s, p, o) in facts {
      ds.insert(Quad::new(ex(s), ex(p), ex(o), GraphName::DefaultGraph));
    }
    ds
  }

  fn local(t: &Term) -> String {
    match t {
      Term::NamedNode(n) => n.as_str().trim_start_matches("http://example.org/").to_string(),
      other => other.to_string(),
    }
  }

  /// Solve `conds` and project each solution onto `vars` (local names).
  fn solve(
    ds: &InMemoryDataset,
    rules: Vec<Rule>,
    conds: &[Condition],
    vars: &[&str],
  ) -> HashSet<Vec<String>> {
    let engine = BackwardChainEngine::new(rules, ds);
    engine
      .solve(conds)
      .iter()
      .map(|b| vars.iter().map(|n| local(b.get(&Variable::new(*n)).unwrap())).collect())
      .collect()
  }

  fn rows(rows: &[&[&str]]) -> HashSet<Vec<String>> {
    rows.iter().map(|r| r.iter().map(|s| s.to_string()).collect()).collect()
  }

  /// Run `f` on a thread; fail instead of hanging when it loops.
  pub(crate) fn within_5s<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
      let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(5)).expect("path evaluation did not terminate within 5 s")
  }

  #[test]
  fn plus_on_chain_has_no_zero_length() {
    let ds = dataset(&[("a", "p", "b"), ("b", "p", "c")]);
    let got = solve(&ds, vec![], &[path(v("x"), plus(p("p")), v("y"))], &["x", "y"]);
    assert_eq!(got, rows(&[&["a", "b"], &["b", "c"], &["a", "c"]]));
  }

  #[test]
  fn cycle_terminates() {
    let got = within_5s(|| {
      let ds = dataset(&[("a", "p", "b"), ("b", "p", "a")]);
      solve(&ds, vec![], &[path(v("x"), plus(p("p")), v("y"))], &["x", "y"])
    });
    assert_eq!(got, rows(&[&["a", "b"], &["b", "a"], &["a", "a"], &["b", "b"]]));
  }

  #[test]
  fn self_loop_and_nested_closures_terminate() {
    let (plus_got, nested) = within_5s(|| {
      let ds = dataset(&[("a", "p", "a")]);
      let plus_got = solve(&ds, vec![], &[path(v("x"), plus(p("p")), v("y"))], &["x", "y"]);
      // `(p*)+` and `((p|q)*)*` from a bound start: ε-cycles in the NFA.
      let alt = PropertyPath::Alt(vec![p("p"), p("q")]);
      let nested = solve(
        &ds,
        vec![],
        &[
          path(c("a"), plus(star(p("p"))), v("y")),
          path(c("a"), star(star(alt)), v("z")),
        ],
        &["y", "z"],
      );
      (plus_got, nested)
    });
    assert_eq!(plus_got, rows(&[&["a", "a"]]));
    assert_eq!(nested, rows(&[&["a", "a"]]));
  }

  #[test]
  fn same_variable_ends_keep_only_cycles() {
    let ds = dataset(&[("a", "p", "b"), ("b", "p", "a"), ("c", "p", "d")]);
    let got = solve(&ds, vec![], &[path(v("x"), plus(p("p")), v("x"))], &["x"]);
    assert_eq!(got, rows(&[&["a"], &["b"]]));
  }

  #[test]
  fn star_and_optional_add_zero_length_for_bound_start() {
    let mut ds = dataset(&[("a", "p", "b"), ("b", "p", "c")]);
    for n in ["a", "b"] {
      ds.insert(Quad::new(ex(n), rdf("type"), ex("Person"), GraphName::DefaultGraph));
    }
    let person = Condition::Pattern(TriplePattern::new(
      v("x"),
      PatternTerm::Concrete(rdf("type").into()),
      c("Person"),
    ));
    // The path comes first: scheduling must run the binding pattern before it.
    let got = solve(&ds, vec![], &[path(v("x"), star(p("p")), v("y")), person.clone()], &["x", "y"]);
    assert_eq!(
      got,
      rows(&[&["a", "a"], &["a", "b"], &["a", "c"], &["b", "b"], &["b", "c"]])
    );
    let opt = PropertyPath::ZeroOrOne(Box::new(p("p")));
    let got = solve(&ds, vec![], &[path(v("x"), opt, v("y")), person], &["x", "y"]);
    assert_eq!(got, rows(&[&["a", "a"], &["a", "b"], &["b", "b"], &["b", "c"]]));
  }

  #[test]
  fn alt_seq_inverse_negated() {
    let ds = dataset(&[("a", "p", "b"), ("a", "q", "c"), ("b", "q", "d"), ("a", "r", "e")]);
    let xy = |expr| solve(&ds, vec![], &[path(v("x"), expr, v("y"))], &["x", "y"]);

    assert_eq!(
      xy(PropertyPath::Alt(vec![p("p"), p("q")])),
      rows(&[&["a", "b"], &["a", "c"], &["b", "d"]])
    );
    assert_eq!(xy(PropertyPath::Seq(vec![p("p"), p("q")])), rows(&[&["a", "d"]]));
    assert_eq!(xy(PropertyPath::Inverse(Box::new(p("p")))), rows(&[&["b", "a"]]));
    assert_eq!(
      xy(PropertyPath::NegSet { fwd: vec![ex("p")], inv: vec![] }),
      rows(&[&["a", "c"], &["b", "d"], &["a", "e"]])
    );
    // `!(^p)` walks non-p edges backwards only.
    assert_eq!(
      xy(PropertyPath::NegSet { fwd: vec![], inv: vec![ex("p")] }),
      rows(&[&["c", "a"], &["d", "b"], &["e", "a"]])
    );
  }

  #[test]
  fn object_bound_and_both_bound() {
    let ds = dataset(&[("a", "p", "b"), ("b", "p", "c")]);
    let got = solve(&ds, vec![], &[path(v("x"), plus(p("p")), c("c"))], &["x"]);
    assert_eq!(got, rows(&[&["a"], &["b"]]));
    // `^p` from the object side: the reversed NFA, pairs swapped back.
    let got = solve(&ds, vec![], &[path(v("x"), PropertyPath::Inverse(Box::new(p("p"))), c("a"))], &["x"]);
    assert_eq!(got, rows(&[&["b"]]));

    let engine = BackwardChainEngine::new(vec![], &ds);
    assert_eq!(engine.solve(&[path(c("a"), plus(p("p")), c("c"))]).len(), 1);
    assert!(engine.solve(&[path(c("c"), plus(p("p")), c("a"))]).is_empty());
  }

  #[test]
  fn derived_edges_are_followed() {
    let ds = dataset(&[("a", "p", "b"), ("b", "q", "c")]);
    let q_to_p = RuleBuilder::named("q-to-p")
      .when(TriplePattern::new(v("x"), c("q"), v("y")))
      .then(TriplePattern::new(v("x"), c("p"), v("y")))
      .build()
      .unwrap();
    let anc = RuleBuilder::named("anc")
      .when(path(v("x"), plus(p("p")), v("y")))
      .then(TriplePattern::new(v("x"), c("anc"), v("y")))
      .build()
      .unwrap();
    let engine = BackwardChainEngine::new(vec![q_to_p, anc], &ds);
    let got: HashSet<Triple> =
      engine.prove(&TriplePattern::new(v("s"), c("anc"), v("o"))).unwrap().into_iter().collect();
    let want: HashSet<Triple> = [("a", "b"), ("b", "c"), ("a", "c")]
      .iter()
      .map(|(s, o)| Triple::new(ex(s), ex("anc"), ex(o)))
      .collect();
    assert_eq!(got, want);
  }

  // -- Forward routing (prop-path 5/11) -------------------------------------

  fn triple(s: PatternTerm, pred: &str, o: PatternTerm) -> TriplePattern {
    TriplePattern::new(s, c(pred), o)
  }

  fn path_rule(name: &str, from: &str, to: &str) -> Rule {
    RuleBuilder::named(name)
      .when(path(v("x"), plus(p(from)), v("y")))
      .then(triple(v("x"), to, v("y")))
      .build()
      .unwrap()
  }

  fn reasoner(facts: &[(&str, &str, &str)], rules: Vec<Rule>) -> crate::model::reasoning_dataset::ReasoningDataset<InMemoryDataset> {
    let mut r = crate::model::reasoning_dataset::ReasoningDataset::new(dataset(facts)).unwrap();
    r.add_rules(rules).unwrap();
    r
  }

  /// `(s, o)` local names of every default-graph quad with predicate `pred`.
  fn pairs<D: crate::model::dataset::Dataset>(d: &D, pred: &str) -> HashSet<(String, String)> {
    d.quads_matching(None, None, None, None)
      .filter_map(|q| q.ok())
      .filter(|q| q.predicate == ex(pred))
      .map(|q| (local(&q.subject.into()), local(&q.object)))
      .collect()
  }

  fn closure(edges: &[(&str, &str)]) -> HashSet<(String, String)> {
    edges.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
  }

  #[test]
  fn forward_chain_engine_rejects_path_rule() {
    let mut eng = crate::ForwardChainEngine::new().unwrap();
    let err = eng.add_rule(path_rule("anc", "p", "r")).unwrap_err().to_string();
    assert!(err.contains("load it into a ReasoningDataset"), "{err}");
  }

  /// Same name added to both stores: the later add wins, one copy only.
  #[test]
  fn reasoning_dataset_same_name_rule_replaces_across_stores() {
    let facts = [("a", "p", "b")];
    let rete_r = RuleBuilder::named("R")
      .when(TriplePattern::new(v("x"), c("p"), v("y")))
      .then(TriplePattern::new(v("x"), c("q"), v("y")))
      .build()
      .unwrap();
    let mut r = reasoner(&facts, vec![rete_r.clone()]);
    assert_eq!(r.rule_count(), 1);

    // Rete -> strata: old Rete copy stops firing.
    r.add_rule(path_rule("R", "p", "r")).unwrap();
    assert_eq!(r.rule_count(), 1);
    assert!(r.rule("R").unwrap().needs_strata());
    r.materialize().unwrap();
    assert!(pairs(&r, "q").is_empty(), "old Rete copy must not fire");
    assert!(!pairs(&r, "r").is_empty());

    // strata -> Rete: no strata copy left.
    r.add_rule(rete_r).unwrap();
    assert_eq!(r.rule_count(), 1);
    assert!(!r.rule("R").unwrap().needs_strata());
    r.materialize().unwrap();
    assert!(!pairs(&r, "q").is_empty());
    assert!(pairs(&r, "r").is_empty(), "old strata copy must not fire");
  }

  #[test]
  fn source8_proves_path_head_without_materialize() {
    let facts = [("a", "p", "b"), ("b", "p", "c")];
    let want = closure(&[("a", "b"), ("b", "c"), ("a", "c")]);
    // Direct backward prove, no materialize.
    let r = reasoner(&facts, vec![path_rule("anc", "p", "r")]);
    let oracle = dataset(&facts);
    let got: HashSet<(String, String)> = r
      .backward_engine(&oracle)
      .prove(&TriplePattern::new(v("s"), c("r"), v("o"))).unwrap()
      .iter()
      .map(|t| (local(&t.subject.clone().into()), local(&t.object)))
      .collect();
    assert_eq!(got, want);
    // Source 8 through `quads_matching` after `prepare_indices`.
    let mut lazy = reasoner(&facts, vec![path_rule("anc", "p", "r")]);
    lazy.prepare_indices().unwrap();
    assert!(!lazy.is_materialized());
    assert_eq!(pairs(&lazy, "r"), want);
  }

  // -- Infinite-loop guards (prop-path 6/11) ---------------------------------

  use crate::engine::forward_chain::EngineError;
  use crate::model::reasoning_dataset::ReasoningError;

  /// `?x :count ?n => ?x :count ?n+1` from `:a :count 0`: every round invents
  /// a literal, so no fixpoint exists.
  fn counter() -> (Vec<Rule>, InMemoryDataset) {
    let src = r#"
      @prefix : <http://example.org/> .
      @prefix math: <http://www.w3.org/2000/10/swap/math#> .
      :a :count 0 .
      { ?x :count ?n. ( ?n 1 ) math:sum ?m. } => { ?x :count ?m. } .
    "#;
    let (rules, facts) = crate::load_n3_rules_from_str(src).unwrap();
    let mut ds = InMemoryDataset::new();
    ds.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    (rules, ds)
  }

  #[test]
  fn counter_materialize_hits_rete_cap() {
    let err = within_5s(|| {
      let (rules, ds) = counter();
      let mut r = crate::model::reasoning_dataset::ReasoningDataset::new(ds).unwrap().with_max_rounds(50);
      r.add_rules(rules).unwrap();
      r.materialize().unwrap_err().to_string()
    });
    assert!(err.contains("no fixpoint after 50 rounds"), "{err}");
  }

  #[test]
  fn counter_in_stratum_hits_stratum_cap() {
    let err = within_5s(|| {
      let (mut rules, ds) = counter();
      // A nullable path on the bound `?x` routes the rule to the stratum loop.
      rules[0].conditions.push(path(v("x"), star(p("p")), v("x")));
      let name = rules[0].name.clone();
      let mut r = crate::model::reasoning_dataset::ReasoningDataset::new(ds).unwrap().with_max_rounds(20);
      r.add_rules(rules).unwrap();
      match r.materialize() {
        Err(ReasoningError::NoFixpoint { stratum, rules }) => {
          assert!(stratum >= 1);
          assert_eq!(rules, vec![name]);
          "ok".to_string()
        }
        other => format!("{other:?}"),
      }
    });
    assert_eq!(err, "ok");
  }

  /// Cross product: 200 `:p` facts -> 40_000 heads, cap 1_000.
  fn cross_product() -> (Vec<Rule>, InMemoryDataset) {
    let mut src = String::from("@prefix : <http://example.org/> .\n");
    for i in 0..200 {
      src.push_str(&format!(":s{i} :p :o{i} .\n"));
    }
    src.push_str("{ ?a :p ?b . ?c :p ?d . } => { ?a :q ?d . } .\n");
    let (rules, facts) = crate::load_n3_rules_from_str(&src).unwrap();
    let mut ds = InMemoryDataset::new();
    ds.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    (rules, ds)
  }

  #[test]
  fn cross_product_hits_derived_fact_cap() {
    let err = within_5s(|| {
      let (rules, ds) = cross_product();
      let mut r = crate::model::reasoning_dataset::ReasoningDataset::new(ds).unwrap().with_max_derived(1_000);
      r.add_rules(rules).unwrap();
      r.materialize().unwrap_err().to_string()
    });
    assert!(err.contains("too many derived facts"), "{err}");
  }

  /// Same rule forced into the stratum loop as counter_in_stratum_hits_stratum_cap
  /// does: a nullable path on the bound `?a`.
  #[test]
  fn stratum_cross_product_hits_derived_fact_cap() {
    let err = within_5s(|| {
      let (mut rules, ds) = cross_product();
      rules[0].conditions.push(path(v("a"), star(p("p")), v("a")));
      assert!(rules[0].needs_strata());
      let mut r = crate::model::reasoning_dataset::ReasoningDataset::new(ds).unwrap().with_max_derived(1_000);
      r.add_rules(rules).unwrap();
      r.materialize().unwrap_err().to_string()
    });
    assert!(err.contains("too many derived facts"), "{err}");
  }

  /// Scoped path (`materialize_graph`): same Rete rule, no strata.
  #[test]
  fn scoped_cross_product_hits_derived_fact_cap() {
    let err = within_5s(|| {
      let (rules, ds) = cross_product();
      let mut r = crate::model::reasoning_dataset::ReasoningDataset::new(ds).unwrap().with_max_derived(1_000);
      r.add_rules(rules).unwrap();
      r.materialize_graph(oxrdf::GraphNameRef::DefaultGraph).unwrap_err().to_string()
    });
    assert!(err.contains("too many derived facts"), "{err}");
  }

  #[test]
  fn counter_prove_hits_backward_cap() {
    let ok = within_5s(|| {
      let (rules, ds) = counter();
      let engine = BackwardChainEngine::new(rules, &ds).with_max_rounds(50);
      matches!(
        engine.prove(&TriplePattern::new(c("a"), c("count"), v("n"))),
        Err(EngineError::NoFixpoint { rounds: 50 })
      )
    });
    assert!(ok);
  }

  /// 10k chained rule applications on the test thread's normal stack: the
  /// depth guard slices the chain into rounds of `MAX_RESOLVE_DEPTH` and the
  /// newest-first round order carries the answer back up in the same round.
  #[test]
  fn backward_chain_of_10k_no_stack_overflow() {
    const N: usize = 10_000;
    // Indexed store: a linear scan per lookup would dominate the run.
    let store = oxigraph::store::Store::new().unwrap();
    for i in 0..N {
      store.insert(&Quad::new(ex(&format!("n{i}")), ex("next"), ex(&format!("n{}", i + 1)), GraphName::DefaultGraph)).unwrap();
    }
    store.insert(&Quad::new(ex(&format!("n{N}")), ex("last"), ex("end"), GraphName::DefaultGraph)).unwrap();
    let ds = crate::model::oxigraph_dataset::OxigraphDataset::new(store);
    let rule = RuleBuilder::named("last-step")
      .when(triple(v("x"), "next", v("y")))
      .when(triple(v("y"), "last", v("z")))
      .then(triple(v("x"), "last", v("z")))
      .build()
      .unwrap();
    // ~N/128 slices plus quiescence: far below the default cap.
    let engine = BackwardChainEngine::new(vec![rule], &ds).with_max_rounds(200);
    let got = engine.prove(&TriplePattern::new(c("n0"), c("last"), v("z"))).unwrap();
    assert_eq!(got, vec![Triple::new(ex("n0"), ex("last"), ex("end"))]);
  }
}

// ═════════════════════════════════════════════
// SECTION: owl:inverseOf through the InverseIndex
// ═════════════════════════════════════════════

#[cfg(test)]
mod inverse_of_index {
  use std::collections::HashSet;

  use oxrdf::{GraphName, GraphNameRef, Literal, Quad, vocab::rdfs};

  use crate::model::dataset::InMemoryDataset;
  use crate::{PatternTerm, Rule, TriplePattern, Variable, owl_simple_rules, rdfs_rules};

  use super::*;

  fn quads(facts: &[Triple]) -> Vec<Quad> {
    facts
      .iter()
      .cloned()
      .map(|t| t.in_graph(GraphName::DefaultGraph))
      .collect()
  }

  fn reasoner(base: Vec<Quad>) -> ReasoningDataset<InMemoryDataset> {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(base);
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rdfs_rules()).unwrap();
    r.add_rules(owl_simple_rules()).unwrap();
    r
  }

  /// `(subject, object)` pairs answering `? p ?`, asserting no duplicates.
  fn pairs<D: Dataset>(
    r: &ReasoningDataset<D>,
    p: &NamedNode,
    graph: Option<GraphNameRef<'_>>,
  ) -> HashSet<(String, String)> {
    let got: Vec<Quad> = r
      .quads_matching(None, Some(p.as_ref()), None, graph)
      .map(|q| q.unwrap())
      .collect();
    let set: HashSet<(String, String)> = got
      .iter()
      .map(|q| (q.subject.to_string(), q.object.to_string()))
      .collect();
    assert_eq!(set.len(), got.len(), "duplicates in {got:?}");
    set
  }

  fn flipped(set: &HashSet<(String, String)>) -> HashSet<(String, String)> {
    set.iter().map(|(s, o)| (o.clone(), s.clone())).collect()
  }

  fn decl() -> Triple {
    Triple::new(ex("parentOf"), owl("inverseOf"), ex("childOf"))
  }

  /// Data in both orientations: `?s childOf ?o` and `?o parentOf ?s` agree.
  #[test]
  fn both_orientations_answer_the_same_facts() {
    let mut r = reasoner(quads(&[
      decl(),
      Triple::new(ex("alice"), ex("parentOf"), ex("bob")),
      Triple::new(ex("dave"), ex("childOf"), ex("carol")),
    ]));
    r.materialize().unwrap();
    let child = pairs(&r, &ex("childOf"), None);
    assert_eq!(child.len(), 2, "{child:?}");
    assert_eq!(flipped(&child), pairs(&r, &ex("parentOf"), None));
    assert!(has_triple(&r, ex("bob"), ex("childOf"), ex("alice")));
    assert!(has_triple(&r, ex("carol"), ex("parentOf"), ex("dave")));
    // Stored once, in the reference form (childOf < parentOf).
    assert!(
      r.inferred_triples()
        .iter()
        .all(|q| q.predicate != ex("parentOf")),
      "{:?}",
      r.inferred_triples()
    );
  }

  /// The declaration arrives after the data (incrementally): the entailed
  /// triples are recanonicalized.
  #[test]
  fn declaration_after_data() {
    let mut r = reasoner(quads(&[Triple::new(
      ex("alice"),
      ex("parentOf"),
      ex("bob"),
    )]));
    r.materialize().unwrap();
    assert!(!has_triple(&r, ex("bob"), ex("childOf"), ex("alice")));
    r.add_quad(decl().in_graph(GraphName::DefaultGraph))
      .unwrap();
    assert!(r.is_materialized());
    assert!(has_triple(&r, ex("bob"), ex("childOf"), ex("alice")));
    // Data added after the declaration, in the other orientation.
    r.add_quad(
      Triple::new(ex("dave"), ex("childOf"), ex("carol")).in_graph(GraphName::DefaultGraph),
    )
    .unwrap();
    // `add_quad` facts live in the minted asserted graph: look in any graph.
    let parent = pairs(&r, &ex("parentOf"), None);
    assert!(parent.contains(&(ex("carol").to_string(), ex("dave").to_string())));
    assert_eq!(
      flipped(&pairs(&r, &ex("childOf"), None)),
      pairs(&r, &ex("parentOf"), None)
    );
  }

  /// Wildcard predicate: every form of each fact, no duplicates, also when
  /// only the swapped form has the asked subject.
  #[test]
  fn wildcard_predicate_returns_every_form() {
    let mut r = reasoner(quads(&[
      decl(),
      Triple::new(ex("alice"), ex("parentOf"), ex("bob")),
    ]));
    r.materialize().unwrap();
    let all: Vec<Quad> = r.all_triples();
    let set: HashSet<&Quad> = all.iter().collect();
    assert_eq!(set.len(), all.len(), "duplicates in {all:?}");
    let fwd = Quad::new(
      ex("alice"),
      ex("parentOf"),
      ex("bob"),
      GraphName::DefaultGraph,
    );
    let inv = Quad::new(
      ex("bob"),
      ex("childOf"),
      ex("alice"),
      GraphName::DefaultGraph,
    );
    assert!(set.contains(&fwd) && set.contains(&inv), "{all:?}");

    let bob = NamedOrBlankNode::from(ex("bob"));
    let from_bob: Vec<Quad> = r
      .quads_matching(Some(bob.as_ref()), None, None, None)
      .map(|q| q.unwrap())
      .collect();
    assert!(from_bob.contains(&inv), "{from_bob:?}");
    assert!(!from_bob.contains(&fwd));
  }

  /// A named graph is kept through the rewrite.
  #[test]
  fn named_graph_is_kept() {
    let g = NamedNode::new_unchecked("http://example.org/g");
    let mut r = reasoner(vec![
      decl().in_graph(GraphName::DefaultGraph),
      Triple::new(ex("alice"), ex("parentOf"), ex("bob")).in_graph(g.clone()),
    ]);
    r.materialize().unwrap();
    let in_g = pairs(
      &r,
      &ex("childOf"),
      Some(GraphNameRef::NamedNode(g.as_ref())),
    );
    assert_eq!(
      in_g,
      HashSet::from([(ex("bob").to_string(), ex("alice").to_string())])
    );
    assert!(pairs(&r, &ex("childOf"), Some(GraphNameRef::DefaultGraph)).is_empty());
  }

  /// `A inverseOf B`, `B inverseOf C` ⇒ A ≡ C, and the declarations are
  /// queryable both ways.
  #[test]
  fn chain_makes_same_direction_equivalent() {
    let mut r = reasoner(quads(&[
      Triple::new(ex("A"), owl("inverseOf"), ex("B")),
      Triple::new(ex("B"), owl("inverseOf"), ex("C")),
      Triple::new(ex("x"), ex("C"), ex("y")),
    ]));
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("x"), ex("A"), ex("y")));
    assert!(has_triple(&r, ex("y"), ex("B"), ex("x")));
    assert!(has_triple(&r, ex("A"), owl("sameAs"), ex("C")));
    assert!(has_triple(&r, ex("B"), owl("inverseOf"), ex("A")));
    assert!(has_triple(&r, ex("C"), owl("inverseOf"), ex("B")));
    assert!(!has_triple(&r, ex("A"), owl("inverseOf"), ex("C")));
  }

  /// `p inverseOf p` keeps `x p y ⇒ y p x`, without looping.
  #[test]
  fn self_inverse_is_symmetric() {
    let mut r = reasoner(quads(&[
      Triple::new(ex("knows"), owl("inverseOf"), ex("knows")),
      Triple::new(ex("a"), ex("knows"), ex("b")),
    ]));
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("b"), ex("knows"), ex("a")));
    assert_eq!(pairs(&r, &ex("knows"), None).len(), 2);
  }

  /// Rules written with a non-reference property match rewritten data, and a
  /// head using one is answerable in both orientations; domain/range and
  /// subPropertyOf declared on either member still hold.
  #[test]
  fn rules_and_schema_on_any_member() {
    let v = |n: &str| PatternTerm::Variable(Variable::new(n));
    let c = |n: NamedNode| PatternTerm::Concrete(n.into());
    let mut r = reasoner(quads(&[
      decl(),
      Triple::new(ex("parentOf"), rdfs::DOMAIN, ex("Parent")),
      Triple::new(ex("parentOf"), rdfs::SUB_PROPERTY_OF, ex("ancestorOf")),
      Triple::new(ex("bob"), ex("childOf"), ex("alice")),
      Triple::new(ex("eve"), ex("adopted"), ex("zoe")),
    ]));
    r.add_rule(Rule::new(
      "parent-is-adult",
      vec![TriplePattern::new(v("x"), c(ex("parentOf")), v("y"))],
      vec![TriplePattern::new(v("x"), c(rdf("type")), c(ex("Adult")))],
    ))
    .unwrap();
    r.add_rule(Rule::new(
      "adoption",
      vec![TriplePattern::new(v("x"), c(ex("adopted")), v("y"))],
      vec![TriplePattern::new(v("x"), c(ex("parentOf")), v("y"))],
    ))
    .unwrap();
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("alice"), rdf("type"), ex("Adult")));
    assert!(has_triple(&r, ex("alice"), rdf("type"), ex("Parent")));
    assert!(has_triple(&r, ex("zoe"), ex("childOf"), ex("eve")));
    assert!(has_triple(&r, ex("eve"), ex("parentOf"), ex("zoe")));
    assert!(has_triple(&r, ex("eve"), rdf("type"), ex("Adult")));
    assert!(has_triple(&r, ex("alice"), ex("ancestorOf"), ex("bob")));
  }

  /// A literal object is never swapped (and does not panic).
  #[test]
  fn literal_object_stays_as_written() {
    let lit = Literal::new_simple_literal("x");
    let mut r = reasoner(quads(&[
      decl(),
      Triple::new(ex("alice"), ex("parentOf"), lit.clone()),
    ]));
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("alice"), ex("parentOf"), lit));
    assert!(pairs(&r, &ex("childOf"), None).is_empty());
  }

  /// Forward materialization and lazy (`prepare_indices` + Source 8) give
  /// the same `?s ?p ?o`.
  #[test]
  fn forward_and_lazy_parity() {
    let facts = [
      Triple::new(ex("A"), owl("inverseOf"), ex("B")),
      Triple::new(ex("B"), owl("inverseOf"), ex("C")),
      Triple::new(ex("A"), rdfs::RANGE, ex("Thing")),
      Triple::new(ex("x"), ex("C"), ex("y")),
      Triple::new(ex("u"), ex("B"), ex("v")),
    ];
    let mut forward = reasoner(quads(&facts));
    forward.materialize().unwrap();
    let mut lazy = reasoner(quads(&facts));
    lazy.prepare_indices().unwrap();
    let f: HashSet<Quad> = forward.all_triples().into_iter().collect();
    let b: HashSet<Quad> = lazy.all_triples().into_iter().collect();
    assert_eq!(f, b);
    let thing = Quad::new(ex("y"), rdf("type"), ex("Thing"), GraphName::DefaultGraph);
    let thing_u = Quad::new(ex("u"), rdf("type"), ex("Thing"), GraphName::DefaultGraph);
    assert!(f.contains(&thing) && f.contains(&thing_u), "{f:?}");
  }
}

mod equivalent_property_index {
  use std::collections::HashSet;

  use oxrdf::{GraphName, GraphNameRef, Literal, Quad, vocab::rdfs};

  use crate::model::dataset::InMemoryDataset;
  use crate::{PatternTerm, Rule, TriplePattern, Variable, owl_simple_rules, rdfs_rules};

  use super::*;

  fn quads(facts: &[Triple]) -> Vec<Quad> {
    facts
      .iter()
      .cloned()
      .map(|t| t.in_graph(GraphName::DefaultGraph))
      .collect()
  }

  fn reasoner(base: Vec<Quad>) -> ReasoningDataset<InMemoryDataset> {
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(base);
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rdfs_rules()).unwrap();
    r.add_rules(owl_simple_rules()).unwrap();
    r
  }

  /// `(subject, object)` pairs answering `? p ?`, asserting no duplicates.
  fn pairs<D: Dataset>(
    r: &ReasoningDataset<D>,
    p: &NamedNode,
    graph: Option<GraphNameRef<'_>>,
  ) -> HashSet<(String, String)> {
    let got: Vec<Quad> = r
      .quads_matching(None, Some(p.as_ref()), None, graph)
      .map(|q| q.unwrap())
      .collect();
    let set: HashSet<(String, String)> = got
      .iter()
      .map(|q| (q.subject.to_string(), q.object.to_string()))
      .collect();
    assert_eq!(set.len(), got.len(), "duplicates in {got:?}");
    set
  }

  fn decl() -> Triple {
    Triple::new(ex("q"), owl("equivalentProperty"), ex("p"))
  }

  fn q(s: &str, p: &str, o: &str) -> Quad {
    Quad::new(ex(s), ex(p), ex(o), GraphName::DefaultGraph)
  }

  /// forward = materialize; lazy = prepare_indices (backward path). Both must see the rewrite.
  fn both(facts: &[Triple]) -> [HashSet<Quad>; 2] {
    let mut f = reasoner(quads(facts));
    f.materialize().unwrap();
    let mut l = reasoner(quads(facts));
    l.prepare_indices().unwrap();
    [
      f.all_triples().into_iter().collect(),
      l.all_triples().into_iter().collect(),
    ]
  }

  #[test]
  fn equivalent_property_both_directions() {
    let facts = [
      decl(),
      Triple::new(ex("a"), ex("q"), ex("b")),
      Triple::new(ex("c"), ex("p"), ex("d")),
    ];
    let [f, l] = both(&facts);
    for set in [&f, &l] {
      assert!(set.contains(&q("a", "p", "b")), "{set:?}");
      assert!(set.contains(&q("c", "q", "d")), "{set:?}");
    }
    assert_eq!(f, l);
    let mut r = reasoner(quads(&facts));
    r.materialize().unwrap();
    assert_eq!(pairs(&r, &ex("p"), None), pairs(&r, &ex("q"), None));
  }

  /// Needs the declaration to reach the index through `add_quad`.
  #[test]
  fn equivalent_property_declaration_after_data() {
    let mut r = reasoner(quads(&[Triple::new(ex("a"), ex("q"), ex("b"))]));
    r.materialize().unwrap();
    r.add_quad(decl().in_graph(GraphName::DefaultGraph)).unwrap();
    assert!(r.is_materialized());
    assert!(r.all_triples().contains(&q("a", "p", "b")));
  }

  /// A fact on the non-reference member inserted through `add_quad`.
  #[test]
  fn equivalent_property_fact_after_materialize() {
    let mut r = reasoner(quads(&[decl()]));
    r.materialize().unwrap();
    r.add_quad(q("c", "q", "d")).unwrap();
    // Asserted facts live in their minted graph, renamed to the reference.
    let asserted = r
      .all_triples()
      .into_iter()
      .find(|x| x.predicate == ex("q"))
      .expect("asserted fact")
      .graph_name;
    let renamed = Quad::new(ex("c"), ex("p"), ex("d"), asserted);
    assert!(r.all_triples().contains(&renamed));
  }

  #[test]
  fn equivalent_property_with_inverse() {
    let facts = [
      decl(),
      Triple::new(ex("q"), owl("inverseOf"), ex("r")),
      Triple::new(ex("a"), ex("p"), ex("b")),
    ];
    for set in both(&facts) {
      assert!(set.contains(&q("b", "r", "a")), "{set:?}");
    }
  }

  #[test]
  fn equivalent_property_with_sub_property() {
    // ref is `p` (smallest IRI): edge on the reference member, then on the other.
    for target in ["p", "q"] {
      let facts = [
        decl(),
        Triple::new(ex("s"), rdfs::SUB_PROPERTY_OF, ex(target)),
        Triple::new(ex("x"), ex("s"), ex("y")),
      ];
      for set in both(&facts) {
        assert!(set.contains(&q("x", "q", "y")), "{target}: {set:?}");
        assert!(set.contains(&q("x", "p", "y")), "{target}: {set:?}");
      }
    }
  }

  /// `a q "5"` is renamed to `p`, so a rule written on `p` fires.
  #[test]
  fn equivalent_property_rule_on_literal() {
    let v = |n: &str| PatternTerm::Variable(Variable::new(n));
    let c = |n: NamedNode| PatternTerm::Concrete(n.into());
    let mut r = reasoner(quads(&[
      decl(),
      Triple::new(ex("a"), ex("q"), Literal::new_simple_literal("5")),
    ]));
    r.add_rule(Rule::new(
      "flag",
      vec![TriplePattern::new(v("x"), c(ex("p")), v("v"))],
      vec![TriplePattern::new(v("x"), c(rdf("type")), c(ex("Flagged")))],
    ))
    .unwrap();
    r.materialize().unwrap();
    assert!(has_triple(&r, ex("a"), rdf("type"), ex("Flagged")));
  }
}

/// rdf:type entailed through `rdfs:subClassOf` stays virtual, but rules and
/// unbound-class patterns must see it (a fieldless `zz9 a Dog`
/// never got `Senior` from `?a a Animal => ?a a Senior`).
mod subclass_types_for_rules {
  use oxrdf::{GraphName, NamedOrBlankNodeRef, Quad, Term, vocab::rdf as rdfv};

  use crate::{load_n3_rules_from_str, model::dataset::InMemoryDataset};

  use super::*;

  const SRC: &str = r#"
    @prefix : <http://example.org/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    :Dog rdfs:subClassOf :Animal .
    :Animal rdfs:subClassOf :Thing .
    :zz9 a :Dog .
    { ?a a :Animal } => { ?a a :Senior } .
    { ?a a :Thing } => { ?a a :Old } .
  "#;

  fn reasoner(indices_only: bool) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(SRC).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rules).unwrap();
    if indices_only {
      r.prepare_indices().unwrap();
    } else {
      r.materialize().unwrap();
    }
    r
  }

  fn types_of(r: &ReasoningDataset<InMemoryDataset>, s: &str) -> Vec<Term> {
    let s = ex(s);
    let quads: Vec<Quad> = r
      .quads_matching(Some(NamedOrBlankNodeRef::NamedNode(s.as_ref())), Some(rdfv::TYPE), None, None)
      .map(Result::unwrap)
      .collect();
    let mut types: Vec<Term> = quads.into_iter().map(|q| q.object).collect();
    let n = types.len();
    types.sort_by_key(|t| t.to_string());
    types.dedup();
    assert_eq!(n, types.len(), "duplicate rows: {types:?}");
    types
  }

  fn instances_of(r: &ReasoningDataset<InMemoryDataset>, c: &str) -> Vec<Quad> {
    let c = Term::from(ex(c));
    r.quads_matching(None, Some(rdfv::TYPE), Some(c.as_ref()), None)
      .map(Result::unwrap)
      .collect()
  }

  fn check(r: &ReasoningDataset<InMemoryDataset>) {
    let want: Vec<Term> = ["Animal", "Dog", "Old", "Senior", "Thing"]
      .map(|c| ex(c).into())
      .into();
    assert_eq!(types_of(r, "zz9"), want);
    for c in ["Senior", "Old", "Thing"] {
      assert!(
        instances_of(r, c).iter().any(|q| q.subject == ex("zz9").into()),
        "zz9 not a {c}"
      );
    }
  }

  #[test]
  fn materialize_fires_rules_on_subclass_instances() {
    let r = reasoner(false);
    check(&r);
    // The supertypes stay virtual: only the rule heads are entailed.
    assert!(
      !r.inferred_triples().iter().any(|q| q.object == ex("Animal").into()),
      "{:?}",
      r.inferred_triples()
    );
  }

  #[test]
  fn prepare_indices_proves_rules_on_subclass_instances() {
    check(&reasoner(true));
  }

  #[test]
  fn add_quad_fires_rules_on_subclass_instances() {
    let mut r = reasoner(false);
    r.add_quad(Quad::new(ex("rex"), rdfv::TYPE, ex("Dog"), GraphName::DefaultGraph))
      .unwrap();
    assert!(instances_of(&r, "Senior").iter().any(|q| q.subject == ex("rex").into()));
    assert!(instances_of(&r, "Old").iter().any(|q| q.subject == ex("rex").into()));
    // A new edge retypes the existing instances.
    r.add_quad(Quad::new(ex("Puppy"), rdfs_ns("subClassOf"), ex("Dog"), GraphName::DefaultGraph))
      .unwrap();
    r.add_quad(Quad::new(ex("bob"), rdfv::TYPE, ex("Puppy"), GraphName::DefaultGraph))
      .unwrap();
    assert!(instances_of(&r, "Senior").iter().any(|q| q.subject == ex("bob").into()));
  }
}

// ═════════════════════════════════════════════
// `log:collectAllIn` + `math:sum` / `min` / `max`: fused aggregates
// ═════════════════════════════════════════════

#[cfg(test)]
mod collect_aggregates {
  use oxrdf::{GraphName, Literal, Term, vocab::xsd};

  use super::ex;
  use crate::{
    AggOp, Condition, ForwardChainEngine, load_n3_rules_from_str,
    model::{
      dataset::{Dataset, InMemoryDataset},
      reasoning_dataset::{ReasoningDataset, ReasoningError},
    },
    rules::stratify::StratifyError,
  };

  const HEADER: &str = r#"
    @prefix : <http://example.org/> .
    @prefix log: <http://www.w3.org/2000/10/swap/log#> .
    @prefix list: <http://www.w3.org/2000/10/swap/list#> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .
    @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
    @prefix unit: <http://qudt.org/vocab/unit/> .
  "#;

  /// `?p :<out> ?x` where `?x` is `<reader>` over the amounts of `?p`'s loans.
  fn agg_rule(reader: &str, out: &str) -> String {
    format!(
      "{{ ?p a :Person . ( ?a {{ ?l :borrower ?p . ?l :amount ?a }} ?L ) log:collectAllIn ?_s . \
         ?L {reader} ?x . }} => {{ ?p :{out} ?x }} .\n"
    )
  }

  /// Sum, min and max rules (`:total`, `:least`, `:most`).
  fn all_aggs() -> String {
    [("math:sum", "total"), ("math:min", "least"), ("math:max", "most")]
      .iter()
      .map(|(r, o)| agg_rule(r, o))
      .collect()
  }

  fn reasoner(src: &str) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(&format!("{HEADER}{src}")).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rules).unwrap();
    r
  }

  /// The two evaluation paths: materialize, and lazy (backward) answering.
  fn both(src: &str) -> [ReasoningDataset<InMemoryDataset>; 2] {
    let mut eager = reasoner(src);
    eager.materialize().unwrap();
    let mut lazy = reasoner(src);
    lazy.prepare_indices().unwrap();
    [eager, lazy]
  }

  /// All objects of `:s :p ?o`.
  fn objects(r: &ReasoningDataset<InMemoryDataset>, s: &str, p: &str) -> Vec<Term> {
    let s = ex(s);
    let p = ex(p);
    let mut v: Vec<Term> = r
      .quads_matching(Some(s.as_ref().into()), Some(p.as_ref()), None, None)
      .map(|q| q.unwrap().object)
      .collect();
    v.sort_by_key(|t| t.to_string());
    v.dedup();
    v
  }

  /// Asserts `:s :p` is exactly `expected` (empty = no result) on both paths.
  fn check(src: &str, cases: &[(&str, &str, Option<Term>)]) {
    for (i, r) in both(src).iter().enumerate() {
      let path = ["materialize", "lazy"][i];
      for (s, p, want) in cases {
        let want: Vec<Term> = want.iter().cloned().collect();
        assert_eq!(objects(r, s, p), want, "{path}: :{s} :{p}");
      }
    }
  }

  fn int(n: i64) -> Option<Term> {
    Some(Literal::from(n).into())
  }

  fn dbl(x: f64) -> Option<Term> {
    Some(Literal::from(x).into())
  }

  fn typed(lex: &str, dt: &str) -> Option<Term> {
    Some(Literal::new_typed_literal(lex, oxrdf::NamedNode::new(dt).unwrap()).into())
  }

  fn flt(lex: &str) -> Option<Term> {
    typed(lex, xsd::FLOAT.as_str())
  }

  const KG: &str = "http://qudt.org/vocab/unit/KiloGM";

  #[test]
  fn sum_min_max_integers() {
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :amount 2 . :l2 :borrower :ann ; :amount 5 . \
       :l3 :borrower :ann ; :amount 3 .\n{}",
      all_aggs()
    );
    check(&src, &[("ann", "total", int(10)), ("ann", "least", int(2)), ("ann", "most", int(5))]);
  }

  #[test]
  fn sum_decimals_and_mixed() {
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :amount 1.5 . :l2 :borrower :ann ; :amount 2 .\n\
       :bob a :Person . :l3 :borrower :bob ; :amount 1.5 . :l4 :borrower :bob ; :amount 0.25 .\n{}",
      all_aggs()
    );
    check(
      &src,
      &[
        ("ann", "total", dbl(3.5)),
        ("ann", "least", dbl(1.5)),
        ("ann", "most", dbl(2.0)),
        ("bob", "least", dbl(0.25)),
      ],
    );
  }

  /// xsd:float inputs keep xsd:float (f32 fold, SPARQL lexical form), so the
  /// retox term equals the one SHACL-AF adds; any double promotes to double.
  #[test]
  fn float_inputs_keep_xsd_float() {
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :amount \"10.5\"^^xsd:float .\n\
       :l2 :borrower :ann ; :amount \"4.0\"^^xsd:float . :l3 :borrower :ann ; :amount \"4.0\"^^xsd:float .\n\
       :bob a :Person . :l4 :borrower :bob ; :amount \"2.5\"^^xsd:float . :l5 :borrower :bob ; :amount 2 .\n\
       :cy a :Person . :l6 :borrower :cy ; :amount \"1.5\"^^xsd:float . :l7 :borrower :cy ; :amount \"2.5\"^^xsd:double .\n\
       :dan a :Person . :l8 :borrower :dan ; :amount \"1.5\"^^xsd:float . :l9 :borrower :dan ; :amount 0.25 .\n{}{}",
      all_aggs(),
      agg_rule("math:avg", "mean"),
    );
    check(
      &src,
      &[
        ("ann", "total", flt("18.5")),
        ("ann", "least", flt("4")), // canonical, as SPARQL MIN
        ("ann", "most", flt("10.5")),
        ("ann", "mean", flt("6.1666665")),
        ("bob", "total", flt("4.5")),
        ("bob", "least", flt("2")),
        ("bob", "most", flt("2.5")),
        ("bob", "mean", flt("2.25")),
        ("cy", "total", dbl(4.0)),
        ("cy", "least", dbl(1.5)),
        ("cy", "most", dbl(2.5)),
        ("cy", "mean", dbl(2.0)),
        ("dan", "total", flt("1.75")),
      ],
    );
  }

  #[test]
  fn duplicate_amounts_count_twice() {
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :amount 5 . :l2 :borrower :ann ; :amount 5 .\n{}{}",
      agg_rule("math:sum", "total"),
      agg_rule("list:length", "kinds"),
    );
    check(&src, &[("ann", "total", int(10)), ("ann", "kinds", int(1))]);
  }

  /// Sum takes every row, count stays distinct `?sel`, min / max ignore
  /// duplicates: amounts 100, 100, 50 on three loans.
  #[test]
  fn row_vs_distinct_semantics() {
    let loans = "{ ?p a :Person . ( ?l { ?l :borrower ?p . ?l :amount ?a } ?L ) log:collectAllIn ?_s . \
                 ?L list:length ?x . } => { ?p :loans ?x } .\n";
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :amount 100 . :l2 :borrower :ann ; :amount 100 . \
       :l3 :borrower :ann ; :amount 50 .\n{}{}{loans}",
      all_aggs(),
      agg_rule("list:length", "kinds"),
    );
    check(
      &src,
      &[
        ("ann", "total", int(250)),
        ("ann", "least", int(50)),
        ("ann", "most", int(100)),
        ("ann", "kinds", int(2)),
        ("ann", "loans", int(3)),
      ],
    );
  }

  #[test]
  fn empty_set() {
    let src = format!(":ann a :Person .\n{}", all_aggs());
    check(&src, &[("ann", "total", int(0)), ("ann", "least", None), ("ann", "most", None)]);
  }

  #[test]
  fn non_numeric_fails() {
    let bad = [r#""abc""#, ":thing", r#""5"^^xsd:string"#, r#""NaN"^^xsd:double"#, r#""INF"^^xsd:double"#];
    for v in bad {
      let src = format!(
        ":ann a :Person . :l1 :borrower :ann ; :amount 1 . :l2 :borrower :ann ; :amount {v} .\n\
         :bob a :Person . :l3 :borrower :bob ; :amount 4 .\n{}",
        all_aggs()
      );
      check(
        &src,
        &[
          ("ann", "total", None),
          ("ann", "least", None),
          ("ann", "most", None),
          ("bob", "total", int(4)),
        ],
      );
    }
  }

  #[test]
  fn unit_values() {
    let one = |a: &str, b: &str| {
      format!(":ann a :Person . :l1 :borrower :ann ; :amount {a} . :l2 :borrower :ann ; :amount {b} .\n{}", all_aggs())
    };
    check(
      &one(r#""5"^^unit:KiloGM"#, r#""3"^^unit:KiloGM"#),
      &[("ann", "total", typed("8", KG)), ("ann", "least", typed("3", KG)), ("ann", "most", typed("5", KG))],
    );
    let none = [("ann", "total", None), ("ann", "least", None), ("ann", "most", None)];
    for (a, b) in [
      (r#""5"^^unit:KiloGM"#, r#""3"^^unit:M"#),
      (r#""5"^^unit:KiloGM"#, r#""3"^^unit:GM"#),
      (r#""5"^^unit:KiloGM"#, "3"),
      (r#""5"^^unit:NOT_A_UNIT"#, r#""3"^^unit:NOT_A_UNIT"#),
    ] {
      check(&one(a, b), &none);
    }
    let deg_c = "http://qudt.org/vocab/unit/DEG_C";
    check(
      &one(r#""20"^^unit:DEG_C"#, r#""30"^^unit:DEG_C"#),
      &[("ann", "total", None), ("ann", "least", typed("20", deg_c)), ("ann", "most", typed("30", deg_c))],
    );
  }

  #[test]
  fn out_bound_or_concrete() {
    let loans = ":ann a :Person . :l1 :borrower :ann ; :amount 4 . :l2 :borrower :ann ; :amount 6 .\n\
                 :ann :expected 10 . :bob a :Person . :bob :expected 11 . :l3 :borrower :bob ; :amount 3 .\n\
                 :cy a :Person . :l4 :borrower :cy ; :amount 1.5 . :l5 :borrower :cy ; :amount 2.5 .\n";
    let fixed = |n: &str, out: &str| {
      format!(
        "{{ ?p a :Person . ( ?a {{ ?l :borrower ?p . ?l :amount ?a }} ?L ) log:collectAllIn ?_s . \
           ?L math:sum {n} . }} => {{ ?p :{out} :yes }} .\n"
      )
    };
    let src = format!(
      "{loans}{}{}{}\
       {{ ?p :expected ?t . ( ?a {{ ?l :borrower ?p . ?l :amount ?a }} ?L ) log:collectAllIn ?_s . \
          ?L math:sum ?t . }} => {{ ?p :asExpected :yes }} .\n\
       {{ ?p a :Person . ( ?a {{ ?l :borrower ?p . ?l :amount ?a }} ?L ) log:collectAllIn ?_s . \
          ?L math:sum ?t . ?t math:equalTo 4 . }} => {{ ?p :numFour :yes }} .\n",
      fixed("10", "ten"),
      fixed("11", "eleven"),
      fixed("4", "four"),
    );
    let yes = Some(ex("yes").into());
    check(
      &src,
      &[
        ("ann", "ten", yes.clone()),
        ("ann", "eleven", None),
        ("ann", "asExpected", yes.clone()),
        ("bob", "asExpected", None),
        // 1.5 + 2.5 is "4.0E0"^^xsd:double: lexically not 4, numerically equal.
        ("cy", "four", None),
        ("cy", "numFour", yes),
      ],
    );
  }

  #[test]
  fn aggregate_over_lower_stratum() {
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :principal 7 . :l2 :borrower :ann ; :principal 8 .\n\
       {{ ?l :principal ?x }} => {{ ?l :amount ?x }} .\n{}",
      all_aggs()
    );
    check(&src, &[("ann", "total", int(15)), ("ann", "least", int(7)), ("ann", "most", int(8))]);
  }

  #[test]
  fn aggregate_over_own_head_rejected() {
    let mut r = reasoner(
      ":ann a :Person . :l1 :borrower :ann ; :amount 1 .\n\
       { ?p a :Person . ( ?a { ?l :borrower ?p . ?l :amount ?a } ?L ) log:collectAllIn ?_s . \
         ?L math:sum ?t . } => { ?p :amount ?t } .",
    );
    let err = r.materialize().unwrap_err();
    assert!(matches!(err, ReasoningError::Stratify(StratifyError::NegativeCycle(_))), "{err}");
  }

  /// Ex. 2 of the harmless-cycle series: `subprop` only re-derives the
  /// `?x :link ?y` that `link_counting` already matched.
  const LINK_RULES: &str = "{ ?x :uniq ?y } => { ?x :link ?y } .\n\
    { ?x :link ?y . ( ?z { ?x :link ?z } ?L ) log:collectAllIn ?_s . ?L list:length ?n . ?n math:equalTo 1 } => { ?x :uniq ?y } .\n";

  /// Ex. 1: rdfs2 (countOne → Ca) only re-derives `?c a :Ca`, a premise of the count.
  #[test]
  fn count_echo_cycle_materializes() {
    let src = "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
      :countOne rdfs:domain :Ca .\n\
      :a a :Ca ; :propOne \"x\" . :b a :Ca ; :propOne \"x\" . :c a :Ca ; :propOne \"y\" .\n\
      { ?c a :Ca . ?c :propOne ?b . ( ?o { ?o a :Ca . ?o :propOne ?b } ?L ) log:collectAllIn ?_s . \
        ?L list:length ?n } => { ?c :countOne ?n } .\n";
    let mut eager = reasoner(src);
    eager.add_rules(crate::rdfs_rules()).unwrap();
    eager.materialize().unwrap();
    let mut lazy = reasoner(src);
    lazy.add_rules(crate::rdfs_rules()).unwrap();
    lazy.prepare_indices().unwrap();
    for r in [&eager, &lazy] {
      assert_eq!(objects(r, "a", "countOne"), int(2).into_iter().collect::<Vec<_>>());
      assert_eq!(objects(r, "b", "countOne"), int(2).into_iter().collect::<Vec<_>>());
      assert_eq!(objects(r, "c", "countOne"), int(1).into_iter().collect::<Vec<_>>());
    }
  }

  #[test]
  fn count_echo_subprop_materializes() {
    // `:c` has two links (d, e): no `:c :uniq :e`.
    check(
      &format!(":a :uniq :b . :c :uniq :d . :c :link :e .\n{LINK_RULES}"),
      &[("a", "uniq", Some(ex("b").into())), ("c", "uniq", Some(ex("d").into())), ("a", "link", Some(ex("b").into()))],
    );
  }

  /// `r2` writes `link` reversed, not an echo of link_counting's premise.
  #[test]
  fn unguarded_link_writer_rejected() {
    let mut r = reasoner(&format!(":a :uniq :b .\n{LINK_RULES}{{ ?x :uniq ?y }} => {{ ?y :link ?x }} .\n"));
    let err = r.materialize().unwrap_err();
    assert!(matches!(err, ReasoningError::Stratify(StratifyError::NegativeCycle(_))), "{err}");
  }

  /// The brief's "still refused" variant is sound to accept: the extra
  /// `uniq` writer reads `p`, which no rule writes, so it is on no cycle.
  #[test]
  fn unguarded_uniq_writer_now_accepted() {
    check(
      &format!(":k :p :m .\n{LINK_RULES}{{ ?x :p ?y }} => {{ ?x :uniq ?y }} .\n"),
      &[("k", "uniq", Some(ex("m").into())), ("k", "link", Some(ex("m").into()))],
    );
  }

  #[test]
  fn forward_engine_rejects_sum() {
    let (rules, _) = load_n3_rules_from_str(&format!("{HEADER}{}", agg_rule("math:sum", "total"))).unwrap();
    let err = ForwardChainEngine::with_rules(rules).err().expect("aggregate rule must be rejected");
    assert!(err.to_string().contains("stratified"), "{err}");
  }

  #[test]
  fn loader_errors() {
    let collect = "( ?a { ?l :amount ?a } ?L ) log:collectAllIn ?_s .";
    for (readers, needle) in [
      ("?L list:length ?n . ?L math:sum ?s .", "more than one aggregate"),
      ("?L math:sum ?s . ?L math:max ?m .", "more than one aggregate"),
      ("?L math:avg ?s . ?L list:length ?n .", "more than one aggregate"),
      ("?L math:avg ?s . ?L :q ?c .", "list values"),
      ("?L math:sum ?s . ?L :q ?c .", "list values"),
      ("?L math:sum ?s . ?L math:product ?x .", "list values"),
      ("", "list:length"),
    ] {
      let src = format!("{HEADER}{{ ?p a :Person . {collect} {readers} }} => {{ ?p :ok :yes }} .");
      let err = load_n3_rules_from_str(&src).unwrap_err().to_string();
      assert!(err.contains(needle), "{readers}: {err}");
    }
  }

  #[test]
  fn nary_sum_untouched() {
    let src = format!(
      ":e :a 2 . :e :b 3 . :ann a :Person . :l1 :borrower :ann ; :amount 4 .\n\
       {{ :e :a ?a. :e :b ?b. ( ?a ?b ) math:sum ?t. }} => {{ :e :total ?t. }} .\n\
       {{ ?p a :Person . ( ?a {{ ?l :borrower ?p . ?l :amount ?a }} ?L ) log:collectAllIn ?_s . \
          ?L math:sum ?s . :e :a ?x . ( ?s ?x ) math:sum ?u . }} => {{ ?p :plus ?u }} .\n"
    );
    let (rules, _) = load_n3_rules_from_str(&format!("{HEADER}{src}")).unwrap();
    let aggs = |r: &crate::Rule| r.conditions.iter().filter(|c| matches!(c, Condition::Aggregate { .. })).count();
    assert_eq!(aggs(&rules[0]), 0);
    assert_eq!(aggs(&rules[1]), 1);
    check(&src, &[("e", "total", int(5)), ("ann", "plus", int(6))]);
  }

  /// `math:avg` folds every row like sum (100, 100, 200 ⇒ 133.33…, not the
  /// distinct-value 150) and is always a double, never truncated to 133.
  #[test]
  fn avg_rows_and_datatype() {
    let src = format!(
      ":ann a :Person . :l1 :borrower :ann ; :amount 100 . :l2 :borrower :ann ; :amount 100 . \
       :l3 :borrower :ann ; :amount 200 .\n\
       :bob a :Person . :l4 :borrower :bob ; :amount 4 . :l5 :borrower :bob ; :amount 6 .\n\
       :cy a :Person .\n{}",
      agg_rule("math:avg", "mean")
    );
    check(&src, &[("ann", "mean", dbl(400.0 / 3.0)), ("bob", "mean", dbl(5.0)), ("cy", "mean", None)]);
  }

  #[test]
  fn avg_units() {
    let one = |a: &str, b: &str| {
      format!(
        ":ann a :Person . :l1 :borrower :ann ; :amount {a} . :l2 :borrower :ann ; :amount {b} .\n{}",
        agg_rule("math:avg", "mean")
      )
    };
    let lex = |x: f64| Literal::from(x).value().to_string();
    check(&one(r#""5"^^unit:KiloGM"#, r#""2"^^unit:KiloGM"#), &[("ann", "mean", typed(&lex(3.5), KG))]);
    // Offset units average fine (only a sum of them is meaningless).
    let deg_c = "http://qudt.org/vocab/unit/DEG_C";
    check(&one(r#""20"^^unit:DEG_C"#, r#""30"^^unit:DEG_C"#), &[("ann", "mean", typed(&lex(25.0), deg_c))]);
    for (a, b) in [(r#""5"^^unit:KiloGM"#, r#""3"^^unit:GM"#), (r#""5"^^unit:KiloGM"#, "3")] {
      check(&one(a, b), &[("ann", "mean", None)]);
    }
  }

  /// Partial `(sum, count)` pairs merge pairwise: (100 + 100) ⊕ (200) is
  /// 133.33…, not the mean of means 125. Finalize of an empty pair is `None`.
  #[test]
  fn avg_acc_merge_is_pairwise() {
    use crate::engine::rete::builtin_filter::AggAcc;
    let empty = AggAcc::new(AggOp::Avg).unwrap();
    let a = empty.merge(empty.row(100.0)).merge(empty.row(100.0));
    let b = empty.merge(empty.row(200.0));
    assert_eq!(a.merge(b).finalize(), Some(400.0 / 3.0));
    assert_eq!(empty.finalize(), None);
    assert_eq!(AggAcc::new(AggOp::Count), None);
    let min = AggAcc::new(AggOp::Min).unwrap();
    assert_eq!(min.merge(min.row(3.0)).merge(min).merge(min.row(1.0)).finalize(), Some(1.0));
  }

  #[test]
  fn agg_op_mapping() {
    let math = "http://www.w3.org/2000/10/swap/math#";
    for (iri, op, name) in [
      ("http://www.w3.org/2000/10/swap/list#length".to_string(), AggOp::Count, "list:length"),
      (format!("{math}sum"), AggOp::Sum, "math:sum"),
      (format!("{math}min"), AggOp::Min, "math:min"),
      (format!("{math}max"), AggOp::Max, "math:max"),
      (format!("{math}avg"), AggOp::Avg, "math:avg"),
    ] {
      assert_eq!(AggOp::from_iri(&iri), Some(op));
      assert_eq!(op.n3_name(), name);
    }
    assert_eq!(AggOp::from_iri(&format!("{math}product")), None);
  }
}

/// A builtin listed before the pattern binding its inputs: the Rete compiles
/// the order backward chaining picks, so both paths agree (and nothing panics).
mod builtin_first {
  use oxrdf::{GraphName, Literal, Term};

  use super::ex;
  use crate::{
    EngineError, ForwardChainEngine, load_n3_rules_from_str,
    model::{
      dataset::{Dataset, InMemoryDataset},
      reasoning_dataset::{ReasoningDataset, ReasoningError},
    },
  };

  const HEADER: &str = r#"
    @prefix : <http://example.org/> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .
    @prefix time: <http://www.w3.org/2000/10/swap/time#> .
  "#;

  fn reasoner(src: &str) -> ReasoningDataset<InMemoryDataset> {
    let (rules, facts) = load_n3_rules_from_str(&format!("{HEADER}{src}")).unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rules).unwrap();
    r
  }

  /// The two evaluation paths: materialize, and lazy (backward) answering.
  fn both(src: &str) -> [ReasoningDataset<InMemoryDataset>; 2] {
    let mut eager = reasoner(src);
    eager.materialize().unwrap();
    let mut lazy = reasoner(src);
    lazy.prepare_indices().unwrap();
    [eager, lazy]
  }

  /// All objects of `:s :p ?o`.
  fn objects(r: &ReasoningDataset<InMemoryDataset>, s: &str, p: &str) -> Vec<Term> {
    let (s, p) = (ex(s), ex(p));
    let mut v: Vec<Term> = r
      .quads_matching(Some(s.as_ref().into()), Some(p.as_ref()), None, None)
      .map(|q| q.unwrap().object)
      .collect();
    v.sort_by_key(|t| t.to_string());
    v.dedup();
    v
  }

  #[test]
  fn builtin_before_binding_pattern_forward_matches_backward() {
    let src = ":a :p 7 . :b :p 3 . { ?v math:greaterThan 5 . ?x :p ?v } => { ?x :big :yes } .";
    let [eager, lazy] = both(src); // must not panic in materialize()
    let yes: Vec<Term> = vec![ex("yes").into()];
    for (path, r) in [("materialize", &eager), ("lazy", &lazy)] {
      assert_eq!(objects(r, "a", "big"), yes, "{path}");
      assert!(objects(r, "b", "big").is_empty(), "{path}");
    }
  }

  #[test]
  fn builtin_function_before_binder() {
    let src = ":a :p 7 . { (?v 1) math:sum ?w . ?x :p ?v } => { ?x :next ?w } .";
    let [eager, lazy] = both(src);
    let eight: Vec<Term> = vec![Literal::from(8i64).into()];
    assert_eq!(objects(&eager, "a", "next"), eight);
    assert_eq!(objects(&lazy, "a", "next"), eight);
  }

  #[test]
  fn never_bound_builtin_is_rule_compilation_error() {
    let (rules, _) =
      load_n3_rules_from_str(&format!("{HEADER}{{ ?y math:greaterThan 5 . ?x :p ?v }} => {{ ?x :q ?v }} ."))
        .unwrap();
    match ReasoningDataset::new(InMemoryDataset::new()).unwrap().add_rules(rules.clone()) {
      Err(ReasoningError::Engine(EngineError::RuleCompilation(m))) => assert!(m.contains("?y"), "{m}"),
      other => panic!("{other:?}"),
    }
    assert!(matches!(ForwardChainEngine::with_rules(rules), Err(EngineError::RuleCompilation(_))));
    // Not run backward: prove_conjunction debug_asserts on stuck builtins.
  }

  #[test]
  fn never_bound_builtin_rule_is_skipped_by_lenient_add() {
    let (rules, facts) = load_n3_rules_from_str(&format!(
      "{HEADER}:a :p 1 . {{ ?x :p ?v }} => {{ ?x :q ?v }} . {{ ?y math:greaterThan 5 . ?x :p ?v }} => {{ ?x :r ?v }} ."
    ))
    .unwrap();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut ds = ReasoningDataset::new(dataset).unwrap();
    let skipped = ds.add_rules_lenient(rules);
    assert_eq!(skipped.len(), 1, "{skipped:?}");
    assert!(matches!(&skipped[0].1, EngineError::RuleCompilation(m) if m.contains("?y")), "{skipped:?}");
    assert_eq!(ds.rule_count(), 1);
    ds.materialize().unwrap();
    let one: Vec<Term> = vec![Literal::from(1i64).into()];
    assert_eq!(objects(&ds, "a", "q"), one);
    assert!(objects(&ds, "a", "r").is_empty());
  }

  #[test]
  fn builtin_only_body_is_rule_compilation_error() {
    // No pattern to hang the filter on: a clean error, not a panic. (Backward
    // chaining may still answer such a body; documented asymmetry.)
    for body in [r#"{ 5 math:greaterThan 3 } => { :s :p :o } ."#, r#"{ "" time:currentTime ?t } => { :s :at ?t } ."#] {
      let (rules, _) = load_n3_rules_from_str(&format!("{HEADER}{body}")).unwrap();
      assert!(matches!(ForwardChainEngine::with_rules(rules), Err(EngineError::RuleCompilation(_))), "{body}");
    }
  }
}

// ═════════════════════════════════════════════
// N3 `_:` in rules: body variables, Skolemized head existentials
// ═════════════════════════════════════════════

#[cfg(test)]
mod existential_bnodes {
  use oxrdf::GraphName;

  use super::*;
  use crate::model::dataset::InMemoryDataset;
  use crate::{Rule, Variable, load_n3_rules_from_str};

  const PFX: &str = "@prefix : <http://example.org/> .\n";
  const SPARQL_PFX: &str = "PREFIX : <http://example.org/> ";

  fn run(src: &str) -> (ReasoningDataset<InMemoryDataset>, Vec<Rule>) {
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let kept = rules.clone();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rules).unwrap();
    r.materialize().unwrap();
    (r, kept)
  }

  fn count(r: &ReasoningDataset<InMemoryDataset>, q: &str) -> usize {
    count_results(r, &format!("{SPARQL_PFX}{q}"))
  }

  #[test]
  fn shared_label_same_bnode() {
    let (r, _) = run(&format!(
      "{PFX} :bob a :Person .\n{{ ?p a :Person }} => {{ ?p :addr _:a . _:a :city :Paris }} ."
    ));
    assert_eq!(count(&r, "SELECT ?a WHERE { :bob :addr ?a . ?a :city :Paris }"), 1);
    assert_eq!(count(&r, "SELECT ?a WHERE { :bob :addr ?a . FILTER(isBlank(?a)) }"), 1);
  }

  #[test]
  fn two_persons_two_mothers() {
    let (r, _) = run(&format!(
      "{PFX} :alice a :Person . :bob a :Person .\n{{ ?p a :Person }} => {{ ?p :mother _:m }} ."
    ));
    assert_eq!(count(&r, "SELECT DISTINCT ?m WHERE { ?p :mother ?m }"), 2);
    assert_eq!(count(&r, "SELECT ?m WHERE { :alice :mother ?m }"), 1);
    assert_eq!(count(&r, "SELECT ?m WHERE { :bob :mother ?m }"), 1);
  }

  #[test]
  fn skolem_fixpoint_stable() {
    let (mut r, _) = run(&format!(
      "{PFX} :alice a :Person . :bob a :Person .\n\
       {{ ?p a :Person }} => {{ ?p :mother _:m }} .\n\
       {{ ?p :mother ?m }} => {{ ?m a :Mother }} ."
    ));
    let q = "SELECT * { ?s ?p ?o }";
    let before = count(&r, q);
    assert_eq!(count(&r, "SELECT ?m { ?m a :Mother }"), 2);
    r.materialize().unwrap(); // must terminate
    assert_eq!(count(&r, q), before);
  }

  const PERSON_MOTHER_CYCLE: &str = "{ ?x a :Person } => { ?x :mother _:m . _:m a :Person } .";

  /// Rejected before the chase, with or without data: the rule needs no
  /// schema fact to close its cycle.
  #[test]
  fn jointly_acyclic_mother_rejected_before_chase() {
    for facts in [":alice a :Person .\n", ""] {
      let (rules, facts) = load_n3_rules_from_str(&format!("{PFX}{facts}{PERSON_MOTHER_CYCLE}")).unwrap();
      let mut dataset = InMemoryDataset::new();
      dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
      let mut r = ReasoningDataset::new(dataset).unwrap();
      r.add_rules(rules).unwrap();
      let e = r.materialize().unwrap_err();
      assert!(
        matches!(
          e,
          crate::model::reasoning_dataset::ReasoningError::Stratify(crate::StratifyError::NonTerminatingExistential { .. })
        ),
        "{e:?}"
      );
    }
  }

  #[test]
  fn jointly_acyclic_address_materializes() {
    let (r, _) = run(&format!("{PFX} :bob a :Person .\n{{ ?p a :Person }} => {{ ?p :address _:a . _:a a :Address }} ."));
    assert_eq!(count(&r, "SELECT ?a { :bob :address ?a . ?a a :Address }"), 1);
  }

  /// Same as `two_persons_two_mothers` through the stratified path.
  #[test]
  fn strata_path_skolemizes() {
    let (mut r, _) = run(&format!(
      "{PFX} @prefix log: <http://www.w3.org/2000/10/swap/log#> .\n\
       :alice a :Person . :bob a :Person .\n\
       {{ ?p a :Person . ?_s log:notIncludes {{ ?p :orphan ?z }} }} => {{ ?p :mother _:m }} ."
    ));
    assert_eq!(count(&r, "SELECT DISTINCT ?m WHERE { ?p :mother ?m }"), 2);
    let q = "SELECT * { ?s ?p ?o }";
    let before = count(&r, q);
    r.materialize().unwrap();
    assert_eq!(count(&r, q), before);
  }

  #[test]
  fn body_bnode_is_variable() {
    let (r, rules) = run(&format!(
      "{PFX} :a :knows :b . :b a :Person .\n{{ ?p :knows _:x . _:x a :Person }} => {{ ?p :knowsPerson :yes }} ."
    ));
    assert!(has_triple(&r, ex("a"), ex("knowsPerson"), ex("yes")));
    assert!(rules[0].existentials.is_empty());
  }

  #[test]
  fn no_bnode_rule_unchanged() {
    let (r, rules) = run(&format!("{PFX} :a :p :b .\n{{ ?x :p ?y }} => {{ ?y :q ?x }} ."));
    assert!(rules[0].existentials.is_empty());
    assert!(has_triple(&r, ex("b"), ex("q"), ex("a")));
  }

  #[test]
  fn loader_existentials_head_only() {
    let (rules, _) = load_n3_rules_from_str(&format!(
      "{PFX} {{ ?p a :Person }} => {{ ?p :addr _:a . _:a :city :Paris }} ."
    ))
    .unwrap();
    assert_eq!(rules[0].existentials, vec![Variable::new("bn-a")]);
  }

  #[test]
  fn loader_label_in_body_and_head_not_existential() {
    let (rules, _) = load_n3_rules_from_str(&format!("{PFX} {{ ?p :addr _:a }} => {{ _:a :of ?p }} .")).unwrap();
    assert!(rules[0].existentials.is_empty());
  }

  #[test]
  fn fact_bnode_still_concrete() {
    let (_, facts) = load_n3_rules_from_str(&format!("{PFX} :s :p _:f .")).unwrap();
    assert_eq!(facts.len(), 1);
    assert!(facts[0].object.is_blank_node());
  }

  const MOTHER_RULE: &str = "{ ?p a :Person } => { ?p :mother _:m . _:m a :Woman } .";
  const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

  /// Same as `run` but with `prepare_indices`: queries go through the backward path.
  fn prepared(src: &str) -> (ReasoningDataset<InMemoryDataset>, Vec<Rule>) {
    let (rules, facts) = load_n3_rules_from_str(src).unwrap();
    let kept = rules.clone();
    let mut dataset = InMemoryDataset::new();
    dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
    let mut r = ReasoningDataset::new(dataset).unwrap();
    r.add_rules(rules).unwrap();
    r.prepare_indices().unwrap();
    (r, kept)
  }

  fn src2() -> String {
    format!("{PFX} :alice a :Person . :bob a :Person .\n{MOTHER_RULE}")
  }

  fn triples(
    r: &ReasoningDataset<InMemoryDataset>,
    s: Option<&NamedOrBlankNode>,
    p: Option<&NamedNode>,
    o: Option<&Term>,
  ) -> std::collections::HashSet<Triple> {
    r.quads_matching(s.map(Into::into), p.map(Into::into), o.map(Into::into), None)
      .map(|q| q.unwrap())
      .map(|q| Triple::new(q.subject, q.predicate, q.object))
      .collect()
  }

  /// Alice's forward-materialized mother bnode.
  fn mother_of(fwd: &ReasoningDataset<InMemoryDataset>, who: &str) -> Term {
    let s: NamedOrBlankNode = ex(who).into();
    triples(fwd, Some(&s), Some(&ex("mother")), None).into_iter().next().unwrap().object
  }

  #[test]
  fn backward_skolem_matches_forward() {
    let (fwd, _) = run(&src2());
    let (bwd, _) = prepared(&src2());
    let mother = ex("mother");
    let ty = NamedNode::new(RDF_TYPE).unwrap();
    let woman: Term = ex("Woman").into();
    let b = triples(&bwd, None, Some(&mother), None);
    assert_eq!(triples(&fwd, None, Some(&mother), None), b);
    let objs: std::collections::HashSet<_> = b.iter().map(|t| t.object.clone()).collect();
    assert_eq!(objs.len(), 2);
    assert!(objs.iter().all(Term::is_blank_node));
    assert_eq!(triples(&fwd, None, Some(&ty), Some(&woman)), triples(&bwd, None, Some(&ty), Some(&woman)));
  }

  #[test]
  fn backward_concrete_bnode_goal() {
    let (fwd, _) = run(&src2());
    let (bwd, _) = prepared(&src2());
    let (a_b, b_b) = (mother_of(&fwd, "alice"), mother_of(&fwd, "bob"));
    let alice: NamedOrBlankNode = ex("alice").into();
    let n = |o: Term| triples(&bwd, Some(&alice), Some(&ex("mother")), Some(&o)).len();
    assert_eq!(n(a_b), 1);
    assert_eq!(n(b_b), 0); // bob's bnode: frontier mismatch
    assert_eq!(n(oxrdf::BlankNode::default().into()), 0);
    assert_eq!(n(ex("carol").into()), 0);
    assert_eq!(n(oxrdf::Literal::from(5).into()), 0);
  }

  #[test]
  fn explain_skolem_type() {
    let (fwd, _) = run(&src2());
    let (mut bwd, kept) = prepared(&src2());
    let Term::BlankNode(b) = mother_of(&fwd, "alice") else { panic!("not a bnode") };
    let t = Triple::new(b.clone(), NamedNode::new(RDF_TYPE).unwrap(), ex("Woman"));
    let proof = bwd.explain(&t, |it| it.next()).unwrap().expect("derivable");
    match proof.justification {
      crate::engine::explain::Justification::Rule { name, bindings, .. } => {
        assert_eq!(name, kept[0].name);
        assert!(bindings.iter().any(|(n, v)| n == "bn-m" && *v == Term::from(b.clone())), "{bindings:?}");
        assert!(bindings.iter().any(|(n, v)| n == "p" && *v == Term::from(ex("alice"))), "{bindings:?}");
      }
      j => panic!("{j:?}"),
    }
  }

  /// Existential rule whose body uses a triple-form builtin: the frontier
  /// after `lift_triple_builtins` must equal the Rete's (same Skolem bnode).
  #[test]
  fn backward_skolem_with_builtin_matches_forward() {
    let src = format!(
      "{PFX} @prefix math: <http://www.w3.org/2000/10/swap/math#> .\n\
       :a :n 2 .\n{{ ?x :n ?n . ?n math:greaterThan 1 }} => {{ ?x :m _:y }} ."
    );
    let (fwd, _) = run(&src);
    let (bwd, _) = prepared(&src);
    let m = ex("m");
    let f = triples(&fwd, None, Some(&m), None);
    assert_eq!(f.len(), 1);
    assert_eq!(f, triples(&bwd, None, Some(&m), None));
  }

  /// Multi-head rule without bnodes: the split keeps both heads reachable.
  #[test]
  fn no_bnode_multi_head_backward() {
    let src = format!("{PFX} :a :p :b .\n{{ ?x :p ?y }} => {{ ?y :q ?x . ?x :r ?y }} .");
    let (bwd, _) = prepared(&src);
    assert!(has_triple(&bwd, ex("b"), ex("q"), ex("a")));
    assert!(has_triple(&bwd, ex("a"), ex("r"), ex("b")));
  }
}
