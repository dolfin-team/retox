#[cfg(feature = "sparql")]
pub(crate) mod cartesian;
pub mod dataset;
#[cfg(feature = "sparql")]
pub mod oxigraph_dataset;
pub mod pattern;
pub mod prefix_map;
pub mod reasoning_dataset;
pub mod vocab;

#[cfg(test)]
mod test {
  use oxrdf::{
    GraphName, NamedNode, Quad,
    vocab::{rdf, rdfs},
  };

  use crate::{
    PatternTerm, Rule, TriplePattern, Variable, custom_reasoner,
    model::dataset::InMemoryDataset,
  };

  fn ex(local: &str) -> NamedNode {
    NamedNode::new(format!("http://example.org/{}", local)).unwrap()
  }

  #[test]
  fn simple_reasoning_test() {
    let mut dataset = InMemoryDataset::new();
    println!("Loading class hierarchy...");
    dataset.insert(Quad::new(
      ex("Dog"),
      rdfs::SUB_CLASS_OF,
      ex("Canin"),
      GraphName::DefaultGraph,
    ));
    dataset.insert(Quad::new(
      ex("Cat"),
      rdfs::SUB_CLASS_OF,
      ex("Felin"),
      GraphName::DefaultGraph,
    ));
    dataset.insert(Quad::new(
      ex("Canin"),
      rdfs::SUB_CLASS_OF,
      ex("Mammal"),
      GraphName::DefaultGraph,
    ));
    dataset.insert(Quad::new(
      ex("Felin"),
      rdfs::SUB_CLASS_OF,
      ex("Mammal"),
      GraphName::DefaultGraph,
    ));
    dataset.insert(Quad::new(
      ex("Felix"),
      rdf::TYPE,
      ex("Cat"),
      GraphName::DefaultGraph,
    ));
    dataset.insert(Quad::new(
      ex("Rex"),
      rdf::TYPE,
      ex("Dog"),
      GraphName::DefaultGraph,
    ));

    let mut rules = Vec::new();
    rules.push(Rule::new(
      "Atomic",
      vec![
        TriplePattern::new(
          PatternTerm::Variable(Variable("x".to_string())),
          crate::PatternTerm::Concrete(oxrdf::Term::NamedNode(rdf::TYPE.into_owned())),
          PatternTerm::Concrete(oxrdf::Term::NamedNode(ex("Dog"))),
        ),
        TriplePattern::new(
          PatternTerm::Variable(Variable("y".to_string())),
          crate::PatternTerm::Concrete(oxrdf::Term::NamedNode(rdf::TYPE.into_owned())),
          PatternTerm::Concrete(oxrdf::Term::NamedNode(ex("Cat"))),
        ),
      ],
      vec![TriplePattern::new(
        crate::PatternTerm::Variable(Variable("x".to_string())),
        PatternTerm::Concrete(oxrdf::Term::NamedNode(ex("hates"))),
        crate::PatternTerm::Variable(Variable("y".to_string())),
      )],
    ));
    let engine = custom_reasoner(dataset, rules).unwrap();
    #[cfg(feature = "sparql")]
    {
      if let Ok(spareval::QueryResults::Solutions(res)) =
        engine.sparql_query("prefix ex: <http://example.org/> SELECT * { ?x ex:hates ?y }")
      {
        assert_eq!(res.count(), 1);
      } else {
        panic!("Did not work");
      }
    }
  }
}
