//! RDF 1.2 data (`rdf_version "1.2"` reifiers) in a reasoning
//! dataset: triple terms load and stay, rules on the asserted edge fire, the
//! hierarchy closure skips them, and nothing panics on a triple-term object.
//! retox's own N3 reader has no `<<( )>>`: 1.2 data comes in as oxrdf
//! triples (oxigraph's Turtle parser), as the callers (shacl, agrafe) do.

use oxigraph::io::{RdfFormat, RdfParser};
use retox::load_n3_rules_from_str;
use retox::model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset};

const DATA: &str = "@prefix : <http://e/> .\n\
  @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n\
  @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n\
  :a :p :b .\n_:r rdf:reifies <<( :a :p :b )>> ; :q \"x\" .\n\
  :p rdfs:subPropertyOf :r .\n";

#[test]
fn triple_terms_in_data_survive_rules() {
  let mut dataset = InMemoryDataset::new();
  dataset.insert_many(
    RdfParser::from_format(RdfFormat::Turtle)
      .for_slice(DATA.as_bytes())
      .map(|q| q.unwrap()),
  );
  let (rules, _) = load_n3_rules_from_str("@prefix : <http://e/> .\n{ ?s :p ?o } => { ?o :back ?s } .\n").unwrap();
  let mut reasoner = ReasoningDataset::new(dataset).unwrap();
  reasoner.add_rules(rules).unwrap();
  reasoner.materialize().unwrap();
  let all: Vec<String> = reasoner.all_triples().into_iter().map(|q| oxrdf::Triple::from(q).to_string()).collect();
  assert!(all.contains(&"<http://e/b> <http://e/back> <http://e/a>".to_string()), "{all:#?}");
  assert!(all.contains(&"<http://e/a> <http://e/r> <http://e/b>".to_string()), "{all:#?}");
  assert!(all.iter().any(|t| t.contains("<<( <http://e/a> <http://e/p> <http://e/b> )>>")), "{all:#?}");
}
