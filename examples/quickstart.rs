//! Smallest end-to-end use of retox as a library: load N3 rules and facts,
//! materialize, read the inferred triples, explain one, query with SPARQL.
//!
//! ```text
//! cargo run --example quickstart
//! ```
use oxrdf::{GraphName, NamedNode, Triple, vocab::rdf};
use retox::model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset};
use retox::{Origin, PrefixMap, load_n3_rules_from_str, rdfs_rules, render_proof};

const N3: &str = r#"
@prefix :     <http://example.org/zoo#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix math: <http://www.w3.org/2000/10/swap/math#> .

:Dog    rdfs:subClassOf :Mammal .
:Mammal rdfs:subClassOf :Animal .
:rex a :Dog ; :age 4 .

{ ?x a :Mammal . ?x :age ?a . ?a math:greaterThan 2 } => { ?x a :Adult } .
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  // Top-level triples come back as facts, `{ } => { }` blocks as rules.
  let (rules, facts) = load_n3_rules_from_str(N3)?;
  let base = InMemoryDataset::from_quads(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)).collect());

  let mut ds = ReasoningDataset::new(base)?;
  ds.add_rules(rdfs_rules())?;
  ds.add_rules(rules)?;
  ds.materialize()?;

  println!("inferred:");
  for q in ds.inferred_triples() {
    println!("  {q}");
  }

  // Proof tree for one derived triple.
  let zoo = |l: &str| NamedNode::new(format!("http://example.org/zoo#{l}"));
  let goal = Triple::new(zoo("rex")?, rdf::TYPE.into_owned(), zoo("Adult")?);
  let mut prefixes = PrefixMap::new();
  prefixes.add("", "http://example.org/zoo#");
  let proofs = ds.explain(&goal, |it| it.take(1).collect::<Vec<_>>())?;
  for p in &proofs {
    println!("\n{}", render_proof(p, &prefixes, &|_| Origin::File("quickstart".into())));
  }

  // SPARQL sees base and inferred triples alike (rdfs:subClassOf closure included).
  #[cfg(feature = "sparql")]
  if let oxigraph::sparql::QueryResults::Solutions(rows) =
    ds.sparql_query("SELECT ?x WHERE { ?x a <http://example.org/zoo#Animal> }")?
  {
    for row in rows {
      println!("animal: {}", row?.get("x").unwrap());
    }
  }
  Ok(())
}
