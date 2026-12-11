//! `materialize` time on a big fixture, for the derivation-count cost
//! (stage 2a, `ReasoningDataset::remove_quad`). Run under `/usr/bin/time -v`
//! for peak RSS:
//!
//! ```text
//! cargo build -p retox --release --example measure_materialize
//! RETOX_PROFILE=rdfs /usr/bin/time -v target/release/examples/measure_materialize
//! ```
//!
//! The fixture is the shape of splash-web's `big_ontology()` (`tree_ontology(1500,
//! 400)`: a binary `rdfs:subClassOf` tree C0..C1499, 400 properties
//! `p<j>: C(j*37%n) -> C(j*91%n)`, every 10th transitive, every 7th the
//! inverse of the previous one), rebuilt here because the original needs the
//! whole app and has no instances; plus 20 000 instances typed at seeded
//! random leaves, 40 000 property links and 3 package-style rules.
//! `RETOX_PROFILE`: `rdfs` (default) or `owl` (RDFS + OWL 2 RL);
//! `RETOX_INSTANCES` (default 20 000; links are twice as many): OWL 2 RL on
//! 20 000 instances exceeds 12 GiB with or without counts. `RETOX_REMOVE=0`
//! stops after the adds (materialize-only peak memory).
use std::time::Instant;

use oxrdf::{GraphName, NamedNode, Quad, Triple, vocab::rdf};
use retox::{RuleProfile, model::dataset::InMemoryDataset, model::reasoning_dataset::ReasoningDataset};

const CLASSES: usize = 1500;
const PROPS: usize = 400;
const RULES: &str = "@prefix : <http://e/> .
  { ?x :p3 ?y . ?y a :C800 } => { ?x a :Tagged } .
  { ?x a :Tagged . ?x :p5 ?z } => { ?z :taggedBy ?x } .
  { ?x :taggedBy ?y . ?x a :C900 } => { ?x a :Linked } .";

fn iri(s: String) -> NamedNode {
  NamedNode::new(format!("http://e/{s}")).unwrap()
}

/// Seeded xorshift.
struct Rng(u64);
impl Rng {
  fn below(&mut self, n: usize) -> usize {
    self.0 ^= self.0 << 13;
    self.0 ^= self.0 >> 7;
    self.0 ^= self.0 << 17;
    (self.0 % n as u64) as usize
  }
}

fn big_fixture(instances: usize) -> Vec<Triple> {
  let owl = |l: &str| NamedNode::new(format!("http://www.w3.org/2002/07/owl#{l}")).unwrap();
  let rdfs = |l: &str| NamedNode::new(format!("http://www.w3.org/2000/01/rdf-schema#{l}")).unwrap();
  let class = |i: usize| iri(format!("C{i}"));
  let prop = |j: usize| iri(format!("p{j}"));
  let mut out = Vec::new();
  for i in 1..CLASSES {
    out.push(Triple::new(class(i), rdfs("subClassOf"), class((i - 1) / 2)));
  }
  for j in 0..PROPS {
    out.push(Triple::new(prop(j), rdfs("domain"), class(j * 37 % CLASSES)));
    out.push(Triple::new(prop(j), rdfs("range"), class(j * 91 % CLASSES)));
    if j % 10 == 0 {
      out.push(Triple::new(prop(j), rdf::TYPE, owl("TransitiveProperty")));
    }
    if j % 7 == 0 && j > 0 {
      out.push(Triple::new(prop(j), owl("inverseOf"), prop(j - 1)));
    }
  }
  let mut rng = Rng(0x2545_F491_4F6C_DD1D);
  let leaves = CLASSES / 2;
  for k in 0..instances {
    out.push(Triple::new(iri(format!("i{k}")), rdf::TYPE, class(leaves + rng.below(CLASSES - leaves))));
  }
  for _ in 0..2 * instances {
    let (s, p, o) = (rng.below(instances), rng.below(PROPS), rng.below(instances));
    out.push(Triple::new(iri(format!("i{s}")), prop(p), iri(format!("i{o}"))));
  }
  out
}

fn main() {
  let owl = std::env::var("RETOX_PROFILE").is_ok_and(|p| p == "owl");
  let instances = std::env::var("RETOX_INSTANCES").map_or(20_000, |n| n.parse().unwrap());
  let (rules, _) = retox::load_n3_rules_from_str(RULES).unwrap();
  let mut ds = InMemoryDataset::new();
  ds.insert_many(big_fixture(instances).into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
  let mut r = ReasoningDataset::new(ds).unwrap();
  r.add_builtin_profile(&RuleProfile::all(true, owl)).unwrap();
  r.add_rules(rules).unwrap();

  let start = Instant::now();
  r.materialize().unwrap();
  println!("materialize: {:.3}s, {} entailed", start.elapsed().as_secs_f64(), r.entailed_count());

  // Two asserted facts to retract: a typed instance, then a link.
  let typed = Quad::new(iri("new0".into()), rdf::TYPE, iri("C1000".into()), GraphName::DefaultGraph);
  let link = Quad::new(iri("new0".into()), iri("p3".into()), iri("i1".into()), GraphName::DefaultGraph);
  for fact in [&typed, &link] {
    let start = Instant::now();
    r.add_quad(fact.clone()).unwrap();
    println!("add_quad: {:.3}s", start.elapsed().as_secs_f64());
  }
  if std::env::var("RETOX_REMOVE").is_ok_and(|v| v == "0") {
    return;
  }
  for fact in [link, typed] {
    let start = Instant::now();
    r.remove_quad(fact).unwrap(); // remove_quad
    println!("remove_quad: {:.3}s", start.elapsed().as_secs_f64()); // remove_quad
  }
}
