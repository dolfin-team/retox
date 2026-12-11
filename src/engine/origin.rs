//! Where the `Fact` leaves of an `explain` proof come from: a file loaded from
//! disk, a mapping file, runtime data, a deployment snapshot, or (unknown) the
//! graph itself. File level only.
//!
//! retox knows nothing of Agrafe: callers hand [`label`] a plain
//! `graph -> Origin` closure, usually [`GraphOrigins::origin`] over a map they
//! filled (the CLI with [`load_files_as_graphs`], Agrafe from a deployment's
//! manifest).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use oxrdfio::{RdfFormat, RdfParser};
use oxrdf::{GraphName, NamedNode, Triple};

use crate::engine::explain::{Justification, Proof};
use crate::model::dataset::InMemoryDataset;
use crate::model::prefix_map::PrefixMap;

/// What [`Origin::fallback`] calls the default graph.
pub const DEFAULT_GRAPH_LABEL: &str = "default";
/// Graph IRI prefix of the files [`load_files_as_graphs`] loads (`{prefix}{i}`).
const FILE_GRAPH_PREFIX: &str = "urn:retox:file:";

/// Where a stored fact comes from.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Origin {
  /// A file loaded from disk (retox CLI).
  File(String),
  /// A mapping's source data file (`data/Airport.csv`).
  Mapping(String),
  /// Data written at runtime (Agrafe's data API).
  RuntimeData,
  /// A deployment's hand-written snapshot; which `.dlf` is not known.
  Snapshot,
  /// Unknown: the graph name itself.
  Graph(String),
}

impl Origin {
  /// No knowledge: the graph name itself. Never panics.
  pub fn fallback(g: &GraphName) -> Self {
    match g {
      GraphName::NamedNode(n) => Self::Graph(n.as_str().into()),
      GraphName::BlankNode(b) => Self::Graph(b.to_string()),
      GraphName::DefaultGraph => Self::Graph(DEFAULT_GRAPH_LABEL.into()),
    }
  }
}

impl fmt::Display for Origin {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::File(p) => write!(f, "file {p}"),
      Self::Mapping(p) => write!(f, "mapping of {p}"),
      Self::RuntimeData => f.write_str("runtime data (API)"),
      Self::Snapshot => f.write_str("hand-written (snapshot)"),
      Self::Graph(g) => write!(f, "graph {g}"),
    }
  }
}

/// Graph IRI → origin, by exact IRI (never a prefix match). Anything not in
/// the map (default graph, blank node, unknown IRI) is [`Origin::fallback`].
#[derive(Debug, Default, Clone)]
pub struct GraphOrigins(HashMap<String, Origin>);

impl GraphOrigins {
  pub fn insert(&mut self, graph_iri: impl Into<String>, origin: Origin) {
    self.0.insert(graph_iri.into(), origin);
  }

  pub fn origin(&self, g: &GraphName) -> Origin {
    match g {
      GraphName::NamedNode(n) => self.0.get(n.as_str()).cloned(),
      _ => None,
    }
    .unwrap_or_else(|| Origin::fallback(g))
  }

  /// `o` with an [`Origin::Graph`] fallback mapped through this table (the
  /// why-not near misses carry fallbacks).
  pub fn relabel(&self, o: &Origin) -> Origin {
    match o {
      Origin::Graph(iri) => self.0.get(iri).cloned().unwrap_or_else(|| o.clone()),
      o => o.clone(),
    }
  }
}

/// Every `Fact` leaf of `proof` with its graph, depth-first, in proof order.
pub fn fact_leaves(proof: &Proof) -> Vec<(Triple, GraphName)> {
  fn walk(p: &Proof, out: &mut Vec<(Triple, GraphName)>) {
    match &p.justification {
      Justification::Fact { graph } => {
        if let Some(t) = &p.fact {
          out.push((t.clone(), graph.clone()));
        }
      }
      Justification::Rule { premises, .. } => premises.iter().for_each(|k| walk(k, out)),
      Justification::Closure { witness, steps, .. } => {
        witness.iter().map(|b| &**b).chain(steps).for_each(|k| walk(k, out))
      }
      Justification::Path { steps, .. } => steps.iter().for_each(|k| walk(k, out)),
      _ => {}
    }
  }
  let mut out = Vec::new();
  walk(proof, &mut out);
  out
}

/// [`fact_leaves`] labelled by `resolve`.
pub fn label(proof: &Proof, resolve: &dyn Fn(&GraphName) -> Origin) -> Vec<(Triple, Origin)> {
  fact_leaves(proof).into_iter().map(|(t, g)| (t, resolve(&g))).collect()
}

/// Load each file into its own named graph `urn:retox:file:{i}`, so `explain`
/// leaves tell them apart; the returned map gives each graph's
/// [`Origin::File`] path back. Index-based IRIs: any path (spaces, non-ASCII)
/// works with no IRI encoding. Format from the extension, Turtle by default;
/// quad formats (TriG, N-Quads) keep their own named graphs, which stay
/// unmapped ([`Origin::Graph`]). Blank nodes are renamed per file. The files'
/// `@prefix` declarations are added to `prefixes` (later files win).
pub fn load_files_as_graphs<P: AsRef<Path>>(
  paths: &[P],
  prefixes: &mut PrefixMap,
) -> Result<(InMemoryDataset, GraphOrigins), Box<dyn std::error::Error>> {
  let mut ds = InMemoryDataset::new();
  let mut origins = GraphOrigins::default();
  for (i, p) in paths.iter().enumerate() {
    let p = p.as_ref();
    let g = NamedNode::new(format!("{FILE_GRAPH_PREFIX}{i}"))?;
    let fmt = p.extension().and_then(|e| e.to_str()).and_then(RdfFormat::from_extension).unwrap_or(RdfFormat::Turtle);
    let mut parser = RdfParser::from_format(fmt)
      .with_default_graph(g.as_ref())
      .rename_blank_nodes()
      .for_reader(BufReader::new(File::open(p).map_err(|e| format!("{}: {e}", p.display()))?));
    for q in parser.by_ref() {
      ds.insert(q.map_err(|e| format!("{}: {e}", p.display()))?);
    }
    parser.prefixes().for_each(|(short, base)| prefixes.add(short, base));
    origins.insert(g.as_str(), Origin::File(p.display().to_string()));
  }
  Ok((ds, origins))
}

#[cfg(test)]
mod tests {
  use super::*;

  fn leaf(g: GraphName) -> Proof {
    let n = |s: &str| NamedNode::new(format!("http://ex/{s}")).unwrap();
    Proof { fact: Some(Triple::new(n("x"), n("p"), n("y"))), justification: Justification::Fact { graph: g } }
  }

  #[test]
  fn origin_named_file_graph() {
    let iri = "urn:retox:file:0";
    let mut m = GraphOrigins::default();
    m.insert(iri, Origin::File("a.ttl".into()));
    let g = GraphName::NamedNode(NamedNode::new(iri).unwrap());
    let got = label(&leaf(g), &|g| m.origin(g));
    assert_eq!(got.into_iter().map(|(_, o)| o).collect::<Vec<_>>(), vec![Origin::File("a.ttl".into())]);
  }

  #[test]
  fn origin_unknown_and_default_fallback() {
    let m = GraphOrigins::default();
    let n = GraphName::NamedNode(NamedNode::new("urn:x:unknown").unwrap());
    assert_eq!(m.origin(&n), Origin::Graph("urn:x:unknown".into()));
    assert_eq!(m.origin(&GraphName::DefaultGraph), Origin::Graph(DEFAULT_GRAPH_LABEL.into()));
    let b = GraphName::BlankNode(oxrdf::BlankNode::new("b1").unwrap());
    assert!(matches!(m.origin(&b), Origin::Graph(s) if s.starts_with("_:")));
  }

  #[test]
  fn origin_display() {
    assert_eq!(Origin::Snapshot.to_string(), "hand-written (snapshot)");
    assert_eq!(Origin::File("a.ttl".into()).to_string(), "file a.ttl");
  }

  #[test]
  fn origin_two_files_two_graphs() {
    let pid = std::process::id();
    let a = std::env::temp_dir().join(format!("retox-origin-{pid}-a b.ttl"));
    let b = std::env::temp_dir().join(format!("retox-origin-{pid}-é.nt"));
    std::fs::write(&a, "@prefix : <http://ex/> .\n:x :p :y .\n").unwrap();
    std::fs::write(&b, "<http://ex/y> <http://ex/p> <http://ex/z> .\n").unwrap();
    let (ds, files) = load_files_as_graphs(&[&a, &b], &mut PrefixMap::new()).unwrap();
    let (rules, _) =
      crate::load_n3_rules_from_str("@prefix : <http://ex/> .\n{ ?a :p ?b . ?b :p ?c } => { ?a :q ?c } .").unwrap();
    let mut rd = crate::custom_reasoner(ds, rules).unwrap();
    let n = |s: &str| NamedNode::new(format!("http://ex/{s}")).unwrap();
    let proof = rd.explain(&Triple::new(n("x"), n("q"), n("z")), |it| it.next()).unwrap().expect("derived");
    let mut got: Vec<_> = label(&proof, &|g| files.origin(g)).into_iter().map(|(_, o)| o).collect();
    got.sort_by_key(|o| o.to_string());
    let mut want = vec![Origin::File(a.display().to_string()), Origin::File(b.display().to_string())];
    want.sort_by_key(|o| o.to_string());
    std::fs::remove_file(&a).ok();
    std::fs::remove_file(&b).ok();
    assert_eq!(got, want);
  }
}
