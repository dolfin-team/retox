// ─────────────────────────────────────────────
// Prefix management
// ─────────────────────────────────────────────

use std::collections::HashMap;

use oxrdf::{NamedNode, Term, Triple, vocab::xsd};

use crate::model::vocab;

pub struct PrefixMap {
  prefixes: HashMap<String, String>,
}

impl PrefixMap {
  pub fn new() -> Self {
    let mut prefixes = HashMap::new();
    prefixes.insert("rdf".to_string(), vocab::RDF_PREFIX.to_string());
    prefixes.insert("rdfs".to_string(), vocab::RDFS_PREFIX.to_string());
    prefixes.insert("owl".to_string(), vocab::OWL_PREFIX.to_string());
    prefixes.insert("xsd".to_string(), vocab::XSD_PREFIX.to_string());
    prefixes.insert("ex".to_string(), "http://example.org/".to_string());
    Self { prefixes }
  }

  pub fn add(&mut self, short: &str, uri: &str) {
    self.prefixes.insert(short.to_string(), uri.to_string());
  }

  /// Expand "prefix:local" into full URI, or return as-is if already a URI
  pub fn expand(&self, term: &str) -> String {
    // Already a full URI
    if term.starts_with('<') && term.ends_with('>') {
      return term[1..term.len() - 1].to_string();
    }
    // Prefixed form
    if let Some(colon_pos) = term.find(':') {
      let prefix = &term[..colon_pos];
      let local = &term[colon_pos + 1..];
      if let Some(base) = self.prefixes.get(prefix) {
        return format!("{}{}", base, local);
      }
    }
    // Bare local name — use default namespace or ex:
    if let Some(base) = self.prefixes.get("ex") {
      format!("{}{}", base, term)
    } else {
      term.to_string()
    }
  }

  pub fn expand_to_named_node(&self, term: &str) -> Result<NamedNode, String> {
    let uri = self.expand(term);
    NamedNode::new(&uri).map_err(|e| format!("Invalid URI '{}': {}", uri, e))
  }

  pub fn compact(&self, uri: &str) -> String {
    let uri_trim = if uri.starts_with("<") && uri.ends_with(">") {
      &uri[1..uri.len() - 1]
    } else {
      uri
    };
    // Longest matching base wins, ties by prefix name: HashMap order would
    // make overlapping bases (default `ex:` vs `http://example.org/x#`) random.
    let best = self
      .prefixes
      .iter()
      .filter(|(_, base)| uri_trim.starts_with(base.as_str()))
      .max_by(|(pa, ba), (pb, bb)| ba.len().cmp(&bb.len()).then(pb.cmp(pa)));
    match best {
      Some((prefix, base)) => format!("{}:{}", prefix, &uri_trim[base.len()..]),
      None => format!("<{}>", uri_trim),
    }
  }

  /// `text` with each `<iri>` compacted (N-Triples strings, e.g. why-not
  /// summaries). Typed literals' datatypes are compacted too.
  pub fn compact_text(&self, text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('<') {
      let Some(j) = rest[i..].find('>') else { break };
      let iri = &rest[i + 1..i + j];
      out.push_str(&rest[..i]);
      if iri.contains(char::is_whitespace) {
        out.push('<'); // a `<` comparison, not an IRI
        rest = &rest[i + 1..];
        continue;
      }
      out.push_str(&self.compact(iri));
      rest = &rest[i + j + 1..];
    }
    out.push_str(rest);
    out
  }

  pub fn compact_triple(&self, triple: &Triple) -> String {
    format!(
      "{} {} {}",
      self.compact_term(&Term::from(triple.subject.clone())),
      self.compact(triple.predicate.as_str()),
      self.compact_term(&triple.object)
    )
  }

  pub fn compact_term(&self, term: &Term) -> String {
    match term {
      Term::NamedNode(nn) => self.compact(nn.as_str()),
      Term::BlankNode(bn) => format!("_:{}", bn.as_str()),
      Term::Literal(lit) => {
        if lit.datatype() == xsd::STRING {
          format!("\"{}\"", lit.value())
        } else if lit.language().is_some() {
          format!("\"{}\"@{}", lit.value(), lit.language().unwrap())
        } else {
          format!(
            "\"{}\"^^{}",
            lit.value(),
            self.compact(lit.datatype().as_str())
          )
        }
      }
      // RDF 1.2 triple term, in the Turtle / SPARQL 1.2 syntax.
      Term::Triple(t) => format!("<<( {} )>>", self.compact_triple(t)),
    }
  }

  pub fn print_prefixes(&self) {
    let sorted: Vec<_> = self.prefixes.iter().collect();
    // sorted.sort_by_key(|(k, _)| k.clone());
    for (short, uri) in sorted {
      println!("  {:8} -> {}", short, uri);
    }
  }

  pub fn to_sparql(&self) -> String {
    let mut full_prefixes = String::new();
    for (short, uri) in &self.prefixes {
      full_prefixes.push_str(&format!("PREFIX {}: <{}>\n", short, uri));
    }
    full_prefixes
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use oxrdf::BlankNode;

  #[test]
  fn compact_triple_blank_subject_no_angle_brackets() {
    let mut p = PrefixMap::new();
    p.add("z", "http://zoo.example/");
    let t = Triple::new(
      BlankNode::new("b0").unwrap(),
      NamedNode::new("http://zoo.example/p").unwrap(),
      Term::from(NamedNode::new("http://zoo.example/o").unwrap()),
    );
    assert_eq!(p.compact_triple(&t), "_:b0 z:p z:o");
  }

  #[test]
  fn compact_longest_base_wins() {
    // A fresh HashMap has a fresh random hasher: loop so first-match order flips.
    for _ in 0..50 {
      let mut p = PrefixMap::new();
      p.add("a", "http://x.example/");
      p.add("b", "http://x.example/deep#");
      assert_eq!(p.compact("http://x.example/deep#z"), "b:z");
      assert_eq!(p.compact("http://x.example/y"), "a:y");
    }
  }
}
