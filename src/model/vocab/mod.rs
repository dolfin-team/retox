pub mod inconsistency;
pub mod owl;

pub const RDF_PREFIX: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
pub const RDFS_PREFIX: &str = "http://www.w3.org/2000/01/rdf-schema#";
pub const OWL_PREFIX: &str = "http://www.w3.org/2002/07/owl#";
pub const XSD_PREFIX: &str = "http://www.w3.org/2001/XMLSchema#";

pub fn rdf_prefix(local: &str) -> String {
  format!("{}{}", RDF_PREFIX, local)
}

pub fn rdfs_prefix(local: &str) -> String {
  format!("{}{}", RDFS_PREFIX, local)
}

pub fn owl_prefix(local: &str) -> String {
  format!("{}{}", OWL_PREFIX, local)
}

pub fn xsd_prefix(local: &str) -> String {
  format!("{}{}", XSD_PREFIX, local)
}
