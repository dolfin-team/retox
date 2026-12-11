use oxigraph::sparql::QueryResults;
use oxrdf::Term;
use spareval::{CancellationToken, InternalQuad, QueryEvaluator, QueryableDataset};
use spargebra::SparqlParser;

use crate::model::dataset::Dataset;
use crate::model::vocab::inconsistency::is_report_predicate;

use super::{ReasoningDataset, ReasoningError};

// -- Sparql queries -----------------------------------------------------------

impl<D: Dataset> ReasoningDataset<D> {
  pub fn sparql_query(&self, query: &str) -> Result<QueryResults<'_>, Box<dyn std::error::Error>> {
    self.sparql_query_cancellable(query, CancellationToken::new())
  }

  /// [`sparql_query`](Self::sparql_query) for request paths: stops
  /// (evaluation and lazy result iteration) once `cancel` is cancelled, and
  /// refuses cartesian products up front, which the token cannot stop
  /// (`model::cartesian`).
  pub fn sparql_query_cancellable(
    &self,
    query: &str,
    cancel: CancellationToken,
  ) -> Result<QueryResults<'_>, Box<dyn std::error::Error>> {
    run_query(self, query, cancel)
  }
}

/// Parse, refuse cartesian products, evaluate `query` over `ds` with `cancel`.
/// Shared by `ReasoningDataset` and `Overlay`.
pub(super) fn run_query<'a, Q: QueryableDataset<'a>>(
  ds: Q,
  query: &str,
  cancel: CancellationToken,
) -> Result<QueryResults<'a>, Box<dyn std::error::Error>> {
  let parsed = SparqlParser::new().parse_query(query)?;
  crate::model::cartesian::check(&parsed)?;
  let evaluator = QueryEvaluator::new().with_cancellation_token(cancel);
  Ok(evaluator.prepare(&parsed).execute(ds)?)
}

/// `QueryableDataset::internal_quads_for_pattern` over any [`Dataset`]: spareval
/// terms to pattern refs, report predicates dropped when `hide`. Shared by
/// `ReasoningDataset` and `Overlay`.
pub(super) fn internal_quads<'a, T: Dataset + 'a>(
  ds: &'a T,
  hide: bool,
  subject: Option<&Term>,
  predicate: Option<&Term>,
  object: Option<&Term>,
  graph_name: Option<Option<&Term>>,
) -> impl Iterator<Item = Result<InternalQuad<Term>, T::Error>> + use<'a, T> {
  // Convert InternalTerm (oxrdf::Term) to the ref types our Dataset trait expects
  let subject_ref = subject.and_then(|t| match t {
    Term::NamedNode(n) => Some(oxrdf::NamedOrBlankNodeRef::from(n.as_ref())),
    Term::BlankNode(b) => Some(oxrdf::NamedOrBlankNodeRef::from(b.as_ref())),
    _ => None,
  });
  let predicate_ref = predicate.and_then(|t| match t {
    Term::NamedNode(n) => Some(n.as_ref()),
    _ => None,
  });
  let object_ref = object.map(|t| oxrdf::TermRef::from(t));
  let graph_name_ref = graph_name.map(|gn| match gn {
    None => oxrdf::GraphNameRef::DefaultGraph,
    Some(t) => match t {
      Term::NamedNode(n) => oxrdf::GraphNameRef::NamedNode(n.as_ref()),
      Term::BlankNode(b) => oxrdf::GraphNameRef::BlankNode(b.as_ref()),
      _ => oxrdf::GraphNameRef::DefaultGraph,
    },
  });

  // Filter after the lookup: covers a named predicate, `?s ?p ?o`, paths, `GRAPH ?g`.
  ds.quads_matching(subject_ref, predicate_ref, object_ref, graph_name_ref)
    .filter(move |r| !hide || r.as_ref().map_or(true, |q| !is_report_predicate(q.predicate.as_str())))
    .map(|result| {
      let quad = result?;
      Ok(InternalQuad {
        subject: Term::from(quad.subject),
        predicate: Term::from(oxrdf::NamedNode::from(quad.predicate)),
        object: quad.object,
        graph_name: match quad.graph_name {
          oxrdf::GraphName::DefaultGraph => None,
          oxrdf::GraphName::NamedNode(n) => Some(Term::from(n)),
          oxrdf::GraphName::BlankNode(b) => Some(Term::from(b)),
        },
      })
    })
}

impl<'a, D: Dataset + 'a> QueryableDataset<'a> for &'a ReasoningDataset<D> {
  type InternalTerm = Term;
  type Error = ReasoningError<D::Error>;

  fn internal_quads_for_pattern(
    &self,
    subject: Option<&Self::InternalTerm>,
    predicate: Option<&Self::InternalTerm>,
    object: Option<&Self::InternalTerm>,
    graph_name: Option<Option<&Self::InternalTerm>>,
  ) -> impl Iterator<Item = Result<InternalQuad<Self::InternalTerm>, Self::Error>> + use<'a, D> {
    let this: &'a ReasoningDataset<D> = *self;
    internal_quads(this, this.hide_reports, subject, predicate, object, graph_name)
  }

  fn internalize_term(&self, term: Term) -> Result<Self::InternalTerm, Self::Error> {
    Ok(term)
  }

  fn externalize_term(&self, term: Self::InternalTerm) -> Result<Term, Self::Error> {
    Ok(term)
  }
}
