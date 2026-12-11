use oxrdf::{NamedNode, NamedOrBlankNode, Term, Triple};
use crate::model::vocab::inconsistency::is_report_predicate;

/// A variable binding name.
///
/// Variables are used in triple patterns as placeholders that can bind to
/// concrete RDF terms during rule evaluation. The name is used to identify
/// the variable and retrieve its bound value later.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Variable(pub String);

impl Variable {
  /// Creates a new variable with the given name.
  pub fn new(name: impl Into<String>) -> Self {
    Variable(name.into())
  }
}

impl std::fmt::Display for Variable {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str(self.0.as_str())?;
    Ok(())
  }
}

/// A term in a rule pattern — either concrete or a variable.
///
/// In rule matching, a pattern term represents a component of a triple pattern.
/// It can either be a concrete RDF term (fixed value) or a variable (placeholder
/// that binds to matching values during rule evaluation).
///
/// # Variants
///
/// * `Variable(...)` - A placeholder that matches any term and binds to it
/// * `Concrete(...)` - A fixed RDF term that must match exactly
///
/// # Example
///
/// ```
/// use oxrdf::Term;
/// use retox::{PatternTerm, Variable, TriplePattern};
///
/// // Pattern: ?subject rdf:type ?type
/// let type_node = oxrdf::NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap();
/// let pattern = TriplePattern::new(
///     PatternTerm::Variable(Variable::new("subject")),
///     PatternTerm::Concrete(Term::from(type_node)),
///     PatternTerm::Variable(Variable::new("type")),
/// );
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PatternTerm {
  Variable(Variable),
  Concrete(Term),
}

impl PatternTerm {
  /// `Variable(v)` becomes `Variable(f(v))`; a concrete term is copied. The one
  /// place a term's variable is rewritten.
  pub(crate) fn map_var(&self, f: &impl Fn(&Variable) -> Variable) -> PatternTerm {
    match self {
      PatternTerm::Variable(v) => PatternTerm::Variable(f(v)),
      PatternTerm::Concrete(t) => PatternTerm::Concrete(t.clone()),
    }
  }
}

/// A triple pattern used in rule conditions.
///
/// Triple patterns are the building blocks of rule conditions in Retox.
/// Each pattern consists of three components (subject, predicate, object),
/// each of which can be either a concrete term or a variable.
///
/// Triple patterns are used to match against RDF triples in the graph,
/// with variables binding to matched values for rule consequence evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TriplePattern {
  /// The subject of the triple pattern (must be a NamedNode or BlankNode in valid RDF)
  pub subject: PatternTerm,
  /// The predicate of the triple pattern (must be a NamedNode)
  pub predicate: PatternTerm,
  /// The object of the triple pattern (can be NamedNode, BlankNode, or Literal)
  pub object: PatternTerm,
}

impl TriplePattern {
  /// [`PatternTerm::map_var`] on subject, predicate and object.
  pub(crate) fn map_vars(&self, f: &impl Fn(&Variable) -> Variable) -> TriplePattern {
    TriplePattern::new(self.subject.map_var(f), self.predicate.map_var(f), self.object.map_var(f))
  }

  /// Creates a new triple pattern with the given subject, predicate, and object.
  pub fn new(s: PatternTerm, p: PatternTerm, o: PatternTerm) -> Self {
    Self {
      subject: s,
      predicate: p,
      object: o,
    }
  }

  /// Extracts all variables mentioned in this pattern.
  ///
  /// Returns a vector of references to all variables found in the subject,
  /// predicate, or object positions. Each variable is returned once,
  /// even if it appears multiple times in the pattern.
  ///
  /// # Example
  ///
  /// ```
  /// use retox::{PatternTerm, Variable, TriplePattern};
  ///
  /// let pattern = TriplePattern::new(
  ///     PatternTerm::Variable(Variable::new("s")),
  ///     PatternTerm::Variable(Variable::new("p")),
  ///     PatternTerm::Variable(Variable::new("o")),
  /// );
  ///
  /// let vars = pattern.variables();
  /// assert_eq!(vars.len(), 3);
  /// ```
  pub fn variables(&self) -> Vec<&Variable> {
    let mut vars = Vec::new();
    if let PatternTerm::Variable(v) = &self.subject {
      vars.push(v);
    }
    if let PatternTerm::Variable(v) = &self.predicate {
      vars.push(v);
    }
    if let PatternTerm::Variable(v) = &self.object {
      vars.push(v);
    }
    vars
  }

  /// Attempt to match this pattern against a concrete triple.
  ///
  /// Returns `Some(bindings)` if the triple matches the pattern,
  /// with any variables bound to the corresponding triple components.
  /// Returns `None` if the triple does not match (e.g. a concrete term
  /// in the pattern differs from the triple's value, or a variable
  /// would need to bind to two different values).
  ///
  /// # Examples
  ///
  /// ```
  /// use oxrdf::{NamedNode, Triple, Term};
  /// use retox::{TriplePattern, PatternTerm, Variable, Bindings};
  ///
  /// let pattern = TriplePattern::new(
  ///     PatternTerm::Variable(Variable::new("x")),
  ///     PatternTerm::Concrete(NamedNode::new("http://example.com/p").unwrap().into()),
  ///     PatternTerm::Variable(Variable::new("y")),
  /// );
  ///
  /// let triple = Triple::new(
  ///     NamedNode::new("http://example.com/s").unwrap(),
  ///     NamedNode::new("http://example.com/p").unwrap(),
  ///     NamedNode::new("http://example.com/o").unwrap(),
  /// );
  ///
  /// let bindings = pattern.matches(&triple).unwrap();
  /// assert_eq!(
  ///     bindings.get(&Variable("x".to_string())),
  ///     Some(&Term::from(NamedNode::new("http://example.com/s").unwrap()))
  /// );
  /// ```
  ///
  /// A variable predicate never matches an OWL 2 RL inconsistency report
  /// (`incons:` predicate): reports feed no rule but the ones naming them.
  pub fn matches(&self, triple: &Triple) -> Option<Bindings> {
    if matches!(self.predicate, PatternTerm::Variable(_)) && is_report_predicate(triple.predicate.as_str()) {
      return None;
    }
    let mut bindings = Bindings::new();

    if !Self::match_component(&self.subject, &triple.subject.clone().into(), &mut bindings) {
      return None;
    }
    if !Self::match_component(
      &self.predicate,
      &triple.predicate.clone().into(),
      &mut bindings,
    ) {
      return None;
    }
    if !Self::match_component(&self.object, &triple.object.clone(), &mut bindings) {
      return None;
    }

    Some(bindings)
  }

  /// Match a single pattern component against a concrete term.
  ///
  /// - If the component is a concrete term, it must equal the value.
  /// - If the component is a variable:
  ///   - If already bound, the existing binding must equal the value.
  ///   - If unbound, bind it to the value.
  fn match_component(pattern: &PatternTerm, value: &Term, bindings: &mut Bindings) -> bool {
    match pattern {
      PatternTerm::Concrete(term) => term == value,
      PatternTerm::Variable(var) => bindings.bind(var, value.clone()),
    }
  }

  /// Instantiate this pattern with concrete bindings, producing a triple.
  ///
  /// Returns `None` if any variable is unbound, or if a bound term
  /// doesn't fit the RDF position constraints (e.g. a Literal in
  /// subject position, or a BlankNode in predicate position).
  pub fn instantiate(&self, bindings: &Bindings) -> Option<Triple> {
    let subject = self.resolve_subject(&self.subject, bindings)?;
    let predicate = self.resolve_predicate(&self.predicate, bindings)?;
    let object = self.resolve_term(&self.object, bindings)?;
    Some(Triple::new(subject, predicate, object))
  }

  /// Partially instantiate this pattern with the given bindings.
  ///
  /// Unlike [`instantiate`](Self::instantiate), this never fails: each
  /// variable that is bound in `bindings` is replaced by its concrete term,
  /// while every unbound variable (and every concrete term) is left in place.
  /// The result is therefore still a [`TriplePattern`] — possibly still
  /// containing variables — rather than a ground [`Triple`].
  ///
  /// This is the substitution primitive used by the backward-chaining engine
  /// when threading partial bindings through a conjunctive body: a subgoal is
  /// formed by applying the bindings accumulated so far to the next condition.
  ///
  /// # Example
  ///
  /// ```
  /// use oxrdf::{NamedNode, Term};
  /// use retox::{TriplePattern, PatternTerm, Variable, Bindings};
  ///
  /// // Pattern: ?x p ?y
  /// let pattern = TriplePattern::new(
  ///     PatternTerm::Variable(Variable::new("x")),
  ///     PatternTerm::Concrete(NamedNode::new("http://example.com/p").unwrap().into()),
  ///     PatternTerm::Variable(Variable::new("y")),
  /// );
  ///
  /// // Bind only ?x.
  /// let mut bindings = Bindings::new();
  /// bindings.bind(&Variable::new("x"), Term::from(NamedNode::new("http://example.com/s").unwrap()));
  ///
  /// let applied = pattern.apply(&bindings);
  /// // ?x became concrete; ?y is still a variable.
  /// assert_eq!(
  ///     applied.subject,
  ///     PatternTerm::Concrete(Term::from(NamedNode::new("http://example.com/s").unwrap()))
  /// );
  /// assert_eq!(applied.object, PatternTerm::Variable(Variable::new("y")));
  /// ```
  pub fn apply(&self, bindings: &Bindings) -> TriplePattern {
    TriplePattern::new(
      Self::apply_component(&self.subject, bindings),
      Self::apply_component(&self.predicate, bindings),
      Self::apply_component(&self.object, bindings),
    )
  }

  /// Substitute a single pattern component against the bindings.
  ///
  /// A bound variable becomes `Concrete(term)`; an unbound variable or an
  /// already-concrete term is returned unchanged.
  fn apply_component(term: &PatternTerm, bindings: &Bindings) -> PatternTerm {
    match term {
      PatternTerm::Variable(var) => match bindings.get(var) {
        Some(value) => PatternTerm::Concrete(value.clone()),
        None => PatternTerm::Variable(var.clone()),
      },
      PatternTerm::Concrete(t) => PatternTerm::Concrete(t.clone()),
    }
  }

  /// Resolve a pattern term in subject position (NamedNode or BlankNode).
  fn resolve_subject(&self, term: &PatternTerm, bindings: &Bindings) -> Option<NamedOrBlankNode> {
    match self.resolve_term(term, bindings)? {
      Term::NamedNode(n) => Some(n.into()),
      Term::BlankNode(b) => Some(b.into()),
      // A literal or an RDF 1.2 triple term is never a subject.
      Term::Literal(_) | Term::Triple(_) => None,
    }
  }

  /// Resolve a pattern term in predicate position (NamedNode only).
  fn resolve_predicate(&self, term: &PatternTerm, bindings: &Bindings) -> Option<NamedNode> {
    match self.resolve_term(term, bindings)? {
      Term::NamedNode(n) => Some(n),
      _ => None,
    }
  }

  /// Resolve a pattern term to a concrete RDF term.
  fn resolve_term(&self, term: &PatternTerm, bindings: &Bindings) -> Option<Term> {
    match term {
      PatternTerm::Concrete(t) => Some(t.clone()),
      PatternTerm::Variable(var) => bindings.get(&var).cloned(),
    }
  }
}

/// A binding environment: variable -> concrete term.
///
/// Bindings represent the result of matching a triple pattern against an RDF graph.
/// They map variable names to the concrete RDF terms they were bound to during
/// pattern matching.
///
/// When evaluating rules, multiple binding sets may be created (one for each
/// matching triple). These can be merged to find combinations or checked for
/// conflicts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bindings {
  map: rustc_hash::FxHashMap<String, Term>,
}

impl Bindings {
  /// Creates a new empty bindings environment.
  pub fn new() -> Self {
    Self {
      map: rustc_hash::FxHashMap::default(),
    }
  }

  /// The bindings as `(name, term)` pairs sorted by name: a hashable key to
  /// dedupe solution rows (aggregates fold over distinct solutions).
  pub(crate) fn row_key(&self) -> Vec<(&str, &Term)> {
    let mut row: Vec<_> = self.map.iter().map(|(k, v)| (k.as_str(), v)).collect();
    row.sort_unstable_by_key(|&(k, _)| k);
    row
  }

    /// Retrieves the term bound to a variable, if any.
  ///
  /// Returns `None` if the variable has not been bound in this environment.
  pub fn get(&self, var: &Variable) -> Option<&Term> {
    self.map.get(&var.0)
  }

  /// Binds a variable to a term in this environment.
  ///
  /// Returns `true` if the binding was added successfully, or `false` if:
  /// - The variable is already bound to a different term (conflict)
  /// - The variable is already bound to the same term (idempotent)
  pub fn bind(&mut self, var: &Variable, term: Term) -> bool {
    use std::collections::hash_map::Entry;
    match self.map.entry(var.0.clone()) {
      Entry::Occupied(existing) => existing.get() == &term,
      Entry::Vacant(slot) => {
        slot.insert(term);
        true
      }
    }
  }

  /// Attempts to merge two binding sets.
  ///
  /// Returns `Some(Bindings)` with the combined bindings if successful,
  /// or `None` if there is a conflict (same variable bound to different terms).
  ///
  /// # Example
  ///
  /// ```
  /// use retox::{Bindings, Variable};
  /// use oxrdf::Term;
  ///
  /// let node_a = oxrdf::NamedNode::new("http://example.org/a").unwrap();
  /// let node_b = oxrdf::NamedNode::new("http://example.org/b").unwrap();
  ///
  /// let mut b1 = Bindings::new();
  /// b1.bind(&Variable::new("x"), Term::from(node_a));
  ///
  /// let mut b2 = Bindings::new();
  /// b2.bind(&Variable::new("y"), Term::from(node_b));
  ///
  /// let merged = b1.merge(&b2);
  /// assert!(merged.is_some());
  /// ```
  pub fn merge(&self, other: &Bindings) -> Option<Bindings> {
    // Conflict check before cloning: a Rete join tries every token pair and
    // most fail, so cloning `self` first dominated materialization (a list-key
    // deployment: ~800k failing merges of ~40-entry maps, ~850 ms).
    for (key, value) in &other.map {
      if self.map.get(key).is_some_and(|existing| existing != value) {
        return None;
      }
    }
    let mut result = self.clone();
    for (key, value) in &other.map {
      result.map.entry(key.clone()).or_insert_with(|| value.clone());
    }
    Some(result)
  }

  /// Allocation-free, order-independent hash for Rete memories: the wrapping
  /// sum of each entry's FxHash. Agrees with `Eq`. Not `Hash for Bindings`,
  /// whose `row_key` allocates and sorts.
  pub(crate) fn mem_hash(&self) -> u64 {
    use std::hash::BuildHasher;
    self.map.iter().fold(0u64, |acc, e| acc.wrapping_add(rustc_hash::FxBuildHasher.hash_one(e)))
  }

  /// Returns `true` if this binding set contains no variable bindings.
  pub fn is_empty(&self) -> bool {
    self.map.is_empty()
  }
}

impl Default for Bindings {
  fn default() -> Self {
    Self::new()
  }
}

/// Over [`row_key`](Bindings::row_key), so equal maps hash equally (consistent
/// with the derived `Eq`). Lets the Rete retraction keep tokens in a hash set.
impl std::hash::Hash for Bindings {
  fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
    self.row_key().hash(h)
  }
}
