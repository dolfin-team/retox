use oxrdf::vocab;
use oxrdf::{NamedNode, NamedNodeRef, Term};

use crate::engine::rete::builtin_filter::{ILL_TYPED_IRI, LOG_NS, MATH_NS};
use crate::model::vocab::{inconsistency as incons, owl};
use crate::{Condition, PatternTerm, Rule, RuleBuilder, TriplePattern, Variable};
/// Creates a concrete pattern term from an IRI string.
///
/// This is a convenience helper that constructs a [`PatternTerm::Concrete`]
/// containing a [`NamedNode`] from the given IRI string.
///
/// # Arguments
///
/// * `iri` - A string slice containing a valid IRI
///
/// # Returns
///
/// A [`PatternTerm::Concrete`] containing the named node
///
/// # Panics
///
/// Panics if the IRI string is not a valid IRI.
pub(super) fn nn(iri: &str) -> PatternTerm {
  PatternTerm::Concrete(Term::NamedNode(NamedNode::new(iri).unwrap()))
}

/// Creates a concrete pattern term from an IRI string.
///
/// This is a convenience helper that constructs a [`PatternTerm::Concrete`]
/// containing a [`NamedNode`] from the given IRI string.
///
/// # Arguments
///
/// * `iri` - A string slice containing a valid IRI
///
/// # Returns
///
/// A [`PatternTerm::Concrete`] containing the named node
///
/// # Panics
///
/// Panics if the IRI string is not a valid IRI.
pub(super) fn pt(iri: NamedNodeRef) -> PatternTerm {
  PatternTerm::Concrete(Term::NamedNode(iri.into_owned()))
}

/// Creates a variable pattern term from a name.
///
/// This is a convenience helper that constructs a [`PatternTerm::Variable`]
/// with the given name.
///
/// # Arguments
///
/// * `name` - The variable name (without the leading `?`)
///
/// # Returns
///
/// A [`PatternTerm::Variable`] containing the named variable
pub(super) fn var(name: &str) -> PatternTerm {
  PatternTerm::Variable(Variable::new(name))
}

/// RDFS domain/range typing rules (`rdfs_rules`). Off for SHACL validation
/// (the write gate and the form's client path): a range-derived `rdf:type`
/// would satisfy every `sh:class`. The only place these names are spelled.
pub const DOMAIN_RANGE_RULES: [&str; 2] = ["rdfs2-domain", "rdfs3-range"];

/// OWL 2 RL rules (`owl_rl_rules`) that inject a value or a type a SHACL shape
/// could count: cls-avf types the value like rdfs3 (satisfies `sh:class`),
/// cls-hv1 adds `u p v` (satisfies `sh:minCount` / `sh:hasValue`). Dropped with
/// [`DOMAIN_RANGE_RULES`]. The only place these names are spelled.
pub const VALUE_TYPING_RULES: [&str; 2] = ["cls-avf", "cls-hv1"];

/// OWL 2 RL rules (`owl_rl_rules`) that derive `owl:sameAs`: prp-fp, prp-ifp,
/// cls-maxc2, cls-maxqc3, cls-maxqc4. Merging two values of a functional /
/// max-1 property would hide an `sh:maxCount` violation, so they are dropped
/// with [`DOMAIN_RANGE_RULES`]. Also prp-key (generated per `owl:hasKey` axiom by
/// `rules::owl_lists`): merging two records with one key would hide a
/// duplicate-key violation. The only place these names are spelled.
pub const SAME_AS_RULES: [&str; 6] = ["prp-fp", "prp-ifp", "cls-maxc2", "cls-maxqc3", "cls-maxqc4", PRP_KEY];

/// Whether rule `name` runs under `domain_range` (false drops
/// [`DOMAIN_RANGE_RULES`], [`VALUE_TYPING_RULES`] and [`SAME_AS_RULES`]).
pub fn rule_kept(domain_range: bool, name: &str) -> bool {
  domain_range
    || ![&DOMAIN_RANGE_RULES[..], &VALUE_TYPING_RULES, &SAME_AS_RULES].iter().any(|l| l.contains(&name))
}

/// `(rdfs, owl)` of a stored reasoning profile (`rdfs,owl`, `rdfs`, `owl`,
/// `none`). Empty (a deployment made before profiles were stored): RDFS, no OWL.
pub fn profile_flags(profile: &str) -> (bool, bool) {
  if profile.trim().is_empty() {
    return (true, false);
  }
  let has = |w: &str| profile.split(',').any(|t| t.trim() == w);
  (has("rdfs"), has("owl"))
}

/// Returns the standard RDFS entailment rules.
///
/// These rules implement the RDFS (RDF Schema) entailment regime as defined
/// in the [W3C RDFS Semantics](https://www.w3.org/TR/rdf-mt/) specification.
/// They enable inference of implicit relationships based on RDFS vocabulary.
///
/// # Rules Included
///
/// - **rdfs2 (domain)**: If a property `p` has domain `C`, and `x p y`,
///   then `x` is of type `C`
/// - **rdfs3 (range)**: If a property `p` has range `C`, and `x p y`,
///   then `y` is of type `C`
/// - **rdfs5 (subPropertyOf transitivity)**: If `p` is a subProperty of `q`,
///   and `q` is a subProperty of `r`, then `p` is a subProperty of `r`
/// - **rdfs7 (subPropertyOf)**: If `p` is a subProperty of `q`, and `x p y`,
///   then `x q y`
/// - **rdfs9 (subClassOf + type)**: If `C` is a subClass of `D`, and `x` is
///   of type `C`, then `x` is of type `D`
/// - **rdfs11 (subClassOf transitivity)**: If `C` is a subClass of `D`,
///   and `D` is a subClass of `E`, then `C` is a subClass of `E`
///
/// # Returns
///
/// A vector of [`Rule`] objects representing the RDFS entailment rules
///
/// # Example
///
/// ```
/// use retox::rdfs_rules;
///
/// let rules = rdfs_rules();
/// assert_eq!(rules.len(), 2);
/// ```
pub fn rdfs_rules() -> Vec<Rule> {
  vec![
    // rdfs2: If (?p rdfs:domain ?C) and (?x ?p ?y) then (?x rdf:type ?C)
    RuleBuilder::named(DOMAIN_RANGE_RULES[0])
      .when(TriplePattern::new(
        var("p"),
        pt(vocab::rdfs::DOMAIN),
        var("C"),
      ))
      .when(TriplePattern::new(var("x"), var("p"), var("y")))
      .then(TriplePattern::new(var("x"), pt(vocab::rdf::TYPE), var("C")))
      .build()
      .unwrap(),
    // rdfs3: If (?p rdfs:range ?C) and (?x ?p ?y) then (?y rdf:type ?C)
    RuleBuilder::named(DOMAIN_RANGE_RULES[1])
      .when(TriplePattern::new(
        var("p"),
        pt(vocab::rdfs::RANGE),
        var("C"),
      ))
      .when(TriplePattern::new(var("x"), var("p"), var("y")))
      .then(TriplePattern::new(var("y"), pt(vocab::rdf::TYPE), var("C")))
      .build()
      .unwrap(),
    // // rdfs5: Transitivity of subPropertyOf
    // // If (?p rdfs:subPropertyOf ?q) and (?q rdfs:subPropertyOf ?r)
    // // then (?p rdfs:subPropertyOf ?r)
    // RuleBuilder::named("rdfs5-subprop-trans")
    //   .when(TriplePattern::new(
    //     var("p"),
    //     pt(vocab::rdfs::SUB_PROPERTY_OF),
    //     var("q"),
    //   ))
    //   .when(TriplePattern::new(
    //     var("q"),
    //     pt(vocab::rdfs::SUB_PROPERTY_OF),
    //     var("r"),
    //   ))
    //   .then(TriplePattern::new(
    //     var("p"),
    //     pt(vocab::rdfs::SUB_PROPERTY_OF),
    //     var("r"),
    //   ))
    //   .build()
    //   .unwrap(),
    // rdfs7: If (?p rdfs:subPropertyOf ?q) and (?x ?p ?y) then (?x ?q ?y)
    // RuleBuilder::named("rdfs7-subprop")
    //   .when(TriplePattern::new(
    //     var("p"),
    //     pt(vocab::rdfs::SUB_PROPERTY_OF),
    //     var("q"),
    //   ))
    //   .when(TriplePattern::new(var("x"), var("p"), var("y")))
    //   .then(TriplePattern::new(var("x"), var("q"), var("y")))
    //   .build()
    //   .unwrap(),
    // rdfs9: If (?C rdfs:subClassOf ?D) and (?x rdf:type ?C)
    // then (?x rdf:type ?D)
    // RuleBuilder::named("rdfs9-subclass-type")
    //   .when(TriplePattern::new(
    //     var("C"),
    //     pt(vocab::rdfs::SUB_CLASS_OF),
    //     var("D"),
    //   ))
    //   .when(TriplePattern::new(var("x"), pt(vocab::rdf::TYPE), var("C")))
    //   .then(TriplePattern::new(var("x"), pt(vocab::rdf::TYPE), var("D")))
    //   .build()
    //   .unwrap(),
    // // rdfs11: Transitivity of subClassOf
    // RuleBuilder::named("rdfs11-subclass-trans")
    //   .when(TriplePattern::new(
    //     var("C"),
    //     pt(vocab::rdfs::SUB_CLASS_OF),
    //     var("D"),
    //   ))
    //   .when(TriplePattern::new(
    //     var("D"),
    //     pt(vocab::rdfs::SUB_CLASS_OF),
    //     var("E"),
    //   ))
    //   .then(TriplePattern::new(
    //     var("C"),
    //     pt(vocab::rdfs::SUB_CLASS_OF),
    //     var("E"),
    //   ))
    //   .build()
    //   .unwrap(),
  ]
}

/// Returns a collection of OWL inference rules (simple subset).
///
/// These rules implement a basic subset of OWL (Web Ontology Language)
/// reasoning capabilities. They are simpler than full OWL reasoning
/// but cover common use cases.
///
/// # Rules Included
///
/// - **owl:sameAs symmetry**: If `x sameAs y`, then `y sameAs x`
/// - **owl:sameAs transitivity**: If `x sameAs y` and `y sameAs z`,
///   then `x sameAs z`
/// - **SymmetricProperty**: If property `p` is declared symmetric,
///   and `x p y`, then `y p x`
/// - **TransitiveProperty**: If property `p` is declared transitive,
///   and `x p y` and `y p z`, then `x p z`
///
/// `owl:inverseOf` needs no rule: `ReasoningDataset` keeps an index of
/// inverse properties, rewrites every triple and rule into one reference
/// property per class, and answers every member at query time.
///
/// # Returns
///
/// A vector of [`Rule`] objects representing the OWL inference rules
///
/// # Example
///
/// ```
/// use retox::owl_simple_rules;
///
/// let rules = owl_simple_rules();
/// assert_eq!(rules.len(), 4);
/// ```
pub fn owl_simple_rules() -> Vec<Rule> {
  vec![
    // sameAs symmetry
    RuleBuilder::named("owl-sameAs-sym")
      .when(TriplePattern::new(var("x"), nn(owl::SAME_AS), var("y")))
      .then(TriplePattern::new(var("y"), nn(owl::SAME_AS), var("x")))
      .build()
      .unwrap(),
    // sameAs transitivity
    RuleBuilder::named("owl-sameAs-trans")
      .when(TriplePattern::new(var("x"), nn(owl::SAME_AS), var("y")))
      .when(TriplePattern::new(var("y"), nn(owl::SAME_AS), var("z")))
      .then(TriplePattern::new(var("x"), nn(owl::SAME_AS), var("z")))
      .build()
      .unwrap(),
    // symmetric property
    RuleBuilder::named("owl-symmetric")
      .when(TriplePattern::new(
        var("p"),
        pt(vocab::rdf::TYPE),
        nn(owl::SYMMETRIC_PROPERTY),
      ))
      .when(TriplePattern::new(var("x"), var("p"), var("y")))
      .then(TriplePattern::new(var("y"), var("p"), var("x")))
      .build()
      .unwrap(),
    // transitive property
    RuleBuilder::named("owl-transitive")
      .when(TriplePattern::new(
        var("p"),
        pt(vocab::rdf::TYPE),
        nn(owl::TRANSITIVE_PROPERTY),
      ))
      .when(TriplePattern::new(var("x"), var("p"), var("y")))
      .when(TriplePattern::new(var("y"), var("p"), var("z")))
      .then(TriplePattern::new(var("x"), var("p"), var("z")))
      .build()
      .unwrap(),
  ]
}

/// `s p o` with each position a variable (`?x`) or an IRI (anything else).
pub(super) fn tp(s: &str, p: &str, o: &str) -> TriplePattern {
  let t = |x: &str| x.strip_prefix('?').map_or_else(|| nn(x), var);
  TriplePattern::new(t(s), t(p), t(o))
}

/// `?n math:equalTo k`: matches `k` and `"k"^^xsd:nonNegativeInteger` alike.
fn equal_to(n: &str, k: i64) -> TriplePattern {
  TriplePattern::new(
    var(n),
    nn(&format!("{MATH_NS}equalTo")),
    PatternTerm::Concrete(Term::Literal(oxrdf::Literal::from(k))),
  )
}

/// `?n math:equalTo 1`.
fn is_one(n: &str) -> TriplePattern {
  equal_to(n, 1)
}

/// `?a log:notEqualTo ?b`: no reflexive `x owl:sameAs x` (eq-ref holds it).
pub(super) fn distinct(a: &str, b: &str) -> TriplePattern {
  tp(a, &format!("{LOG_NS}notEqualTo"), b)
}

/// OWL 2 RL/RDF rules, group A (W3C OWL 2 Profiles, tables 4-9): the
/// fixed-arity rules not covered by [`owl_simple_rules`] or by the indices.
/// One rule per W3C id, named by it, in table order:
/// prp-fp, prp-ifp, cls-svf1, cls-svf2, cls-avf, cls-hv1, cls-hv2, cls-maxc2,
/// cls-maxqc3, cls-maxqc4, scm-dom1, scm-dom2, scm-rng1, scm-rng2, scm-hv,
/// scm-svf1, scm-svf2, scm-avf1, scm-avf2.
///
/// dt-type1 / dt-type2 are skipped: the head subject of dt-type2 is a literal,
/// which a derived triple cannot hold (`resolve_subject`, `oxrdf::Triple`).
/// sameAs heads add `log:notEqualTo` so no reflexive sameAs is emitted.
///
/// ```
/// use retox::owl_rl_rules;
/// assert_eq!(owl_rl_rules().len(), 19);
/// ```
pub fn owl_rl_rules() -> Vec<Rule> {
  let (a, sc, sp) = (
    vocab::rdf::TYPE.as_str(),
    vocab::rdfs::SUB_CLASS_OF.as_str(),
    vocab::rdfs::SUB_PROPERTY_OF.as_str(),
  );
  let (dom, rng) = (vocab::rdfs::DOMAIN.as_str(), vocab::rdfs::RANGE.as_str());
  let rule = |name: &str, body: Vec<TriplePattern>, head: TriplePattern| {
    body.into_iter().fold(RuleBuilder::named(name), RuleBuilder::when).then(head).build().unwrap()
  };
  let same = |x: &str, y: &str| tp(x, owl::SAME_AS, y);
  vec![
    rule(
      SAME_AS_RULES[0],
      vec![tp("?p", a, owl::FUNCTIONAL_PROPERTY), tp("?x", "?p", "?y1"), tp("?x", "?p", "?y2"), distinct("?y1", "?y2")],
      same("?y1", "?y2"),
    ),
    rule(
      SAME_AS_RULES[1],
      vec![
        tp("?p", a, owl::INVERSE_FUNCTIONAL_PROPERTY),
        tp("?x1", "?p", "?y"),
        tp("?x2", "?p", "?y"),
        distinct("?x1", "?x2"),
      ],
      same("?x1", "?x2"),
    ),
    rule(
      "cls-svf1",
      vec![
        tp("?x", owl::SOME_VALUES_FROM, "?y"),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?u", "?p", "?v"),
        tp("?v", a, "?y"),
      ],
      tp("?u", a, "?x"),
    ),
    rule(
      "cls-svf2",
      vec![tp("?x", owl::SOME_VALUES_FROM, owl::THING), tp("?x", owl::ON_PROPERTY, "?p"), tp("?u", "?p", "?v")],
      tp("?u", a, "?x"),
    ),
    rule(
      VALUE_TYPING_RULES[0],
      vec![
        tp("?x", owl::ALL_VALUES_FROM, "?y"),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?v"),
      ],
      tp("?v", a, "?y"),
    ),
    rule(
      VALUE_TYPING_RULES[1],
      vec![tp("?x", owl::HAS_VALUE, "?y"), tp("?x", owl::ON_PROPERTY, "?p"), tp("?u", a, "?x")],
      tp("?u", "?p", "?y"),
    ),
    rule(
      "cls-hv2",
      vec![tp("?x", owl::HAS_VALUE, "?y"), tp("?x", owl::ON_PROPERTY, "?p"), tp("?u", "?p", "?y")],
      tp("?u", a, "?x"),
    ),
    rule(
      SAME_AS_RULES[2],
      vec![
        tp("?x", owl::MAX_CARDINALITY, "?n"),
        is_one("n"),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?y1"),
        tp("?u", "?p", "?y2"),
        distinct("?y1", "?y2"),
      ],
      same("?y1", "?y2"),
    ),
    rule(
      SAME_AS_RULES[3],
      vec![
        tp("?x", owl::MAX_QUALIFIED_CARDINALITY, "?n"),
        is_one("n"),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?x", owl::ON_CLASS, "?c"),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?y1"),
        tp("?y1", a, "?c"),
        tp("?u", "?p", "?y2"),
        tp("?y2", a, "?c"),
        distinct("?y1", "?y2"),
      ],
      same("?y1", "?y2"),
    ),
    rule(
      SAME_AS_RULES[4],
      vec![
        tp("?x", owl::MAX_QUALIFIED_CARDINALITY, "?n"),
        is_one("n"),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?x", owl::ON_CLASS, owl::THING),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?y1"),
        tp("?u", "?p", "?y2"),
        distinct("?y1", "?y2"),
      ],
      same("?y1", "?y2"),
    ),
    rule("scm-dom1", vec![tp("?p", dom, "?c1"), tp("?c1", sc, "?c2")], tp("?p", dom, "?c2")),
    rule("scm-dom2", vec![tp("?p2", dom, "?c"), tp("?p1", sp, "?p2")], tp("?p1", dom, "?c")),
    rule("scm-rng1", vec![tp("?p", rng, "?c1"), tp("?c1", sc, "?c2")], tp("?p", rng, "?c2")),
    rule("scm-rng2", vec![tp("?p2", rng, "?c"), tp("?p1", sp, "?p2")], tp("?p1", rng, "?c")),
    rule(
      "scm-hv",
      vec![
        tp("?c1", owl::HAS_VALUE, "?i"),
        tp("?c1", owl::ON_PROPERTY, "?p1"),
        tp("?c2", owl::HAS_VALUE, "?i"),
        tp("?c2", owl::ON_PROPERTY, "?p2"),
        tp("?p1", sp, "?p2"),
      ],
      tp("?c1", sc, "?c2"),
    ),
    rule(
      "scm-svf1",
      vec![
        tp("?c1", owl::SOME_VALUES_FROM, "?y1"),
        tp("?c1", owl::ON_PROPERTY, "?p"),
        tp("?c2", owl::SOME_VALUES_FROM, "?y2"),
        tp("?c2", owl::ON_PROPERTY, "?p"),
        tp("?y1", sc, "?y2"),
      ],
      tp("?c1", sc, "?c2"),
    ),
    rule(
      "scm-svf2",
      vec![
        tp("?c1", owl::SOME_VALUES_FROM, "?y"),
        tp("?c1", owl::ON_PROPERTY, "?p1"),
        tp("?c2", owl::SOME_VALUES_FROM, "?y"),
        tp("?c2", owl::ON_PROPERTY, "?p2"),
        tp("?p1", sp, "?p2"),
      ],
      tp("?c1", sc, "?c2"),
    ),
    rule(
      "scm-avf1",
      vec![
        tp("?c1", owl::ALL_VALUES_FROM, "?y1"),
        tp("?c1", owl::ON_PROPERTY, "?p"),
        tp("?c2", owl::ALL_VALUES_FROM, "?y2"),
        tp("?c2", owl::ON_PROPERTY, "?p"),
        tp("?y1", sc, "?y2"),
      ],
      tp("?c1", sc, "?c2"),
    ),
    // Reversed per W3C: a subproperty's allValuesFrom is the weaker restriction.
    rule(
      "scm-avf2",
      vec![
        tp("?c1", owl::ALL_VALUES_FROM, "?y"),
        tp("?c1", owl::ON_PROPERTY, "?p1"),
        tp("?c2", owl::ALL_VALUES_FROM, "?y"),
        tp("?c2", owl::ON_PROPERTY, "?p2"),
        tp("?p1", sp, "?p2"),
      ],
      tp("?c2", sc, "?c1"),
    ),
  ]
}

/// Existential variable of an inconsistency report node.
const REPORT_VAR: &str = "report";

/// A rule concluding `false` (OWL 2 RL): it derives the report node `_:sk`
/// (Skolem, one per rule and values of `terms`) with `incons:rule "name"` and
/// `incons:term{i}` per offending term, in order. Generic over the body, so
/// path (list) bodies can reuse it.
pub fn inconsistency_rule(name: &str, body: Vec<Condition>, terms: &[&str]) -> Rule {
  report_rule(name, name, body, terms.iter().map(|t| var(t)).collect())
}

/// [`inconsistency_rule`] named `name` reporting W3C id `id` (`incons:rule`),
/// with head terms that may be concrete (a list member of a generated rule).
pub(crate) fn report_rule(name: &str, id: &str, body: Vec<Condition>, terms: Vec<PatternTerm>) -> Rule {
  let r = Variable::new(REPORT_VAR);
  let head = |p: oxrdf::NamedNode, o: PatternTerm| TriplePattern::new(PatternTerm::Variable(r.clone()), pt(p.as_ref()), o);
  let rule_lit = PatternTerm::Concrete(Term::Literal(oxrdf::Literal::new_simple_literal(id)));
  let b = body.into_iter().fold(RuleBuilder::named(name).exists(r.clone()), RuleBuilder::when);
  let b = b.then(head(NamedNode::new_unchecked(incons::RULE), rule_lit));
  terms
    .into_iter()
    .enumerate()
    .fold(b, |b, (i, t)| b.then(head(incons::term(i + 1), t)))
    .build()
    .unwrap()
}

// W3C ids of the OWL 2 RL rules with a `false` head (fixed arity) ...
pub const EQ_DIFF1: &str = "eq-diff1";
pub const PRP_IRP: &str = "prp-irp";
pub const PRP_ASYP: &str = "prp-asyp";
pub const PRP_PDW: &str = "prp-pdw";
pub const PRP_NPA1: &str = "prp-npa1";
pub const PRP_NPA2: &str = "prp-npa2";
pub const CLS_NOTHING2: &str = "cls-nothing2";
pub const CLS_COM: &str = "cls-com";
pub const CLS_MAXC1: &str = "cls-maxc1";
pub const CLS_MAXQC1: &str = "cls-maxqc1";
pub const CLS_MAXQC2: &str = "cls-maxqc2";
pub const CAX_DW: &str = "cax-dw";
pub const DT_NOT_TYPE: &str = "dt-not-type";
// ... and of the rules over rdf:List axioms, generated per axiom by `rules::owl_lists`.
pub const PRP_SPO2: &str = "prp-spo2";
pub const CLS_INT1: &str = "cls-int1";
pub const CLS_INT2: &str = "cls-int2";
pub const SCM_INT: &str = "scm-int";
pub const CLS_UNI: &str = "cls-uni";
pub const SCM_UNI: &str = "scm-uni";
pub const CLS_OO: &str = "cls-oo";
pub const PRP_KEY: &str = "prp-key";
pub const PRP_ADP: &str = "prp-adp";
pub const CAX_ADC: &str = "cax-adc";
pub const EQ_DIFF2: &str = "eq-diff2";
pub const EQ_DIFF3: &str = "eq-diff3";

/// W3C ids of the OWL 2 RL rules over rdf:List axioms (`rules::owl_lists`).
pub const OWL_LIST_RULES: [&str; 12] = [
  PRP_SPO2, CLS_INT1, CLS_INT2, SCM_INT, CLS_UNI, SCM_UNI, CLS_OO, PRP_KEY, PRP_ADP, CAX_ADC, EQ_DIFF2, EQ_DIFF3,
];

/// How a report rule's rules are built: one fixed rule
/// ([`owl_inconsistency_rules`]) or generated per list axiom (`rules::owl_lists`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReportKind {
  FixedBody,
  List,
}

/// One OWL 2 RL rule with a `false` head: its report's term names (W3C role
/// order, the single source of report term order) and the two roles that are
/// interchangeable (the axiom is symmetric: swapping them reports the same
/// violation), named by variable, never by position.
pub(crate) struct ReportRule {
  pub id: &'static str,
  pub terms: &'static [&'static str],
  pub symmetric: Option<(&'static str, &'static str)>,
  pub kind: ReportKind,
}

const fn row(
  id: &'static str,
  terms: &'static [&'static str],
  symmetric: Option<(&'static str, &'static str)>,
  kind: ReportKind,
) -> ReportRule {
  ReportRule { id, terms, symmetric, kind }
}

/// Every report rule: fixed-arity ones in [`owl_inconsistency_rules`] order, then the list ones.
pub(crate) const REPORT_RULES: &[ReportRule] = {
  use ReportKind::{FixedBody as F, List as L};
  &[
    row(EQ_DIFF1, &["x", "y"], Some(("x", "y")), F),
    row(PRP_IRP, &["p", "x"], None, F),
    row(PRP_ASYP, &["p", "x", "y"], Some(("x", "y")), F),
    row(PRP_PDW, &["p1", "p2", "x", "y"], Some(("p1", "p2")), F),
    row(PRP_NPA1, &["x", "p", "i1", "i2"], None, F),
    row(PRP_NPA2, &["x", "p", "i", "lt"], None, F),
    row(CLS_NOTHING2, &["x"], None, F),
    row(CLS_COM, &["c1", "c2", "x"], Some(("c1", "c2")), F),
    row(CLS_MAXC1, &["x", "p", "u", "y"], None, F),
    row(CLS_MAXQC1, &["x", "p", "c", "u", "y"], None, F),
    row(CLS_MAXQC2, &["x", "p", "u", "y"], None, F),
    row(CAX_DW, &["c1", "c2", "x"], Some(("c1", "c2")), F),
    row(DT_NOT_TYPE, &["lt", "dt"], None, F),
    row(PRP_ADP, &["p1", "p2", "u", "w"], Some(("p1", "p2")), L),
    row(CAX_ADC, &["c1", "c2", "z"], Some(("c1", "c2")), L),
    row(EQ_DIFF2, &["x", "y"], Some(("x", "y")), L),
    row(EQ_DIFF3, &["x", "y"], Some(("x", "y")), L),
  ]
};

/// The [`REPORT_RULES`] row of `id`.
pub(crate) fn report_row(id: &str) -> Option<&'static ReportRule> {
  REPORT_RULES.iter().find(|r| r.id == id)
}

/// Positions, in the report's term list, of the two interchangeable roles of
/// `rule` (e.g. prp-asyp -> `(1, 2)`), or `None`.
pub fn symmetric_roles(rule: &str) -> Option<(usize, usize)> {
  let row = report_row(rule)?;
  let (a, b) = row.symmetric?;
  Some((row.terms.iter().position(|t| *t == a)?, row.terms.iter().position(|t| *t == b)?))
}

/// OWL 2 RL/RDF rules whose W3C head is `false` (fixed arity, W3C OWL 2
/// Profiles §4.3 tables 4-9), as [`inconsistency_rule`]s, one per W3C id in
/// [`REPORT_RULES`] order: eq-diff1, prp-irp, prp-asyp, prp-pdw,
/// prp-npa1, prp-npa2, cls-nothing2, cls-com, cls-maxc1, cls-maxqc1,
/// cls-maxqc2, cax-dw, dt-not-type. The list-based ones (prp-adp, cax-adc,
/// eq-diff2/3) are generated per axiom by `rules::owl_lists`.
///
/// ```
/// assert_eq!(retox::owl_inconsistency_rules().len(), 13);
/// ```
pub fn owl_inconsistency_rules() -> Vec<Rule> {
  let a = vocab::rdf::TYPE.as_str();
  let body = |id: &str| -> Vec<TriplePattern> {
    match id {
      EQ_DIFF1 => vec![tp("?x", owl::SAME_AS, "?y"), tp("?x", owl::DIFFERENT_FROM, "?y")],
      PRP_IRP => vec![tp("?p", a, owl::IRREFLEXIVE_PROPERTY), tp("?x", "?p", "?x")],
      PRP_ASYP => vec![tp("?p", a, owl::ASYMMETRIC_PROPERTY), tp("?x", "?p", "?y"), tp("?y", "?p", "?x")],
      PRP_PDW => vec![tp("?p1", owl::PROPERTY_DISJOINT_WITH, "?p2"), tp("?x", "?p1", "?y"), tp("?x", "?p2", "?y")],
      PRP_NPA1 => vec![
        tp("?x", owl::SOURCE_INDIVIDUAL, "?i1"),
        tp("?x", owl::ASSERTION_PROPERTY, "?p"),
        tp("?x", owl::TARGET_INDIVIDUAL, "?i2"),
        tp("?i1", "?p", "?i2"),
      ],
      PRP_NPA2 => vec![
        tp("?x", owl::SOURCE_INDIVIDUAL, "?i"),
        tp("?x", owl::ASSERTION_PROPERTY, "?p"),
        tp("?x", owl::TARGET_VALUE, "?lt"),
        tp("?i", "?p", "?lt"),
      ],
      CLS_NOTHING2 => vec![tp("?x", a, owl::NOTHING)],
      CLS_COM => vec![tp("?c1", owl::COMPLEMENT_OF, "?c2"), tp("?x", a, "?c1"), tp("?x", a, "?c2")],
      CLS_MAXC1 => vec![
        tp("?x", owl::MAX_CARDINALITY, "?n"),
        equal_to("n", 0),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?y"),
      ],
      CLS_MAXQC1 => vec![
        tp("?x", owl::MAX_QUALIFIED_CARDINALITY, "?n"),
        equal_to("n", 0),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?x", owl::ON_CLASS, "?c"),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?y"),
        tp("?y", a, "?c"),
      ],
      CLS_MAXQC2 => vec![
        tp("?x", owl::MAX_QUALIFIED_CARDINALITY, "?n"),
        equal_to("n", 0),
        tp("?x", owl::ON_PROPERTY, "?p"),
        tp("?x", owl::ON_CLASS, owl::THING),
        tp("?u", a, "?x"),
        tp("?u", "?p", "?y"),
      ],
      CAX_DW => vec![tp("?c1", owl::DISJOINT_WITH, "?c2"), tp("?x", a, "?c1"), tp("?x", a, "?c2")],
      // ponytail: `?s ?p ?lt` is an all-wildcard alpha (every triple); a
      // literal-only alpha test if it shows on large deployments.
      DT_NOT_TYPE => vec![tp("?s", "?p", "?lt"), tp("?lt", ILL_TYPED_IRI, "?dt")],
      _ => unreachable!("{id}"),
    }
  };
  REPORT_RULES
    .iter()
    .filter(|r| r.kind == ReportKind::FixedBody)
    .map(|r| inconsistency_rule(r.id, body(r.id).into_iter().map(Condition::from).collect(), r.terms))
    .collect()
}

#[cfg(test)]
mod filter_tests {
  use super::*;

  #[test]
  fn rule_kept_filters_only_domain_range() {
    assert!(!rule_kept(false, "rdfs2-domain"));
    assert!(!rule_kept(false, "rdfs3-range"));
    assert!(rule_kept(true, "rdfs2-domain"));
    assert!(rule_kept(false, "n3_rule_0"));
    assert!(!rule_kept(false, VALUE_TYPING_RULES[0]));
    assert!(!rule_kept(false, VALUE_TYPING_RULES[1]));
    assert!(rule_kept(false, "cls-svf1"));
    assert!(rule_kept(true, VALUE_TYPING_RULES[0]));
    assert!(SAME_AS_RULES.iter().all(|n| !rule_kept(false, n) && rule_kept(true, n)));
  }

  #[test]
  fn owl_rl_rule_names_are_w3c_ids() {
    let names: Vec<String> = owl_rl_rules().into_iter().map(|r| r.name.to_string()).collect();
    let want = [
      "prp-fp", "prp-ifp", "cls-svf1", "cls-svf2", "cls-avf", "cls-hv1", "cls-hv2", "cls-maxc2", "cls-maxqc3",
      "cls-maxqc4", "scm-dom1", "scm-dom2", "scm-rng1", "scm-rng2", "scm-hv", "scm-svf1", "scm-svf2", "scm-avf1",
      "scm-avf2",
    ];
    assert_eq!(names, want);
  }

  #[test]
  fn domain_range_names_exist_in_rdfs_rules() {
    let names: Vec<_> = rdfs_rules().iter().map(|r| r.name.clone()).collect();
    for n in DOMAIN_RANGE_RULES {
      assert!(names.iter().any(|x| x == n), "{n}");
    }
  }

  #[test]
  fn profile_flags_cases() {
    assert_eq!(profile_flags(""), (true, false));
    assert_eq!(profile_flags("rdfs,owl"), (true, true));
    assert_eq!(profile_flags("owl"), (false, true));
    assert_eq!(profile_flags("none"), (false, false));
  }

  #[test]
  fn owl_inconsistency_rule_names_are_w3c_ids() {
    let names: Vec<String> = owl_inconsistency_rules().into_iter().map(|r| r.name).collect();
    let want = [
      "eq-diff1", "prp-irp", "prp-asyp", "prp-pdw", "prp-npa1", "prp-npa2", "cls-nothing2", "cls-com", "cls-maxc1",
      "cls-maxqc1", "cls-maxqc2", "cax-dw", "dt-not-type",
    ];
    assert_eq!(names, want);
    assert!(names.iter().all(|n| rule_kept(false, n)));
  }

  #[test]
  fn symmetric_roles_by_name() {
    assert_eq!(symmetric_roles("eq-diff1"), Some((0, 1)));
    assert_eq!(symmetric_roles("prp-asyp"), Some((1, 2)));
    assert_eq!(symmetric_roles("prp-pdw"), Some((0, 1)));
    assert_eq!(symmetric_roles("cax-dw"), Some((0, 1)));
    assert_eq!(symmetric_roles("cls-com"), Some((0, 1)));
    assert_eq!(symmetric_roles(CAX_ADC), Some((0, 1)));
    for row in REPORT_RULES {
      assert_eq!(symmetric_roles(row.id).is_some(), row.symmetric.is_some(), "{}", row.id);
    }
  }

  #[test]
  fn report_rows_consistent() {
    let mut seen = std::collections::HashSet::new();
    for row in REPORT_RULES {
      assert!(seen.insert(row.id), "dup {}", row.id);
      if let Some((a, b)) = row.symmetric {
        assert!(row.terms.contains(&a) && row.terms.contains(&b), "{}", row.id);
      }
      if row.kind == ReportKind::List {
        assert!(OWL_LIST_RULES.contains(&row.id), "{}", row.id);
      }
    }
    for id in [PRP_ADP, CAX_ADC, EQ_DIFF2, EQ_DIFF3] {
      assert!(report_row(id).is_some_and(|r| r.kind == ReportKind::List), "{id}");
    }
    let fixed = REPORT_RULES.iter().filter(|r| r.kind == ReportKind::FixedBody).count();
    assert_eq!(fixed, owl_inconsistency_rules().len());
  }
}
