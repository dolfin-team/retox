pub mod ast;
pub mod lexer;
pub mod loader;

#[allow(unused)]
include!(concat!(env!("OUT_DIR"), "/rules/n3/n3.rs"));

#[cfg(test)]
mod tests {
  use super::loader::load_n3_rules_from_str;

  #[test]
  fn test_parse_n3_rules() {
    let input = r#"
            @prefix ex: <http://example.org/> .

            {
                ?x ex:parent ?y .
                ?y ex:brother ?z .
            } => {
                ?x ex:uncle ?z .
            } .
        "#;

    let (rules, _facts) = load_n3_rules_from_str(input).unwrap();
    assert_eq!(rules.len(), 1);
    assert_eq!(rules[0].name, "n3_rule_1");
    assert_eq!(rules[0].conditions.len(), 2);
    assert_eq!(rules[0].conclusions.len(), 1);
  }

  #[test]
  fn test_multiple_rules() {
    let input = r#"
            @prefix ex: <http://example.org/> .
            @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .

            { ?x ex:parent ?y . ?y ex:parent ?z . }
            => { ?x ex:grandparent ?z . } .

            { ?x ex:hasPet ?y . }
            => { ?x rdf:type ex:PetOwner . } .
        "#;

    let (rules, _facts) = load_n3_rules_from_str(input).unwrap();
    assert_eq!(rules.len(), 2);
  }

  #[test]
  fn test_a_keyword() {
    let input = r#"
            @prefix ex: <http://example.org/> .

            { ?x a ex:Dog . }
            => { ?x a ex:Animal . } .
        "#;

    let (rules, _facts) = load_n3_rules_from_str(input).unwrap();
    assert_eq!(rules.len(), 1);
    // 'a' should resolve to rdf:type
  }

  const Q: &str = "@prefix : <http://example.org/> .
    @prefix log: <http://www.w3.org/2000/10/swap/log#> .
    @prefix list: <http://www.w3.org/2000/10/swap/list#> .
    @prefix math: <http://www.w3.org/2000/10/swap/math#> .";

  fn load(body: &str) -> Result<crate::Rule, String> {
    load_n3_rules_from_str(&format!("{Q}\n{{ {body} }} => {{ ?c a :Flag }} ."))
      .map(|(mut r, _)| r.remove(0))
      .map_err(|e| e.to_string())
  }

  #[test]
  fn quantifier_shapes_load() {
    use crate::Condition;
    let r = load("?c a :Customer . ?_scope log:notIncludes { ?r :customer ?c . } .").unwrap();
    assert!(matches!(&r.conditions[1], Condition::NotIncludes { formula } if formula.len() == 1));

    let r = load("?c a :Customer . ( ?r { ?r :customer ?c . } ?_v1 ) log:collectAllIn ?_scope . \
                  ?_v1 list:length ?_v2 . ?_v2 math:notLessThan 2 .")
    .unwrap();
    assert_eq!(r.conditions.len(), 3, "collectAllIn + list:length fuse into one Aggregate");
    assert!(
      matches!(&r.conditions[1], Condition::Aggregate { op: crate::AggOp::Count, select, .. } if select.0 == "r")
    );

    let r = load("?c a :Customer . ( { ?r :customer ?c } { ?r a :Late } ) log:forAllIn ?_scope .").unwrap();
    assert!(matches!(&r.conditions[1], Condition::ForAll { domain, body } if domain.len() == 1 && body.len() == 1));
    assert!(r.is_non_monotonic());
  }

  #[test]
  fn quantifier_load_errors() {
    for (body, needle) in [
      ("?c a :C . :kb log:notIncludes { ?c :p ?x } .", "unbound variable"),
      ("?c a :C . ?c log:notIncludes { ?c :p ?x } .", "must be unbound"),
      ("?c a :C . ( ?r { ?r :p ?c } ?l ) log:collectAllIn ?s .", "list:length"),
      ("?c a :C . ?l list:length ?n .", "no log:collectAllIn"),
      ("?c a :C . ( ?r { ?r :p ?c } ?l ) log:collectAllIn ?s . ?l list:length ?n . ?l :q ?c .", "list values"),
      ("?c :p { ?c :q ?x } .", "formula"),
    ] {
      let err = load(body).expect_err(body);
      assert!(err.contains(needle), "{body}: {err}");
    }
  }

  #[test]
  fn forward_engine_rejects_quantified_rules() {
    let r = load("?c a :C . ?_scope log:notIncludes { ?c :p ?x } .").unwrap();
    let err = crate::ForwardChainEngine::with_rules(vec![r]).err().expect("must reject");
    assert!(err.to_string().contains("stratified"), "{err}");
  }

  // ---- property paths ----

  use crate::rules::path::PropertyPath as P;

  fn n(l: &str) -> oxrdf::NamedNode {
    oxrdf::NamedNode::new(format!("http://example.org/{l}")).unwrap()
  }
  fn i(l: &str) -> P {
    P::Iri(n(l))
  }
  fn b(p: P) -> Box<P> {
    Box::new(p)
  }

  /// The path of `?x <path> ?y`, with `?x` bound by `?x a :T`.
  fn path(p: &str) -> P {
    let r = load_n3_rules_from_str(&format!("{Q}\n{{ ?x a :T . ?x {p} ?y }} => {{ ?x :r ?y }} ."))
      .unwrap_or_else(|e| panic!("{p}: {e}"))
      .0
      .remove(0);
    match &r.conditions[1] {
      crate::Condition::Path { path, .. } => path.expr.clone(),
      other => panic!("{p}: expected a Path, got {other:?}"),
    }
  }

  #[test]
  fn path_operators_parse() {
    let ty = P::Iri(oxrdf::NamedNode::new("http://www.w3.org/1999/02/22-rdf-syntax-ns#type").unwrap());
    for (src, want) in [
      ("^:p", P::Inverse(b(i("p")))),
      (":p/:q", P::Seq(vec![i("p"), i("q")])),
      (":p/:q/:s", P::Seq(vec![i("p"), i("q"), i("s")])),
      (":p|:q", P::Alt(vec![i("p"), i("q")])),
      (":p+", P::OneOrMore(b(i("p")))),
      (":p*", P::ZeroOrMore(b(i("p")))),
      (":p?", P::ZeroOrOne(b(i("p")))),
      ("^:p+", P::Inverse(b(P::OneOrMore(b(i("p")))))),
      ("!:p", P::NegSet { fwd: vec![n("p")], inv: vec![] }),
      ("!(:p)", P::NegSet { fwd: vec![n("p")], inv: vec![] }),
      ("!(:p|^:q)", P::NegSet { fwd: vec![n("p")], inv: vec![n("q")] }),
      ("(:p|:q)/:r", P::Seq(vec![P::Alt(vec![i("p"), i("q")]), i("r")])),
      ("<http://example.org/p>+", P::OneOrMore(b(i("p")))),
      ("a/:sub*", P::Seq(vec![ty, P::ZeroOrMore(b(i("sub")))])),
      (
        "(:brotherOf/(:fatherOf|:motherOf))|(:fatherOf|:cousinOf)",
        P::Alt(vec![
          P::Seq(vec![i("brotherOf"), P::Alt(vec![i("fatherOf"), i("motherOf")])]),
          P::Alt(vec![i("fatherOf"), i("cousinOf")]),
        ]),
      ),
    ] {
      assert_eq!(path(src), want, "{src}");
      assert_eq!(path(&want.to_string()), want, "round-trip {want}");
    }
  }

  #[test]
  fn path_question_before_variable() {
    // `?` followed by a space then `?me`: ZeroOrOne, then the object variable.
    let r = load_n3_rules_from_str(&format!("{Q}\n{{ ?x a :T . ?x :p? ?me }} => {{ ?x :r ?me }} ."))
      .unwrap()
      .0
      .remove(0);
    let crate::Condition::Path { path, object, .. } = &r.conditions[1] else { panic!("{r:?}") };
    assert_eq!(path.expr, P::ZeroOrOne(b(i("p"))));
    assert_eq!(object, &crate::PatternTerm::Variable(crate::Variable::new("me")));
  }

  #[test]
  fn plain_verbs_stay_patterns() {
    use crate::Condition;
    let r = load_n3_rules_from_str(&format!("{Q}\n{{ ?x :p ?y . ?x a :C . ?x (:p) ?y }} => {{ ?x :r ?y }} ."))
      .unwrap()
      .0
      .remove(0);
    assert!(r.conditions.iter().all(|c| matches!(c, Condition::Pattern(_))), "{r:?}");
    // Subject collections and typed literals still parse.
    load("?c a :C . ( 1 2 ) math:sum ?s . ?c :v \"3\"^^:T .").unwrap();
  }

  #[test]
  fn path_load_errors() {
    for (src, needle) in [
      ("{ ?x :p ?y } => { ?x :p+ ?y } .", "property path not allowed in rule head"),
      ("{ ?x :p* ?y } => { ?x :r ?y } .", "nullable property path"),
      (":a :p+ :b .", "property path"),
    ] {
      let err = load_n3_rules_from_str(&format!("{Q}\n{src}")).expect_err(src).to_string();
      assert!(err.contains(needle), "{src}: {err}");
    }
  }
}
