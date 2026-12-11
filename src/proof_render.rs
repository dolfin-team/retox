//! Text rendering of `explain` proof trees, one line per node with its kind
//! tag right-aligned in one column:
//!
//! ```text
//! :alice rdf:type :Animal           [closure subClassOf]
//! ├─ :alice rdf:type :Dog           [file pets.ttl]
//! └─ :Dog ⊑ :Mammal ⊑ :Animal
//!    ├─ :Dog rdfs:subClassOf :Mammal     [file zoo.ttl]
//!    └─ :Mammal rdfs:subClassOf :Animal  [file zoo.ttl]
//! ```
//!
//! A clock-dependent rule's tag is followed by [`CLOCK_TAG`]:
//! `[rule r ?x=:p] [clock]`.

use oxrdf::{GraphName, Term, Triple};

use crate::engine::explain::{ClosureKind, Justification, Proof};
use crate::engine::origin::Origin;
use crate::model::prefix_map::PrefixMap;
use crate::owl;

/// Marker appended to rule lines of clock-dependent rules.
pub const CLOCK_TAG: &str = "[clock]";

/// Spaces between the widest line and the tag column.
const TAG_GAP: usize = 2;

/// One rendered node before layout.
struct Node {
  label: String,
  tag: Option<String>,
  kids: Vec<Node>,
}

/// `proof` as a tree, IRIs compacted with `prefixes`, `Fact` leaves labelled
/// with `origin` of their graph. No trailing newline; deterministic.
pub fn render_proof(
  proof: &Proof,
  prefixes: &PrefixMap,
  origin: &dyn Fn(&GraphName) -> Origin,
) -> String {
  let root = node(proof, prefixes, origin);
  let mut lines = vec![(root.label.clone(), root.tag.clone())];
  layout(&root, "", &mut lines);
  align(lines)
}

/// One laid-out line: left part (branch prefix + label), optional right tag.
pub(crate) type Line = (String, Option<String>);

/// Prefix of a child line under a parent whose continuation prefix is `pre`.
pub(crate) fn branch(pre: &str, last: bool) -> String {
  format!("{pre}{}", if last { "└─ " } else { "├─ " })
}

/// Continuation prefix for the lines below a child (its sub-lines and kids).
pub(crate) fn cont(pre: &str, last: bool) -> String {
  format!("{pre}{}", if last { "   " } else { "│  " })
}

/// `lines` joined, tags aligned in one column after the widest left part.
/// No trailing newline; a line without tag gets no padding and may be wider.
pub(crate) fn align(lines: Vec<Line>) -> String {
  // chars(), not len(): `├ ─ ⊑ ✗` are multi-byte.
  // Untagged lines (long summaries) do not push the column.
  let col = lines
    .iter()
    .filter(|(_, t)| t.is_some())
    .map(|(l, _)| l.chars().count())
    .max()
    .unwrap_or(0)
    + TAG_GAP;
  lines
    .into_iter()
    .map(|(left, tag)| match tag {
      Some(t) => format!("{left}{}{t}", " ".repeat(col - left.chars().count())),
      None => left,
    })
    .collect::<Vec<_>>()
    .join("\n")
}

fn layout(n: &Node, pre: &str, out: &mut Vec<Line>) {
  for (i, k) in n.kids.iter().enumerate() {
    let last = i + 1 == n.kids.len();
    out.push((format!("{}{}", branch(pre, last), k.label), k.tag.clone()));
    layout(k, &cont(pre, last), out);
  }
}

fn node(p: &Proof, px: &PrefixMap, origin: &dyn Fn(&GraphName) -> Origin) -> Node {
  let fact = || {
    p.fact
      .as_ref()
      .map(|t| px.compact_triple(t))
      .unwrap_or_default()
  };
  let sub = |ps: &[Proof]| ps.iter().map(|k| node(k, px, origin)).collect::<Vec<_>>();
  let (label, tag, kids) = match &p.justification {
    Justification::Fact { graph } => (fact(), format!("[{}]", origin(graph)), vec![]),
    Justification::Rule {
      name,
      bindings,
      premises,
      clock_dependent,
    } => {
      let clock = if *clock_dependent { format!(" {CLOCK_TAG}") } else { String::new() };
      (fact(), format!("[rule {name}{}]{clock}", binds(bindings, px)), sub(premises))
    }
    Justification::Closure {
      kind,
      witness,
      steps,
    } => {
      let mut kids: Vec<Node> = witness.iter().map(|w| node(w, px, origin)).collect();
      match steps.as_slice() {
        [_, _, ..] => kids.push(Node {
          label: chain(*kind, steps, px),
          tag: None,
          kids: sub(steps),
        }),
        _ => kids.extend(sub(steps)),
      }
      (fact(), format!("[closure {}]", closure_name(*kind)), kids)
    }
    Justification::Builtin { call, outcome } => {
      (call.clone(), format!("[builtin {outcome}]"), vec![])
    }
    Justification::NotIncludes { formula, bindings } => (
      format!("not {formula}"),
      format!("[not{}]", binds(bindings, px)),
      vec![],
    ),
    Justification::Aggregate { op, values, result } => {
      let vs: Vec<_> = values.iter().map(|v| px.compact_term(v)).collect();
      (
        format!("{op}({}) = {}", vs.join(", "), px.compact_term(result)),
        format!("[aggregate {op}]"),
        vec![],
      )
    }
    Justification::Path { path, steps } => (path.clone(), "[path]".into(), sub(steps)),
    Justification::ForAll { bindings } => (
      "forAll".into(),
      format!("[forall{}]", binds(bindings, px)),
      vec![],
    ),
    Justification::Unexplained { reason } => (fact(), format!("[unexplained: {reason}]"), vec![]),
  };
  Node {
    label,
    tag: Some(tag),
    kids,
  }
}

/// ` ?a=:x ?b=:y`, sorted by variable name.
fn binds(bindings: &[(String, Term)], px: &PrefixMap) -> String {
  let mut b: Vec<_> = bindings.iter().collect();
  b.sort_by(|x, y| x.0.cmp(&y.0));
  b.iter()
    .map(|(v, t)| format!(" ?{v}={}", px.compact_term(t)))
    .collect()
}

/// The grouping line of a closure chain: `:Dog ⊑ :Mammal ⊑ :Animal`. A step
/// may run backwards (`:D owl:equivalentClass :C` for `:C ⊑ :D`): each step
/// adds the endpoint it does not share with the previous node, and an
/// `owl:equivalentClass` step joins with ` ≡ `.
fn chain(kind: ClosureKind, steps: &[Proof], px: &PrefixMap) -> String {
  let sym = match kind {
    ClosureKind::SubClassOf | ClosureKind::SubPropertyOf | ClosureKind::TypeHierarchy => " ⊑ ",
    ClosureKind::SameAs => " = ",
    ClosureKind::InverseOf => " ↔ ",
  };
  let facts: Vec<&Triple> = steps.iter().filter_map(|s| s.fact.as_ref()).collect();
  let Some(first) = facts.first() else { return String::new() };
  let ends = |t: &Triple| -> (Term, Term) { (t.subject.clone().into(), t.object.clone()) };
  let (s0, o0) = ends(first);
  // Start from the end of step 1 that step 2 does not touch.
  let starts_at_object = facts.get(1).is_some_and(|t| {
    let (s1, o1) = ends(t);
    (s0 == s1 || s0 == o1) && o0 != s1 && o0 != o1
  });
  let mut last = if starts_at_object { o0 } else { s0 };
  let mut out = px.compact_term(&last);
  for t in facts {
    let (s, o) = ends(t);
    let next = if s == last { o } else if o == last { s } else { o };
    out.push_str(if t.predicate.as_str() == owl::EQUIVALENT_CLASS { " ≡ " } else { sym });
    out.push_str(&px.compact_term(&next));
    last = next;
  }
  out
}

fn closure_name(kind: ClosureKind) -> &'static str {
  match kind {
    ClosureKind::SubClassOf => "subClassOf",
    ClosureKind::SubPropertyOf => "subPropertyOf",
    ClosureKind::SameAs => "sameAs",
    ClosureKind::InverseOf => "inverseOf",
    ClosureKind::TypeHierarchy => "typeHierarchy",
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::engine::origin::GraphOrigins;
  use oxrdf::NamedNode;

  const Z: &str = "http://zoo.example/";
  const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
  const SUB: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";

  fn nn(s: &str) -> NamedNode {
    NamedNode::new(if s.starts_with("http") {
      s.to_string()
    } else {
      format!("{Z}{s}")
    })
    .unwrap()
  }
  fn t(s: &str, p: &str, o: &str) -> Triple {
    Triple::new(nn(s), nn(p), nn(o))
  }
  fn graph(g: &str) -> GraphName {
    GraphName::NamedNode(NamedNode::new(format!("urn:g:{g}")).unwrap())
  }
  fn leaf(f: Triple, g: &str) -> Proof {
    Proof {
      fact: Some(f),
      justification: Justification::Fact { graph: graph(g) },
    }
  }

  #[test]
  fn chain_names_equivalence_steps_either_direction() {
    let mut px = PrefixMap::new();
    px.add("", Z);
    let eqc = owl::EQUIVALENT_CLASS;
    for first in [t("A", eqc, "B"), t("B", eqc, "A")] {
      let steps = [leaf(first, "zoo"), leaf(t("B", SUB, "C"), "zoo")];
      assert_eq!(chain(ClosureKind::TypeHierarchy, &steps, &px), ":A ≡ :B ⊑ :C");
    }
    // A single backwards step still reads from its subject.
    assert_eq!(chain(ClosureKind::TypeHierarchy, &[leaf(t("D", eqc, "C"), "zoo")], &px), ":D ≡ :C");
  }

  #[test]
  fn explain_render_snapshot() {
    let mut px = PrefixMap::new();
    px.add("", Z);
    let mut origins = GraphOrigins::default();
    origins.insert("urn:g:zoo", Origin::File("zoo.ttl".into()));
    origins.insert("urn:g:pets", Origin::Mapping("data/pets.csv".into()));
    let rule = Proof {
      fact: Some(t("alice", "likes", "bob")),
      justification: Justification::Rule {
        name: "r1".into(),
        // Reverse order: the renderer sorts.
        bindings: vec![
          ("y".into(), nn("bob").into()),
          ("x".into(), nn("alice").into()),
        ],
        premises: vec![leaf(t("alice", "knows", "bob"), "zoo")],
        clock_dependent: false,
      },
    };
    let proof = Proof {
      fact: Some(t("alice", RDF_TYPE, "Animal")),
      justification: Justification::Closure {
        kind: ClosureKind::SubClassOf,
        witness: Some(Box::new(Proof {
          fact: Some(t("alice", RDF_TYPE, "Dog")),
          justification: Justification::Rule {
            name: "r0".into(),
            bindings: vec![],
            premises: vec![leaf(t("alice", RDF_TYPE, "Dog"), "pets"), rule],
            clock_dependent: false,
          },
        })),
        steps: vec![
          leaf(t("Dog", SUB, "Mammal"), "zoo"),
          leaf(t("Mammal", SUB, "Animal"), "zoo"),
        ],
      },
    };
    let out = render_proof(&proof, &px, &|g| origins.origin(g));
    let expected = "\
:alice rdf:type :Animal                [closure subClassOf]
├─ :alice rdf:type :Dog                [rule r0]
│  ├─ :alice rdf:type :Dog             [mapping of data/pets.csv]
│  └─ :alice :likes :bob               [rule r1 ?x=:alice ?y=:bob]
│     └─ :alice :knows :bob            [file zoo.ttl]
└─ :Dog ⊑ :Mammal ⊑ :Animal
   ├─ :Dog rdfs:subClassOf :Mammal     [file zoo.ttl]
   └─ :Mammal rdfs:subClassOf :Animal  [file zoo.ttl]";
    assert_eq!(out, expected, "\n{out}");
  }

  #[test]
  fn clock_rule_line_has_tag() {
    let p = Proof {
      fact: Some(t("p", RDF_TYPE, "Adult")),
      justification: Justification::Rule {
        name: "r".into(),
        bindings: vec![],
        premises: vec![leaf(t("p", "birth", "b"), "zoo")],
        clock_dependent: true,
      },
    };
    let out = render_proof(&p, &PrefixMap::new(), &Origin::fallback);
    assert!(out.lines().next().unwrap().ends_with(&format!("[rule r] {CLOCK_TAG}")), "{out}");
  }

  #[test]
  fn align_counts_chars_not_bytes() {
    let out = align(vec![
      ("├─ ✓ :a ⊑ :b".into(), Some("[t]".into())),
      ("└─ x".into(), Some("[u]".into())),
      ("plain".into(), None),
    ]);
    let cols: Vec<usize> = out.lines().filter_map(|l| l.chars().position(|c| c == '[')).collect();
    assert_eq!(cols[0], cols[1]);
    assert!(!out.lines().last().unwrap().ends_with(' '));
  }

  #[test]
  fn explain_render_fallback_origin() {
    let p = Proof {
      fact: Some(t("a", "p", "b")),
      justification: Justification::Fact {
        graph: GraphName::DefaultGraph,
      },
    };
    let out = render_proof(&p, &PrefixMap::new(), &Origin::fallback);
    assert!(out.ends_with("[graph default]"), "{out}");
    let unknown = leaf(t("a", "p", "b"), "nowhere");
    let out = render_proof(&unknown, &PrefixMap::new(), &|g| {
      GraphOrigins::default().origin(g)
    });
    assert!(out.ends_with("[graph urn:g:nowhere]"), "{out}");
  }
}
