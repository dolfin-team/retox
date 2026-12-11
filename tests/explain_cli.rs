//! `retox explain`: the compiled binary on a fixture with two derivations.

use std::process::{Command, Output};

const FX: &str = concat!(
  env!("CARGO_MANIFEST_DIR"),
  "/tests/fixtures/explain_zoo.ttl"
);

fn run(args: &[&str]) -> Output {
  Command::new(env!("CARGO_BIN_EXE_retox"))
    .arg("explain")
    .args(args)
    .output()
    .unwrap()
}

fn out(o: &Output) -> String {
  String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn explain_max_two_proofs() {
  let o = run(&[FX, ":rex", "rdf:type", ":Animal", "--max", "2"]);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  let s = out(&o);
  assert_eq!(
    s.lines().filter(|l| l.starts_with("proof #")).count(),
    2,
    "{s}"
  );
  assert!(s.contains("[file "), "{s}");
}

#[test]
fn explain_default_one_proof() {
  let s = out(&run(&[FX, ":rex", "rdf:type", ":Animal"]));
  assert_eq!(
    s.lines().filter(|l| l.starts_with("proof #")).count(),
    1,
    "{s}"
  );
}

#[test]
fn explain_json_lines() {
  let o = run(&[FX, ":rex", "rdf:type", ":Animal", "--all", "--json"]);
  assert!(o.status.success());
  let s = out(&o);
  let lines: Vec<_> = s.lines().filter(|l| !l.is_empty()).collect();
  assert!(lines.len() >= 2, "{s}");
  for l in &lines {
    let v: serde_json::Value = serde_json::from_str(l).unwrap();
    assert!(v["proof"].is_object() && v["origins"].is_object(), "{l}");
  }
  assert!(!s.contains("proof #"));
}

#[test]
fn explain_not_derivable() {
  let o = run(&[FX, ":rex", "rdf:type", ":Plant"]);
  assert!(o.status.success());
  assert_eq!(out(&o).trim(), "not derivable");
}

#[test]
fn explain_bad_file() {
  let o = run(&["/no/such/file.ttl", ":a", ":b", ":c"]);
  assert_eq!(o.status.code(), Some(1));
  assert!(String::from_utf8_lossy(&o.stderr).contains("/no/such/file.ttl"));
}

#[test]
fn explain_all_max_conflict() {
  let o = run(&[FX, ":a", ":b", ":c", "--all", "--max", "2"]);
  assert!(!o.status.success());
}

#[test]
fn explain_closure_proof() {
  let o = run(&[FX, ":rex", "rdf:type", ":Animal", "--all"]);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  let s = out(&o);
  assert!(s.contains("[closure typeHierarchy]"), "{s}");
  assert_eq!(s.lines().filter(|l| l.starts_with("proof #")).count(), 3, "{s}");
}

/// Clock rule and its dependent carry `[clock]` / `"clock_dependent":true`.
/// Rules come as `.n3` (the CLI takes `.rules` and `.n3`): `.rules` bodies
/// are `TriplePattern::parse` lines, with no `""` subject for
/// `time:currentTime`. No `--now` option: the past birth date keeps the
/// result stable under the real clock.
#[test]
fn explain_marks_clock_rules() {
  let fx = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/clock/");
  let (data, rules) = (format!("{fx}people.ttl"), format!("{fx}rules.n3"));
  let o = run(&[&data, &rules, ":p", "rdf:type", ":Voter"]);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  let s = out(&o);
  let tagged = s.lines().filter(|l| l.contains("[rule ") && l.ends_with(retox::CLOCK_TAG));
  assert_eq!(tagged.count(), 2, "{s}");
  let json = out(&run(&[&data, &rules, ":p", "rdf:type", ":Voter", "--json"]));
  assert!(json.contains("\"clock_dependent\":true"), "{json}");
}
