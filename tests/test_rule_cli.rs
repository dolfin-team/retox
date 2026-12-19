//! `retox test-rule`: every file given on the command line is run, not just
//! the first, and the exit status reflects failures in any of them.

use std::process::{Command, Output};

const D: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/test_rule/");

fn run(files: &[&str]) -> Output {
  Command::new(env!("CARGO_BIN_EXE_retox"))
    .arg("test-rule")
    .args(files.iter().map(|f| format!("{D}{f}")))
    .output()
    .unwrap()
}

fn stdout(o: &Output) -> String {
  String::from_utf8_lossy(&o.stdout).into_owned()
}

#[test]
fn single_passing_file() {
  let o = run(&["uncle.rules"]);
  assert!(o.status.success(), "{}", stdout(&o));
  assert!(stdout(&o).contains("uncle.rules::uncle_basic"), "{}", stdout(&o));
}

#[test]
fn every_file_is_run() {
  let o = run(&["uncle.rules", "grandparent.rules"]);
  let out = stdout(&o);
  assert!(o.status.success(), "{out}");
  assert!(out.contains("uncle.rules::uncle_basic"), "{out}");
  assert!(out.contains("grandparent.rules::grandparent_basic"), "{out}");
  assert!(out.contains("All 2 tests passed"), "{out}");
}

#[test]
fn failure_in_a_later_file_fails_the_run() {
  let o = run(&["uncle.rules", "failing.rules"]);
  let out = stdout(&o);
  assert!(!o.status.success(), "{out}");
  assert!(out.contains("uncle.rules::uncle_basic"), "{out}");
  assert!(out.contains("failing.rules::sibling_wrong_expectation"), "{out}");
  assert!(out.contains("Expected triple not found"), "{out}");
}

#[test]
fn missing_file_is_reported_and_others_still_run() {
  let o = run(&["does-not-exist.rules", "uncle.rules"]);
  let out = stdout(&o);
  assert!(!o.status.success(), "{out}");
  assert!(out.contains("does-not-exist.rules::<load>"), "{out}");
  assert!(out.contains("uncle.rules::uncle_basic"), "{out}");
}
