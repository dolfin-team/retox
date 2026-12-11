//! `retox whynot`: the compiled binary on a fixture where `:alice` (age 15)
//! fails rule 1 on `15 > 18` and rule 2 on two independent conjuncts.

use std::process::{Command, Output};

const D: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/whynot/");

fn run(spo: &str, extra: &[&str]) -> Output {
  Command::new(env!("CARGO_BIN_EXE_retox"))
    .arg("whynot")
    .arg(format!("{D}people.ttl"))
    .arg(format!("{D}rules.n3"))
    .args(spo.split(' '))
    .args(extra)
    .output()
    .unwrap()
}

fn ok(spo: &str, extra: &[&str]) -> String {
  let o = run(spo, extra);
  assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
  String::from_utf8(o.stdout).unwrap()
}

const ALICE: &str = ":alice :canVote true";

#[test]
fn whynot_depth1_hides_nested() {
  let d1 = ok(ALICE, &["--depth", "1"]);
  assert!(!d1.contains("15 > 18"), "{d1}");
  assert!(d1.contains("[expand 2]"), "{d1}");
  let d2 = ok(ALICE, &["--depth", "2"]);
  assert_ne!(d1, d2);
  let d3 = ok(ALICE, &["--depth", "3"]);
  assert!(d3.contains("15 > 18"), "{d3}");
  assert_eq!(ok(ALICE, &[]), d3, "default depth is 3");
}

#[test]
fn whynot_json_parses() {
  let o = run(ALICE, &["--json"]);
  assert!(o.status.success());
  let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
  assert_eq!(v["tree"]["kind"]["type"], "goal");
  // Expanded children are included.
  assert!(
    v["tree"]["children"][1]["node"]["children"][0]["node"].is_object(),
    "{v:#}"
  );
}

#[test]
fn whynot_all_fail_lists_both() {
  let all = ok(ALICE, &["--all-fail", "--depth", "3"]);
  assert!(
    all.contains(":member :club") && all.contains(":paid true"),
    "{all}"
  );
  let first = ok(ALICE, &["--depth", "3"]);
  assert!(
    first.contains(":member :club") && !first.contains(":paid true"),
    "{first}"
  );
}

#[test]
fn whynot_derivable_message() {
  let out = ok(":bob :canVote true", &[]);
  assert!(
    out.starts_with("derivable — use: why :bob :canVote"),
    "{out}"
  );
  let o = run(":bob :canVote true", &["--json"]);
  assert!(o.status.success());
  let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
  assert_eq!(v["derivable"], true);
}

#[test]
fn whynot_depth_zero_rejected() {
  assert!(!run(ALICE, &["--depth", "0"]).status.success());
}
