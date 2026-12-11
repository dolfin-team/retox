// ─────────────────────────────────────────────
// Rule file parsing
// ─────────────────────────────────────────────

use oxrdf::Triple;

use crate::{PrefixMap, Rule, TriplePattern, parse_triple_terms};

pub struct RuleFile {
  pub rules: Vec<Rule>,
  pub tests: Vec<RuleTest>,
}

pub struct RuleTest {
  pub name: String,
  pub data: Vec<Triple>,
  pub expect: Vec<Triple>,
  pub reject: Vec<Triple>,
}

impl RuleFile {
  pub fn parse(path: &str) -> Result<RuleFile, String> {
    let content =
      std::fs::read_to_string(path).map_err(|e| format!("Cannot read '{}': {}", path, e))?;

    let mut prefixes = PrefixMap::new();
    let mut rules: Vec<Rule> = Vec::new();
    let mut tests: Vec<RuleTest> = Vec::new();

    let mut current_rule_name: Option<String> = None;
    let mut current_rule_if: Vec<String> = Vec::new();
    let mut current_rule_then: Vec<String> = Vec::new();
    let mut in_then = false;

    let mut current_test_name: Option<String> = None;
    let mut current_test_data: Vec<String> = Vec::new();
    let mut current_test_expect: Vec<String> = Vec::new();
    let mut current_test_reject: Vec<String> = Vec::new();

    let flush_rule = |name: &Option<String>,
                      if_lines: &[String],
                      then_lines: &[String],
                      prefixes: &PrefixMap|
     -> Result<Option<Rule>, String> {
      if let Some(name) = name {
        if if_lines.is_empty() {
          return Err(format!("Rule '{}' has no @if conditions", name));
        }
        if then_lines.is_empty() {
          return Err(format!("Rule '{}' has no @then consequences", name));
        }
        let conditions = TriplePattern::parse(&if_lines.join(", "), prefixes)?;
        let consequences = TriplePattern::parse(&then_lines.join(", "), prefixes)?;
        Ok(Some(Rule::new(name, conditions, consequences)))
      } else {
        Ok(None)
      }
    };

    let flush_test = |name: &Option<String>,
                      data_lines: &[String],
                      expect_lines: &[String],
                      reject_lines: &[String],
                      prefixes: &PrefixMap|
     -> Result<Option<RuleTest>, String> {
      if let Some(name) = name {
        let mut data = Vec::new();
        for line in data_lines {
          let line_clean = line.trim_end_matches('.');
          let tokens: Vec<&str> = line_clean.split_whitespace().collect();
          if tokens.len() >= 3 {
            data.push(parse_triple_terms(&tokens[..3], prefixes)?);
          }
        }
        let mut expect = Vec::new();
        for line in expect_lines {
          let line_clean = line.trim_end_matches('.');
          let tokens: Vec<&str> = line_clean.split_whitespace().collect();
          if tokens.len() >= 3 {
            expect.push(parse_triple_terms(&tokens[..3], prefixes)?);
          }
        }
        let mut reject = Vec::new();
        for line in reject_lines {
          let line_clean = line.trim_end_matches('.');
          let tokens: Vec<&str> = line_clean.split_whitespace().collect();
          if tokens.len() >= 3 {
            reject.push(parse_triple_terms(&tokens[..3], prefixes)?);
          }
        }
        Ok(Some(RuleTest {
          name: name.clone(),
          data,
          expect,
          reject,
        }))
      } else {
        Ok(None)
      }
    };

    for line in content.lines() {
      let line = line.trim();

      // Skip empty lines and comments
      if line.is_empty() || line.starts_with('#') {
        continue;
      }

      if line.starts_with("@prefix") {
        // @prefix ex: <http://example.org/> .
        let rest = line
          .trim_start_matches("@prefix")
          .trim()
          .trim_end_matches('.')
          .trim();
        if let Some(colon_pos) = rest.find(':') {
          let short = rest[..colon_pos].trim();
          let uri = rest[colon_pos + 1..]
            .trim()
            .trim_start_matches('<')
            .trim_end_matches('>');
          prefixes.add(short, uri);
        }
        continue;
      }

      if line.starts_with("@rule") {
        // Flush previous rule if any
        if let Some(rule) = flush_rule(
          &current_rule_name,
          &current_rule_if,
          &current_rule_then,
          &prefixes,
        )? {
          rules.push(rule);
        }
        current_rule_name = Some(line.trim_start_matches("@rule").trim().to_string());
        current_rule_if.clear();
        current_rule_then.clear();
        in_then = false;
        continue;
      }

      // ponytail: no property-path syntax in .rules; add it when a .rules user needs it.
      if line.starts_with("@if") {
        let rest = line.trim_start_matches("@if").trim();
        if !rest.is_empty() {
          current_rule_if.push(rest.to_string());
        }
        in_then = false;
        continue;
      }

      if line.starts_with("@then") {
        let rest = line.trim_start_matches("@then").trim();
        if !rest.is_empty() {
          current_rule_then.push(rest.to_string());
        }
        in_then = true;
        continue;
      }

      if line.starts_with("@test") {
        // Flush previous rule and test
        if let Some(rule) = flush_rule(
          &current_rule_name,
          &current_rule_if,
          &current_rule_then,
          &prefixes,
        )? {
          rules.push(rule);
        }
        current_rule_name = None;
        current_rule_if.clear();
        current_rule_then.clear();

        if let Some(test) = flush_test(
          &current_test_name,
          &current_test_data,
          &current_test_expect,
          &current_test_reject,
          &prefixes,
        )? {
          tests.push(test);
        }

        current_test_name = Some(line.trim_start_matches("@test").trim().to_string());
        current_test_data.clear();
        current_test_expect.clear();
        current_test_reject.clear();
        continue;
      }

      if line.starts_with("@data") {
        let rest = line
          .trim_start_matches("@data")
          .trim()
          .trim_end_matches('.');
        if !rest.is_empty() {
          current_test_data.push(rest.trim().to_string());
        }
        continue;
      }

      if line.starts_with("@expect") {
        let rest = line
          .trim_start_matches("@expect")
          .trim()
          .trim_end_matches('.');
        if !rest.is_empty() {
          current_test_expect.push(rest.trim().to_string());
        }
        continue;
      }

      if line.starts_with("@reject") {
        let rest = line
          .trim_start_matches("@reject")
          .trim()
          .trim_end_matches('.');
        if !rest.is_empty() {
          current_test_reject.push(rest.trim().to_string());
        }
        continue;
      }

      // Continuation lines for @if / @then
      if current_rule_name.is_some() {
        if in_then {
          current_rule_then.push(line.to_string());
        } else {
          current_rule_if.push(line.to_string());
        }
      }
    }

    // Flush final rule/test
    if let Some(rule) = flush_rule(
      &current_rule_name,
      &current_rule_if,
      &current_rule_then,
      &prefixes,
    )? {
      rules.push(rule);
    }
    if let Some(test) = flush_test(
      &current_test_name,
      &current_test_data,
      &current_test_expect,
      &current_test_reject,
      &prefixes,
    )? {
      tests.push(test);
    }

    Ok(RuleFile { rules, tests })
  }
}
