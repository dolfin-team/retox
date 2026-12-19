// src/main.rs

use oxrdf::GraphName;
use oxrdf::NamedNode;
use oxrdf::Quad;
use oxrdf::Term;
use oxrdf::Triple;
use oxrdf::vocab::rdf;
use oxrdf::vocab::rdfs;
use retox::Condition;
use retox::PatternTerm;
use retox::PrefixMap;
use retox::Rule;
use retox::RuleFile;
use retox::custom_reasoner;
use retox::model::dataset::Dataset;
use retox::model::reasoning_dataset::ReasoningDataset;
use retox::owl_reasoner;
use retox::parse_triple_terms;
use retox::render_proof;
use retox::{GraphOrigins, Origin, Proof, fact_leaves, load_files_as_graphs};
use retox::rdfs_reasoner;
use retox::rdfs_rules;
use retox::load_n3_rules;
use retox::whynot_cli::{
  COMMANDS as WHYNOT_COMMANDS, DEFAULT_DEPTH, WhyNotRepl, WhyNotSession, derivable_json, derivable_msg,
  repl_help as whynot_repl_help, should_discard,
};
use spareval::QueryResults;

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use rustyline::Editor;
use rustyline::error::ReadlineError;
use rustyline::history::DefaultHistory;

// ─────────────────────────────────────────────
// CLI definition with clap
// ─────────────────────────────────────────────

#[derive(Parser)]
#[command(
  name = "retox",
  about = "Forward-chaining RDFS/OWL reasoner on Oxigraph",
  version,
  after_help = r#"EXAMPLES:
    retox demo
    retox test-rule my_rules.rules
    retox repl --profile owl
    retox explain zoo.ttl :rex rdf:type :Animal --max 2
    RUST_LOG=debug retox repl"#
)]
struct Cli {
  #[command(subcommand)]
  command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
  /// Interactive REPL (default if no command given)
  Repl {
    /// Reasoning profile to load
    #[arg(short, long, value_enum, default_value_t = Profile::Rdfs)]
    profile: Profile,
  },

  /// Run built-in demo with Animal/Mammal/Dog hierarchy
  Demo,

  /// Load and test rules from a rule file
  TestRule {
    /// Rule file(s) to test
    #[arg(required = true)]
    files: Vec<String>,
  },

  /// Explain how a triple is derived: print its proof tree(s)
  ///
  /// Arguments: one or more files (.ttl, .nt or any RDF extension, and .rules)
  /// followed by exactly three terms S P O (prefix:local or <iri>, prefixes
  /// from the loaded files): the last three values are the triple.
  Explain {
    #[arg(required = true, num_args = 4.., value_name = "FILES... S P O")]
    args: Vec<String>,
    /// Print every proof
    #[arg(long, conflicts_with = "max")]
    all: bool,
    /// Print at most N proofs (default 1)
    #[arg(long, value_name = "N")]
    max: Option<usize>,
    /// One compact JSON object per proof and line: {"proof", "origins"}
    #[arg(long)]
    json: bool,
    /// Reasoning profile
    #[arg(short, long, value_enum, default_value_t = Profile::Rdfs)]
    profile: Profile,
  },

  /// Explain why a triple is NOT derived: its failure tree
  ///
  /// Arguments as for `explain` (.n3 files add N3 rules and facts).
  Whynot {
    #[arg(required = true, num_args = 4.., value_name = "FILES... S P O")]
    args: Vec<String>,
    /// Expand the tree to depth N (1 = top level only)
    #[arg(long, value_name = "N", default_value_t = DEFAULT_DEPTH, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    depth: usize,
    /// List every failing conjunct of each rule node
    #[arg(long)]
    all_fail: bool,
    /// One JSON document: the tree with its expanded nodes
    #[arg(long)]
    json: bool,
    /// Reasoning profile
    #[arg(short, long, value_enum, default_value_t = Profile::Rdfs)]
    profile: Profile,
  },
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum Profile {
  /// No rules loaded
  Bare,
  /// RDFS entailment rules
  Rdfs,
  /// RDFS + OWL entailment rules
  Owl,
}

// ─────────────────────────────────────────────
// Custom error type for test failures
// ─────────────────────────────────────────────

#[derive(Debug)]
struct TestFailureError {
  failed: usize,
  total: usize,
}

impl fmt::Display for TestFailureError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{} of {} test(s) failed", self.failed, self.total)
  }
}

impl std::error::Error for TestFailureError {}

// ─────────────────────────────────────────────
// main
// ─────────────────────────────────────────────

fn main() -> Result<(), Box<dyn std::error::Error>> {
  env_logger::init();

  let cli = Cli::parse();

  let result = match cli.command {
    Some(Commands::Repl { profile }) => run_repl(profile),
    Some(Commands::Demo) => run_demo(),
    Some(Commands::TestRule { files }) => run_test_rule(&files),
    Some(Commands::Explain { args, all, max, json, profile }) => run_explain(&args, all, max, json, profile),
    Some(Commands::Whynot { args, depth, all_fail, json, profile }) => run_whynot(&args, depth, all_fail, json, profile),
    None => run_repl(Profile::Rdfs),
  };

  match result {
    Ok(()) => Ok(()),
    Err(e) => {
      // Check if it's a test failure (expected, already printed details)
      if e.downcast_ref::<TestFailureError>().is_some() {
        eprintln!("\nError: {}", e);
        std::process::exit(1);
      }
      // All other errors: let the default handler print and exit 1
      Err(e)
    }
  }
}

// ─────────────────────────────────────────────
// Helpers for demo / test-rule
// ─────────────────────────────────────────────

struct TestResult {
  name: String,
  passed: bool,
  message: String,
  duration: std::time::Duration,
}

impl TestResult {
  fn pass(name: &str, duration: std::time::Duration) -> Self {
    Self {
      name: name.to_string(),
      passed: true,
      message: "OK".to_string(),
      duration,
    }
  }
  fn fail(name: &str, message: &str, duration: std::time::Duration) -> Self {
    Self {
      name: name.to_string(),
      passed: false,
      message: message.to_string(),
      duration,
    }
  }
}

fn ex(local: &str) -> NamedNode {
  NamedNode::new(format!("http://example.org/{}", local)).unwrap()
}

fn owl_nn(local: &str) -> NamedNode {
  NamedNode::new(retox::owl_prefix(local)).unwrap()
}

fn has_triple<D: Dataset>(
  engine: &ReasoningDataset<D>,
  subject: NamedNode,
  predicate: NamedNode,
  object: impl Into<Term>,
) -> bool {
  if let Ok(QueryResults::Boolean(value)) =
    engine.sparql_query(format!("ASK {{ {} {} {} }}", subject, predicate, object.into()).as_str())
  {
    value
  } else {
    false
  }
}

fn load_triples_to_dataset(d: &mut InMemoryDataset, triples: Vec<Triple>) -> &mut InMemoryDataset {
  d.insert_many(
    triples
      .into_iter()
      .map(|t| t.in_graph(GraphName::DefaultGraph)),
  )
}

fn run_single_test<F>(name: &str, f: F) -> TestResult
where
  F: FnOnce() -> Result<(), String>,
{
  let start = Instant::now();
  match f() {
    Ok(()) => TestResult::pass(name, start.elapsed()),
    Err(msg) => TestResult::fail(name, &msg, start.elapsed()),
  }
}

fn print_test_results(results: &[TestResult]) {
  let total = results.len();
  let passed = results.iter().filter(|r| r.passed).count();
  let failed = total - passed;

  println!();
  for r in results {
    let icon = if r.passed { "✅" } else { "❌" };
    let timing = format!("{:.2?}", r.duration);
    if r.passed {
      println!("  {} {} ({})", icon, r.name, timing);
    } else {
      println!("  {} {} ({})", icon, r.name, timing);
      println!("       {}", r.message);
    }
  }

  println!();
  println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
  if failed == 0 {
    println!("  ✅ All {} tests passed", total);
  } else {
    println!("  ❌ {}/{} tests failed", failed, total);
  }
  let total_time: std::time::Duration = results.iter().map(|r| r.duration).sum();
  println!("  ⏱  Total time: {:.2?}", total_time);
  println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
}

// ─────────────────────────────────────────────
// Command: test-rule (from file)
// ─────────────────────────────────────────────

fn run_test_rule(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
  if args.is_empty() {
    eprintln!("Usage: retox test-rule <file.rules>...");
    std::process::exit(1);
  }

  // Every file is run; one that cannot be read or parsed counts as a failure
  // and the others still run. Test names are `<file>::<test>`.
  let mut results = Vec::new();
  for path in args {
    results.extend(test_rule_file(path));
  }

  print_test_results(&results);

  let failed = results.iter().filter(|r| !r.passed).count();
  if failed > 0 {
    Err(Box::new(TestFailureError {
      failed,
      total: results.len(),
    }))
  } else {
    Ok(())
  }
}

/// The `@test` results of one rule file, or a single failed result when the
/// file cannot be parsed.
fn test_rule_file(path: &str) -> Vec<TestResult> {
  println!("=== Loading rule file: {} ===\n", path);

  let rule_file = match RuleFile::parse(path) {
    Ok(f) => f,
    Err(e) => {
      println!("  Cannot load: {e}\n");
      return vec![TestResult::fail(&format!("{path}::<load>"), &e, std::time::Duration::ZERO)];
    }
  };

  println!(
    "Loaded {} rule(s), {} test(s)\n",
    rule_file.rules.len(),
    rule_file.tests.len()
  );

  // Print rules
  for rule in &rule_file.rules {
    println!("  Rule: {}", rule.name);
    println!("    Conditions:    {}", rule.conditions.len());
    println!("    Consequences:  {}", rule.conclusions.len());
  }
  println!();

  if rule_file.tests.is_empty() {
    println!("No tests defined in file.\n");
  }

  rule_file
    .tests
    .iter()
    .map(|test| {
      run_single_test(&format!("{path}::{}", test.name), || {
        // Build engine with all rules from file + RDFS base rules
        let mut all_rules = rdfs_rules();
        all_rules.extend(rule_file.rules.iter().cloned());

        let mut dataset = InMemoryDataset::new();
        // Load test data
        load_triples_to_dataset(&mut dataset, test.data.clone());
        let engine = custom_reasoner(dataset, all_rules).map_err(|e| format!("Reasoning failed: {e}"))?;

        // Check expected triples
        for expected in &test.expect {
          if let Ok(false) = engine.contains(expected.clone().in_graph(GraphName::DefaultGraph).as_ref()) {
            return Err(format!(
              "Expected triple not found: {} {} {}",
              expected.subject, expected.predicate, expected.object
            ));
          }
        }

        // Check rejected triples
        for rejected in &test.reject {
          if let Ok(true) = engine.contains(rejected.clone().in_graph(GraphName::DefaultGraph).as_ref()) {
            return Err(format!(
              "Unexpected triple found: {} {} {}",
              rejected.subject, rejected.predicate, rejected.object
            ));
          }
        }

        Ok(())
      })
    })
    .collect()
}

// ─────────────────────────────────────────────
// Demo mode
// ─────────────────────────────────────────────

use retox::model::dataset::InMemoryDataset;

fn run_demo() -> Result<(), Box<dyn std::error::Error>> {
  println!("=== RETOX Demo ===\n");

  let mut dataset = InMemoryDataset::new();

  println!("Loading class hierarchy...");
  dataset.insert(Quad::new(
    ex("Dog"),
    rdfs::SUB_CLASS_OF,
    ex("Mammal"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("Cat"),
    rdfs::SUB_CLASS_OF,
    ex("Mammal"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("Mammal"),
    rdfs::SUB_CLASS_OF,
    ex("Animal"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("Animal"),
    rdfs::SUB_CLASS_OF,
    ex("LivingThing"),
    GraphName::DefaultGraph,
  ));

  println!("Loading property hierarchy...");
  dataset.insert(Quad::new(
    ex("hasPet"),
    rdfs::SUB_PROPERTY_OF,
    ex("knows"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("hasPet"),
    rdfs::DOMAIN,
    ex("Person"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("hasPet"),
    rdfs::RANGE,
    ex("Animal"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("friendOf"),
    rdf::TYPE,
    owl_nn("SymmetricProperty"),
    GraphName::DefaultGraph,
  ));

  println!("Loading instance data...");
  dataset.insert(Quad::new(
    ex("fido"),
    rdf::TYPE,
    ex("Dog"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("whiskers"),
    rdf::TYPE,
    ex("Cat"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("alice"),
    ex("hasPet"),
    ex("fido"),
    GraphName::DefaultGraph,
  ));
  dataset.insert(Quad::new(
    ex("alice"),
    ex("friendOf"),
    ex("bob"),
    GraphName::DefaultGraph,
  ));

  println!("\nRunning forward chaining...");
  let start = Instant::now();

  let engine = owl_reasoner(dataset).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

  let elapsed = start.elapsed();

  let prefixes = PrefixMap::new();

  println!("\n=== Results ===\n");

  // Show fido's types
  println!("Fido's types:");
  print_types(&engine, &ex("fido"), &prefixes);

  println!("\nWhiskers' types:");
  print_types(&engine, &ex("whiskers"), &prefixes);

  println!("\nAlice's types:");
  print_types(&engine, &ex("alice"), &prefixes);

  println!("\nSymmetric inference (friendOf):");
  println!(
    "  bob friendOf alice? {}",
    if has_triple(&engine, ex("bob"), ex("friendOf"), ex("alice")) {
      "✅ YES"
    } else {
      "❌ NO"
    }
  );

  println!("\nSubPropertyOf inference:");
  println!(
    "  alice knows fido? {}",
    if has_triple(&engine, ex("alice"), ex("knows"), ex("fido")) {
      "✅ YES"
    } else {
      "❌ NO"
    }
  );

  println!("\nDomain/Range inference:");
  println!(
    "  alice a Person? {}",
    if has_triple(&engine, ex("alice"), rdf::TYPE.into(), ex("Person")) {
      "✅ YES"
    } else {
      "❌ NO"
    }
  );
  println!(
    "  fido a Animal (via range)? {}",
    if has_triple(&engine, ex("fido"), rdf::TYPE.into(), ex("Animal")) {
      "✅ YES"
    } else {
      "❌ NO"
    }
  );

  let stats = engine.stats();
  println!("\n=== Stats ===");
  println!("  Reasoning time:  {:.2?}", elapsed);
  println!("  Rules fired:     {}", stats.rules_fired);
  println!("  Triples inferred:{}", stats.triples_inferred);
  println!("  Iterations:      {}", stats.iterations);

  Ok(())
}

fn print_types<D: Dataset>(
  engine: &ReasoningDataset<D>,
  subject: &NamedNode,
  prefixes: &PrefixMap,
) {
  let types = engine.quads_matching(
    Some(oxrdf::NamedOrBlankNodeRef::NamedNode(subject.as_ref())),
    Some(rdf::TYPE),
    None,
    None,
  );
  let mut inside = false;
  for res in types {
    inside = true;
    if let Ok(t) = res {
      println!("  - {}", prefixes.compact(t.object.to_string().as_str()));
    } else {
      println!("  - Failed!");
    }
  }
  if !inside {
    println!("  (none)");
  }
}

// ─────────────────────────────────────────────
// REPL (rustyline-based)
// ─────────────────────────────────────────────

/// Custom rustyline helper for tab-completion of REPL commands.
#[derive(rustyline::Helper, rustyline::Highlighter, rustyline::Validator, rustyline::Hinter)]
struct ReplHelper {
  commands: Vec<String>,
}

impl ReplHelper {
  fn new() -> Self {
    let commands = REPL_COMMANDS
      .iter()
      .flat_map(|c| c.names.iter().copied())
    .chain(WHYNOT_COMMANDS)
    .map(String::from)
    .collect();
    Self { commands }
  }
}

impl rustyline::completion::Completer for ReplHelper {
  type Candidate = String;

  fn complete(
    &self,
    line: &str,
    pos: usize,
    _ctx: &rustyline::Context<'_>,
  ) -> rustyline::Result<(usize, Vec<String>)> {
    let line_to_cursor = &line[..pos];
    // Only complete the first token (the command)
    if line_to_cursor.contains(' ') {
      return Ok((pos, vec![]));
    }
    let prefix = line_to_cursor.to_lowercase();
    let matches: Vec<String> = self
      .commands
      .iter()
      .filter(|c| c.starts_with(&prefix))
      .cloned()
      .collect();
    Ok((0, matches))
  }
}

const HISTORY_FILE: &str = ".retox_history";

fn run_repl(profile: Profile) -> Result<(), Box<dyn std::error::Error>> {
  println!(
    "{}",
    match profile {
      Profile::Bare => "Starting with no rules (bare mode)",
      Profile::Rdfs => "Starting with RDFS rules",
      Profile::Owl => "Starting with RDFS + OWL rules",
    }
  );
  run_repl_with_engine(make_reasoner(profile, InMemoryDataset::new())?)
}

// ─────────────────────────────────────────────
// Proofs: `retox explain` and REPL `why`
// ─────────────────────────────────────────────

/// Proofs printed when neither `--all` nor `--max` is given.
const DEFAULT_PROOF_LIMIT: usize = 1;
const NOT_DERIVABLE: &str = "not derivable";
const NO_MORE_PROOFS: &str = "no more proofs";
const WHY_PROMPT: &str = "  ? ";
const WHY_HINT: &str = "  ; or Enter = next proof, . or q = stop";

/// The reasoner of `profile` over `dataset`, silently.
fn make_reasoner(
  profile: Profile,
  dataset: InMemoryDataset,
) -> Result<ReasoningDataset<InMemoryDataset>, Box<dyn std::error::Error>> {
  Ok(match profile {
    Profile::Bare => custom_reasoner(dataset, vec![])?,
    Profile::Rdfs => rdfs_reasoner(dataset)?,
    Profile::Owl => owl_reasoner(dataset)?,
  })
}

/// Header line of the `k`-th proof (1-based).
fn proof_header(k: usize) -> String {
  format!("proof #{k}")
}

/// `{"proof": .., "origins": {graph: origin}}` for the graphs `proof` uses.
fn proof_json(proof: &Proof, origins: &GraphOrigins) -> Result<String, serde_json::Error> {
  let used: std::collections::BTreeMap<String, Origin> =
    fact_leaves(proof).into_iter().map(|(_, g)| (g.to_string(), origins.origin(&g))).collect();
  serde_json::to_string(&serde_json::json!({ "proof": proof, "origins": used }))
}

fn run_explain(
  args: &[String],
  all: bool,
  max: Option<usize>,
  json: bool,
  profile: Profile,
) -> Result<(), Box<dyn std::error::Error>> {
  let (mut engine, prefixes, origins, triple) = load_inputs(args, profile)?;
  let limit = if all { usize::MAX } else { max.unwrap_or(DEFAULT_PROOF_LIMIT) };
  let resolve = |g: &GraphName| origins.origin(g);
  let shown = engine.explain(&triple, |it| -> Result<usize, serde_json::Error> {
    let mut shown = 0;
    for (k, p) in it.take(limit).enumerate() {
      if json {
        println!("{}", proof_json(&p, &origins)?);
      } else {
        if k > 0 {
          println!();
        }
        println!("{}\n{}", proof_header(k + 1), render_proof(&p, &prefixes, &resolve));
      }
      shown += 1;
    }
    Ok(shown)
  })??;
  if shown == 0 && !json {
    println!("{NOT_DERIVABLE}");
  }
  Ok(())
}

/// `FILES... S P O` of `explain` / `whynot`: `.rules` and `.n3` files add
/// rules (`.n3` facts go to the default graph), other files are RDF data, one
/// graph each; the triple's prefixes come from the loaded files.
fn load_inputs(
  args: &[String],
  profile: Profile,
) -> Result<(ReasoningDataset<InMemoryDataset>, PrefixMap, GraphOrigins, Triple), Box<dyn std::error::Error>> {
  let (files, spo) = args.split_at(args.len() - 3);
  let is_rules = |f: &&String| f.ends_with(".rules") || f.ends_with(".n3");
  let (rule_files, data_files): (Vec<&String>, Vec<&String>) = files.iter().partition(is_rules);
  let mut prefixes = PrefixMap::new();
  let (mut dataset, origins) = load_files_as_graphs(&data_files, &mut prefixes)?;
  let mut rules = vec![];
  for f in rule_files {
    if f.ends_with(".n3") {
      let (rs, facts) = load_n3_rules(f)?;
      dataset.insert_many(facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)));
      rules.extend(rs);
    } else {
      rules.extend(RuleFile::parse(f)?.rules);
    }
  }
  let mut engine = make_reasoner(profile, dataset)?;
  for r in rules {
    engine.add_rule(r)?;
  }
  let toks: Vec<&str> = spo.iter().map(String::as_str).collect();
  let triple = parse_triple_terms(&toks, &prefixes)?;
  Ok((engine, prefixes, origins, triple))
}

fn run_whynot(
  args: &[String],
  depth: usize,
  all_fail: bool,
  json: bool,
  profile: Profile,
) -> Result<(), Box<dyn std::error::Error>> {
  let (mut engine, prefixes, origins, triple) = load_inputs(args, profile)?;
  engine.prepare_indices()?;
  let Some(mut s) = WhyNotSession::start(&engine, &triple)? else {
    match json {
      true => println!("{}", derivable_json(&prefixes, &triple)),
      false => println!("{}", derivable_msg(&prefixes, &triple)),
    }
    return Ok(());
  };
  s.open_to_depth(&engine, depth, all_fail)?;
  match json {
    true => println!("{}", serde_json::to_string_pretty(&s.to_json())?),
    false => println!("{}", s.render(&prefixes, &origins, &[])),
  }
  Ok(())
}

/// REPL `why`: print proofs of `triple` one at a time, Prolog-style. Each next
/// proof is computed only when asked for.
fn run_why(
  engine: &mut ReasoningDataset<InMemoryDataset>,
  triple: &Triple,
  prefixes: &PrefixMap,
  rl: &mut Editor<ReplHelper, DefaultHistory>,
) {
  let resolve = Origin::fallback;
  let res = engine.explain(triple, |it| {
    let mut shown = 0;
    loop {
      let Some(p) = it.next() else {
        println!("{}", if shown == 0 { NOT_DERIVABLE } else { NO_MORE_PROOFS });
        return;
      };
      shown += 1;
      println!("{}", render_proof(&p, prefixes, &resolve));
      loop {
        match rl.readline(WHY_PROMPT) {
          Ok(s) => match s.trim() {
            "" | ";" | "n" => break,
            "." | "q" => return,
            _ => println!("{WHY_HINT}"),
          },
          Err(ReadlineError::Interrupted | ReadlineError::Eof) => return,
          Err(e) => {
            eprintln!("Readline error: {e}");
            return;
          }
        }
      }
    }
  });
  if let Err(e) = res {
    println!("Error: {e}");
  }
}

type ReplResult = Result<Control, Box<dyn std::error::Error>>;

/// What the REPL loop does after a command handler returns.
enum Control {
  Continue,
  Quit,
  /// Start the multiline SPARQL flow; the payload is the initial buffer.
  StartMultiline(String),
}

/// State shared by the REPL command handlers.
struct ReplCtx {
  engine: ReasoningDataset<InMemoryDataset>,
  prefixes: PrefixMap,
  rl: Editor<ReplHelper, DefaultHistory>,
}

/// One REPL command: `names[0]` is the primary name, the rest are aliases.
/// Every name is offered by tab completion.
struct ReplCmd {
  names: &'static [&'static str],
  /// (ctx, lowercased first token, rest after the first space, full trimmed line)
  run: fn(&mut ReplCtx, &str, &str, &str) -> ReplResult,
}

#[rustfmt::skip]
const REPL_COMMANDS: &[ReplCmd] = &[
  ReplCmd { names: &["quit", "exit", "q"], run: cmd_quit },
  ReplCmd { names: &["help", "h", "?"], run: cmd_help },
  ReplCmd { names: &["assert", "add", "+"], run: cmd_assert },
  ReplCmd { names: &["reason", "run", "r"], run: cmd_reason },
  ReplCmd { names: &["why"], run: cmd_why },
  ReplCmd { names: &["types", "t"], run: cmd_types },
  ReplCmd { names: &["dump", "d"], run: cmd_dump },
  ReplCmd { names: &["dump-inferred", "di"], run: cmd_dump_inferred },
  ReplCmd { names: &["stats", "s"], run: cmd_stats },
  ReplCmd { names: &["count", "c"], run: cmd_count },
  ReplCmd { names: &["prefixes", "p"], run: cmd_prefixes },
  ReplCmd { names: &["prefix"], run: cmd_prefix },
  ReplCmd { names: &["reset"], run: cmd_reset },
  ReplCmd { names: &["rule"], run: cmd_rule },
  ReplCmd { names: &["test"], run: cmd_test },
  ReplCmd { names: &["query", "select", "ask", "construct"], run: cmd_query },
];

fn cmd_quit(_ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  println!("Bye!");
  Ok(Control::Quit)
}

fn cmd_help(_ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  println!("{}", format_repl_help(None));
  Ok(Control::Continue)
}

fn cmd_assert(ctx: &mut ReplCtx, _cmd: &str, rest: &str, _line: &str) -> ReplResult {
  if rest.is_empty() {
    println!("Usage: assert <subject> <predicate> <object>");
    return Ok(Control::Continue);
  }
  let tokens: Vec<&str> = rest.split_whitespace().collect();
  match parse_triple_terms(&tokens, &ctx.prefixes) {
    Ok(triple) => match ctx
      .engine
      .add_quad(triple.in_graph(GraphName::DefaultGraph))
    {
      Ok(_) => println!("Asserted. (Run 'reason' to compute inferences)"),
      Err(e) => println!("Error: {}", e),
    },
    Err(e) => println!("Parse error: {}", e),
  }
  Ok(Control::Continue)
}

fn cmd_reason(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  let start = Instant::now();
  match ctx.engine.materialize() {
    Ok(_) => {
      let elapsed = start.elapsed();
      let stats = ctx.engine.stats();
      println!("Reasoning complete in {:.2?}", elapsed);
      println!("  New inferences: {}", stats.triples_inferred);
      println!("  Iterations:     {}", stats.iterations);
      let lines = inconsistency_lines(&ctx.engine, &ctx.prefixes);
      println!("  Inconsistencies: {}", lines.len());
      lines.iter().for_each(|l| println!("{l}"));
      let errors = ctx.engine.owl_list_errors();
      if !errors.is_empty() {
        println!("  Malformed OWL lists: {}", errors.len());
        errors.iter().for_each(|e| println!("  warning: {e}"));
      }
    }
    Err(e) => println!("Error: {}", e),
  }
  Ok(Control::Continue)
}

/// One `  inconsistent (<W3C id>): t1, t2` line per OWL 2 RL violation.
fn inconsistency_lines<D: Dataset>(engine: &ReasoningDataset<D>, prefixes: &PrefixMap) -> Vec<String> {
  engine
    .inconsistencies()
    .iter()
    .map(|i| {
      let terms: Vec<String> = i.terms.iter().map(|t| prefixes.compact_term(t)).collect();
      format!("  inconsistent ({}): {}", i.rule, terms.join(", "))
    })
    .collect()
}

fn cmd_why(ctx: &mut ReplCtx, _cmd: &str, rest: &str, _line: &str) -> ReplResult {
  if rest.is_empty() {
    println!("Usage: why <subject> <predicate> <object>");
    return Ok(Control::Continue);
  }
  let tokens: Vec<&str> = rest.split_whitespace().collect();
  match parse_triple_terms(&tokens, &ctx.prefixes) {
    Ok(triple) => run_why(&mut ctx.engine, &triple, &ctx.prefixes, &mut ctx.rl),
    Err(e) => println!("Parse error: {}", e),
  }
  Ok(Control::Continue)
}

fn cmd_types(ctx: &mut ReplCtx, _cmd: &str, rest: &str, _line: &str) -> ReplResult {
  if rest.is_empty() {
    println!("Usage: types <subject>");
    return Ok(Control::Continue);
  }
  match ctx.prefixes.expand_to_named_node(rest) {
    Ok(subject) => print_types(&ctx.engine, &subject, &ctx.prefixes),
    Err(e) => println!("Parse error: {}", e),
  }
  Ok(Control::Continue)
}

/// `dump` / `dump-inferred` body: one compacted `s p o` per line.
fn print_triples(triples: &[impl std::borrow::Borrow<Quad>], prefixes: &PrefixMap) {
  for triple in triples {
    let triple = triple.borrow();
    println!(
      "  {} {} {}",
      prefixes.compact(format!("{}", triple.subject).as_str()),
      prefixes.compact(triple.predicate.as_str()),
      prefixes.compact_term(&triple.object),
    );
  }
}

fn cmd_dump(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  let start = Instant::now();
  let triples = ctx.engine.all_triples();
  print_triples(&triples, &ctx.prefixes);
  println!("\n{} triple(s) in {:.2?}", triples.len(), start.elapsed());
  Ok(Control::Continue)
}

fn cmd_dump_inferred(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  let start = Instant::now();
  let triples = ctx.engine.inferred_triples();
  print_triples(&triples, &ctx.prefixes);
  println!(
    "\n{} inferred triple(s) in {:.2?}",
    triples.len(),
    start.elapsed()
  );
  Ok(Control::Continue)
}

fn cmd_stats(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  let stats = ctx.engine.stats();
  let total = ctx.engine.all_triples().len();
  println!("  Total triples:    {}", total);
  println!("  Inferred triples: {}", stats.triples_inferred);
  println!("  Rules fired:      {}", stats.rules_fired);
  println!("  Iterations:       {}", stats.iterations);
  Ok(Control::Continue)
}

fn cmd_count(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  println!(
    "  {} triples",
    ctx.engine.count_matching(None, None, None, None)?
  );
  Ok(Control::Continue)
}

fn cmd_prefixes(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  ctx.prefixes.print_prefixes();
  Ok(Control::Continue)
}

fn cmd_prefix(ctx: &mut ReplCtx, _cmd: &str, rest: &str, _line: &str) -> ReplResult {
  let tokens: Vec<&str> = rest.split_whitespace().collect();
  if tokens.len() != 2 {
    println!("Usage: prefix <short> <uri>");
    return Ok(Control::Continue);
  }
  let uri = tokens[1].trim_start_matches('<').trim_end_matches('>');
  ctx.prefixes.add(tokens[0], uri);
  println!("Added prefix: {} -> {}", tokens[0], uri);
  Ok(Control::Continue)
}

fn cmd_reset(ctx: &mut ReplCtx, _cmd: &str, _rest: &str, _line: &str) -> ReplResult {
  ctx.engine.reset()?;
  println!("Engine reset (all triples and state cleared).");
  Ok(Control::Continue)
}

fn cmd_rule(ctx: &mut ReplCtx, _cmd: &str, rest: &str, _line: &str) -> ReplResult {
  handle_rule_command(rest, &mut ctx.engine, &ctx.prefixes)?;
  Ok(Control::Continue)
}

fn cmd_test(ctx: &mut ReplCtx, _cmd: &str, rest: &str, _line: &str) -> ReplResult {
  handle_inline_test(rest, &mut ctx.engine, &ctx.prefixes)?;
  Ok(Control::Continue)
}

/// `query <SPARQL>` takes the text after the command; `select`/`ask`/`construct`
/// are themselves the start of the query, so they take the whole line.
fn cmd_query(ctx: &mut ReplCtx, cmd: &str, rest: &str, line: &str) -> ReplResult {
  let sparql = if cmd == "query" { rest } else { line };
  if sparql.is_empty() {
    println!("Enter SPARQL query (end with ;):");
    return Ok(Control::StartMultiline(String::new()));
  }
  if let Some(query) = sparql.strip_suffix(';') {
    run_sparql_query(&ctx.engine, query, &ctx.prefixes);
    Ok(Control::Continue)
  } else {
    Ok(Control::StartMultiline(sparql.to_string()))
  }
}

fn run_repl_with_engine(
  engine: ReasoningDataset<InMemoryDataset>,
) -> Result<(), Box<dyn std::error::Error>> {
  let mut multiline_buf = String::new();
  let mut in_multiline = false;
  let mut whynot = WhyNotRepl::default();

  // Set up rustyline editor with helper
  let helper = ReplHelper::new();
  let config = rustyline::Config::builder().auto_add_history(false).build();
  let mut rl: Editor<ReplHelper, DefaultHistory> = Editor::with_config(config)?;
  rl.set_helper(Some(helper));

  // Load history (ignore errors — file may not exist yet)
  let _ = rl.load_history(HISTORY_FILE);

  let mut ctx = ReplCtx {
    engine,
    prefixes: PrefixMap::new(),
    rl,
  };

  println!("\n=== RETOX Interactive REPL ===");
  println!("Type 'help' for commands.\n");

  loop {
    let prompt = if in_multiline { "  ... " } else { "retox> " };

    let readline = ctx.rl.readline(prompt);
    match readline {
      Ok(raw_line) => {
        // Added here, not by auto_add_history: `why`'s `;` / `.` answers stay out.
        if !raw_line.trim().is_empty() {
          let _ = ctx.rl.add_history_entry(raw_line.as_str());
        }
        let line = raw_line.trim();
        // Handle multiline SPARQL input
        if in_multiline {
          if line.ends_with(';') {
            multiline_buf.push(' ');
            multiline_buf.push_str(&line[..line.len() - 1]);
            let query = multiline_buf.clone();
            multiline_buf.clear();
            in_multiline = false;
            run_sparql_query(&ctx.engine, &query, &ctx.prefixes);
          } else {
            multiline_buf.push(' ');
            multiline_buf.push_str(line);
          }
          continue;
        }

        if line.is_empty() {
          continue;
        }

        let parts: Vec<&str> = line.splitn(2, ' ').collect();
        let cmd = parts[0].to_lowercase();
        let rest = parts.get(1).map(|s| s.trim()).unwrap_or("");

        if should_discard(&cmd) {
          whynot.discard();
        }
        if let Some(out) = whynot.handle(&cmd, rest, &mut ctx.engine, &ctx.prefixes) {
          println!("{out}");
          continue;
        }
        match REPL_COMMANDS
          .iter()
          .find(|c| c.names.contains(&cmd.as_str()))
        {
          Some(c) => match (c.run)(&mut ctx, &cmd, rest, line)? {
            Control::Continue => {}
            Control::Quit => break,
            Control::StartMultiline(buf) => {
              in_multiline = true;
              multiline_buf = buf;
            }
          },
          None => println!(
            "Unknown command: '{}'. Type 'help' for available commands.",
            cmd
          ),
        }
      }
      Err(ReadlineError::Interrupted) => {
        // Ctrl-C: cancel current multiline or just ignore
        if in_multiline {
          println!("(cancelled multiline input)");
          multiline_buf.clear();
          in_multiline = false;
        } else {
          println!("Type 'quit' to exit.");
        }
      }

      Err(ReadlineError::Eof) => {
        // Ctrl-D
        println!("\nBye!");
        break;
      }

      Err(err) => {
        eprintln!("Readline error: {:?}", err);
        break;
      }
    }
  }
  // Save history on exit
  if let Err(e) = ctx.rl.save_history(HISTORY_FILE) {
    eprintln!("Warning: could not save history: {}", e);
  }

  Ok(())
}

// ─────────────────────────────────────────────
// REPL sub-commands: rule
// ─────────────────────────────────────────────

/// Add each rule; a rejected one is reported and skipped, never aborts the rest
/// (a `?` here used to end the whole REPL). `add_rule` validates before mutating,
/// so a rejected rule never evicts a loaded rule of the same name.
/// Returns (loaded, one "rule '<name>' rejected: <err>" per rejected rule).
fn add_rules_reporting<D: Dataset>(
  engine: &mut ReasoningDataset<D>,
  rules: Vec<Rule>,
) -> (usize, Vec<String>) {
  let mut loaded = 0;
  let mut rejected = Vec::new();
  for rule in rules {
    let name = rule.name.to_string();
    match engine.add_rule(rule) {
      Ok(()) => loaded += 1,
      Err(e) => rejected.push(format!("rule '{name}' rejected: {e}")),
    }
  }
  (loaded, rejected)
}

fn handle_rule_command<D: Dataset>(
  rest: &str,
  engine: &mut ReasoningDataset<D>,
  prefixes: &PrefixMap,
) -> Result<(), Box<dyn std::error::Error>> {
  let parts: Vec<&str> = rest.splitn(2, ' ').collect();
  let subcmd = parts.first().map(|s| s.to_lowercase()).unwrap_or_default();
  let subrest = parts.get(1).map(|s| s.trim()).unwrap_or("");

  match subcmd.as_str() {
    "add" | "a" => {
      if subrest.is_empty() {
        println!("Usage: rule add <name>: <conditions> -> <consequences>");
        println!("Example: rule add uncle: ?x ex:parent ?y, ?y ex:brother ?z -> ?x ex:uncle ?z");
        return Ok(());
      }
      match Rule::parse(subrest, prefixes) {
        Ok(rule) => {
          let name = rule.name.to_string();
          let cond_count = rule.conditions.len();
          let cons_count = rule.conclusions.len();
          match engine.add_rule(rule) {
            Ok(()) => {
              println!(
                "Added rule '{}' ({} conditions, {} consequences)",
                name, cond_count, cons_count
              );
              println!("Run 'reason' to apply.");
            }
            Err(e) => println!("Error: {e}"),
          }
        }
        Err(e) => println!("Parse error: {}", e),
      }
    }

    "list" | "ls" | "l" => {
      let rules = engine.rules().collect::<Vec<&Rule>>();
      if rules.is_empty() {
        println!("  No rules loaded.");
      } else {
        println!("  {:4} {:<30} {:>5} {:>5}", "#", "Name", "Cond", "Cons");
        println!("  {}", "─".repeat(50));
        for (i, rule) in rules.iter().enumerate() {
          println!(
            "  {:4} {:<30} {:>5} {:>5}",
            i + 1,
            rule.name,
            rule.conditions.len(),
            rule.conclusions.len()
          );
        }
        println!("\n  {} rule(s) total", rules.len());
      }
    }

    "test" | "t" => {
      if subrest.is_empty() {
        println!("Usage: rule test <name>");
        println!("Tests a specific rule by adding minimal data and checking inference.");
        return Ok(());
      }
      handle_rule_test(subrest, engine, prefixes)?;
    }

    "show" => {
      if subrest.is_empty() {
        println!("Usage: rule show <name>");
        return Ok(());
      }
      match engine.rule(subrest) {
        Some(rule) => {
          println!("Rule: {}", rule.name);
          println!("  IF:");
          for cond in &rule.conditions {
            println!("    {}", format_condition(cond, prefixes));
          }
          println!("  THEN:");
          for cons in &rule.conclusions {
            println!(
              "    {} {} {}",
              format_pattern_term(&cons.subject, prefixes),
              format_pattern_term(&cons.predicate, prefixes),
              format_pattern_term(&cons.object, prefixes),
            );
          }
        }
        None => println!("Rule '{}' not found", subrest),
      }
    }

    "load" => {
      if subrest.is_empty() {
        println!("Usage: rule load <file.rules>");
        return Ok(());
      }
      match RuleFile::parse(subrest) {
        Ok(rule_file) => {
          let (loaded, rejected) = add_rules_reporting(engine, rule_file.rules);
          for msg in &rejected {
            println!("Error: {msg}");
          }
          print!("Loaded {} rule(s) from '{}'", loaded, subrest);
          if !rejected.is_empty() {
            print!(" ({} rejected)", rejected.len());
          }
          println!();
          if !rule_file.tests.is_empty() {
            println!(
              "  ({} test(s) also loaded — use 'test-rule {}' to run them)",
              rule_file.tests.len(),
              subrest
            );
          }
        }
        Err(e) => println!("Error loading '{}': {}", subrest, e),
      }
    }

    "" => {
      println!("Rule sub-commands: add, list, show, test, remove, load");
    }

    other => {
      println!(
        "Unknown rule sub-command: '{}'. Options: add, list, show, test, remove, load",
        other
      );
    }
  }

  Ok(())
}

fn handle_rule_test<D: Dataset>(
  rule_name: &str,
  engine: &mut ReasoningDataset<D>,
  prefixes: &PrefixMap,
) -> Result<(), Box<dyn std::error::Error>> {
  let rule = match engine.rule(rule_name) {
    Some(r) => r.clone(),
    None => {
      println!(
        "Rule '{}' not found. Use 'rule list' to see available rules.",
        rule_name
      );
      return Ok(());
    }
  };

  println!("Testing rule: {}", rule.name);
  println!();

  // Show rule structure
  println!("  IF:");
  for cond in &rule.conditions {
    println!("    {}", format_condition(cond, prefixes));
  }
  println!("  THEN:");
  for cons in &rule.conclusions {
    println!(
      "    {} {} {}",
      format_pattern_term(&cons.subject, prefixes),
      format_pattern_term(&cons.predicate, prefixes),
      format_pattern_term(&cons.object, prefixes),
    );
  }
  println!();

  // Create a minimal test engine with just this rule
  let mut test_engine = custom_reasoner(InMemoryDataset::new(), vec![rule.clone()])
    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

  // Generate synthetic test data based on condition patterns
  println!("  Generating test data from condition patterns...");
  let mut test_data = Vec::new();
  let mut var_counter = 0u32;
  let mut var_values: HashMap<String, NamedNode> = HashMap::new();

  for cond in rule.conditions {
    // Only ordinary triple patterns map to synthetic data triples; builtin
    // calls (`( ?x ?y ) math:sum ?z`) compute from already-bound inputs and
    // assert nothing, so there is nothing to seed for them.
    let cond = match cond {
      Condition::Pattern(p) => p,
      _ => continue,
    };
    let s = resolve_test_term(&cond.subject, &mut var_values, &mut var_counter, prefixes);
    let p = resolve_test_term_nn(&cond.predicate, &mut var_values, &mut var_counter, prefixes);
    let o = resolve_test_term(&cond.object, &mut var_values, &mut var_counter, prefixes);

    let triple = Triple::new(
      NamedNode::new(s.as_str()).unwrap(),
      p,
      NamedNode::new(o.as_str()).unwrap(),
    );
    println!(
      "    + {} {} {}",
      prefixes.compact(format!("{}", triple.subject).as_str()),
      prefixes.compact(triple.predicate.as_str()),
      prefixes.compact_term(&triple.object.clone().into()),
    );
    test_data.push(triple);
  }

  for triple in &test_data {
    test_engine.add_quad(triple.clone().in_graph(GraphName::DefaultGraph))?;
  }

  println!();
  println!("  Running reasoning...");
  let start = Instant::now();
  test_engine.materialize()?;
  let elapsed = start.elapsed();

  let stats = test_engine.stats();
  println!("  Done in {:.2?}", elapsed);
  println!("  Inferences: {}", stats.triples_inferred);

  if stats.triples_inferred > 0 {
    println!();
    println!("  ✅ Rule fired! Inferred triples:");
    let inferred = test_engine.inferred_triples();
    for triple in &inferred {
      println!(
        "    {} {} {}",
        prefixes.compact(format!("{}", triple.subject).as_str()),
        prefixes.compact(triple.predicate.as_str()),
        prefixes.compact_term(&triple.object),
      );
    }

    // Verify expected consequences
    println!();
    println!("  Checking expected consequences:");
    for cons in rule.conclusions {
      let s = var_values
        .get(&pattern_var_name(&cons.subject))
        .map(|nn| nn.as_str().to_string())
        .unwrap_or_else(|| pattern_concrete_uri(&cons.subject));
      let p = var_values
        .get(&pattern_var_name(&cons.predicate))
        .map(|nn| nn.as_str().to_string())
        .unwrap_or_else(|| pattern_concrete_uri(&cons.predicate));
      let o = var_values
        .get(&pattern_var_name(&cons.object))
        .map(|nn| nn.as_str().to_string())
        .unwrap_or_else(|| pattern_concrete_uri(&cons.object));

      if !s.is_empty() && !p.is_empty() && !o.is_empty() {
        let found = test_engine.contains(
          Quad::new(
            NamedNode::new(&s).unwrap(),
            NamedNode::new(&p).unwrap(),
            Term::from(NamedNode::new(&o).unwrap()),
            GraphName::DefaultGraph,
          )
          .as_ref(),
        );
        let (icon, lbl) = match found {
          Ok(true) => ("✅", "FOUND"),
          Ok(false) => ("❌", "MISSING"),
          _ => ("❌", "ERROR"),
        };
        println!(
          "    {} {} {} {} — {}",
          icon,
          prefixes.compact(&s),
          prefixes.compact(&p),
          prefixes.compact(&o),
          lbl
        );
      }
    }
  } else {
    println!();
    println!("  ⚠️  Rule did not fire. This could mean:");
    println!("    - The generated test data didn't match conditions");
    println!("    - The rule requires more specific data");
    println!("  Try adding data manually and running 'reason'.");
  }

  Ok(())
}

// ─────────────────────────────────────────────
// REPL sub-command: inline test
// ─────────────────────────────────────────────

fn handle_inline_test<D: Dataset>(
  rest: &str,
  engine: &mut ReasoningDataset<D>,
  prefixes: &PrefixMap,
) -> Result<(), Box<dyn std::error::Error>> {
  let parts: Vec<&str> = rest.splitn(2, ' ').collect();
  let subcmd = parts.first().map(|s| s.to_lowercase()).unwrap_or_default();
  let subrest = parts.get(1).map(|s| s.trim()).unwrap_or("");

  match subcmd.as_str() {
    "has" | "expect" => {
      if subrest.is_empty() {
        println!("Usage: test has <subject> <predicate> <object>");
        return Ok(());
      }
      let tokens: Vec<&str> = subrest.split_whitespace().collect();
      match parse_triple_terms(&tokens, prefixes) {
        Ok(triple) => {
          if let Ok(true) =
            engine.contains(triple.clone().in_graph(GraphName::DefaultGraph).as_ref())
          {
            println!("  ✅ FOUND: {}", prefixes.compact_triple(&triple));
          } else {
            println!("  ❌ NOT FOUND: {}", prefixes.compact_triple(&triple));
          }
        }
        Err(e) => println!("Parse error: {}", e),
      }
    }

    "not" | "reject" => {
      if subrest.is_empty() {
        println!("Usage: test not <subject> <predicate> <object>");
        return Ok(());
      }
      let tokens: Vec<&str> = subrest.split_whitespace().collect();
      match parse_triple_terms(&tokens, prefixes) {
        Ok(triple) => {
          if let Ok(true) =
            engine.contains(triple.clone().in_graph(GraphName::DefaultGraph).as_ref())
          {
            println!(
              "  ❌ UNEXPECTEDLY PRESENT: {}",
              prefixes.compact_triple(&triple),
            );
          } else {
            println!(
              "  ✅ CORRECTLY ABSENT: {}",
              prefixes.compact_triple(&triple),
            );
          }
        }
        Err(e) => println!("Parse error: {}", e),
      }
    }

    "count" => {
      if subrest.is_empty() {
        println!("Usage: test count <expected_number>");
        return Ok(());
      }
      match subrest.parse::<usize>() {
        Ok(expected) => {
          let actual = engine.count_matching(None, None, None, None)?;
          if actual == expected {
            println!("  ✅ Triple count matches: {}", actual);
          } else {
            println!("  ❌ Expected {} triples, found {}", expected, actual);
          }
        }
        Err(_) => println!("Invalid number: {}", subrest),
      }
    }

    "scenario" => {
      println!("Running inline scenario test...");
      println!("Enter assertions, then 'test run' to execute, 'test done' to finish.");
      println!("(Not yet implemented — use 'test has' / 'test not' for now)");
    }

    "" => {
      println!("Test sub-commands:");
      println!("  test has <s> <p> <o>    — Assert triple exists");
      println!("  test not <s> <p> <o>    — Assert triple does NOT exist");
      println!("  test count <n>          — Assert triple count");
    }

    other => {
      println!(
        "Unknown test sub-command: '{}'. Type 'test' for options.",
        other
      );
    }
  }

  Ok(())
}

// ─────────────────────────────────────────────
// SPARQL execution
// ─────────────────────────────────────────────

fn run_sparql_query(engine: &ReasoningDataset<InMemoryDataset>, query: &str, prefixes: &PrefixMap) {
  // Prepend prefix declarations
  let mut full_query = String::new();
  full_query.push_str(prefixes.to_sparql().as_str());
  full_query.push_str(query);

  let start = Instant::now();
  match engine.sparql_query(&full_query) {
    Ok(results) => {
      let elapsed = start.elapsed();
      match results {
        oxigraph::sparql::QueryResults::Solutions(solutions) => {
          let vars: Vec<String> = solutions
            .variables()
            .iter()
            .map(|v| v.as_str().to_string())
            .collect();

          // Header
          println!("{}", "─".repeat(70));
          for v in &vars {
            print!("  {:20}", format!("?{}", v));
          }
          println!();
          println!("{}", "─".repeat(70));

          let mut count = 0usize;
          for solution in solutions {
            match solution {
              Ok(sol) => {
                for v in &vars {
                  let val = sol
                    .get(v.as_str())
                    .map(|term| prefixes.compact_term(term))
                    .unwrap_or_else(|| "(unbound)".to_string());
                  print!("  {:20}", val);
                }
                println!();
                count += 1;
              }
              Err(e) => println!("  Error: {}", e),
            }
          }

          println!("{}", "─".repeat(70));
          println!("{} result(s) in {:.2?}", count, elapsed);
        }
        oxigraph::sparql::QueryResults::Boolean(b) => {
          println!(
            "Result: {} ({:.2?})",
            if b { "true" } else { "false" },
            elapsed
          );
        }
        oxigraph::sparql::QueryResults::Graph(_) => {
          println!("CONSTRUCT/DESCRIBE results (not shown in tabular form)");
        }
      }
    }
    Err(e) => println!("SPARQL error: {}", e),
  }
}

// ─────────────────────────────────────────────
// Formatting helpers
// ─────────────────────────────────────────────

fn format_pattern_term(pt: &PatternTerm, prefixes: &PrefixMap) -> String {
  match pt {
    PatternTerm::Variable(v) => format!("?{}", v.0),
    PatternTerm::Concrete(term) => prefixes.compact_term(term),
  }
}

/// Render a rule-body condition for display: an ordinary triple, or a
/// list-subject builtin call `( arg… ) predicate output`.
fn format_condition(cond: &Condition, prefixes: &PrefixMap) -> String {
  match cond {
    Condition::Pattern(p) => format!(
      "{} {} {}",
      format_pattern_term(&p.subject, prefixes),
      format_pattern_term(&p.predicate, prefixes),
      format_pattern_term(&p.object, prefixes),
    ),
    Condition::Builtin(call) => {
      let args = call
        .args
        .iter()
        .map(|a| format_pattern_term(a, prefixes))
        .collect::<Vec<_>>()
        .join(" ");
      format!(
        "( {} ) {} {}",
        args,
        prefixes.compact_term(&call.predicate.clone().into()),
        format_pattern_term(&call.output, prefixes),
      )
    }
    Condition::NotIncludes { formula } => {
      format!("?_scope log:notIncludes {}", format_formula(formula, prefixes))
    }
    Condition::Aggregate { op, select, formula, out } => format!(
      "( ?{} {} ?_list ) log:collectAllIn ?_scope . ?_list {} {}",
      select.0,
      format_formula(formula, prefixes),
      op.n3_name(),
      format_pattern_term(out, prefixes),
    ),
    Condition::ForAll { domain, body } => format!(
      "( {} {} ) log:forAllIn ?_scope",
      format_formula(domain, prefixes),
      format_formula(body, prefixes),
    ),
    Condition::Path { subject, path, object } => format!(
      "{} {} {}",
      format_pattern_term(subject, prefixes),
      path.expr,
      format_pattern_term(object, prefixes),
    ),
  }
}

fn format_formula(conds: &[Condition], prefixes: &PrefixMap) -> String {
  let inner: Vec<String> = conds.iter().map(|c| format_condition(c, prefixes)).collect();
  format!("{{ {} }}", inner.join(" . "))
}

fn pattern_var_name(pt: &PatternTerm) -> String {
  match pt {
    PatternTerm::Variable(v) => format!("{}", v),
    _ => String::new(),
  }
}

fn pattern_concrete_uri(pt: &PatternTerm) -> String {
  match pt {
    PatternTerm::Concrete(Term::NamedNode(nn)) => nn.as_str().to_string(),
    _ => String::new(),
  }
}

/// Generate a synthetic NamedNode value for a variable during rule testing
fn resolve_test_term(
  pt: &PatternTerm,
  var_values: &mut HashMap<String, NamedNode>,
  counter: &mut u32,
  _prefixes: &PrefixMap,
) -> String {
  match pt {
    PatternTerm::Variable(v) => {
      let name = format!("{}", v);
      if let Some(nn) = var_values.get(&name) {
        nn.as_str().to_string()
      } else {
        *counter += 1;
        let nn = NamedNode::new(format!("http://example.org/_test_{}", counter)).unwrap();
        let uri = nn.as_str().to_string();
        var_values.insert(name, nn);
        uri
      }
    }
    PatternTerm::Concrete(Term::NamedNode(nn)) => nn.as_str().to_string(),
    PatternTerm::Concrete(Term::Literal(lit)) => {
      // For testing purposes, create a named node stand-in
      format!("http://example.org/_literal_{}", lit.value())
    }
    _ => {
      *counter += 1;
      format!("http://example.org/_test_{}", counter)
    }
  }
}

fn resolve_test_term_nn(
  pt: &PatternTerm,
  var_values: &mut HashMap<String, NamedNode>,
  counter: &mut u32,
  prefixes: &PrefixMap,
) -> NamedNode {
  let uri = resolve_test_term(pt, var_values, counter, prefixes);
  NamedNode::new(&uri).unwrap()
}

// ─────────────────────────────────────────────
// REPL help
// ─────────────────────────────────────────────

// Hand-written. When adding or removing an entry in REPL_COMMANDS, update this text.
fn format_repl_help(help_message: Option<String>) -> String {
  format!(
    r#"
REPL COMMANDS:

  Data manipulation:
    assert <s> <p> <o>          Assert a triple (prefix:local or <full-uri>)
    retract <s> <p> <o>         Remove a triple
    clear                       Clear all triples and inferences
    reset                       Clear triples and reset engine state

  Reasoning:
    reason (or 'r')             Run forward chaining to fixpoint
    reason-verbose (or 'rv')    Run with per-iteration detail

  Querying:
    types <subject>             Show all rdf:type for subject
    why <s> <p> <o>             Show proofs of a triple (; next, . stop)
{}
    query <SPARQL>;             Run SPARQL SELECT/ASK (end with ;)
    dump                        Print all triples
    dump-inferred               Print only inferred triples
    stats                       Show reasoning statistics
    count                       Count total triples

  Rules:
    rule add <def>              Add a custom rule (see below)
    rule list                   List all active rules
    rule show <name>            Show rule details
    rule test <name>            Auto-test a rule with synthetic data
    rule remove <name>          Remove a rule
    rule load <file>            Load rules from .rules file

  Testing:
    test has <s> <p> <o>        Assert triple exists in store
    test not <s> <p> <o>        Assert triple does NOT exist
    test count <n>              Assert triple count

  Prefixes:
    prefixes                    Show active prefixes
    prefix <short> <uri>        Add a prefix

  Term syntax:
    ex:foo                      Prefixed name
    <http://full/uri>           Full URI
    ?x                          Variable (in rules)
    "literal"                   String literal

  Other:
    help                        {}
    quit / exit                 Exit REPL

RULE SYNTAX:
    rule add uncle: ?x :parent ?y, ?y :brother ?z -> ?x :uncle ?z
    rule add mortal: ?x rdf:type :Human -> ?x :will :die

TEST FILE FORMAT (.rules):
    # Comments start with hash
    @prefix ex: <http://example.org/> .

    @rule transitive_subclass
    @if ?x rdfs:subClassOf ?y, ?y rdfs:subClassOf ?z
    @then ?x rdfs:subClassOf ?z

    @test transitive_subclass
    @data ex:A rdfs:subClassOf ex:B .
    @data ex:B rdfs:subClassOf ex:C .
    @expect ex:A rdfs:subClassOf ex:C .
    @reject ex:C rdfs:subClassOf ex:A .
"#,
    whynot_repl_help(),
    help_message.unwrap_or("This message".to_string())
  )
}

#[cfg(test)]
mod tests {
  use super::*;
  use retox::Variable;

  fn engine() -> ReasoningDataset<InMemoryDataset> {
    ReasoningDataset::new(InMemoryDataset::new()).unwrap()
  }
  fn rule(src: &str) -> Rule {
    Rule::parse(src, &PrefixMap::new()).unwrap()
  }

  #[test]
  fn reason_lists_inconsistencies() {
    let ttl = "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
      <http://e/p> a owl:IrreflexiveProperty . <http://e/a> <http://e/p> <http://e/a> .";
    let mut ds = InMemoryDataset::new();
    for q in oxrdfio::RdfParser::from_format(oxrdfio::RdfFormat::Turtle).for_slice(ttl.as_bytes()) {
      ds.insert(q.unwrap());
    }
    let e = make_reasoner(Profile::Owl, ds).unwrap();
    let lines = inconsistency_lines(&e, &PrefixMap::new());
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("prp-irp"), "{lines:?}");
  }

  #[test]
  fn reason_reports_malformed_owl_lists() {
    let ttl = "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n\
      @prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n\
      <http://e/C> owl:intersectionOf _:l . _:l rdf:first <http://e/A> .";
    let mut ds = InMemoryDataset::new();
    for q in oxrdfio::RdfParser::from_format(oxrdfio::RdfFormat::Turtle).for_slice(ttl.as_bytes()) {
      ds.insert(q.unwrap());
    }
    let e = make_reasoner(Profile::Owl, ds).unwrap();
    let errors = e.owl_list_errors();
    assert_eq!(errors.len(), 3, "{errors:?}"); // cls-int1, cls-int2, scm-int
    assert!(errors[0].to_string().starts_with("malformed list in cls-int1 axiom on <http://e/C>"), "{}", errors[0]);
  }

  #[test]
  fn repl_rejected_rule_keeps_state() {
    let mut e = engine();
    // valid rule with the same name as the bad one below
    e.add_rule(rule("bad: ?x ex:p ?y -> ?x ex:q ?y")).unwrap();
    let t = parse_triple_terms(&["ex:a", "ex:p", "ex:b"], &PrefixMap::new()).unwrap();
    e.add_quad(t.in_graph(GraphName::DefaultGraph)).unwrap();
    let before = e.all_triples().len();

    let (loaded, rejected) =
      add_rules_reporting(&mut e, vec![rule("bad: ?x ex:p ?y -> ?x ex:q ?z")]);
    assert_eq!(loaded, 0);
    assert_eq!(rejected.len(), 1);
    assert!(
      rejected[0].contains("?z") && rejected[0].contains("'bad'"),
      "{}",
      rejected[0]
    );
    // old same-name rule intact: head object is still ?y, not ?z
    let kept = e.rule("bad").expect("old rule kept");
    assert_eq!(e.rule_count(), 1);
    assert_eq!(
      kept.conclusions[0].object,
      PatternTerm::Variable(Variable("y".to_string()))
    );
    assert_eq!(e.all_triples().len(), before);
  }

  #[test]
  fn repl_rule_load_skips_bad_rule() {
    let mut e = engine();
    let rules = vec![
      rule("good1: ?x ex:p ?y -> ?x ex:q ?y"),
      rule("bad: ?x ex:p ?y -> ?x ex:q ?z"),
      rule("good2: ?x ex:q ?y -> ?y ex:r ?x"),
    ];
    let (loaded, rejected) = add_rules_reporting(&mut e, rules);
    assert_eq!((loaded, rejected.len()), (2, 1));
    assert!(e.rule("good1").is_some() && e.rule("good2").is_some() && e.rule("bad").is_none());
  }

  // Real repro file: RuleFile::parse still accepts the invalid rule (no validation),
  // add_rules_reporting rejects it.
  #[test]
  fn repl_bad_rules_file_parses_then_rejects() {
    let path = std::env::temp_dir().join(format!("retox_repl_bad_{}.rules", std::process::id()));
    std::fs::write(
      &path,
      "@prefix ex: <http://example.org/> .\n@rule bad\n@if ?x ex:p ?y\n@then ?x ex:q ?z\n",
    )
    .unwrap();
    let rf = RuleFile::parse(path.to_str().unwrap()).expect("RuleFile::parse must not validate");
    let _ = std::fs::remove_file(&path);
    let mut e = engine();
    let (loaded, rejected) = add_rules_reporting(&mut e, rf.rules);
    assert_eq!((loaded, rejected.len()), (0, 1));
    assert!(rejected[0].contains("?z"), "{}", rejected[0]);
  }
}
