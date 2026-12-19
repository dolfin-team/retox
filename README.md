# retox

[![crates.io](https://img.shields.io/crates/v/retox.svg)](https://crates.io/crates/retox)
[![docs.rs](https://docs.rs/retox/badge.svg)](https://docs.rs/retox)
[![license](https://img.shields.io/crates/l/retox.svg)](https://github.com/dolfin-team/retox)

A forward-chaining **RDFS / OWL 2 RL reasoner with N3 rules**, written in Rust, over
[oxrdf](https://crates.io/crates/oxrdf) graphs. It can explain every answer it gives:
for a derived triple it shows a proof tree, and for a missing triple it shows a failure tree.

retox is the inference engine of the [Dolfin language](https://www.dolfin.fr) tool suite.
Dolfin `.dlf` models are compiled to OWL/Turtle and N3 rules by
[irukame](https://github.com/dolfin-team/irukame). retox runs those rules, and
[dolfin-shacl](https://github.com/dolfin-team/dolfin-shacl) validates the result.
The [radeau](https://github.com/dolfin-team/radeau) CLI and the Agrafe platform depend on it too.
retox does not depend on Dolfin, though: any Turtle data with N3 rules will do.

## At a glance

- **Rete engine** with incremental assertion and retraction. An insert or delete is
  propagated without re-running everything (except T-box, hierarchy and identity edits, which
  trigger a re-materialization).
- **Hybrid materialization**: rule consequences are materialized. Subclass and subproperty
  closure, `owl:sameAs` and `owl:inverseOf` are answered by query-time indices, not stored
  (built on [rdfs-hierarchy](https://crates.io/crates/rdfs-hierarchy)).
- **Rule presets**: RDFS, OWL 2 RL (property, class, schema and list-axiom rules) and OWL
  inconsistency detection (see [Rule profiles](#rule-profiles)).
- **N3 rules** with negation-as-failure, universal quantification, aggregates, SPARQL-style
  property paths and existentials (Skolemized). Builtins cover math, dates, durations and
  unit-aware quantities.
- **Stratification**: a rule set with negation or aggregates is split into strata. If it
  cannot be stratified (for example, a negative cycle or a non-terminating existential), it is
  rejected with an error and never run.
- **Explanations**: `explain` returns proof trees and `whynot` returns failure trees with
  near misses. Both are available from the library, the CLI and the REPL, as text or JSON.
- **Backward chaining**: a tabled, goal-directed engine handles lazy queries, explanations
  and time-dependent rules.
- **Clock overlay**: rules that read `time:currentTime` are split off. Everything else is
  materialized once, and the clock-dependent rules are re-run per request at a given instant.
- **SPARQL 1.2** over base plus inferred triples (feature `sparql`).
- **RDF 1.2**: triple terms and `rdf:reifies` in input data.
- **wasm32**: builds with `default-features = false`.

## Install

```sh
cargo install retox            # the CLI
```

```toml
[dependencies]
retox = "0.2"                                                          # library + CLI deps
retox = { version = "0.2", default-features = false, features = ["sparql"] }  # library only
```

| Feature | Default | What it adds |
|---|---|---|
| `sparql` | yes | SPARQL over the reasoning dataset (in-memory oxigraph `Store`, no RocksDB) |
| `cli` | yes | the `retox` binary (REPL, `explain`, `whynot`, `test-rule`); pulls in clap, rustyline, env_logger |

With `default-features = false` the crate has no CLI dependencies and compiles for `wasm32`.

## Command line

Given `zoo.ttl`:

```turtle
@prefix :     <http://example.org/zoo#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
:Dog rdfs:subClassOf :Mammal .
:Mammal rdfs:subClassOf :Animal .
:rex a :Dog ; :age 4 .
:tom a :Cat .
```

and `rules.n3`:

```n3
@prefix :     <http://example.org/zoo#> .
@prefix math: <http://www.w3.org/2000/10/swap/math#> .
{ ?x a :Mammal . ?x :age ?a . ?a math:greaterThan 2 } => { ?x a :Adult } .
```

**Explain** a derived triple:

```text
$ retox explain zoo.ttl rules.n3 :rex rdf:type :Adult
proof #1
:rex rdf:type :Adult                 [rule n3_rule_1 ?a="4"^^xsd:integer ?x=:rex]
├─ :rex rdf:type :Mammal             [closure typeHierarchy]
│  ├─ :rex rdf:type :Dog             [file zoo.ttl]
│  └─ :Dog rdfs:subClassOf :Mammal   [file zoo.ttl]
├─ :rex :age "4"^^xsd:integer        [file zoo.ttl]
└─ "4"^^xsd:integer > "2"^^xsd:integer  [builtin held]
```

**Why not?** Ask about a triple that is not derived:

```text
$ retox whynot zoo.ttl rules.n3 :tom rdf:type :Adult
✗ :tom rdf:type :Adult                  is not derivable from current data and rules
├─ 1 stored facts for :tom rdf:type :Adult   closure
│     types of :tom: :Cat; their superclasses: none; none reaches :Adult
├─ 2 rule n3_rule_1                     rule failed
│  │  conjunct 1 `?x rdf:type :Mammal` failed
│  └─ 2.1 conjunct 1                    goal
│     ├─ 2.1.1 stored facts for :tom rdf:type :Mammal  [expand 2.1.1]
…
```

| Command | Purpose |
|---|---|
| `retox` / `retox repl [-p bare\|rdfs\|owl]` | interactive REPL (default profile `rdfs`) |
| `retox demo` | built-in Animal / Mammal / Dog demo |
| `retox explain FILES… S P O [--max N \| --all] [--json] [-p profile]` | proof trees (one proof by default) |
| `retox whynot FILES… S P O [--depth N] [--all-fail] [--json] [-p profile]` | failure tree (depth 3 by default) |
| `retox test-rule FILE.rules` | run the `@test` blocks of a rule file |

Input files for `explain` and `whynot`:
- `.n3` files supply rules, and their facts go to the default graph.
- `.rules` files use the rule-file format described below.
- Any other RDF file (Turtle, N-Triples, RDF/XML…) is loaded as one named graph per file,
  so each proof leaf names the file its fact came from.
- Terms are written as `ex:foo`, `<http://…>`, `?x` or `"literal"`, using the prefixes
  declared in the loaded files.

### REPL

```text
retox> prefix ex <http://example.org/>
retox> + ex:ann ex:parent ex:bob
retox> + ex:bob ex:brother ex:carl
retox> rule add uncle: ?x ex:parent ?y, ?y ex:brother ?z -> ?x ex:uncle ?z
retox> reason
retox> why ex:ann ex:uncle ex:carl        # proofs one at a time: ';' next, '.' stop
retox> whynot ex:bob ex:uncle ex:carl     # then: expand 2.1 / more 2 / allfail 2
retox> select ?s ?o where { ?s ex:uncle ?o };
```

Other commands: `types <s>`, `dump`, `dump-inferred`, `stats`, `count`, `prefixes`,
`reset`, `rule list|show|test|load`, `test has|not|count`. Type `help` for the full list.
History is kept in `.retox_history`, and `RUST_LOG=debug retox repl` shows engine logging.

### Rule files with tests

`.rules` is a compact rule format with built-in unit tests:

```text
@prefix ex: <http://example.org/> .
@rule uncle
@if ?x ex:parent ?y, ?y ex:brother ?z
@then ?x ex:uncle ?z

@test basic
@data   ex:ann ex:parent ex:bob .
@data   ex:bob ex:brother ex:carl .
@expect ex:ann ex:uncle ex:carl .
@reject ex:bob ex:uncle ex:carl .
```

`retox test-rule uncle.rules` runs each test over the RDFS rules plus the file's rules. It
exits with a non-zero status if any test fails.

## Library

```rust
use oxrdf::{GraphName, NamedNode, Triple, vocab::rdf};
use retox::model::{dataset::InMemoryDataset, reasoning_dataset::ReasoningDataset};
use retox::{Origin, PrefixMap, load_n3_rules_from_str, rdfs_rules, render_proof};

let (rules, facts) = load_n3_rules_from_str(N3)?;  // `{…} => {…}` rules + top-level facts
let base = InMemoryDataset::from_quads(
  facts.into_iter().map(|t| t.in_graph(GraphName::DefaultGraph)).collect(),
);

let mut ds = ReasoningDataset::new(base)?;
ds.add_rules(rdfs_rules())?;
ds.add_rules(rules)?;
ds.materialize()?;

for q in ds.inferred_triples() { println!("{q}"); }      // materialized rule output

let goal = Triple::new(NamedNode::new("http://example.org/zoo#rex")?, rdf::TYPE.into_owned(),
                       NamedNode::new("http://example.org/zoo#Adult")?);
let proofs = ds.explain(&goal, |it| it.take(1).collect::<Vec<_>>())?;
let why_not = ds.why_not(&goal)?;                        // WhyNot::Derivable | NotDerivable(tree)

// feature "sparql": the query sees base, inferred and closure triples alike
let rows = ds.sparql_query("SELECT ?x WHERE { ?x a <http://example.org/zoo#Animal> }")?;
```

A runnable version is in [`examples/quickstart.rs`](examples/quickstart.rs) (`cargo run --example quickstart`).

Key types:

| Item | Role |
|---|---|
| `ReasoningDataset<D: Dataset>` | the main entry point. It wraps a base dataset (treated as read-only) and implements `Dataset` over base + inferred + index-derived triples. Methods include `add_rules`, `add_builtin_profile`, `materialize`, `add_quad` / `remove_quad` (incremental), `explain`, `why_not`, `inconsistencies`, `sparql_query` and `stats`. |
| `InMemoryDataset`, `OxigraphDataset` | bundled `Dataset` implementations |
| `rdfs_reasoner`, `owl_reasoner`, `custom_reasoner` | one-call presets that return an already materialized `ReasoningDataset` |
| `load_n3_rules`, `load_n3_rules_from_str`, `parse_n3` | N3 loading; rules are named `n3_rule_1`, `n3_rule_2`, … |
| `Rule`, `RuleBuilder`, `Rule::parse` | build rules in code: `RuleBuilder::named("r").when(p).then(q).build()` |
| `ClockFree` → `Overlay` | materialize the clock-free part once, then `clock_free.at(now)` for each request |
| `ForwardChainEngine` | the storage-less Rete core, for embedding with your own store |
| `BackwardChainEngine` | tabled goal-directed prover over a dataset oracle |
| `stratify`, `stratify_tbox`, `rule_placement`, `clock_dependent` | static analyses (used by the Dolfin editor and form tooling) |

Limits: `DEFAULT_MAX_ROUNDS` (10 000) and `DEFAULT_MAX_DERIVED` (2 000 000) protect against
runaway rule sets. You can change them with `with_max_rounds` and `with_max_derived`.

## Rule profiles

| Set | Rules |
|---|---|
| `rdfs_rules()` | `rdfs2` (domain), `rdfs3` (range). `subClassOf` / `subPropertyOf` closure (`rdfs5/7/9/11`) is answered by indices. |
| `owl_simple_rules()` | `sameAs` symmetry and transitivity, symmetric and transitive properties |
| `owl_rl_rules()` | OWL 2 RL `prp-fp`, `prp-ifp`, `cls-svf1/2`, `cls-avf`, `cls-hv1/2`, `cls-maxc2`, `cls-maxqc3/4`, `scm-dom1/2`, `scm-rng1/2`, `scm-hv`, `scm-svf1/2`, `scm-avf1/2` |
| `OWL_LIST_RULES` | rules generated for each `rdf:List` axiom: `prp-spo2`, `cls-int1/2`, `scm-int`, `cls-uni`, `scm-uni`, `cls-oo`, `prp-key`, `prp-adp`, `cax-adc`, `eq-diff2/3`. Malformed lists are reported by `owl_list_errors()`. |
| `owl_inconsistency_rules()` | `eq-diff1`, `prp-irp`, `prp-asyp`, `prp-pdw`, `prp-npa1/2`, `cax-dw`, `cls-nothing2`, `cls-com`, `cls-maxc1`, `cls-maxqc1/2`, `dt-not-type`… These rules write report nodes, which `inconsistencies()` reads back. |

`RuleProfile::all(rdfs, owl)` and `builtin_rules(rdfs, owl, keep)` combine these sets, and
`profile_flags("rdfs,owl")` parses the CLI form.

## N3 dialect

Supported:

- `@prefix`, facts with `;` and `,`, and rules `{ body } => { head } .`.
- Literals: strings (with `@lang` or `^^type`), integers and decimals. Collections `( … )` are
  allowed as builtin subjects.
- Variables in the head only, and blank nodes, are existentials. They are Skolemized, and
  termination is checked statically.
- Property paths in predicate position, written as in SPARQL: `p1/p2`, `p1|p2`, `^p`, `p+`,
  `p*`, `p?`, `!p`, `!(p|^q)`.
- Negation: `?_scope log:notIncludes { … }`.
- Universal quantification: `( { domain } { body } ) log:forAllIn ?_scope`.
- Aggregates: `( ?v { pattern } ?list ) log:collectAllIn ?_scope . ?list math:sum ?total`.
  The reader can be `list:length`, `math:sum`, `math:min`, `math:max` or `math:avg`.

Builtins:

| Namespace | Builtins |
|---|---|
| `math:` `http://www.w3.org/2000/10/swap/math#` | `greaterThan`, `lessThan`, `equalTo`, `notEqualTo`, `notLessThan`, `notGreaterThan` (numbers, `xsd:date`, `xsd:dateTime`, durations); unary `absoluteValue`, `negation`, `floor`, `ceiling`, `rounded`; n-ary `( ?a ?b ) math:sum / difference / product / quotient ?r` |
| `dq:` `https://dolfin.dev/quantity#` | unit-aware comparisons (the six above plus `greaterThanOrEqual`, `lessThanOrEqual`) between unit-typed literals such as `"5"^^<https://dolfin.dev/unit/km>` and `"3000"^^<https://dolfin.dev/unit/m>`, with dimension checking and °C/°F offsets. Uses [dolfin-units](https://crates.io/crates/dolfin-units) and QUDT metadata. |
| `dt:` `https://dolfin.dev/time#` | `( ?to ?from ) dt:years ?d`, `dt:date`, `dt:time` |
| `time:` `http://www.w3.org/2000/10/swap/time#` | `"" time:currentTime ?now`. It returns one instant per materialization, which can be pinned with `pin_clock`. |
| `log:` | `equalTo`, `notEqualTo`, plus the quantifiers above |

Not supported yet: `@base`, `<=`, `@forAll` / `@forSome`, `[ … ]` blank-node syntax,
`true` / `false` keywords, double literals, and the `string:` / general `list:` builtins.
[docs/examples-math-rules.md](docs/examples-math-rules.md) has worked math examples.

## Architecture

```text
src/
  rules/       N3 lexer + LALRPOP grammar (n3/), Rule model, builtin rule sets,
               stratification, property paths (NFA), clock analysis, rule placement
  engine/      rete/ (alpha, beta, terminal nodes, builtin filters), forward_chain,
               backward_chain (tabled), explain/ (proofs, why_not), presets, origin
  model/       Dataset trait + in-memory/oxigraph backends, ReasoningDataset
               (strata, lifts, retraction, queries, SPARQL, clock overlay)
  index/       sameAs and inverseOf indices (subsumption comes from rdfs-hierarchy)
  main.rs      CLI + REPL;  whynot_cli.rs  why-not tree rendering
```

## Development

```sh
cargo test --all-features                     # ~820 unit + integration tests (CI also runs the other feature sets)
cargo run --example quickstart
cargo build --no-default-features             # library-only / wasm-ready build
RETOX_PROFILE=owl cargo run --release --example measure_materialize   # materialization benchmark
```

The code is formatted with `rustfmt` using 2-space indentation (`rustfmt.toml`).
`tests/fixtures/units_oracle/` is generated by `scripts/gen_units_oracle.py`.

## License

MIT
