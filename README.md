# retox

[![crates.io](https://img.shields.io/crates/v/retox.svg)](https://crates.io/crates/retox)
[![docs.rs](https://docs.rs/retox/badge.svg)](https://docs.rs/retox)
[![license](https://img.shields.io/crates/l/retox.svg)](https://github.com/dolfin-team/retox)

A forward-chaining RDFS / OWL reasoner over [oxrdf](https://crates.io/crates/oxrdf) graphs, with N3 rules.

- **Rete engine** with incremental assertion and retraction.
- **Presets**: no rules, RDFS, RDFS + OWL (`rdfs_reasoner`, `owl_reasoner`, `custom_reasoner`).
- **N3 rules** (`load_n3_rules`), with math, list, log and temporal builtins, and unit-aware quantity comparisons (through [dolfin-units](https://crates.io/crates/dolfin-units)).
- **Stratification** of rules with negation and aggregates; a rule set that cannot be stratified is reported, not run.
- **Explanations**: proof trees for a derived triple (`explain`), failure trees for a triple that is not derived (`whynot`).
- **SPARQL** over the base and inferred triples (feature `sparql`).

Part of the [Dolfin language](https://www.dolfin.fr) tool suite.

## Features

| Feature | Default | What it adds |
|---|---|---|
| `sparql` | yes | SPARQL over the reasoning dataset, oxigraph `Store` adapter |
| `cli` | yes | the `retox` binary (REPL, `explain`, `whynot`, `test-rule`) |

Library users who do not need the CLI take `default-features = false`. That build has no
clap / rustyline / env_logger and compiles for `wasm32`.

```toml
[dependencies]
retox = { version = "0.1", default-features = false, features = ["sparql"] }
```

## Command line

```sh
cargo install retox
retox                                              # interactive REPL
retox explain data.ttl rules.n3 ex:rex rdf:type ex:Animal
retox whynot data.ttl rules.n3 ex:rex rdf:type ex:Cat
```

## License

MIT
