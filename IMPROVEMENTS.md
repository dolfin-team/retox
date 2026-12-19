# Proposed improvements

Findings from a review of retox 0.2.0 (on 2026-12-19) and of the public dolfin-team crates that
use it (irukame, dolfin-shacl, radeau, rdfs-hierarchy). The baseline is healthy:
`cargo test --all-features` passes all 814 tests, with 9 ignored. Items are ordered by priority.

## P0: bugs

1. ✅ **Fixed:** relative IRIs are now resolved against `@base`, with tests in `loader.rs`.
   **`@base` makes the N3 loader panic.** The arm `N3Statement::Base(_) => todo!()` in
   `src/rules/n3/loader.rs:55` is reached by any N3 input containing `@base`. A library must not
   panic on user input. The fix is to resolve relative IRIs against the base, or at least
   return an error. To reproduce: `retox explain f.n3 :a :p :b` with `@base <http://ex/> .` in `f.n3`.
2. ✅ **Fixed:** every file is run, and a bad file is reported as a failure (`tests/test_rule_cli.rs`).
   **`retox test-rule` ignores every file after the first.** clap accepts `<FILES>...`, but
   `run_test_rule` reads only `args[0]` (`src/main.rs:294`). It should loop over the files
   and aggregate the pass and fail counts.
3. **The REPL help lists commands that do not exist.** `reason-verbose` (`rv`) and
   `rule remove <name>` appear in the help text (`src/main.rs:1744`, `:1761`) but have no
   handler. `test scenario` prints "not yet implemented". Either implement them
   (`ForwardChainEngine::remove_rule` already exists) or remove them from the help.
4. ✅ **Fixed** together with item 2.
   **`custom_reasoner(...).unwrap()` in `test-rule`.** A rule file that fails stratification
   crashes the CLI instead of reporting the failure as a test error.

## P1: reliability and tooling

4b. **The CLI ignores prefixes declared in `.n3` files.** `load_inputs` in `src/main.rs`
   collects prefixes only from RDF data files. With only `rules.n3`, the term `:b` cannot be
   resolved, and the CLI answers "not derivable" when it should report an unknown prefix.
   The CLI should merge the N3 prefixes, and an unknown prefix should be an error.

5. ✅ **Partly done:** `.github/ci.yml` (move it to `.github/workflows/` to enable it) runs tests on all three feature sets,
   clippy (deny-level lints only), the wasm32 builds and the quickstart example. The test
   suite did not compile without `sparql`; that is fixed. Still to do:
   - **`cargo fmt --check`.** The tree has about 940 rustfmt diffs across about 30 files,
     and no rustfmt setting reproduces the current style. Run `cargo fmt` once in a
     dedicated commit, then add the check to CI.
   - **`clippy -D warnings`.** There are about 170 style warnings, 55 of them
     `result_large_err`.

   The original item: **Add CI.** The repo has no `.github/workflows`. A minimal matrix would run:
   - `cargo fmt --check`
   - `cargo clippy --all-targets --all-features -- -D warnings`
   - `cargo test --all-features`
   - `cargo build --no-default-features`
   - `cargo build --no-default-features --target wasm32-unknown-unknown`

   The wasm32 build is a promise in the README and in `Cargo.toml` comments that nothing
   checks today. It matters because downstream crates (shape-validate, formol-web) rely on it.
6. **Fix the 9 compiler warnings.** They include dead fields in `engine/rete/terminal.rs`, a
   non-snake-case `expand_subClassOf_hierarchy` in `model/reasoning_dataset/hierarchy.rs:141`,
   and a blanket `#[allow(unused)]` in `rules/n3/mod.rs`.
7. **Turn internal-invariant panics into errors or `debug_assert!`s on library paths.**
   Examples:
   - `panic!("push_child: unknown parent node")` in `engine/rete/network.rs:328`
   - `HashMap::get(..).unwrap()` calls in the Rete network
   - `concrete(..).unwrap()` and `stack.pop().unwrap()` in `rules/stratify.rs`

   The 13 `RuleBuilder::build().unwrap()` calls on static rules in `builtins.rs` are fine.
8. **Add a CHANGELOG.** Three crates pin `retox = "0.2.0"`, and the history is a single
   monorepo import. Keep a Changelog plus `cargo-semver-checks` in CI would protect them.
9. **Add fuzzing and property tests.** A `cargo-fuzz` target on `load_n3_rules_from_str`
   would have caught the `@base` panic. A proptest could check that incremental
   `add_quad` / `remove_quad` gives the same result as a fresh `materialize()`. The
   clock-overlay suite already checks this equivalence for the overlay.

## P2: documentation

10. **Remove stale docs** (the README has now been updated):
    - `docs/examples-math-rules.md` says n-ary `( ?a ?b ) math:sum ?r` is "not implemented
      (Tier 2)", but the grammar and `builtin_filter.rs` implement sum, difference, product
      and quotient.
    - The doc comment of `rdfs_rules()` lists `rdfs5/7/9/11`, but the function returns only
      `rdfs2` and `rdfs3`. The commented-out rule code in `rules/builtins.rs` (around lines
      155 to 230) can go.
    - The module doc of `engine/backward_chain.rs` ("P1 … recursion not yet safe", "Placeholder
      for P2") contradicts the tabled implementation that is there now.
    - `lib.rs` and the clap `about` text say "reasoner on Oxigraph", but the engine is
      storage-agnostic and oxigraph is optional.
11. **Rustdoc for the public API.** `ReasoningDataset` should explain the hybrid model in its
    type docs: subsumption, `sameAs` and `inverseOf` are not in `inferred_triples()` but are
    visible through `quads_matching` and SPARQL. The quickstart shows that this surprises
    users. A crate-level example would also help.
12. **Remove monorepo-internal references from public comments.** Names such as splash-web,
    formol-web, shape-validate, `shacl-plan.md` and `quantity-datatypes-plan.md` mean nothing
    outside the monorepo. Either link the public repos or reword.
13. **Align the IRI domains.** The custom builtin namespaces use `https://dolfin.dev/…` while
    the homepage is `dolfin.fr`. Document the namespaces, or move them before 1.0 while
    changing them is still cheap.

## P3: features

14. **Close N3 dialect gaps.** Support `true` / `false` and double literals, `[ … ]`
    blank-node syntax, `<=`, and `@forAll` / `@forSome` (the parser could also reject the
    last two with a clear message). Add a `string:` builtin namespace (concatenation,
    contains, matches) and general `list:` builtins (`member`, `first`, `in`). Add the
    missing math builtins `remainder`, `integerQuotient` and `exponentiation`. These are
    common in EYE and cwm rule sets and would make retox a drop-in for more existing N3.
15. **Make the `.rules` format more robust.** Today it splits on whitespace, so a literal
    with a space breaks it, and it has no property paths. Reuse the N3 term lexer for
    `@data`, `@expect` and `@reject` lines.
16. **Improve the REPL.** Add `load <file>` for data files, which today can only be passed to
    `explain` and `whynot`. Add `rule remove`. Add `explain --json` parity.
17. **Run `test-rule` on `.n3` files.** Allow `# @test` blocks in N3 comments, so that the N3
    rules irukame emits from Dolfin can carry their own regression tests.
18. **Publish benchmarks.** `examples/measure_materialize.rs` notes that OWL 2 RL on 20 000
    instances exceeds 12 GiB. Track that number in CI, for example with criterion or iai, and
    look at reducing derivation-count memory.
19. **Split oversized modules.** `src/main.rs` (1.9k lines, CLI and REPL in one file) could
    become `cli/` and `repl/` modules. `src/tests/rules_test.rs` is 6.3k lines.
