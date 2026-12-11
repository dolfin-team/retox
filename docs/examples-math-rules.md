# Examples: math expressions in rules — actual state

Snapshot of what math in rules can and **cannot** do right now (Tier 1 landed,
Tier 2 not). Source of truth: `src/engine/rete/builtin_filter.rs`,
`src/tests/rules_test.rs` (`mod math_builtins`).

Two facts to hold first:

1. **Two ways in, both real.** There *is* an N3 text loader
   (`load_n3_rules_from_str`, `src/rules/n3/loader.rs:17`; lexer + `n3.lalrpop`
   grammar). Unary and comparison math need no special syntax — the math IRI is
   an ordinary predicate, so `{ … math:negation … } => { … }` parses fine and
   the network classifies it as a builtin at `add_rule`. The math *tests*
   themselves build rules **programmatically** (`Rule::new` / `TriplePattern` /
   `PatternTerm`); each example below shows both forms. Only Tier 2's list
   subject `( ?x ?y )` is missing from the lexer — see below.
2. **A builtin lives in one triple.** subject = input, predicate = the math IRI
   (`http://www.w3.org/2000/10/swap/math#…`), object = output / expected value.
   Three slots, so only **unary** functions fit. Binary/n-ary needs a list
   subject `( ?x ?y )` — not implemented (Tier 2).

Math IRI helper used throughout:

```rust
fn math(local: &str) -> NamedNode {
  NamedNode::new(format!("http://www.w3.org/2000/10/swap/math#{}", local)).unwrap()
}
```

---

## SUPPORTED today

### 1. Unary function mode — bind a *new* variable

The output var is unbound at this point in the body, so the builtin **computes
and binds** it; the head then uses it.

N3 notation:

```
{ ?x :temp ?t .  ?t math:negation ?n }  =>  { ?x :negTemp ?n }
```

Fact:

```
:a :temp 5 .                # integer literal
```

Rust (runnable — mirrors `test_unary_negation_binds_output`):

```rust
let rule = Rule::new(
  "negate_temp",
  vec![
    TriplePattern::new(  // ?x :temp ?t
      PatternTerm::Variable(Variable::new("x")),
      PatternTerm::Concrete(ex("temp").into()),
      PatternTerm::Variable(Variable::new("t")),
    ),
    TriplePattern::new(  // ?t math:negation ?n   <-- function mode, binds ?n
      PatternTerm::Variable(Variable::new("t")),
      PatternTerm::Concrete(math("negation").into()),
      PatternTerm::Variable(Variable::new("n")),
    ),
  ],
  vec![TriplePattern::new(  // => ?x :negTemp ?n
    PatternTerm::Variable(Variable::new("x")),
    PatternTerm::Concrete(ex("negTemp").into()),
    PatternTerm::Variable(Variable::new("n")),
  )],
);

let mut dataset = InMemoryDataset::new();
dataset.insert_many(
  vec![Triple::new(ex("a"), ex("temp"), Literal::from(5i64))]
    .into_iter()
    .map(|t| t.in_graph(GraphName::DefaultGraph)),
);
let mut reasoner = ReasoningDataset::new(dataset).unwrap();
reasoner.add_rules(vec![rule]).unwrap();
reasoner.materialize().unwrap();
```

Derived triple:

```
:a :negTemp -5 .            # xsd:integer (integer in → integer out)
```

### 2. The five unary functions

All take subject=input, object=output. Recognized in
`UnaryOp::from_iri` (`builtin_filter.rs:63`):

| math IRI            | f64 op      | example          | result |
|---------------------|-------------|------------------|--------|
| `math:absoluteValue`| `x.abs()`   | `-7`             | `7`    |
| `math:negation`     | `-x`        | `5`              | `-5`   |
| `math:floor`        | `x.floor()` | `2.7` (double)   | `2.0`  |
| `math:ceiling`      | `x.ceil()`  | `4`              | `4`    |
| `math:rounded`      | `x.round()` | `9`              | `9`    |

N3 (one rule each):

```
{ ?x :in ?v .  ?v math:absoluteValue ?r }  =>  { ?x :out ?r }
{ ?x :in ?v .  ?v math:floor         ?r }  =>  { ?x :out ?r }
```

Note the IRI is **`rounded`**, not `round`.

### 3. Datatype follows the input (Trap D)

The output literal's datatype is chosen deliberately, not `format!`-ed:

- input is `xsd:integer`  → output `xsd:integer` (`Literal::from(i64)`)
- input is anything else  → output `xsd:double`  (`Literal::from(f64)`)

```
:a :in 2.7 .                          # xsd:double
{ ?x :in ?v . ?v math:floor ?r } => { ?x :out ?r }
# derives:  :a :out 2.0e0 .           # xsd:double — NOT integer 2
```

Why it matters: later patterns match by **exact `Term` equality** (lexical).
`floor(2.7)` as `2.0` double will **not** unify with an `xsd:integer` `2`
pattern downstream.

### 4. Unary filter mode — output is a constant / already bound

If the object position is concrete (or a var bound upstream), the same builtin
**computes and checks equality** instead of binding. Subsumes the comparisons.

N3:

```
{ ?x :temp ?t .  ?t math:negation -5 }  =>  { ?x a :Matched }
```

```
:a :temp 5 .   →  negation(5) == -5  → fires,  :a a :Matched
:a :temp 5 .   →  negation(5) == 99  → does NOT fire
```

Rust object slot is the only change vs. example 1:

```rust
PatternTerm::Concrete(Literal::from(-5i64).into()),   // expected value, not a var
```

### 5. Comparison builtins — filter only, never bind

The original six. Both operands must be bound numeric literals; parsed as
`f64`; node returns `bool` (`builtin_filter.rs:113`).

```
math:greaterThan   math:lessThan   math:equalTo
math:greaterThanOrEqual   math:lessThanOrEqual   math:notEqualTo
```

N3 — keep a fact only when its temperature is above a threshold:

```
{ ?x :temp ?t .  ?t math:greaterThan 100 }  =>  { ?x a :Overheating }
```

`equalTo` / `notEqualTo` compare with an `f64::EPSILON` tolerance, so
`2.0 math:equalTo 2` holds across datatypes — unlike the exact-`Term` equality
used by filter-mode functions in §4.

---

## NOT YET SUPPORTED (Tier 2)

### Binary / n-ary arithmetic — `sum`, `difference`, `product`, `quotient`

Needs a **list subject** `( ?x ?y )`, which needs a `(`/`)` lexer token, an
AST collection → arg-vec, and `Rule.conditions` widened to a
`Condition = Pattern | BuiltinCall` enum. None of that exists yet.

```
# DESIRED (cwm syntax) — does NOT work today:
{ ( ?x ?y ) math:sum     ?z }  =>  { … }
{ ( ?x ?y ) math:product ?z }  =>  { … }
{ ( ?s 1  ) math:difference ?d }   # chained arithmetic
```

`( ?x ?y )` fits nowhere: `TriplePattern.subject` is a single `PatternTerm`
(Trap B). `is_builtin_predicate` (`builtin_filter.rs:177`) does **not** list
`sum`/`difference`/`product`/`quotient` — a rule using them is treated as an
ordinary alpha pattern (matches the literal predicate IRI, never computes).

### `math:exponentiation`

Listed in the W3C reference but **not** in `UnaryOp` — unrecognized.

### Infix expression syntax — explicitly rejected, will not be added

```
{ ?z = ?x + ?y }            # never. predicate-style only.
```

Handout §1: *"Do NOT add infix expression syntax to the AST — no `?x + ?y`."*

---

## One-line summary

| capability                                   | state |
|----------------------------------------------|-------|
| unary compute-and-bind (`negation`, …)       | ✅ |
| unary compute-and-check (constant output)    | ✅ |
| 6 comparison filters                          | ✅ |
| integer/double datatype preservation          | ✅ |
| binary/n-ary `sum`/`product`/… with `( )`     | ❌ Tier 2 |
| `exponentiation`                              | ❌ |
| infix `?x + ?y`                               | ❌ never |
| N3 *text* file (unary + comparison math)      | ✅ `load_n3_rules_from_str` |
| N3 *text* file with `( ?x ?y )` list subject  | ❌ Tier 2 (no `(` token) |

---

## Appendix — a complete N3 text file (unary + comparison only)

Loadable today via `load_n3_rules_from_str` / `load_n3_rules(path)`. No `( )`,
no `sum`/`product`, no infix.

```n3
@prefix ex:   <http://example.org/> .
@prefix math: <http://www.w3.org/2000/10/swap/math#> .

# Facts
ex:alice ex:balance -40 .
ex:bob   ex:temp    2.7 .
ex:carol ex:age     30 .

# Unary function mode — bind a new var
{ ?x ex:balance ?b . ?b math:absoluteValue ?a } => { ?x ex:debt ?a } .
{ ?x ex:temp    ?t . ?t math:floor         ?f } => { ?x ex:tempFloor ?f } .

# Comparison filter
{ ?x ex:age ?n . ?n math:greaterThanOrEqual 18 } => { ?x a ex:Adult } .
```

Derives: `ex:alice ex:debt 40`, `ex:bob ex:tempFloor 2.0e0`,
`ex:carol a ex:Adult`.
