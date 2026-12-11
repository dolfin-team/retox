use std::cmp::Ordering;
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::{Arc, OnceLock};

use dolfin_units::Dimensions;
use oxrdf::{Literal, NamedOrBlankNode, Term, Triple, vocab::xsd};
use oxsdatatypes::{Date, DateTime, DayTimeDuration, Double, Duration, Time, YearMonthDuration};
use smallvec::SmallVec;

use crate::{AggOp, BuiltinCall, Bindings, PatternTerm, TriplePattern, Variable, engine::rete::NodeId};

/// Base IRI for the W3C SWAP math builtins.
pub(crate) const MATH_NS: &str = "http://www.w3.org/2000/10/swap/math#";

/// Base IRI for dolfin unit-aware comparison predicates (`dq:greaterThan`, …).
/// These carry the same six local names as `math:` but compare physical
/// quantities by dimension + SI magnitude (see [`Operand::Quantity`]).
const DQ_NS: &str = "https://dolfin.dev/quantity#";

/// Base IRI for the W3C SWAP log builtins (`log:equalTo`, `log:notEqualTo`).
pub(crate) const LOG_NS: &str = "http://www.w3.org/2000/10/swap/log#";

/// `time:currentTime`, the W3C SWAP time builtin (`?x time:currentTime ?t`,
/// subject ignored). Bound to the run's [`Now`].
pub(crate) const CURRENT_TIME_IRI: &str = "http://www.w3.org/2000/10/swap/time#currentTime";

/// `( ?to ?from ) dt:years ?d`: the whole calendar years from `from` to `to`
/// (each an `xsd:date` or `xsd:dateTime`, read in its own timezone) as an
/// `xsd:yearMonthDuration` (`P18Y`, `-P2Y`). A year counts once its month
/// and day are reached, so `P18Y` is decided exactly on the birthday, unlike
/// a day-count `math:difference` (`P6574D`), which is indeterminate against
/// `P18Y`. Same formula as irukame's SHACL `age` function (shacl-plan.md).
const YEARS_IRI: &str = "https://dolfin.dev/time#years";

/// `?t dt:date ?d` / `?t dt:time ?d`: the UTC date / time of day of the
/// `xsd:dateTime` `?t`, zone-less (`now()` against a date / time field).
/// See [`now_part`].
const DATE_PART_IRI: &str = "https://dolfin.dev/time#date";
const TIME_PART_IRI: &str = "https://dolfin.dev/time#time";
/// `?lt retox:illTypedAs ?dt`: binds `?dt` to the datatype of `?lt` when its
/// lexical form is invalid for it ([`is_well_formed`]); fails otherwise. Used
/// by the OWL 2 RL `dt-not-type` rule.
pub(crate) const ILL_TYPED_IRI: &str = concat!(crate::model::vocab::inconsistency::retox_ns!(), "illTypedAs");

/// The instant `time:currentTime` returns: one `xsd:dateTime` for a whole
/// materialization, so a time-dependent rule sees the same value in every Rete
/// round, every stratum and the backward engine (SPARQL only fixes `NOW()` per
/// query). `Clone` shares the cell (one materialization: forward and backward
/// engine); a dataset copy uses [`detached`](Self::detached) instead.
///
/// Read lazily from the system clock (truncated to whole seconds) on first
/// use, then fixed: a run that never calls `time:currentTime` never touches the
/// clock, which also keeps wasm builds without a clock working.
#[derive(Clone, Default)]
pub struct Now(Arc<OnceLock<Term>>);

impl Now {
  /// A clock pinned to `at` (tests, reproducible runs).
  pub fn pinned(at: DateTime) -> Self {
    Self::from_term(date_time_term(at))
  }

  /// A clock already holding `t`.
  fn from_term(t: Term) -> Self {
    let cell = OnceLock::new();
    let _ = cell.set(t);
    Self(Arc::new(cell))
  }

  /// A clock not sharing this one's cell: the same instant if it was already
  /// read or pinned, else its own unset lazy cell. For copies of a dataset
  /// (`ReasoningDataset::clone_onto`): a copy's first read must not write the
  /// original's cell.
  pub fn detached(&self) -> Self {
    self.0.get().map_or_else(Self::default, |t| Self::from_term(t.clone()))
  }

  #[cfg(test)]
  pub(crate) fn cell(&self) -> &Arc<OnceLock<Term>> {
    &self.0
  }

  /// The instant, as a canonical `xsd:dateTime` literal.
  pub fn get(&self) -> &Term {
    self.0.get_or_init(|| {
      let now = DateTime::now();
      let frac = now.second().checked_rem(1).unwrap_or_default();
      date_time_term(now.checked_sub_day_time_duration(DayTimeDuration::new(frac)).unwrap_or(now))
    })
  }
}

impl std::fmt::Debug for Now {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_tuple("Now").field(&self.0.get()).finish()
  }
}

fn date_time_term(dt: DateTime) -> Term {
  Literal::new_typed_literal(dt.to_string(), xsd::DATE_TIME).into()
}

const QUDT_NS: &str = "http://qudt.org/schema/qudt/";

/// The QUDT self-description of unit datatypes the built-in table does not
/// know (Decision 3 of quantity-datatypes-plan.md: a project-namespace unit
/// datatype `<dt> qudt:conversionMultiplier c; qudt:hasDimensionVector qkdv:…`).
///
/// Filled from the facts *seeded* into the forward engine
/// ([`ForwardChainEngine::assert_triple`](crate::ForwardChainEngine::assert_triple)),
/// so it is complete before the first Rete round. Cleared on reset, shared
/// with the backward engine like [`Now`].
///
/// ponytail: metadata a rule *derives* is not seen; a comparison against such a
/// unit fails. Feed derived triples here too if a ruleset ever mints units.
#[derive(Clone, Default, Debug)]
pub struct UnitMeta(Arc<HashMap<String, UnitEntry>>);

#[derive(Clone, Default, Debug)]
struct UnitEntry {
  multiplier: Option<f64>,
  offset: Option<f64>,
  dim: Option<Dimensions>,
}

impl UnitMeta {
  /// Record `t` if it is a `qudt:conversionMultiplier` /
  /// `qudt:conversionOffset` / `qudt:hasDimensionVector` triple on an IRI.
  pub(crate) fn observe(&mut self, t: &Triple) {
    let Some(local) = t.predicate.as_str().strip_prefix(QUDT_NS) else { return };
    let NamedOrBlankNode::NamedNode(unit) = &t.subject else { return };
    let num = match &t.object {
      Term::Literal(l) => l.value().trim().parse::<f64>().ok().filter(|x| x.is_finite()),
      _ => None,
    };
    let dim = match &t.object {
      Term::NamedNode(v) => Dimensions::from_qudt_dimension_vector_iri(v.as_str()),
      _ => None,
    };
    let (num, dim) = match local {
      "conversionMultiplier" | "conversionOffset" if num.is_some() => (num, None),
      "hasDimensionVector" if dim.is_some() => (None, dim),
      _ => return,
    };
    let e = Arc::make_mut(&mut self.0).entry(unit.as_str().to_owned()).or_default();
    match local {
      "conversionMultiplier" => e.multiplier = num,
      "conversionOffset" => e.offset = num,
      _ => e.dim = dim,
    }
  }

  /// `(offset, multiplier, dimension)` of a fully described unit datatype,
  /// with QUDT's `SI = (value + offset) × multiplier`.
  fn get(&self, iri: &str) -> Option<(f64, f64, Dimensions)> {
    let e = self.0.get(iri)?;
    Some((e.offset.unwrap_or(0.0), e.multiplier?, e.dim.clone()?))
  }
}

/// A built-in node in the Rete network.
///
/// Built-ins come in two flavours, distinguished by [`function_mode`]:
///
/// - **Filter mode** (the original behaviour): the node tests already-bound
///   values and either passes the token through or drops it. All comparison
///   predicates (`math:greaterThan`, …) are always filters. A *function*
///   predicate (unary `negation`, n-ary `sum`, …) is also a filter when its
///   output position is already bound (a constant, or a variable bound
///   upstream): it computes the value and checks it for equality.
/// - **Function mode**: the node *computes* a value from its inputs (`args`)
///   and **binds** it to the output variable (`output`), introducing a new
///   variable into the token. This is decided at compile time in `add_rule`
///   when the output var is not yet in the accumulated variable set.
///
/// # Arity
///
/// A *unary* builtin (`?in math:negation ?out`) fits a plain triple and arrives
/// with `args = [subject]`, `output = object`. An *n-ary* builtin
/// (`( ?x ?y ) math:sum ?z`) cannot fit a three-position triple, so it arrives
/// as a `Condition::Builtin` whose argument list becomes `args` directly.
/// Comparison predicates are binary filters: `args = [left]`, `output = right`.
///
/// # Memory
///
/// Every built-in node stores the tokens it passed on (in function mode, the
/// *augmented* token: input token + output binding) in [`memory`], exactly
/// like a beta node. A downstream beta joins a new alpha match against that
/// memory directly. Re-filtering the upstream memory on every right
/// activation instead cloned and re-evaluated whole chains (a list-key rule
/// has a filter after every list cell), and in function mode it would also
/// drop the output binding. Filter results only depend on the token and the
/// materialization's fixed [`Now`], so a stored result never goes stale.
#[derive(Clone)]
pub struct BuiltinFilterNode {
  pub id: NodeId,
  pub parent: NodeId,
  pub predicate: String, // e.g., "...math#greaterThan" or "...math#sum"
  /// Input operands: the list elements of an n-ary call, the single subject of
  /// a unary function, or the left operand of a comparison.
  pub args: SmallVec<[PatternTerm; 2]>,
  /// Output position (the triple object): the variable to bind in function
  /// mode, or the right operand / expected value in filter mode.
  pub output: PatternTerm,
  /// `true` when this node computes its output and binds a new variable.
  /// Set in `add_rule` when the output var is unbound at this point in the chain.
  pub function_mode: bool,
  /// Tokens passed on (augmented in function mode, see the type-level note).
  pub memory: crate::engine::rete::beta::Memory<Bindings>,
  pub children: SmallVec<[NodeId; 4]>,
}

/// Classification of a recognized builtin predicate.
///
/// Exposed `pub(crate)` so backward-chaining can classify a
/// builtin by predicate IRI without a Rete node — see [`eval_builtin`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum BuiltinOp {
  /// A comparison: tests two bound operands, never binds (always filter mode).
  /// The flag is `true` for a `dq:` predicate, `false` for `math:` (they differ
  /// on duration-vs-duration, see [`CompareOp::apply`]).
  Compare(CompareOp, bool),
  /// `log:equalTo` (`true`) / `log:notEqualTo` (`false`): RDF term identity
  /// (SPARQL `sameTerm`), not value equality. Same filter contract as `Compare`.
  TermEq(bool),
  /// A unary value-producing function.
  Unary(UnaryOp),
  /// An n-ary (fold) value-producing function.
  Nary(NaryOp),
  /// `time:currentTime`: a nullary function (no inputs, subject ignored).
  Now,
  /// `dt:years`: whole calendar years between two instants.
  Years,
  /// `dt:date` (`true`) / `dt:time`: a dateTime's UTC date / time of day.
  Part(bool),
  /// `retox:illTypedAs`: the datatype of an ill-typed literal.
  IllTyped,
}

impl BuiltinOp {
  /// Classify a predicate IRI into a [`BuiltinOp`], or `None` if unrecognized.
  pub(crate) fn from_iri(iri: &str) -> Option<Self> {
    if let Some(u) = UnaryOp::from_iri(iri) {
      return Some(Self::Unary(u));
    }
    if let Some(n) = NaryOp::from_iri(iri) {
      return Some(Self::Nary(n));
    }
    if iri == CURRENT_TIME_IRI {
      return Some(Self::Now);
    }
    if iri == YEARS_IRI {
      return Some(Self::Years);
    }
    if iri == DATE_PART_IRI || iri == TIME_PART_IRI {
      return Some(Self::Part(iri == DATE_PART_IRI));
    }
    if iri == ILL_TYPED_IRI {
      return Some(Self::IllTyped);
    }
    match iri.strip_prefix(LOG_NS) {
      Some("equalTo") => return Some(Self::TermEq(true)),
      Some("notEqualTo") => return Some(Self::TermEq(false)),
      _ => {}
    }
    CompareOp::from_iri(iri).map(|op| Self::Compare(op, iri.starts_with(DQ_NS)))
  }
}

/// The six comparison predicates (bound-output, bool-returning).
#[derive(Debug, Clone, Copy)]
pub(crate) enum CompareOp {
  GreaterThan,
  LessThan,
  EqualTo,
  GreaterThanOrEqual,
  LessThanOrEqual,
  NotEqualTo,
}

/// The operator symbol of a comparison predicate (`>`, `≥`, …), `None` for
/// any other predicate. For why-not texts (`15 > 18`).
pub(crate) fn compare_symbol(iri: &str) -> Option<&'static str> {
  CompareOp::from_iri(iri).map(CompareOp::symbol)
}

impl CompareOp {
  fn symbol(self) -> &'static str {
    match self {
      Self::GreaterThan => ">",
      Self::LessThan => "<",
      Self::EqualTo => "=",
      Self::GreaterThanOrEqual => "≥",
      Self::LessThanOrEqual => "≤",
      Self::NotEqualTo => "≠",
    }
  }

  fn from_iri(iri: &str) -> Option<Self> {
    // The `dq:` (dolfin-quantity) predicates share the six `math:` local names;
    // they differ only in operand handling (unit-aware, see `CompareOp::apply`).
    // `dq:` also takes `greaterThanOrEqual` / `lessThanOrEqual`, the names
    // irukame emits for quantity `>=` / `<=` (irukame/src/turtle.rs).
    if let Some(local) = iri.strip_prefix(DQ_NS) {
      match local {
        "greaterThanOrEqual" => return Some(Self::GreaterThanOrEqual),
        "lessThanOrEqual" => return Some(Self::LessThanOrEqual),
        _ => {}
      }
    }
    let local = iri.strip_prefix(MATH_NS).or_else(|| iri.strip_prefix(DQ_NS))?;
    match local {
      "greaterThan" => Some(Self::GreaterThan),
      "lessThan" => Some(Self::LessThan),
      "equalTo" => Some(Self::EqualTo),
      "notLessThan" => Some(Self::GreaterThanOrEqual),
      "notGreaterThan" => Some(Self::LessThanOrEqual),
      "notEqualTo" => Some(Self::NotEqualTo),
      _ => None,
    }
  }

  /// Apply the comparison to two typed operands.
  ///
  /// The numeric path is byte-identical to the original `f64` logic (exact
  /// ordering, epsilon-based (in)equality) so the E2/E4 numeric parity gates are
  /// unaffected. Temporal operands compare via `PartialOrd`; anything that does
  /// not compare — cross-type operands (date vs dateTime, date vs time, instant
  /// vs duration, temporal vs numeric), timezone-incomparable instants
  /// (`partial_cmp` returns `None`, the ±14h window) or indeterminate durations
  /// (`P1M` vs `P30D`) — fails the filter, matching XPath's
  /// type-error-drops-the-row rule.
  ///
  /// Duration vs duration depends on `dq`: under `math:` (`dq == false`) it uses
  /// the XSD partial order (`P1M > PT15M` holds, since `P1M >= P28D`); under
  /// `dq:` both sides are T¹ quantities (Decision 5), so a side with a year/month
  /// part fails every operator and day-time sides compare in seconds.
  fn apply(self, a: &Operand, b: &Operand, dq: bool) -> bool {
    match (a, b) {
      (Operand::Duration(a), Operand::Duration(b)) if dq => match (duration_seconds(a), duration_seconds(b)) {
        (Some(a), Some(b)) => self.from_ord(si_ord(a, b)),
        _ => false,
      },
      (Operand::Num(a) | Operand::Lexical(a), Operand::Num(b) | Operand::Lexical(b)) => self.cmp_f64(*a, *b),
      (Operand::Date(a), Operand::Date(b)) => self.from_ord(a.partial_cmp(b)),
      (Operand::DateTime(a), Operand::DateTime(b)) => self.from_ord(a.partial_cmp(b)),
      (Operand::Time(a), Operand::Time(b)) => self.from_ord(a.partial_cmp(b)),
      (Operand::Duration((a, _)), Operand::Duration((b, _))) => self.from_ord(a.partial_cmp(b)),
      // Physical quantities: comparable only when dimensions match; then compare
      // their SI magnitudes. A dimension mismatch is a type error and drops the
      // row (same contract as cross-type above).
      (Operand::Quantity { si: a, dim: ad }, Operand::Quantity { si: b, dim: bd }) => {
        ad == bd && self.from_ord(si_ord(*a, *b))
      }
      // A dimensionless quantity (`unit:1`) compares with an xsd numeric literal
      // (not with a number parsed out of an arbitrary datatype, see `Lexical`).
      (Operand::Quantity { si: a, dim }, Operand::Num(b)) if *dim == Dimensions::dimensionless() => {
        self.from_ord(si_ord(*a, *b))
      }
      (Operand::Num(a), Operand::Quantity { si: b, dim }) if *dim == Dimensions::dimensionless() => {
        self.from_ord(si_ord(*a, *b))
      }
      // A day-time duration is a T¹ quantity in seconds (Decision 5). A
      // duration with year/month parts has no fixed length: type error.
      (Operand::Duration(d), Operand::Quantity { si, dim }) if *dim == time_dim() => {
        duration_seconds(d).is_some_and(|a| self.from_ord(si_ord(a, *si)))
      }
      (Operand::Quantity { si, dim }, Operand::Duration(d)) if *dim == time_dim() => {
        duration_seconds(d).is_some_and(|b| self.from_ord(si_ord(*si, b)))
      }
      _ => false,
    }
  }

  /// The original `f64` comparison logic (exact ordering, epsilon (in)equality),
  /// factored out so both plain numbers and SI-reduced quantities share it and
  /// the numeric parity gates stay byte-identical.
  fn cmp_f64(self, a: f64, b: f64) -> bool {
    match self {
      Self::GreaterThan => a > b,
      Self::LessThan => a < b,
      Self::EqualTo => (a - b).abs() < f64::EPSILON,
      Self::GreaterThanOrEqual => a >= b,
      Self::LessThanOrEqual => a <= b,
      Self::NotEqualTo => (a - b).abs() >= f64::EPSILON,
    }
  }

  /// Decide a comparison from a `partial_cmp` result. `None` (incomparable) is a
  /// type error and fails every operator, including `notEqualTo`.
  fn from_ord(self, ord: Option<Ordering>) -> bool {
    match self {
      Self::GreaterThan => ord == Some(Ordering::Greater),
      Self::LessThan => ord == Some(Ordering::Less),
      Self::GreaterThanOrEqual => matches!(ord, Some(Ordering::Greater | Ordering::Equal)),
      Self::LessThanOrEqual => matches!(ord, Some(Ordering::Less | Ordering::Equal)),
      Self::EqualTo => ord == Some(Ordering::Equal),
      Self::NotEqualTo => matches!(ord, Some(Ordering::Less | Ordering::Greater)),
    }
  }
}

/// A comparison operand: a number, a temporal value ordered by `PartialOrd`, or
/// a physical quantity (SI magnitude + dimension vector).
///
/// Produced by [`operand_value`] from a bound literal, dispatched on its
/// datatype. Only the comparison builtins use this; value-producing functions
/// (`math:sum`, …) keep their `f64`-only path.
enum Operand {
  /// An xsd numeric literal (`xsd:integer`, `xsd:double`, …).
  Num(f64),
  /// A number parsed from a literal of any other datatype (`"5"^^xsd:string`,
  /// `"5"@en`, an IRI that is not a unit datatype). Compares with numbers like
  /// [`Operand::Num`] (legacy leniency) but never with a quantity.
  Lexical(f64),
  Date(Date),
  DateTime(DateTime),
  Time(Time),
  /// Any of `xsd:duration` / `dayTimeDuration` / `yearMonthDuration`, lifted to
  /// the general type so the subtypes compare with each other. The flag marks an
  /// `xsd:yearMonthDuration`, which never compares with a time quantity (even
  /// `P0M`); other durations do when they have no year/month part. Under `dq:`
  /// the same holds for duration vs duration; `math:` keeps the XSD order.
  Duration((Duration, bool)),
  /// A physical quantity reduced to SI: `si` is the magnitude in the SI base
  /// unit of `dim` (offset already applied for °C / °F).
  Quantity { si: f64, dim: Dimensions },
}

/// Order two SI magnitudes, treating a relative difference within 1e-9 as
/// equal: unit factors are not exact in `f64` (5280 ft reduces to
/// 1609.3440000000001 m, 1 mi to 1609.344 m) and a conversion must not flip
/// `equalTo` or the strict orderings. The tolerance applies to finite values
/// only (∞ must not equal every finite value). `None` (NaN) fails every operator.
fn si_ord(a: f64, b: f64) -> Option<Ordering> {
  if a == b || (a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * a.abs().max(b.abs())) {
    Some(Ordering::Equal)
  } else {
    a.partial_cmp(&b)
  }
}

fn time_dim() -> Dimensions {
  Dimensions { time: 1, ..Dimensions::dimensionless() }
}

/// Seconds of a duration with no year/month part. `None` for a calendar
/// duration (`P1M`, any `xsd:yearMonthDuration`, see [`Operand::Duration`]).
fn duration_seconds((d, calendar): &(Duration, bool)) -> Option<f64> {
  if *calendar {
    return None;
  }
  let dt = DayTimeDuration::try_from(*d).ok()?;
  Some(f64::from(Double::from(dt.as_seconds())))
}

/// Offset (affine) temperature units, which the `dolfin-units` registry does not
/// carry (it maps a unit to a pure scale). Returns `(offset, scale)` with
/// `kelvin = (value + offset) * scale`, so absolute zero lands on exactly 0.
/// Takes the legacy canonical name (`degC`) or the QUDT IRI (`unit:DEG_C`).
fn offset_unit(unit: &str) -> Option<(f64, f64)> {
  match unit.strip_prefix(dolfin_units::UNIT_IRI_BASE).or_else(|| unit.strip_prefix(dolfin_units::QUDT_UNIT_BASE))? {
    "degC" | "DEG_C" => Some((273.15, 1.0)),
    "degF" | "DEG_F" => Some((459.67, 5.0 / 9.0)),
    _ => None,
  }
}

/// The unary value-producing math functions (Tier 1).
#[derive(Debug, Clone, Copy)]
pub(crate) enum UnaryOp {
  AbsoluteValue,
  Negation,
  Floor,
  Ceiling,
  Rounded,
}

impl UnaryOp {
  fn from_iri(iri: &str) -> Option<Self> {
    match iri.strip_prefix(MATH_NS)? {
      "absoluteValue" => Some(Self::AbsoluteValue),
      "negation" => Some(Self::Negation),
      "floor" => Some(Self::Floor),
      "ceiling" => Some(Self::Ceiling),
      "rounded" => Some(Self::Rounded),
      _ => None,
    }
  }

  fn apply(self, x: f64) -> f64 {
    match self {
      Self::AbsoluteValue => x.abs(),
      Self::Negation => -x,
      Self::Floor => x.floor(),
      Self::Ceiling => x.ceil(),
      Self::Rounded => x.round(),
    }
  }
}

/// The n-ary (fold) value-producing math functions (Tier 2).
#[derive(Debug, Clone, Copy)]
pub(crate) enum NaryOp {
  Sum,
  Difference,
  Product,
  Quotient,
}

impl NaryOp {
  fn from_iri(iri: &str) -> Option<Self> {
    match iri.strip_prefix(MATH_NS)? {
      "sum" => Some(Self::Sum),
      "difference" => Some(Self::Difference),
      "product" => Some(Self::Product),
      "quotient" => Some(Self::Quotient),
      _ => None,
    }
  }

  /// Fold the operands left-to-right. Returns `None` for an empty operand list
  /// or a division by zero (which has no canonical numeric answer here).
  fn fold(self, vals: &[f64]) -> Option<f64> {
    let (first, rest) = vals.split_first()?;
    let mut acc = *first;
    match self {
      Self::Sum => {
        for v in rest {
          acc += v;
        }
      }
      Self::Product => {
        for v in rest {
          acc *= v;
        }
      }
      Self::Difference => {
        for v in rest {
          acc -= v;
        }
      }
      Self::Quotient => {
        for v in rest {
          if *v == 0.0 {
            return None;
          }
          acc /= v;
        }
      }
    }
    Some(acc)
  }
}

impl BuiltinFilterNode {
  /// Filter-mode evaluation: returns whether the token passes this built-in.
  ///
  /// - Comparison predicates parse both operands (`args[0]`, `output`) as `f64`.
  /// - A function predicate in filter mode computes its value from `args` and
  ///   checks it for **exact `Term` equality** against the resolved `output`
  ///   (a constant or an upstream-bound variable). Equality is lexical, so the
  ///   computed value is canonicalized the same way as in function mode.
  ///
  /// Delegates to the same core as the binding-level [`eval_builtin`]. Filter
  /// mode never binds: an unbound output variable (which [`eval_builtin`]
  /// reports as `Bind`) does not pass.
  pub fn evaluate(&self, bindings: &Bindings, now: &Now, units: &UnitMeta) -> bool {
    matches!(
      eval_builtin_parts(&self.predicate, &self.args, &self.output, bindings, now, units),
      BuiltinOutcome::Pass
    )
  }

  /// Compute the value of a function builtin (unary or n-ary) from its `args`.
  ///
  /// Returns `None` if the predicate is not a function, any input is unbound or
  /// non-numeric, or the fold has no answer (empty / division by zero).
  ///
  /// # Output datatype (Trap D)
  ///
  /// The produced literal is later compared by **exact equality** and cloned
  /// into the head, so its datatype is chosen deliberately rather than left to
  /// `format!`-ing an `f64`:
  ///
  /// - **all inputs integer** ⇒ `xsd:integer` (`Literal::from(i64)`, matching
  ///   the loader).
  /// - **any input non-integer** ⇒ `xsd:double` (`Literal::from(f64)`).
  ///
  /// This is a thin wrapper around the free [`compute_builtin_value`], which
  /// also backs the binding-level [`eval_builtin`]; the int/double
  /// canonicalization therefore lives in exactly one place, guaranteeing
  /// backward-computed literals equal forward-computed ones by construction.
  pub fn compute_value(&self, bindings: &Bindings, now: &Now) -> Option<Term> {
    compute_builtin_value(&self.predicate, &self.args, bindings, now)
  }

  /// The output variable of a function-mode builtin (the `output`, if it is a
  /// variable). `None` when the output position is a constant (filter mode).
  pub fn output_var(&self) -> Option<&crate::Variable> {
    match &self.output {
      PatternTerm::Variable(v) => Some(v),
      PatternTerm::Concrete(_) => None,
    }
  }
}

/// `log:equalTo` / `log:notEqualTo`: both sides must be bound (else fail, like
/// the math comparisons); then `==` on [`Term`] is RDF term identity.
fn term_eq(eq: bool, left: Option<&PatternTerm>, right: &PatternTerm, b: &Bindings) -> bool {
  match (left.and_then(|l| resolve_term(l, b)), resolve_term(right, b)) {
    (Some(l), Some(r)) => (l == r) == eq,
    _ => false,
  }
}

/// Resolve a pattern term to a bound [`Term`]: a constant resolves to itself, a
/// variable resolves via `b` (or `None` if unbound). Shared by the Rete node
/// and the binding-level [`eval_builtin`].
fn resolve_term<'a>(term: &'a PatternTerm, b: &'a Bindings) -> Option<&'a Term> {
  match term {
    PatternTerm::Concrete(t) => Some(t),
    PatternTerm::Variable(v) => b.get(v),
  }
}

/// Resolve a pattern term to a comparison [`Operand`], dispatched on the bound
/// literal's datatype:
///
/// - `xsd:date` ⇒ [`Operand::Date`]
/// - `xsd:dateTime` / `xsd:dateTimeStamp` ⇒ [`Operand::DateTime`]
/// - `xsd:time` ⇒ [`Operand::Time`]
/// - `xsd:duration` / `dayTimeDuration` / `yearMonthDuration` ⇒ [`Operand::Duration`]
/// - an xsd numeric type ⇒ parse the lexical form as `f64` ⇒ [`Operand::Num`]
/// - a unit datatype (QUDT, project namespace, legacy `dolfin.dev/unit/`, or
///   described by `qudt:` triples, see [`unit_datatype`]) ⇒ [`Operand::Quantity`]
/// - anything else ⇒ parse the lexical form as `f64` ⇒ [`Operand::Lexical`]
///
/// Returns `None` for an unbound/non-literal term, or a temporal literal whose
/// lexical form does not parse (a malformed date fails the comparison rather
/// than matching). Shared by the Rete node and the binding-level [`eval_builtin`].
fn operand_value(term: &PatternTerm, b: &Bindings, units: &UnitMeta) -> Option<Operand> {
  let lit = match resolve_term(term, b)? {
    Term::Literal(l) => l,
    _ => return None,
  };
  let dt = lit.datatype();
  if let Some(t) = temporal_kind(dt) {
    // The temporal arithmetic's classifier; a malformed value is `None` and
    // never falls through to the numeric / unit branches below.
    return match t {
      Temporal::Date => Date::from_str(lit.value()).ok().map(Operand::Date),
      Temporal::DateTime => DateTime::from_str(lit.value()).ok().map(Operand::DateTime),
      // The one DurKind → bool conversion: the comparison operand keeps its
      // year/month flag (`Operand::Duration`), arithmetic keeps the kind.
      Temporal::Dur(k) => duration_of(lit).map(|(d, _)| Operand::Duration((d, k == DurKind::YearMonth))),
    };
  }
  if dt == xsd::TIME {
    Time::from_str(lit.value()).ok().map(Operand::Time)
  } else if is_xsd_numeric(dt) {
    lit.value().trim().parse().ok().map(Operand::Num)
  } else if let Some(unit) = unit_datatype(dt.as_str(), units) {
    // A unit datatype: the lexical form is the value as written, the datatype
    // IRI names the unit. A malformed value or an unknown unit fails the
    // filter, and so does a finite value whose SI reduction overflows
    // (`1e308 km`), which would otherwise compare as ∞.
    let (offset, coeff, dim) = unit?;
    let value: f64 = lit.value().trim().parse().ok()?;
    let si = (value + offset) * coeff;
    if value.is_finite() && !si.is_finite() {
      return None;
    }
    Some(Operand::Quantity { si, dim })
  } else {
    lit.value().trim().parse().ok().map(Operand::Lexical)
  }
}

/// `(offset, coefficient, dimension)` of a unit datatype IRI, with
/// `SI = (value + offset) × coefficient`:
///
/// - °C / °F (legacy `dolfin.dev/unit/degC` or QUDT `unit:DEG_C`), see [`offset_unit`];
/// - a QUDT unit, a project `<ns>unit/<canonical>` or a legacy
///   `dolfin.dev/unit/<canonical>` IRI, via the dolfin-units registry;
/// - else the datatype's own `qudt:` description ([`UnitMeta`]).
///
/// `None` when `iri` is not a unit datatype at all (the caller falls back to
/// [`Operand::Lexical`]); `Some(None)` for an IRI in the QUDT or legacy unit
/// namespace that resolves to nothing: such a literal fails the filter
/// instead of comparing as a plain number.
#[allow(clippy::option_option)]
fn unit_datatype(iri: &str, units: &UnitMeta) -> Option<Option<(f64, f64, Dimensions)>> {
  if let Some((offset, scale)) = offset_unit(iri) {
    let kelvin = Dimensions { temperature: 1, ..Dimensions::dimensionless() };
    return Some(Some((offset, scale, kelvin)));
  }
  // Only IRIs with a `unit/` segment can resolve (`resolve_unit_datatype`
  // builds the registry, so skip it for `xsd:string` and the like).
  if iri.contains("unit/")
    && let Ok((coeff, dim)) = dolfin_units::resolve_unit_datatype(iri)
  {
    return Some(Some((0.0, coeff, dim)));
  }
  if let Some(meta) = units.get(iri) {
    return Some(Some(meta));
  }
  let reserved = iri.starts_with(dolfin_units::QUDT_UNIT_BASE) || iri.starts_with(dolfin_units::UNIT_IRI_BASE);
  reserved.then_some(None)
}

/// Whether `dt` is `xsd:decimal`, `xsd:double`, `xsd:float` or a type derived
/// from `xsd:decimal` (`xsd:integer`, `xsd:int`, …).
fn is_xsd_numeric(dt: oxrdf::NamedNodeRef<'_>) -> bool {
  [
    xsd::DECIMAL, xsd::DOUBLE, xsd::FLOAT, xsd::INTEGER, xsd::LONG, xsd::INT, xsd::SHORT, xsd::BYTE,
    xsd::NON_NEGATIVE_INTEGER, xsd::NON_POSITIVE_INTEGER, xsd::POSITIVE_INTEGER, xsd::NEGATIVE_INTEGER,
    xsd::UNSIGNED_LONG, xsd::UNSIGNED_INT, xsd::UNSIGNED_SHORT, xsd::UNSIGNED_BYTE,
  ]
  .contains(&dt)
}

/// Compute the value of a function builtin (unary or n-ary) from its `args`.
///
/// Returns `None` if `predicate` is not a function, any input is unbound or
/// non-numeric, or the fold has no answer (empty / division by zero).
///
/// # Output datatype (Trap D)
///
/// The produced literal is compared by **exact equality** and cloned into the
/// head, so its datatype is chosen deliberately rather than left to a
/// `format!`-ed `f64`. This single function owns that canonicalization for both
/// the forward path ([`BuiltinFilterNode::compute_value`]) and the backward
/// path ([`eval_builtin`]):
///
/// - **all inputs integer** ⇒ `xsd:integer` (`Literal::from(i64)`).
/// - **any input non-integer** ⇒ `xsd:double` (`Literal::from(f64)`).
///
/// `time:currentTime` ignores `args` and returns `now`.
pub(crate) fn compute_builtin_value(
  predicate: &str,
  args: &[PatternTerm],
  bindings: &Bindings,
  now: &Now,
) -> Option<Term> {
  let op = match BuiltinOp::from_iri(predicate)? {
    BuiltinOp::Unary(u) => Computed::Unary(u),
    BuiltinOp::Nary(n) => Computed::Nary(n),
    BuiltinOp::Now => return Some(now.get().clone()),
    BuiltinOp::Years => return whole_years(args, bindings),
    BuiltinOp::Part(date) => {
      let [arg] = args else { return None };
      let Term::Literal(lit) = resolve_term(arg, bindings)? else { return None };
      let TArg::Dt(_) = temporal_arg(lit)? else { return None };
      let datatype = if date { xsd::DATE } else { xsd::TIME };
      return Some(Literal::new_typed_literal(now_part(date, lit.value())?, datatype).into());
    }
    BuiltinOp::IllTyped => {
      let [arg] = args else { return None };
      let Term::Literal(l) = resolve_term(arg, bindings)? else { return None };
      return (!is_well_formed(l)).then(|| l.datatype().into_owned().into());
    }
    BuiltinOp::Compare(..) | BuiltinOp::TermEq(_) => return None,
  };

  // Temporal branch: if any operand is a temporal literal (date / dateTime /
  // any xsd duration, see [`temporal_kind`]), route to the XPath-typed arithmetic path and never touch
  // the `f64` gather below — the numeric path stays byte-identical, so the
  // E2/E4 parity gates are unaffected.
  if args_have_temporal(args, bindings) {
    return compute_temporal_value(op, args, bindings);
  }

  // Gather numeric inputs, tracking whether they are all integers.
  let mut vals: SmallVec<[f64; 2]> = SmallVec::new();
  let mut all_int = true;
  for arg in args {
    let lit = match resolve_term(arg, bindings)? {
      Term::Literal(l) => l,
      _ => return None,
    };
    let (x, int) = numeric_input(lit)?;
    all_int &= int;
    vals.push(x);
  }

  let result = match op {
    Computed::Unary(u) => {
      if vals.len() != 1 {
        return None;
      }
      u.apply(vals[0])
    }
    Computed::Nary(n) => n.fold(&vals)?,
  };

  Some(numeric_term(result, all_int))
}

/// A literal's numeric value, and whether it is exactly `xsd:integer`.
/// Parses the lexical form as `f64`; the datatype gate is the caller's.
fn numeric_input(lit: &Literal) -> Option<(f64, bool)> {
  let x: f64 = lit.value().parse().ok()?;
  Some((x, lit.datatype() == xsd::INTEGER))
}

/// The canonical result literal of a numeric function (see
/// [`compute_builtin_value`], Trap D): `xsd:integer` when every input was
/// integer, else `xsd:double`.
fn numeric_term(r: f64, all_int: bool) -> Term {
  if all_int { Literal::from(r as i64).into() } else { Literal::from(r).into() }
}

/// Running state of a numeric aggregate: each row is a one-row state
/// ([`Self::row`]) merged in, and [`Self::finalize`] runs once, after the
/// last merge. Count never gets here: the evaluator counts distinct values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum AggAcc {
  Sum(f64),
  Min(Option<f64>),
  Max(Option<f64>),
  /// `math:avg`: `(sum, rows)`; partial pairs add up, never their means.
  AvgPair { sum: f64, count: u64 },
}

impl AggAcc {
  /// The empty state of `op`; `None` for Count.
  pub(crate) fn new(op: AggOp) -> Option<Self> {
    match op {
      AggOp::Count => None,
      AggOp::Sum => Some(Self::Sum(0.0)),
      AggOp::Min => Some(Self::Min(None)),
      AggOp::Max => Some(Self::Max(None)),
      AggOp::Avg => Some(Self::AvgPair { sum: 0.0, count: 0 }),
    }
  }

  /// The state of one row of value `x`, same op as `self`.
  pub(crate) fn row(self, x: f64) -> Self {
    match self {
      Self::Sum(_) => Self::Sum(x),
      Self::Min(_) => Self::Min(Some(x)),
      Self::Max(_) => Self::Max(Some(x)),
      Self::AvgPair { .. } => Self::AvgPair { sum: x, count: 1 },
    }
  }

  /// Combine two partial states of the same op.
  pub(crate) fn merge(self, other: Self) -> Self {
    let pick = |a: Option<f64>, b: Option<f64>, f: fn(f64, f64) -> f64| match (a, b) {
      (Some(a), Some(b)) => Some(f(a, b)),
      (a, b) => a.or(b),
    };
    match (self, other) {
      (Self::Sum(a), Self::Sum(b)) => Self::Sum(a + b),
      (Self::Min(a), Self::Min(b)) => Self::Min(pick(a, b, f64::min)),
      (Self::Max(a), Self::Max(b)) => Self::Max(pick(a, b, f64::max)),
      (Self::AvgPair { sum: s1, count: c1 }, Self::AvgPair { sum: s2, count: c2 }) => {
        Self::AvgPair { sum: s1 + s2, count: c1 + c2 }
      }
      (a, b) => unreachable!("merging aggregate states of different ops: {a:?} / {b:?}"),
    }
  }

  /// The result; `None` for an empty Min / Max / Avg (never divides by zero).
  /// Takes `self`: call it once, after every merge.
  pub(crate) fn finalize(self) -> Option<f64> {
    match self {
      Self::Sum(s) => Some(s),
      Self::Min(m) | Self::Max(m) => m,
      Self::AvgPair { count: 0, .. } => None,
      Self::AvgPair { sum, count } => Some(sum / count as f64),
    }
  }
}

/// The `xsd:float` / `xsd:double` side of a plain numeric aggregate (see
/// [`aggregate_value`]). [`AggAcc`] still computes the f64 value; all float /
/// double promotion rules live here.
struct Widest {
  any_float: bool,
  any_double: bool,
  /// SPARQL `SUM` over `xsd:float` is an f32 fold; `AVG` is that over the count.
  // ponytail: list order, spareval folds in solution order; the last bit may differ on long non-exact lists.
  sum32: f32,
}

impl Widest {
  fn new() -> Self {
    Self { any_float: false, any_double: false, sum32: 0.0 }
  }

  /// One plain numeric input. Derived integer types and decimal are neither
  /// float nor double: they rank below float.
  fn push(&mut self, l: &Literal) -> Option<()> {
    self.any_float |= l.datatype() == xsd::FLOAT;
    self.any_double |= l.datatype() == xsd::DOUBLE;
    // From the lexical form, not the f64 value `as f32` (double rounding).
    self.sum32 += l.value().parse::<f32>().ok()?;
    Some(())
  }

  /// Whether a float / double input was seen; if not, the caller keeps the
  /// legacy integer / double result and never calls [`Self::finish`].
  fn applies(&self) -> bool {
    self.any_float || self.any_double
  }

  /// The result over `n` inputs of f64 value `r` (from [`AggAcc`]), in
  /// canonical form like SPARQL (`MIN` of "4.0"^^xsd:float is "4"); `None` if
  /// not finite.
  // ponytail: float Min / Max is `r as f32`, rounding twice; may differ in the last bit from a direct f32 parse.
  fn finish(&self, op: AggOp, r: f64, n: usize) -> Option<Term> {
    let v = match op {
      _ if self.any_double => return Some(Literal::from(r).into()),
      AggOp::Sum => self.sum32,
      AggOp::Avg => self.sum32 / n as f32,
      _ => r as f32,
    };
    v.is_finite().then(|| Literal::from(v).into())
  }
}

/// Sum / Min / Max / Avg of a fused `log:collectAllIn` list (semantics on
/// [`crate::Condition::Aggregate`]). `None` fails the condition: the values
/// are not all plain numeric or all of one unit datatype, a value or the
/// result is not finite, a sum is over an offset unit, or Min / Max / Avg is
/// empty. Count never gets here: the evaluator counts distinct values itself.
///
/// Result datatype (XPath promotion, as SPARQL `SUM` / `MIN` / `MAX` / `AVG`
/// that SHACL-AF runs, so both engines add the same term): any `xsd:double`
/// input gives `xsd:double`; otherwise any `xsd:float` input gives
/// `xsd:float`, Sum / Avg computed as an f32 fold, Min / Max the winning
/// input's value promoted to that datatype, in canonical form (see
/// [`Widest`]). Integer and decimal inputs keep the legacy
/// `xsd:integer` / `xsd:double` result; unit-typed values keep their unit.
// ponytail: f64 like the rest of this file; sums past 2^53 lose precision, `as i64` saturates.
pub(crate) fn aggregate_value(op: AggOp, vals: &[Term], units: &UnitMeta) -> Option<Term> {
  enum Mode<'a> {
    Unset,
    Plain,
    Unit(oxrdf::NamedNodeRef<'a>),
  }
  let mut mode = Mode::Unset;
  let mut acc = AggAcc::new(op)?;
  let mut all_int = true;
  let mut wide = Widest::new();
  for v in vals {
    let Term::Literal(l) = v else { return None };
    let dt = l.datatype();
    match (unit_datatype(dt.as_str(), units), &mode) {
      (Some(None), _) => return None,
      (Some(Some(_)), _) if op == AggOp::Sum && offset_unit(dt.as_str()).is_some() => return None,
      (Some(Some(_)), Mode::Unset) => mode = Mode::Unit(dt),
      (Some(Some(_)), Mode::Unit(d)) if *d == dt => {}
      (Some(Some(_)), _) => return None,
      (None, Mode::Unset | Mode::Plain) if is_xsd_numeric(dt) => mode = Mode::Plain,
      (None, _) => return None,
    }
    let (x, int) = numeric_input(l)?;
    if !x.is_finite() {
      return None;
    }
    acc = acc.merge(acc.row(x));
    all_int &= int;
    if matches!(mode, Mode::Plain) {
      wide.push(l)?;
    }
  }
  // A mean of integers is not an integer (100, 100, 200 ⇒ 133.33…): Avg is a double.
  all_int &= op != AggOp::Avg;
  let r = acc.finalize()?;
  if !r.is_finite() {
    return None;
  }
  Some(match mode {
    Mode::Unit(dt) => Literal::new_typed_literal(Literal::from(r).value(), dt).into(),
    Mode::Unset | Mode::Plain if wide.applies() => return wide.finish(op, r, vals.len()),
    Mode::Unset | Mode::Plain => numeric_term(r, all_int),
  })
}

/// Why [`aggregate_of`] has no value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AggFailure {
  /// Min / Max / Avg over no value.
  Empty,
  /// A value that is not a number (an IRI, a string, a date, NaN / ±INF).
  NonNumeric(Term),
  /// Values in different units, or plain numbers mixed with unit values.
  MixedUnits,
  /// Numbers that do not fold: a sum over an offset unit (°C), an overflow.
  Incomputable,
}

impl std::fmt::Display for AggFailure {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      Self::Empty => f.write_str("empty set"),
      Self::NonNumeric(v) => write!(f, "non-numeric value {v}"),
      Self::MixedUnits => f.write_str("mixed units"),
      Self::Incomputable => f.write_str("not computable (offset-unit sum or overflow)"),
    }
  }
}

/// [`aggregate_value`], with why it failed. The failure is classified only
/// once `aggregate_value` has given up, so the fold itself stays unchanged.
pub(crate) fn aggregate_of(op: AggOp, vals: &[Term], units: &UnitMeta) -> Result<Term, AggFailure> {
  if let Some(t) = aggregate_value(op, vals, units) {
    return Ok(t);
  }
  if vals.is_empty() {
    return Err(AggFailure::Empty);
  }
  let numeric = |l: &Literal| {
    matches!(unit_datatype(l.datatype().as_str(), units), Some(Some(_)))
      || (is_xsd_numeric(l.datatype()) && numeric_input(l).is_some_and(|(x, _)| x.is_finite()))
  };
  for v in vals {
    match v {
      Term::Literal(l) if numeric(l) => {}
      _ => return Err(AggFailure::NonNumeric(v.clone())),
    }
  }
  let datatypes: std::collections::HashSet<_> = vals.iter().filter_map(|v| match v { Term::Literal(l) => Some(l.datatype()), _ => None }).collect();
  let has_unit = datatypes.iter().any(|d| unit_datatype(d.as_str(), units).is_some());
  if has_unit && datatypes.len() > 1 {
    return Err(AggFailure::MixedUnits);
  }
  Err(AggFailure::Incomputable)
}

/// `dt:years` (see [`YEARS_IRI`]): `None` unless both operands are a date
/// or dateTime.
fn whole_years(args: &[PatternTerm], bindings: &Bindings) -> Option<Term> {
  let ymd = |arg: &PatternTerm| -> Option<(i64, u8, u8)> {
    let Term::Literal(lit) = resolve_term(arg, bindings)? else { return None };
    match temporal_arg(lit)? {
      TArg::Dt(d) => Some((d.year(), d.month(), d.day())),
      TArg::D(d) => Some((d.year(), d.month(), d.day())),
      TArg::Dur(..) => None,
    }
  };
  let [to, from] = args else { return None };
  let ((ty, tm, td), (fy, fm, fd)) = (ymd(to)?, ymd(from)?);
  // Feb 29 birthdays age on Mar 1 in common years, as irukame's SHACL
  // function does.
  let years = ty - fy - i64::from((tm, td) < (fm, fd));
  Some(Literal::new_typed_literal(YearMonthDuration::new(years.checked_mul(12)?).to_string(), xsd::YEAR_MONTH_DURATION).into())
}

/// The UTC date (`date`) or time of day of dateTime `lexical`, zone-less;
/// a zone-less input is read as UTC. Its own offset subtracted, the
/// canonical form split at 'T' and the zone stripped: must agree with
/// irukame's SPARQL (`irukame::shacl::{NOW_UTC, T_SEP, ZONE_RE}`), fractional
/// seconds kept.
fn now_part(date: bool, lexical: &str) -> Option<String> {
  let dt = DateTime::from_str(lexical).ok()?;
  let utc = dt.checked_sub_day_time_duration(dt.timezone().unwrap_or_default())?.to_string();
  let (d, t) = utc.split_once('T')?;
  let t = t.strip_suffix('Z').unwrap_or(t);
  let t = match t.len().checked_sub(6) {
    Some(i) if matches!(t.as_bytes()[i], b'+' | b'-') => &t[..i],
    _ => t,
  };
  Some(if date { d } else { t }.to_string())
}

/// Declared duration datatype of an operand. Decides the datatype of an
/// all-zero result (see [`duration_term`]) and the year/month flag of
/// [`Operand::Duration`].
#[derive(Clone, Copy, PartialEq)]
enum DurKind {
  DayTime,
  YearMonth,
  General,
}

impl DurKind {
  /// Same kind stays; any mix widens to `General`.
  fn join(self, o: Self) -> Self {
    if self == o { self } else { Self::General }
  }
}

/// Temporal datatype classes: `dateTimeStamp` reads as `DateTime`.
#[derive(Clone, Copy, PartialEq)]
enum Temporal {
  Date,
  DateTime,
  Dur(DurKind),
}

/// The only place naming the date / dateTime / dateTimeStamp and the three
/// XSD duration datatypes for temporal arithmetic and comparison operands.
fn temporal_kind(dt: oxrdf::NamedNodeRef<'_>) -> Option<Temporal> {
  Some(if dt == xsd::DATE {
    Temporal::Date
  } else if dt == xsd::DATE_TIME || dt == xsd::DATE_TIME_STAMP {
    Temporal::DateTime
  } else if dt == xsd::DURATION {
    Temporal::Dur(DurKind::General)
  } else if dt == xsd::DAY_TIME_DURATION {
    Temporal::Dur(DurKind::DayTime)
  } else if dt == xsd::YEAR_MONTH_DURATION {
    Temporal::Dur(DurKind::YearMonth)
  } else {
    return None;
  })
}

/// Parse a duration-typed literal into a general `Duration` plus its declared
/// kind. `None` for a non-duration datatype or a malformed lexical form (each
/// kind with its own lexical space: `"PT1H"^^xsd:yearMonthDuration` fails).
fn duration_of(lit: &Literal) -> Option<(Duration, DurKind)> {
  let Some(Temporal::Dur(k)) = temporal_kind(lit.datatype()) else { return None };
  let v = lit.value();
  let d = match k {
    DurKind::General => Duration::from_str(v).ok()?,
    DurKind::DayTime => DayTimeDuration::from_str(v).ok()?.into(),
    DurKind::YearMonth => YearMonthDuration::from_str(v).ok()?.into(),
  };
  Some((d, k))
}

/// A typed temporal operand for `math:sum` / `math:difference`, dispatched from
/// a bound literal's datatype. Instants (`Dt`/`D`) and durations (`Dur`, any of
/// the three XSD duration types lifted to a general `Duration`, with its
/// declared kind) combine per XPath `op:add-*` / `op:subtract-*` rules.
enum TArg {
  Dt(DateTime),
  D(Date),
  Dur(Duration, DurKind),
}

/// Same three-way split as [`TArg`], but as a fold *result* — the value a
/// temporal computation produces, ready to canonicalize back into a literal.
enum TVal {
  Dt(DateTime),
  D(Date),
  Dur(Duration, DurKind),
}

/// True when any operand resolves to a temporal literal (date, dateTime,
/// dateTimeStamp or any XSD duration, see [`temporal_kind`]) — the gate for the
/// temporal branch in [`compute_builtin_value`].
fn args_have_temporal(args: &[PatternTerm], b: &Bindings) -> bool {
  args.iter().any(|a| {
    matches!(resolve_term(a, b), Some(Term::Literal(l)) if temporal_kind(l.datatype()).is_some())
  })
}

/// Parse a bound literal into a [`TArg`], or `None` if it is not a supported
/// temporal literal (a numeric operand mixed into a temporal computation lands
/// here ⇒ the whole builtin fails, matching XPath's type-error rule).
fn temporal_arg(lit: &Literal) -> Option<TArg> {
  match temporal_kind(lit.datatype())? {
    Temporal::DateTime => DateTime::from_str(lit.value()).ok().map(TArg::Dt),
    Temporal::Date => Date::from_str(lit.value()).ok().map(TArg::D),
    Temporal::Dur(_) => duration_of(lit).map(|(d, k)| TArg::Dur(d, k)),
  }
}

/// A duration result as the narrowest XSD type holding it: no month part ⇒
/// `dayTimeDuration`, no day/time part ⇒ `yearMonthDuration`, both ⇒
/// `duration`. An all-zero value (`P0D`, `PT0S`, `-P0M`) follows the operands:
/// `kind` DayTime / YearMonth keeps that type, a mix gives `duration`. The
/// lexical form is the library's `Display` of the chosen type.
fn duration_term(d: Duration, kind: DurKind) -> Term {
  let (ym, dt) = (YearMonthDuration::try_from(d).ok(), DayTimeDuration::try_from(d).ok());
  let (lex, ty) = match (ym, dt) {
    (Some(_), Some(z)) if kind == DurKind::DayTime => (z.to_string(), xsd::DAY_TIME_DURATION),
    (Some(z), Some(_)) if kind == DurKind::YearMonth => (z.to_string(), xsd::YEAR_MONTH_DURATION),
    (Some(_), Some(_)) | (None, None) => (d.to_string(), xsd::DURATION),
    (None, Some(x)) => (x.to_string(), xsd::DAY_TIME_DURATION),
    (Some(x), None) => (x.to_string(), xsd::YEAR_MONTH_DURATION),
  };
  Literal::new_typed_literal(lex, ty).into()
}

/// Canonicalize a temporal result into a typed literal, using the library's own
/// `Display` — the same single-source discipline as the int/double path, so
/// backward-computed literals equal forward-computed ones by construction.
fn tval_to_term(v: TVal) -> Term {
  match v {
    TVal::Dt(x) => Literal::new_typed_literal(x.to_string(), xsd::DATE_TIME).into(),
    TVal::D(x) => Literal::new_typed_literal(x.to_string(), xsd::DATE).into(),
    TVal::Dur(d, k) => duration_term(d, k),
  }
}

/// `math:sum` over temporal operands (commutative, so operand order is free).
///
/// At most one instant is allowed: 0 instants ⇒ the duration total; 1 instant ⇒
/// that instant shifted by the duration total; >1 instant ⇒ type error (`None`,
/// XPath has no add-instants).
///
/// Durations of any XSD duration type fold into ONE general `Duration` first,
/// then shift the instant once (`checked_add_duration`: months, then day/time),
/// so `01-31 + P1M + P1M` equals `01-31 + P2M` (`03-31`), not a twice-clamped
/// `03-29`. A `date` shifted by a time part stays a `date` (time truncated).
///
/// Mixed year/month + day/time durations sum to `xsd:duration`: a deliberate
/// extension, XPath rejects mixed durations. Month and second parts of opposite
/// signs are not representable in XSD: the library's `checked_add` returns
/// `None` for them.
// ponytail: one Duration accumulator, so `?d + P18Y + "-P1D"` is None (P18Y-1D
// unrepresentable) though applying each in turn would be valid. Upgrade path:
// separate month and second accumulators.
fn temporal_sum(targs: Vec<TArg>) -> Option<TVal> {
  let mut instant: Option<TArg> = None;
  let mut dur_acc: Option<(Duration, DurKind)> = None;
  for a in targs {
    match a {
      TArg::Dur(d, k) => {
        dur_acc = Some(match dur_acc {
          Some((acc, ak)) => (acc.checked_add(d)?, ak.join(k)),
          None => (d, k),
        });
      }
      inst => {
        if instant.is_some() {
          return None; // two instants — undefined
        }
        instant = Some(inst);
      }
    }
  }
  match instant {
    Some(TArg::Dt(dt)) => Some(TVal::Dt(match dur_acc {
      Some((d, _)) => dt.checked_add_duration(d)?,
      None => dt,
    })),
    Some(TArg::D(d0)) => Some(TVal::D(match dur_acc {
      Some((d, _)) => d0.checked_add_duration(d)?,
      None => d0,
    })),
    // No instant: the result is the duration total (there must be one).
    _ => {
      let (d, k) = dur_acc?;
      Some(TVal::Dur(d, k))
    }
  }
}

/// `math:difference` over temporal operands, folded left-to-right (`a − b − …`).
///
/// Type transitions per XPath: instant − instant ⇒ `dayTimeDuration`; instant −
/// duration (any XSD duration) ⇒ instant of the same type; duration − duration
/// ⇒ duration, typed as in [`duration_term`] (mixed kinds ⇒ `xsd:duration`, the
/// same extension as [`temporal_sum`]; opposite-signed parts ⇒ `None`). Any
/// other pairing (duration − instant, crossing date/dateTime) is a type error
/// ⇒ `None`. Unlike `sum`, each subtrahend applies in turn, so `d − P1M − P1M`
/// clamps at each step (XPath sequential semantics).
fn temporal_difference(targs: Vec<TArg>) -> Option<TVal> {
  let mut it = targs.into_iter();
  let mut acc = match it.next()? {
    TArg::Dt(x) => TVal::Dt(x),
    TArg::D(x) => TVal::D(x),
    TArg::Dur(x, k) => TVal::Dur(x, k),
  };
  for nxt in it {
    acc = match (acc, nxt) {
      (TVal::Dt(a), TArg::Dt(b)) => TVal::Dur(a.checked_sub(b)?.into(), DurKind::DayTime),
      (TVal::Dt(a), TArg::Dur(d, _)) => TVal::Dt(a.checked_sub_duration(d)?),
      (TVal::D(a), TArg::D(b)) => TVal::Dur(a.checked_sub(b)?.into(), DurKind::DayTime),
      (TVal::D(a), TArg::Dur(d, _)) => TVal::D(a.checked_sub_duration(d)?),
      (TVal::Dur(a, ak), TArg::Dur(d, k)) => TVal::Dur(a.checked_sub(d)?, ak.join(k)),
      _ => return None,
    };
  }
  Some(acc)
}

/// Compute a temporal `math:sum` / `math:difference`. Every operand must be a
/// supported temporal literal; a non-temporal or unbound operand, an unary op,
/// or `product`/`quotient` (undefined on temporal values) yields `None`.
fn compute_temporal_value(op: Computed, args: &[PatternTerm], bindings: &Bindings) -> Option<Term> {
  let n = match op {
    Computed::Nary(n) => n,
    Computed::Unary(_) => return None,
  };
  let mut targs: Vec<TArg> = Vec::with_capacity(args.len());
  for arg in args {
    let lit = match resolve_term(arg, bindings)? {
      Term::Literal(l) => l,
      _ => return None,
    };
    targs.push(temporal_arg(lit)?);
  }
  let out = match n {
    NaryOp::Sum => temporal_sum(targs)?,
    NaryOp::Difference => temporal_difference(targs)?,
    NaryOp::Product | NaryOp::Quotient => return None,
  };
  Some(tval_to_term(out))
}

/// Outcome of evaluating a builtin against a binding set, with no Rete token.
///
/// Used by backward chaining and why-not replay, which have only a [`BuiltinCall`] and
/// a [`Bindings`] — no token to pass through a Rete node.
pub(crate) enum BuiltinOutcome {
  /// Function mode produced a value to bind to the output variable.
  Bind(Variable, Term),
  /// A filter/comparison succeeded; no new binding is introduced.
  Pass,
  /// A filter/comparison failed; the caller should prune this branch.
  Fail,
}

/// Evaluate a builtin against a binding set, without a Rete token.
///
/// Thin wrapper over the core shared by backward chaining / why-not replay
/// (here) and the Rete filter node ([`BuiltinFilterNode::evaluate`]),
/// classifying `call.predicate` with [`BuiltinOp`]:
///
/// - **Compare**: resolve `args[0]` and `output` numerically (both must be
///   bound). [`BuiltinOutcome::Pass`] if the comparison holds, else
///   [`BuiltinOutcome::Fail`]. Never binds.
/// - **Unary/Nary function** with a *bound* output (constant or var bound in
///   `b`): compute the value and compare for **exact `Term` equality** to the
///   bound output — `Pass`/`Fail` (filter-mode-on-function).
/// - **Unary/Nary function** with an *unbound* output variable: compute the
///   value and [`BuiltinOutcome::Bind`] it to that variable.
///
/// Any required input that is unbound or non-numeric, or a failed fold, yields
/// [`BuiltinOutcome::Fail`]. Backward callers gate with `builtin_ready`,
/// so a surprise-unbound is treated as the safe `Fail` default — never a panic.
pub(crate) fn eval_builtin(call: &BuiltinCall, b: &Bindings, now: &Now, units: &UnitMeta) -> BuiltinOutcome {
  eval_builtin_parts(call.predicate.as_str(), &call.args, &call.output, b, now, units)
}

/// Core of [`eval_builtin`] over borrowed parts, so the Rete node can call it
/// without building a [`BuiltinCall`].
fn eval_builtin_parts(
  predicate: &str,
  args: &[PatternTerm],
  output: &PatternTerm,
  b: &Bindings,
  now: &Now,
  units: &UnitMeta,
) -> BuiltinOutcome {
  match BuiltinOp::from_iri(predicate) {
    Some(BuiltinOp::Compare(op, dq)) => {
      match (
        args.first().and_then(|a| operand_value(a, b, units)),
        operand_value(output, b, units),
      ) {
        (Some(a), Some(out)) if op.apply(&a, &out, dq) => BuiltinOutcome::Pass,
        _ => BuiltinOutcome::Fail,
      }
    }
    Some(BuiltinOp::TermEq(eq)) => {
      if term_eq(eq, args.first(), output, b) {
        BuiltinOutcome::Pass
      } else {
        BuiltinOutcome::Fail
      }
    }
    Some(BuiltinOp::Unary(_) | BuiltinOp::Nary(_) | BuiltinOp::Now | BuiltinOp::Years | BuiltinOp::Part(_) | BuiltinOp::IllTyped) => {
      let computed = match compute_builtin_value(predicate, args, b, now) {
        Some(t) => t,
        None => return BuiltinOutcome::Fail,
      };
      match resolve_term(output, b) {
        // Output already bound: filter-mode-on-function (exact Term equality).
        Some(expected) => {
          if &computed == expected {
            BuiltinOutcome::Pass
          } else {
            BuiltinOutcome::Fail
          }
        }
        // Output is an unbound variable: bind the computed value.
        None => match output {
          PatternTerm::Variable(v) => BuiltinOutcome::Bind(v.clone(), computed),
          // resolve_term returned None only for an unbound variable, so a
          // concrete term here is impossible; Fail is the safe default.
          PatternTerm::Concrete(_) => BuiltinOutcome::Fail,
        },
      }
    }
    None => BuiltinOutcome::Fail,
  }
}

/// Helper enum: a function op narrowed to the value-producing cases.
enum Computed {
  Unary(UnaryOp),
  Nary(NaryOp),
}

/// Whether `iri` is any recognized builtin predicate (comparison or function),
/// returning the IRI when so. Used to classify a plain-triple condition.
pub(crate) fn is_builtin_predicate(pattern: &TriplePattern) -> Option<String> {
  match &pattern.predicate {
    PatternTerm::Concrete(Term::NamedNode(n)) => {
      let s = n.as_str();
      if BuiltinOp::from_iri(s).is_some() {
        Some(s.to_string())
      } else {
        None
      }
    }
    _ => None,
  }
}

/// Whether `iri` is a value-producing function predicate (unary, n-ary or
/// `time:currentTime`).
/// These are the only builtins that may run in function mode.
pub(crate) fn is_function_predicate(iri: &str) -> bool {
  matches!(
    BuiltinOp::from_iri(iri),
    Some(BuiltinOp::Unary(_) | BuiltinOp::Nary(_) | BuiltinOp::Now | BuiltinOp::Years | BuiltinOp::Part(_) | BuiltinOp::IllTyped)
  )
}

/// Whether `lit`'s lexical form is valid for its datatype. Unknown datatypes
/// are accepted. Shared with the `shacl` crate (`sh:datatype`).
pub fn is_well_formed(lit: &Literal) -> bool {
  use oxrdf::vocab::rdf;
  use oxsdatatypes::{Decimal, Float, GDay, GMonth, GMonthDay, GYear, GYearMonth};
  let v = lit.value();
  let dt = lit.datatype();
  if dt == rdf::LANG_STRING {
    return lit.language().is_some();
  }
  if let Some((min, max)) = integer_range(dt) {
    return !v.contains(['.', 'e', 'E']) && v.parse::<i128>().is_ok_and(|n| n >= min && n <= max);
  }
  if let Some(Temporal::Dur(_)) = temporal_kind(dt) {
    return duration_of(lit).is_some();
  }
  match dt.as_str() {
    s if s == xsd::BOOLEAN.as_str() => matches!(v, "true" | "false" | "1" | "0"),
    s if s == xsd::DECIMAL.as_str() => !v.contains(['e', 'E']) && Decimal::from_str(v).is_ok(),
    s if s == xsd::FLOAT.as_str() => Float::from_str(v).is_ok(),
    s if s == xsd::DOUBLE.as_str() => Double::from_str(v).is_ok(),
    s if s == xsd::DATE.as_str() => Date::from_str(v).is_ok(),
    s if s == xsd::DATE_TIME.as_str() => DateTime::from_str(v).is_ok(),
    s if s == xsd::DATE_TIME_STAMP.as_str() => DateTime::from_str(v).is_ok_and(|d| d.timezone().is_some()),
    s if s == xsd::TIME.as_str() => Time::from_str(v).is_ok(),
    s if s == xsd::G_YEAR.as_str() => GYear::from_str(v).is_ok(),
    s if s == xsd::G_YEAR_MONTH.as_str() => GYearMonth::from_str(v).is_ok(),
    s if s == xsd::G_MONTH.as_str() => GMonth::from_str(v).is_ok(),
    s if s == xsd::G_MONTH_DAY.as_str() => GMonthDay::from_str(v).is_ok(),
    s if s == xsd::G_DAY.as_str() => GDay::from_str(v).is_ok(),
    _ => true,
  }
}

/// Value range of `xsd:integer` and its derived types.
pub fn integer_range(dt: oxrdf::NamedNodeRef<'_>) -> Option<(i128, i128)> {
  let r = match dt.as_str().strip_prefix(crate::model::vocab::XSD_PREFIX)? {
    "integer" => (i128::MIN, i128::MAX),
    "long" => (i64::MIN.into(), i64::MAX.into()),
    "int" => (i32::MIN.into(), i32::MAX.into()),
    "short" => (i16::MIN.into(), i16::MAX.into()),
    "byte" => (i8::MIN.into(), i8::MAX.into()),
    "unsignedLong" => (0, u64::MAX.into()),
    "unsignedInt" => (0, u32::MAX.into()),
    "unsignedShort" => (0, u16::MAX.into()),
    "unsignedByte" => (0, u8::MAX.into()),
    "nonNegativeInteger" => (0, i128::MAX),
    "positiveInteger" => (1, i128::MAX),
    "nonPositiveInteger" => (i128::MIN, 0),
    "negativeInteger" => (i128::MIN, -1),
    _ => return None,
  };
  Some(r)
}

#[cfg(test)]
mod tests {
  use oxrdf::{BlankNode, NamedNode};

  use super::*;

  fn call(pred: &str, l: PatternTerm, r: PatternTerm) -> BuiltinCall {
    BuiltinCall { predicate: NamedNode::new(format!("{LOG_NS}{pred}")).unwrap(), args: vec![l], output: r }
  }

  fn c(t: impl Into<Term>) -> PatternTerm {
    PatternTerm::Concrete(t.into())
  }

  fn pass(pred: &str, l: PatternTerm, r: PatternTerm, b: &Bindings) -> bool {
    matches!(eval_builtin(&call(pred, l, r), b, &Now::default(), &UnitMeta::default()), BuiltinOutcome::Pass)
  }

  /// Check `log:equalTo` gives `expected` and `log:notEqualTo` its negation.
  fn check(l: impl Into<Term>, r: impl Into<Term>, expected: bool) {
    let (l, r) = (l.into(), r.into());
    let b = Bindings::new();
    assert_eq!(pass("equalTo", c(l.clone()), c(r.clone()), &b), expected, "{l} log:equalTo {r}");
    assert_eq!(pass("notEqualTo", c(l.clone()), c(r.clone()), &b), !expected, "{l} log:notEqualTo {r}");
  }

  /// `dt:date` / `dt:time`: the UTC date / time of day, zone-less.
  #[test]
  fn now_parts() {
    use super::now_part;
    assert_eq!(now_part(true, "2026-06-15T23:30:00Z").as_deref(), Some("2026-06-15"));
    // +02:00 is still the 15th in UTC
    assert_eq!(now_part(true, "2026-06-16T01:30:00+02:00").as_deref(), Some("2026-06-15"));
    assert_eq!(now_part(false, "2026-06-16T01:30:00+02:00").as_deref(), Some("23:30:00"));
    assert_eq!(now_part(false, "2026-06-15T20:00:00-05:00").as_deref(), Some("01:00:00"));
    // zone-less read as UTC
    assert_eq!(now_part(false, "2026-06-15T12:00:00"), now_part(false, "2026-06-15T12:00:00Z"));
    // fractional seconds kept: the SPARQL STRAFTER / REPLACE keeps them too
    assert_eq!(now_part(false, "2026-06-15T12:00:00.123456Z").as_deref(), Some("12:00:00.123456"));
    assert_eq!(now_part(true, "not-a-datetime"), None);
    // the builtin itself: typed xsd:date / xsd:time, None on a date
    let at = |v: &str, dt| vec![c(Literal::new_typed_literal(v, dt))];
    let now = Now::default();
    let date = compute_builtin_value(DATE_PART_IRI, &at("2026-06-16T01:30:00+02:00", xsd::DATE_TIME), &Bindings::new(), &now);
    assert_eq!(date, Some(Literal::new_typed_literal("2026-06-15", xsd::DATE).into()));
    assert_eq!(compute_builtin_value(TIME_PART_IRI, &at("2026-06-15", xsd::DATE), &Bindings::new(), &now), None);
  }

  /// `dt:years`: whole calendar years, decided on the birthday itself, in
  /// each instant's own timezone; `None` for a non-temporal operand.
  #[test]
  fn whole_years() {
    let lit = |v: &str, dt| c(Literal::new_typed_literal(v, dt));
    let years = |to: PatternTerm, from: &str| {
      compute_builtin_value(YEARS_IRI, &[to, lit(from, xsd::DATE)], &Bindings::new(), &Now::default())
        .map(|t| t.to_string())
    };
    let at = |dt: &str| lit(dt, xsd::DATE_TIME);
    let ym = |v: &str| Some(format!("\"{v}\"^^<http://www.w3.org/2001/XMLSchema#yearMonthDuration>"));
    assert_eq!(years(at("2026-06-15T12:00:00Z"), "2008-06-15"), ym("P18Y"));
    assert_eq!(years(at("2026-06-15T12:00:00Z"), "2008-06-16"), ym("P17Y"));
    assert_eq!(years(at("2026-06-15T00:30:00+02:00"), "2008-06-15"), ym("P18Y"));
    assert_eq!(years(lit("2026-06-15", xsd::DATE), "2030-01-01"), ym("-P4Y"));
    assert_eq!(years(c(Literal::from(3)), "2008-06-15"), None);
  }

  /// The backward path ([`eval_builtin`]) reads the same [`UnitMeta`] as the
  /// Rete node: a project unit with `qudt:` triples compares, without them it fails.
  #[test]
  fn backward_quantity_compare_reads_unit_meta() {
    let furlong = NamedNode::new("http://example.org/unit/furlong").unwrap();
    let q = |p: &str| NamedNode::new(format!("{QUDT_NS}{p}")).unwrap();
    let mut units = UnitMeta::default();
    units.observe(&Triple::new(furlong.clone(), q("conversionMultiplier"), Literal::from(201.168)));
    units.observe(&Triple::new(
      furlong.clone(),
      q("hasDimensionVector"),
      NamedNode::new("http://qudt.org/vocab/dimensionvector/A0E0L1I0M0H0T0D0").unwrap(),
    ));
    let call = BuiltinCall {
      predicate: NamedNode::new(format!("{DQ_NS}greaterThan")).unwrap(),
      args: vec![c(Literal::new_typed_literal("1", furlong.as_ref()))],
      output: c(Literal::new_typed_literal("200", NamedNode::new("http://qudt.org/vocab/unit/M").unwrap())),
    };
    let run = |u: &UnitMeta| matches!(eval_builtin(&call, &Bindings::new(), &Now::default(), u), BuiltinOutcome::Pass);
    assert!(run(&units));
    assert!(!run(&UnitMeta::default()));
  }

  #[test]
  fn term_identity() {
    let iri = |s: &str| NamedNode::new(format!("http://ex/{s}")).unwrap();
    check(iri("a"), iri("a"), true);
    check(iri("a"), iri("b"), false);
    check(Literal::new_simple_literal("Bob"), Literal::new_simple_literal("Bob"), true);
    check(Literal::new_simple_literal("Bob"), Literal::new_simple_literal("Alice"), false);
    check(Literal::new_simple_literal("x"), Literal::new_language_tagged_literal("x", "en").unwrap(), false);
    check(Literal::new_typed_literal("18", xsd::INTEGER), Literal::new_typed_literal("18.0", xsd::DECIMAL), false);
    check(Literal::from(true), Literal::from(true), true);
    check(Literal::from(true), Literal::from(false), false);
    check(BlankNode::new("b1").unwrap(), BlankNode::new("b1").unwrap(), true);
    check(BlankNode::new("b1").unwrap(), BlankNode::new("b2").unwrap(), false);
    // IRI vs its string spelling is two different terms.
    check(iri("a"), Literal::new_simple_literal("http://ex/a"), false);
  }

  #[test]
  fn variable_join_and_unbound() {
    let (x, y) = (Variable::new("x"), Variable::new("y"));
    let (vx, vy) = (PatternTerm::Variable(x.clone()), PatternTerm::Variable(y.clone()));
    let mut b = Bindings::new();
    b.bind(&x, Literal::new_simple_literal("Bob").into());
    // Unbound side fails both builtins, like math: comparisons.
    assert!(!pass("equalTo", vx.clone(), vy.clone(), &b));
    assert!(!pass("notEqualTo", vx.clone(), vy.clone(), &b));
    let mut same = b.clone();
    same.bind(&y, Literal::new_simple_literal("Bob").into());
    assert!(pass("equalTo", vx.clone(), vy.clone(), &same));
    assert!(!pass("notEqualTo", vx.clone(), vy.clone(), &same));
    let mut diff = b.clone();
    diff.bind(&y, Literal::new_simple_literal("Alice").into());
    assert!(!pass("equalTo", vx.clone(), vy.clone(), &diff));
    assert!(pass("notEqualTo", vx, vy, &diff));
  }

  fn node(pred: &str, args: Vec<PatternTerm>, output: PatternTerm, function_mode: bool) -> BuiltinFilterNode {
    BuiltinFilterNode {
      id: crate::engine::rete::NodeId(0),
      parent: crate::engine::rete::NodeId(0),
      predicate: pred.to_string(),
      args: args.into(),
      output,
      function_mode,
      memory: Default::default(),
      children: Default::default(),
    }
  }

  /// `evaluate` is exactly `eval_builtin(..) == Pass` for compare ops, both outcomes.
  #[test]
  fn node_evaluate_matches_eval_builtin_compare() {
    let int = |n: i32| c(Literal::from(n));
    let gt = format!("{MATH_NS}greaterThan");
    let b = Bindings::new();
    for (l, r) in [(3, 2), (2, 3), (2, 2)] {
      let n = node(&gt, vec![int(l)], int(r), false);
      let call = BuiltinCall { predicate: NamedNode::new(gt.clone()).unwrap(), args: vec![int(l)], output: int(r) };
      let want = matches!(eval_builtin(&call, &b, &Now::default(), &UnitMeta::default()), BuiltinOutcome::Pass);
      assert_eq!(n.evaluate(&b, &Now::default(), &UnitMeta::default()), want, "{l} > {r}");
      assert_eq!(want, l > r);
    }
  }

  /// Filter mode never binds: an unbound output variable must give `false`
  /// (eval_builtin reports `Bind` there). A bound, equal output passes.
  #[test]
  fn node_evaluate_unbound_output_is_false() {
    let sum = format!("{MATH_NS}sum");
    let args = vec![c(Literal::from(1)), c(Literal::from(2))];
    let (now, units) = (Now::default(), UnitMeta::default());
    let unbound = node(&sum, args.clone(), PatternTerm::Variable(Variable::new("z")), true);
    assert!(!unbound.evaluate(&Bindings::new(), &now, &units));
    let ok = node(&sum, args.clone(), c(Literal::from(3)), false);
    let bad = node(&sum, args, c(Literal::from(4)), false);
    assert!(ok.evaluate(&Bindings::new(), &now, &units));
    assert!(!bad.evaluate(&Bindings::new(), &now, &units));
  }

  /// Unknown predicate fails.
  #[test]
  fn node_evaluate_unknown_predicate_false() {
    let n = node("http://ex/nope", vec![c(Literal::from(1))], c(Literal::from(1)), false);
    assert!(!n.evaluate(&Bindings::new(), &Now::default(), &UnitMeta::default()));
  }

  #[test]
  fn well_formedness() {
    let l = |v: &str, dt| Literal::new_typed_literal(v, dt);
    assert!(!is_well_formed(&l("abc", xsd::INTEGER)));
    assert!(!is_well_formed(&l("300", xsd::BYTE)));
    assert!(!is_well_formed(&l("2024-02-30", xsd::DATE)));
    assert!(is_well_formed(&l("2024-02-29", xsd::DATE)));
  }

  #[test]
  fn ill_typed_as_binds_datatype_only_for_bad_literals() {
    let now = Now::default();
    let x = Variable::new("x");
    let run = |lit: Literal| {
      let mut b = Bindings::new();
      b.bind(&x, lit.into());
      compute_builtin_value(ILL_TYPED_IRI, &[PatternTerm::Variable(x.clone())], &b, &now)
    };
    assert_eq!(run(Literal::new_typed_literal("abc", xsd::INTEGER)), Some(xsd::INTEGER.into_owned().into()));
    assert_eq!(run(Literal::new_typed_literal("12", xsd::INTEGER)), None);
    let unknown = NamedNode::new("urn:unknown").unwrap();
    assert_eq!(run(Literal::new_typed_literal("x", unknown)), None);
    assert!(is_function_predicate(ILL_TYPED_IRI));
  }

  /// Duration well-formedness goes through `duration_of`, each kind with its
  /// own lexical space.
  #[test]
  fn is_well_formed_durations() {
    assert!(is_well_formed(&Literal::new_typed_literal("P1Y", xsd::DURATION)));
    assert!(!is_well_formed(&Literal::new_typed_literal("1Y", xsd::DURATION)));
    assert!(!is_well_formed(&Literal::new_typed_literal("x", xsd::DAY_TIME_DURATION)));
    assert!(!is_well_formed(&Literal::new_typed_literal("PT1H", xsd::YEAR_MONTH_DURATION)));
  }
}
