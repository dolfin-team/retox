"""Generate tests/fixtures/units_oracle/<unit>.tsv (one file per left-hand
unit): expected results of unit-aware comparisons, computed by pint (the
reference implementation). Also writes src/tests/units_oracle_cases.rs, one
`#[test]` per fixture file.

Run: uv run --with pint python scripts/gen_units_oracle.py

Each row: a_value, a_unit, op, b_value, b_unit, expected (1/0).
`a_unit`/`b_unit` are dolfin canonical unit strings (the local name of the
`https://dolfin.dev/unit/` datatype IRI); empty means a plain xsd:double.

Semantics (pint + one tolerance rule):
- different dimensions: pint raises DimensionalityError => every op is false
  (type error drops the row, incl. notEqualTo).
- same dimension: both sides are reduced to SI base units by pint (kelvin for
  degC/degF); equality is math.isclose(rel_tol=1e-9) there, so float noise from
  unit factors (5280 ft vs 1 mi) does not break it; ordering is strict outside
  that band.
"""

import itertools
import math
import os
import random
import re

import pint

ureg = pint.UnitRegistry()
Q = ureg.Quantity

# dolfin canonical unit -> pint expression
UNITS = {
    "m": "m", "km": "km", "cm": "cm", "mm": "mm", "um": "um",
    "ft": "ft", "in": "inch", "yd": "yd", "mi": "mi",
    "kg": "kg", "g": "g", "mg": "mg", "t": "t", "lb": "lb", "oz": "oz",
    "s": "s", "ms": "ms", "min": "min", "h": "hour", "d": "day",
    "L": "L", "mL": "mL", "m3": "m**3", "cm3": "cm**3",
    "m.s-1": "m/s", "km.h-1": "km/hour", "mi.h-1": "mi/hour",
    "m.s-2": "m/s**2",
    "Pa": "Pa", "kPa": "kPa", "bar": "bar", "atm": "atm",
    "J": "J", "kJ": "kJ", "cal": "cal", "kcal": "kcal", "kW.h": "kW*hour",
    "W": "W", "kW": "kW",
    "N": "N", "kN": "kN", "kg.m.s-2": "kg*m/s**2",
    "Hz": "Hz", "kHz": "kHz", "s-1": "1/s",
    "kg.m-3": "kg/m**3", "g.L-1": "g/L",
    "K": "K", "mK": "mK", "degC": "degC", "degF": "degF",
    "kt": "knot", "nmi": "nautical_mile", "pt": "pint", "ct": "carat",
    "at": "technical_atmosphere", "ha": "hectare", "u": "u", "kDa": "kDa",
    "ym": "ym", "zs": "zs", "rg": "rg", "qm": "qm", "Rm": "Rm", "Qg": "Qg", "μm": "um",
    "1": "dimensionless",
    "": "dimensionless",  # plain xsd:double, fixture file plain.tsv
}

OPS = ["lessThan", "greaterThan", "equalTo", "notEqualTo", "notLessThan", "notGreaterThan"]
REL = 1e-9


def expect(av, au, op, bv, bu):
    a, b = Q(av, UNITS[au]), Q(bv, UNITS[bu])
    if a.dimensionality != b.dimensionality:
        return False
    am, bm = a.to_base_units().magnitude, b.to_base_units().magnitude
    eq = math.isclose(am, bm, rel_tol=REL) or am == bm
    return {
        "lessThan": am < bm and not eq,
        "greaterThan": am > bm and not eq,
        "equalTo": eq,
        "notEqualTo": not eq,
        "notLessThan": am > bm or eq,
        "notGreaterThan": am < bm or eq,
    }[op]


OFFSET = {"degC", "degF"}


def ill_conditioned(av, au, bv, bu):
    """Near absolute zero, reducing degC/degF to kelvin cancels ~460 against
    ~460 and leaves no significant digits: `1e-9 K` vs `-459.6699999982 degF`
    is exactly equal, yet pint and f64 each round it to a different strict
    order. No f64 implementation can agree there, so those cases are skipped."""
    if not OFFSET & {au, bu}:
        return False
    return max(abs(Q(av, UNITS[au]).to("K").magnitude), abs(Q(bv, UNITS[bu]).to("K").magnitude)) < 1e-6


def dim(u):
    return Q(1, UNITS[u]).dimensionality


def fmt(x):
    return repr(float(x))


def main():
    rng = random.Random(42)
    rows = set()
    units = list(UNITS)
    for au, bu in itertools.product(units, units):
        if dim(au) == dim(bu):
            for av in [0.0, -3.5, 2.0, 1e6, 1e-9]:
                exact = Q(av, UNITS[au]).to(UNITS[bu]).magnitude
                for bv in {exact, exact * (1 + 1e-6) + 1e-12, exact * (1 - 1e-6) - 1e-12, 1.0}:
                    if ill_conditioned(av, au, bv, bu):
                        continue
                    for op in OPS:
                        rows.add((fmt(av), au, op, fmt(bv), bu))
        elif rng.random() < 0.08:
            for op in OPS:
                rows.add(("2.0", au, op, "2.0", bu))
    # headline + hand-picked cases
    for r in [("2.0", "kg", "lessThan", "1.0", "t"), ("1000.0", "g", "equalTo", "1.0", "kg"),
              ("1.0", "kg", "lessThan", "1.0", "m"), ("5280.0", "ft", "equalTo", "1.0", "mi"),
              ("-40.0", "degC", "equalTo", "-40.0", "degF"), ("0.0", "degC", "equalTo", "273.15", "K"),
              ("100.0", "degC", "greaterThan", "211.0", "degF"), ("1.0", "Hz", "equalTo", "1.0", "s-1")]:
        rows.add(r)
    # infinities and whitespace-padded lexical forms (xsd collapses whitespace)
    for av, au, bv, bu in [("INF", "kg", "1.0", "kg"), ("-INF", "m", "1.0", "km"), ("INF", "t", "INF", "g"),
                           (" 5.0", "kg", "5000.0 ", "g")]:
        for op in OPS:
            rows.add((av, au, op, bv, bu))
    out = "tests/fixtures/units_oracle"
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    by_unit = {}
    for r in sorted(rows):
        by_unit.setdefault(r[1], []).append(r)
    for unit, rs in by_unit.items():
        with open(f"{out}/{unit or 'plain'}.tsv", "w") as f:
            for av, au, op, bv, bu in rs:
                f.write(f"{av}\t{au}\t{op}\t{bv}\t{bu}\t{int(expect(float(av), au, op, float(bv), bu))}\n")
    with open("src/tests/units_oracle_cases.rs", "w") as f:
        f.write("// @generated by scripts/gen_units_oracle.py, do not edit.\n")
        for unit in by_unit:
            name = unit or "plain"
            ident = "u_" + re.sub(r"[^A-Za-z0-9]", "_", name)
            f.write(f'oracle!({ident}, "{name}");\n')
    print(len(rows), "cases in", len(by_unit), "files")


if __name__ == "__main__":
    main()
