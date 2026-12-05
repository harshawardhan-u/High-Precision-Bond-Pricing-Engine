"""Property-based invariants over randomly generated term sheets (Hypothesis).

Each property must hold for *every* valid bond, settlement date and yield -
not just for hand-picked examples. Failing inputs are shrunk to a minimal
counter-example automatically.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.bond import FixedRateBond
from bondengine.calendar import BusinessDayConvention as BDC
from bondengine.cashflows import YieldConvention, build_leg, compile_profile
from bondengine.daycount import DayCount
from bondengine.kernel import BondBatch, analytics, dirty_price, solve_yield

D = dt.date


@st.composite
def bonds_and_settlement(draw):
    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    issue = draw(st.dates(min_value=D(2000, 1, 1), max_value=D(2035, 12, 31)))
    months = draw(st.integers(min_value=3, max_value=12 * 40))
    extra = draw(st.integers(min_value=0, max_value=90))
    y, m = divmod(issue.month - 1 + months, 12)
    maturity = D(issue.year + y, m + 1, min(issue.day, 28)) + dt.timedelta(days=extra)
    assume(maturity > issue + dt.timedelta(days=7))
    bond = FixedRateBond(
        bond_id="H",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=0.0 if freq == 0 else draw(st.floats(min_value=0.0, max_value=0.25)),
        frequency=freq,
        day_count=draw(st.sampled_from(list(DayCount))),
        redemption=draw(st.sampled_from([100.0, 100.0, 101.5])),
        calendar=draw(st.sampled_from(["NULL", "WEEKENDS", "IN"])),
        accrual_convention=draw(st.sampled_from(list(BDC))),
        payment_convention=draw(st.sampled_from(list(BDC))),
        maturity_convention=draw(st.sampled_from(list(BDC))),
        end_of_month=draw(st.booleans()),
        ex_coupon_days=draw(st.sampled_from([0, 0, 7, 15])),
    )
    leg = build_leg(bond)
    span = (leg.redemption_date - bond.issue_date).days
    assume(span > 1)
    settle = bond.issue_date + dt.timedelta(days=draw(st.integers(min_value=0, max_value=span - 1)))
    return bond, settle


yields = st.floats(min_value=-0.02, max_value=0.60)
conventions = st.sampled_from(list(YieldConvention))


def _batch(bond: FixedRateBond, settle: D, conv: YieldConvention) -> BondBatch:
    return BondBatch.from_profiles([compile_profile(bond, settle, conv)])


@given(case=bonds_and_settlement(), y=yields, conv=conventions)
def test_price_yield_roundtrip(case, y, conv) -> None:
    bond, settle = case
    b = _batch(bond, settle, conv)
    price = dirty_price(b, np.array([y]))
    solved = solve_yield(b, price)
    assert solved.converged[0]
    # The recovered yield reprices to within 1e-12 per 100 face. (Yield itself
    # is only identifiable to ~1e-12/duration, which is unbounded as t -> 0.)
    assert abs(dirty_price(b, solved.value)[0] - price[0]) <= 1e-12 * max(1.0, price[0])
    if (compile_profile(bond, settle, conv).times[-1]) > 0.25:
        assert abs(solved.value[0] - y) <= 1e-9


@given(case=bonds_and_settlement(), y1=yields, y2=yields, conv=conventions)
def test_price_strictly_decreasing_and_convex(case, y1, y2, conv) -> None:
    bond, settle = case
    assume(abs(y1 - y2) > 1e-6)
    lo, hi = sorted((y1, y2))
    b = _batch(bond, settle, conv)
    p_lo, p_hi = dirty_price(b, np.array([lo])), dirty_price(b, np.array([hi]))
    assert p_lo[0] > p_hi[0]
    a = analytics(b, np.array([lo]))
    assert a.convexity[0] > 0 and a.modified_duration[0] > 0 and a.dv01[0] > 0


@given(case=bonds_and_settlement(), y=yields)
def test_dirty_equals_clean_plus_accrued_and_accrued_bounded(case, y) -> None:
    bond, settle = case
    profile = compile_profile(bond, settle)
    a = analytics(BondBatch.from_profiles([profile]), np.array([y]))
    assert a.dirty[0] == a.clean[0] + a.accrued[0] or abs(a.dirty[0] - (a.clean[0] + a.accrued[0])) <= 1e-12
    leg = build_leg(bond)
    max_coupon = max((c.amount for c in leg.coupons), default=0.0)
    assert -max_coupon - 1e-12 <= profile.accrued <= max_coupon + 1e-12


@given(case=bonds_and_settlement(), conv=conventions)
def test_profile_structure(case, conv) -> None:
    bond, settle = case
    p = compile_profile(bond, settle, conv)
    assert all(d > settle for d in p.pay_dates)
    assert list(p.pay_dates) == sorted(p.pay_dates)
    assert all(t >= 0 for t in p.times) and list(p.times) == sorted(p.times)
    assert p.amounts[-1] == bond.redemption
    assert all(a >= 0 for a in p.amounts)


@given(case=bonds_and_settlement(), y=yields)
def test_macaulay_bounded_by_maturity(case, y) -> None:
    bond, settle = case
    p = compile_profile(bond, settle)
    a = analytics(BondBatch.from_profiles([p]), np.array([y]))
    assert 0 < a.macaulay_duration[0] <= p.times[-1] + 1e-12


@given(case=bonds_and_settlement(), y=st.floats(min_value=0.0, max_value=0.3))
def test_higher_coupon_never_cheaper(case, y) -> None:
    bond, settle = case
    assume(bond.frequency > 0 and bond.coupon_rate < 0.24)
    richer = dataclasses.replace(bond, coupon_rate=bond.coupon_rate + 0.01)
    p1 = dirty_price(_batch(bond, settle, YieldConvention.BOND), np.array([y]))[0]
    p2 = dirty_price(_batch(richer, settle, YieldConvention.BOND), np.array([y]))[0]
    assert p2 >= p1 - 1e-12


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_engine_deterministic_across_runs(seed: int) -> None:
    from bondengine.synthetic import generate_dataset
    from bondengine.engine import PricingEngine
    from bondengine.io import read_quotes  # noqa: F401  (import path exercised)

    data = generate_dataset(150, seed)
    bonds = {}
    for row in data["term_sheets"]:
        try:
            b = FixedRateBond.from_mapping(row)
        except ValueError:
            continue
        bonds[b.bond_id] = b
    from bondengine.engine import Quote, parse_quote_type
    from bondengine.dates import parse_optional_date

    quotes = []
    for q in data["quotes"]:
        if not math.isfinite(float(q["value"])):
            continue
        try:
            quotes.append(Quote(q["bond_id"], parse_quote_type(q["quote_type"]), float(q["value"]),
                                parse_optional_date(q["settlement_date"]), parse_optional_date(q["trade_date"])))
        except ValueError:
            continue
    r1 = [r.to_dict() for r in PricingEngine(bonds).price(quotes)]
    r2 = [r.to_dict() for r in PricingEngine(bonds).price(list(reversed(quotes)))]
    # Same inputs -> bitwise identical outputs, regardless of order in the batch.
    by_key = {(d["bond_id"], d["input_value"], d["quote_type"], d["settlement_date"]): d for d in r2}
    for d in r1:
        other = by_key[(d["bond_id"], d["input_value"], d["quote_type"], d["settlement_date"])]
        for k in ("clean_price", "dirty_price", "ytm_pct", "modified_duration", "convexity"):
            assert (d[k] == other[k]) or (d[k] != d[k] and other[k] != other[k]), (k, d, other)
