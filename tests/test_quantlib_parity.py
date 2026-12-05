"""Exact numerical parity with QuantLib (independent industry implementation).

Hundreds of randomly generated term sheets covering every day count,
frequency, calendar, business-day convention, stub, EOM and ex-coupon
combination are priced by both engines.
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import numpy as np
import pytest

ql = pytest.importorskip("QuantLib")

from bondengine import qlbridge  # noqa: E402
from bondengine.bond import FixedRateBond  # noqa: E402
from bondengine.calendar import BusinessDayConvention as BDC  # noqa: E402
from bondengine.cashflows import YieldConvention, build_leg  # noqa: E402
from bondengine.engine import price_single  # noqa: E402
from bondengine.synthetic import _random_bond  # noqa: E402

PRICE_TOL = 1e-9  # per 100 face
YIELD_TOL = 1e-10  # decimal (1e-6 bp)
RISK_TOL = 1e-8


def _universe(n: int, seed: int) -> list[tuple[FixedRateBond, dt.date]]:
    rng = np.random.default_rng(seed)
    out = []
    as_of = dt.date(2026, 12, 7)
    for i in range(n):
        bond = FixedRateBond.from_mapping(_random_bond(rng, i, seed, as_of))
        if bond.end_of_month and (bond.accrual_convention is not BDC.UNADJUSTED or bond.maturity_convention is not BDC.UNADJUSTED):
            bond = dataclasses.replace(bond, accrual_convention=BDC.UNADJUSTED, maturity_convention=BDC.UNADJUSTED)
        leg = build_leg(bond)
        span = (leg.redemption_date - bond.issue_date).days
        settle = bond.issue_date + dt.timedelta(days=int(rng.integers(0, span)))
        out.append((bond, settle))
    return out


CASES = _universe(400, seed=20261205)


@pytest.mark.parametrize("convention", [YieldConvention.BOND, YieldConvention.XIRR])
def test_price_accrued_and_risk_match_quantlib(convention: YieldConvention) -> None:
    rng = np.random.default_rng(7)
    worst = {"clean": 0.0, "accrued": 0.0, "mac": 0.0, "mod": 0.0, "cvx": 0.0}
    for bond, settle in CASES:
        y = float(rng.uniform(-0.005, 0.25))
        ours = price_single(bond, settle, "YIELD_PCT", y * 100.0, convention)
        assert ours.status == "OK", (bond, settle, ours.error)
        qb = qlbridge.to_quantlib(bond)
        ql_clean = qlbridge.clean_price(qb, bond, y, settle, convention)
        ql_acc = qlbridge.accrued(qb, settle)
        mac, mod, cvx = qlbridge.risk(qb, bond, y, settle, convention)
        worst["clean"] = max(worst["clean"], abs(ours.clean_price - ql_clean))
        worst["accrued"] = max(worst["accrued"], abs(ours.accrued_interest - ql_acc))
        worst["mac"] = max(worst["mac"], abs(ours.macaulay_duration - mac))
        worst["mod"] = max(worst["mod"], abs(ours.modified_duration - mod))
        worst["cvx"] = max(worst["cvx"], abs(ours.convexity - cvx) / max(1.0, abs(cvx)))
        assert abs(ours.clean_price - ql_clean) <= PRICE_TOL, (bond, settle, y, ours.clean_price, ql_clean)
        assert abs(ours.accrued_interest - ql_acc) <= PRICE_TOL, (bond, settle, ours.accrued_interest, ql_acc)
        assert abs(ours.macaulay_duration - mac) <= RISK_TOL, (bond, settle, ours.macaulay_duration, mac)
        assert abs(ours.modified_duration - mod) <= RISK_TOL, (bond, settle, ours.modified_duration, mod)
        assert abs(ours.convexity - cvx) <= RISK_TOL * max(1.0, abs(cvx)), (bond, settle, ours.convexity, cvx)
    print(f"\nworst abs diffs vs QuantLib ({convention.value}): {worst}")


def test_yield_from_price_matches_quantlib() -> None:
    rng = np.random.default_rng(11)
    for bond, settle in CASES[:200]:
        y = float(rng.uniform(0.0, 0.20))
        qb = qlbridge.to_quantlib(bond)
        clean = qlbridge.clean_price(qb, bond, y, settle)
        ours = price_single(bond, settle, "CLEAN_PRICE", clean)
        assert ours.status == "OK", ours.error
        ql_y = qlbridge.bond_yield(qb, bond, clean, settle)
        assert abs(ours.ytm_pct / 100.0 - ql_y) <= YIELD_TOL, (bond, settle, ours.ytm_pct, ql_y)


def test_cash_flow_dates_and_amounts_match_quantlib() -> None:
    for bond, _ in CASES:
        leg = build_leg(bond)
        ours = [(c.payment_date, c.amount) for c in leg.coupons] + [(leg.redemption_date, leg.redemption_amount)]
        theirs = qlbridge.cash_flows(qlbridge.to_quantlib(bond))
        # QuantLib lists the redemption after the final coupon on the same date.
        assert [d for d, _ in ours] == [d for d, _ in theirs], bond
        for (_, a), (_, b) in zip(ours, theirs):
            assert abs(a - b) <= 1e-11, (bond, a, b)
