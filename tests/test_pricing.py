"""Pricing correctness: closed forms, textbook values, risk measures, edge cases."""

from __future__ import annotations

import datetime as dt
import math

import pytest

from bondengine.calendar import BusinessDayConvention as BDC
from bondengine.cashflows import YieldConvention, build_leg, compile_profile
from bondengine.daycount import DayCount
from bondengine.engine import price_single
from bondengine.precision import settlement_amount

from conftest import make_bond

D = dt.date


def annuity_price(coupon: float, y: float, periods: int, f: int) -> float:
    c, r = 100 * coupon / f, y / f
    return c * (1 - (1 + r) ** -periods) / r + 100 * (1 + r) ** -periods


def test_closed_form_on_coupon_date() -> None:
    # 20y 10% semi-annual at 11% (Fabozzi's classic example, ~91.98)
    bond = make_bond(issue_date=D(2000, 1, 1), maturity_date=D(2020, 1, 1), coupon_rate=0.10)
    res = price_single(bond, D(2000, 1, 1), "YIELD_PCT", 11.0)
    assert res.clean_price == pytest.approx(annuity_price(0.10, 0.11, 40, 2), abs=1e-11)
    assert res.clean_price == pytest.approx(91.9775, abs=1e-3)
    assert res.accrued_interest == 0.0


@pytest.mark.parametrize("dc", [DayCount.THIRTY_360, DayCount.ACT_ACT_ICMA, DayCount.THIRTY_E_360])
@pytest.mark.parametrize("f", [1, 2, 4, 12])
def test_par_bond_prices_at_par(dc: DayCount, f: int) -> None:
    bond = make_bond(coupon_rate=0.0725, frequency=f, day_count=dc)
    res = price_single(bond, D(2024, 1, 15), "YIELD_PCT", 7.25)
    assert res.clean_price == pytest.approx(100.0, abs=1e-11)


def test_accrued_interest_30_360() -> None:
    bond = make_bond()  # 8% semi, coupons 15-Jan / 15-Jul
    res = price_single(bond, D(2024, 4, 15), "YIELD_PCT", 8.0)
    assert res.accrued_interest == pytest.approx(4.0 * 90 / 180, abs=1e-14)
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)


def test_zero_coupon_bond_closed_form() -> None:
    bond = make_bond(coupon_rate=0.0, frequency=0, day_count=DayCount.ACT_365F)
    settle = D(2025, 1, 15)
    res = price_single(bond, settle, "YIELD_PCT", 7.0)
    t = (D(2030, 1, 15) - settle).days / 365.0
    assert res.dirty_price == pytest.approx(100 / 1.07**t, rel=1e-14)
    assert res.macaulay_duration == pytest.approx(t, rel=1e-14)
    assert res.modified_duration == pytest.approx(t / 1.07, rel=1e-14)


def test_xirr_convention_matches_direct_formula() -> None:
    bond = make_bond(day_count=DayCount.ACT_365F, calendar="WEEKENDS")
    settle = D(2024, 3, 7)
    y = 0.0812
    res = price_single(bond, settle, "YIELD_PCT", y * 100, YieldConvention.XIRR)
    leg = build_leg(bond)
    flows = [(c.payment_date, c.amount) for c in leg.coupons if c.payment_date > settle]
    flows.append((leg.redemption_date, leg.redemption_amount))
    direct = sum(a / (1 + y) ** ((d - settle).days / 365.0) for d, a in flows)
    assert res.dirty_price == pytest.approx(direct, rel=1e-14)


def test_dv01_and_convexity_match_finite_differences() -> None:
    bond = make_bond(maturity_date=D(2045, 1, 15), coupon_rate=0.0675, day_count=DayCount.ACT_ACT_ICMA)
    settle = D(2026, 5, 20)
    y, h = 7.1, 1e-4  # percent
    mid = price_single(bond, settle, "YIELD_PCT", y)
    up = price_single(bond, settle, "YIELD_PCT", y + h)
    dn = price_single(bond, settle, "YIELD_PCT", y - h)
    dy = h / 100.0
    assert mid.dv01 == pytest.approx(-(up.dirty_price - dn.dirty_price) / (2 * dy) * 1e-4, rel=1e-7)
    fd_cvx = (up.dirty_price - 2 * mid.dirty_price + dn.dirty_price) / (dy * dy) / mid.dirty_price
    assert mid.convexity == pytest.approx(fd_cvx, rel=1e-4)
    assert mid.price_yield_elasticity == pytest.approx(-mid.modified_duration * y / 100.0, rel=1e-14)


def test_settlement_on_coupon_date_excludes_that_coupon() -> None:
    bond = make_bond()
    on = price_single(bond, D(2024, 7, 15), "YIELD_PCT", 8.0)
    assert on.accrued_interest == 0.0
    assert compile_profile(bond, D(2024, 7, 15)).pay_dates[0] == D(2025, 1, 15)


def test_ex_coupon_window_negative_accrued_and_coupon_removed() -> None:
    bond = make_bond(ex_coupon_days=15)  # record date 15 calendar days before payment
    settle = D(2024, 7, 5)  # 10 days before the 15-Jul coupon -> ex
    res = price_single(bond, settle, "YIELD_PCT", 8.0)
    assert res.accrued_interest == pytest.approx(-4.0 * 10 / 180, abs=1e-14)
    profile = compile_profile(bond, settle)
    assert profile.amounts[0] == 0.0  # seller keeps the coupon
    cum = price_single(make_bond(), settle, "YIELD_PCT", 8.0)
    assert res.dirty_price < cum.dirty_price


def test_holiday_coupon_paid_following_accrual_unadjusted() -> None:
    # 15-Jan-2028 is a Saturday: accrual ends on the 15th, cash moves to Monday 17th.
    bond = make_bond(calendar="WEEKENDS", accrual_convention=BDC.UNADJUSTED, payment_convention=BDC.FOLLOWING)
    leg = build_leg(bond)
    c = next(c for c in leg.coupons if c.accrual_end == D(2028, 1, 15))
    assert c.payment_date == D(2028, 1, 17)
    assert c.amount == pytest.approx(4.0, abs=1e-14)  # amount unaffected by the roll
    # Settling between accrual end and payment: buyer pays the full coupon as accrued.
    res = price_single(bond, D(2028, 1, 16), "YIELD_PCT", 8.0)
    assert res.accrued_interest == pytest.approx(4.0, abs=1e-14)


def test_pull_to_par_near_maturity() -> None:
    bond = make_bond()
    res = price_single(bond, D(2030, 1, 14), "YIELD_PCT", 8.0)
    # One 30/360 day = 1/180 of a semi-annual period left: discount 104 by 1.04^(1/180).
    assert res.dirty_price == pytest.approx(104.0 * 1.04 ** (-1 / 180), rel=1e-13)
    assert abs(res.clean_price - 100.0) < 0.05


def test_negative_and_extreme_yields() -> None:
    bond = make_bond()
    neg = price_single(bond, D(2024, 1, 15), "YIELD_PCT", -0.75)
    assert neg.status == "OK" and neg.clean_price > 100 + 8 * 6
    hi = price_single(bond, D(2024, 1, 15), "YIELD_PCT", 900.0)
    assert hi.status == "OK" and 0 < hi.clean_price < 1.0


def test_price_to_yield_roundtrip_extremes() -> None:
    bond = make_bond(maturity_date=D(2055, 1, 15))
    for clean in (1.0, 20.0, 99.999, 250.0):
        r = price_single(bond, D(2024, 3, 3), "CLEAN_PRICE", clean)
        assert r.status == "OK", r.error
        assert r.clean_price == pytest.approx(clean, abs=1e-10)


@pytest.mark.parametrize(
    ("settle", "code"),
    [(D(2019, 12, 31), "SETTLEMENT_OUT_OF_RANGE"), (D(2030, 1, 15), "SETTLEMENT_OUT_OF_RANGE")],
)
def test_settlement_outside_bond_life_rejected(settle: D, code: str) -> None:
    res = price_single(make_bond(), settle, "YIELD_PCT", 8.0)
    assert res.status == "ERROR" and res.error_code == code


def test_unattainable_price_and_bad_yield_rejected() -> None:
    bond = make_bond()
    assert price_single(bond, D(2024, 1, 15), "CLEAN_PRICE", 1e-9).error_code == "PRICE_NOT_ATTAINABLE"
    assert price_single(bond, D(2024, 1, 15), "YIELD_PCT", -250.0).error_code == "YIELD_OUT_OF_RANGE"
    assert price_single(bond, D(2024, 1, 15), "CLEAN_PRICE", math.inf).error_code == "NON_FINITE_VALUE"


@pytest.mark.parametrize(
    "overrides",
    [
        {"maturity_date": D(2019, 1, 1)},
        {"frequency": 3},
        {"coupon_rate": -0.01},
        {"coupon_rate": math.nan},
        {"frequency": 0, "coupon_rate": 0.05},
        {"face_value": 0.0},
        {"calendar": "MARS"},
        {"first_coupon_date": D(2031, 1, 1)},
        {"ex_coupon_days": 400},
    ],
)
def test_invalid_term_sheets_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError):
        make_bond(**overrides)


def test_leap_day_maturity_and_month_end_coupons() -> None:
    bond = make_bond(issue_date=D(2020, 2, 29), maturity_date=D(2032, 2, 29), end_of_month=True, day_count=DayCount.ACT_ACT_ICMA)
    leg = build_leg(bond)
    assert {c.accrual_end.day for c in leg.coupons} <= {28, 29, 31}
    assert all(c.amount == pytest.approx(4.0, abs=1e-12) for c in leg.coupons)


def test_settlement_amount_is_exact_decimal() -> None:
    # 1,000 bonds of face 1,00,000 at 101.234567% -> rounded half-even to the paisa.
    assert str(settlement_amount(101.234567, 100000.0, 1000)) == "101234567.00"
    assert str(settlement_amount(100.0000005, 1000.0, 1)) == "1000.00"
