"""Day-count conventions: textbook values, ISDA/ICMA corner cases, algebraic properties."""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.daycount import DayCount, day_count, parse_day_count, year_fraction

D = dt.date
dates = st.dates(min_value=D(1990, 1, 1), max_value=D(2090, 12, 31))


def test_act_360_and_act_365f() -> None:
    assert year_fraction(DayCount.ACT_360, D(2024, 1, 1), D(2024, 7, 1)) == 182 / 360
    assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 365


@pytest.mark.parametrize(
    ("d1", "d2", "bond_basis", "eurobond"),
    [
        (D(2024, 1, 31), D(2024, 2, 29), 29, 29),  # D1=31 -> 30; Feb end untouched
        (D(2024, 1, 30), D(2024, 3, 31), 60, 60),  # D2=31 & D1=30 -> D2=30
        (D(2024, 1, 15), D(2024, 3, 31), 76, 75),  # D2=31 kept under bond basis when D1<30
        (D(2024, 3, 31), D(2024, 9, 30), 180, 180),
        (D(2023, 2, 28), D(2023, 8, 31), 183, 182),
    ],
)
def test_thirty_360_variants(d1: D, d2: D, bond_basis: int, eurobond: int) -> None:
    assert day_count(DayCount.THIRTY_360, d1, d2) == bond_basis
    assert day_count(DayCount.THIRTY_E_360, d1, d2) == eurobond


def test_act_act_isda_splits_by_calendar_year() -> None:
    # 2023-07-01 -> 2024-07-01: 184 days of 2023 (/365) + 182 days of 2024 (/366)
    assert year_fraction(DayCount.ACT_ACT_ISDA, D(2023, 7, 1), D(2024, 7, 1)) == pytest.approx(184 / 365 + 182 / 366, abs=1e-15)


def test_act_act_icma_regular_period_is_exact() -> None:
    # A regular semi-annual period is exactly 0.5 regardless of its 181/184 actual days.
    for start, end in [(D(2024, 1, 15), D(2024, 7, 15)), (D(2024, 7, 15), D(2025, 1, 15))]:
        assert year_fraction(DayCount.ACT_ACT_ICMA, start, end, start, end) == 0.5


def test_act_act_icma_short_and_long_stubs() -> None:
    # Short first stub: 2024-03-01 -> 2024-07-15 inside notional period 2024-01-15 -> 2024-07-15
    yf = year_fraction(DayCount.ACT_ACT_ICMA, D(2024, 3, 1), D(2024, 7, 15), D(2024, 1, 15), D(2024, 7, 15))
    assert yf == pytest.approx(0.5 * 136 / 182, abs=1e-15)
    # Long first coupon spanning a notional boundary = sum of the two pieces
    long_yf = year_fraction(DayCount.ACT_ACT_ICMA, D(2023, 11, 1), D(2024, 7, 15), D(2024, 1, 15), D(2024, 7, 15))
    piece1 = 0.5 * (D(2024, 1, 15) - D(2023, 11, 1)).days / (D(2024, 1, 15) - D(2023, 7, 15)).days
    assert long_yf == pytest.approx(piece1 + 0.5, abs=1e-15)


def test_act_act_icma_long_first_coupon_paid_after_accrual_end() -> None:
    # Regression (found by the 100k stress run): d1 < ref_start < ref_end < d2.
    # QuantLib raises here; the engine splits at ref_end.
    rs, re = D(2027, 1, 20), D(2027, 2, 20)
    yf = year_fraction(DayCount.ACT_ACT_ICMA, D(2026, 8, 18), D(2027, 2, 22), rs, re)
    expected = year_fraction(DayCount.ACT_ACT_ICMA, D(2026, 8, 18), re, rs, re) + year_fraction(
        DayCount.ACT_ACT_ICMA, re, D(2027, 2, 22), re, D(2027, 3, 20)
    )
    assert yf == expected
    assert 0.5 < yf < 0.55


@pytest.mark.parametrize("dc", list(DayCount))
@given(d1=dates, d2=dates)
def test_antisymmetry_and_zero(dc: DayCount, d1: D, d2: D) -> None:
    assert year_fraction(dc, d1, d1) == 0.0
    # 30/360 bond basis is *not* antisymmetric by definition (its D2 rule depends
    # on D1); ICMA needs a reference period and is covered above.
    if dc not in (DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360):
        assert year_fraction(dc, d1, d2) == pytest.approx(-year_fraction(dc, d2, d1), abs=1e-14)


@pytest.mark.parametrize("dc", [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA])
@given(a=dates, b=dates, c=dates)
def test_actual_conventions_are_additive(dc: DayCount, a: D, b: D, c: D) -> None:
    a, b, c = sorted((a, b, c))
    assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == pytest.approx(year_fraction(dc, a, c), abs=1e-12)


@given(d1=dates, d2=dates)
def test_actual_conventions_monotone_in_days(d1: D, d2: D) -> None:
    d1, d2 = sorted((d1, d2))
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        assert year_fraction(dc, d1, d2) >= 0.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [("act/365", DayCount.ACT_365F), ("ACT/ACT (ICMA)", DayCount.ACT_ACT_ICMA), ("30E/360", DayCount.THIRTY_E_360), ("act/act", DayCount.ACT_ACT_ICMA)],
)
def test_parse_aliases(text: str, expected: DayCount) -> None:
    assert parse_day_count(text) is expected


def test_parse_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown day count"):
        parse_day_count("ACT/999")
