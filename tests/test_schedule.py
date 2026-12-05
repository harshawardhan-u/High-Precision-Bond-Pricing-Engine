"""Calendars and schedule generation."""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendar import INDIA, NULL_CALENDAR, WEEKENDS_ONLY, BusinessDayConvention as BDC, Calendar
from bondengine.schedule import generate_schedule

D = dt.date


def test_business_day_conventions() -> None:
    sat = D(2026, 1, 31)  # Saturday, last day of month
    assert WEEKENDS_ONLY.adjust(sat, BDC.FOLLOWING) == D(2026, 2, 2)
    assert WEEKENDS_ONLY.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 1, 30)
    assert WEEKENDS_ONLY.adjust(sat, BDC.PRECEDING) == D(2026, 1, 30)
    assert WEEKENDS_ONLY.adjust(sat, BDC.UNADJUSTED) == sat
    assert WEEKENDS_ONLY.adjust(D(2026, 2, 1), BDC.MODIFIED_PRECEDING) == D(2026, 2, 2)


def test_indian_fixed_holidays_and_settlement() -> None:
    assert not INDIA.is_business_day(D(2027, 1, 26))  # Republic Day (Tuesday)
    assert not INDIA.is_business_day(D(2026, 10, 2))  # Gandhi Jayanti (Friday)
    # T+1 from Thursday 2026-10-01 skips the holiday and the weekend.
    assert INDIA.advance_business_days(D(2026, 10, 1), 1) == D(2026, 10, 5)


def test_calendar_rejects_all_weekend() -> None:
    with pytest.raises(ValueError):
        Calendar("BAD", weekend=frozenset(range(7)))


def test_regular_semiannual_schedule() -> None:
    s = generate_schedule(D(2020, 1, 15), D(2025, 1, 15), 6, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED)
    assert s.periods == 10
    assert all(s.is_regular)
    assert s.dates[0] == D(2020, 1, 15) and s.dates[-1] == D(2025, 1, 15)


def test_short_first_stub_is_at_the_front() -> None:
    s = generate_schedule(D(2020, 3, 1), D(2025, 1, 15), 6, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED)
    assert s.dates[:2] == (D(2020, 3, 1), D(2020, 7, 15))
    assert s.is_regular[0] is False and all(s.is_regular[1:])


def test_rolls_from_maturity_never_drift() -> None:
    # 31-Aug maturity, semi-annual: Feb dates clamp to 28/29 but Aug stays on the 31st.
    s = generate_schedule(D(2020, 8, 31), D(2024, 8, 31), 6, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED)
    assert D(2023, 8, 31) in s.dates and D(2024, 2, 29) in s.dates and D(2023, 2, 28) in s.dates


def test_end_of_month_rule() -> None:
    s = generate_schedule(D(2020, 2, 29), D(2024, 2, 29), 6, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED, end_of_month=True)
    assert all(d.day in (28, 29, 31) for d in s.dates)
    assert D(2023, 8, 31) in s.dates


def test_eom_does_not_move_explicit_first_coupon() -> None:
    # Regression (100k stress run): EOM used to push an off-cycle first coupon
    # date onto the next roll date, creating a zero-length period.
    s = generate_schedule(
        D(2023, 3, 31), D(2053, 3, 31), 3, INDIA, BDC.UNADJUSTED, BDC.UNADJUSTED, end_of_month=True, first_date=D(2023, 6, 27)
    )
    assert s.dates[:3] == (D(2023, 3, 31), D(2023, 6, 27), D(2023, 6, 30))
    assert all(a < b for a, b in zip(s.dates, s.dates[1:]))


def test_maturity_convention_preceding() -> None:
    # 2028-01-15 is a Saturday: redemption accrual end moves to Friday.
    s = generate_schedule(D(2023, 1, 16), D(2028, 1, 15), 12, WEEKENDS_ONLY, BDC.UNADJUSTED, BDC.PRECEDING)
    assert s.dates[-1] == D(2028, 1, 14)


def test_zero_coupon_schedule() -> None:
    s = generate_schedule(D(2024, 1, 1), D(2029, 1, 1), 0, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED)
    assert s.dates == (D(2024, 1, 1), D(2029, 1, 1))


def test_invalid_schedules_rejected() -> None:
    with pytest.raises(ValueError):
        generate_schedule(D(2025, 1, 1), D(2024, 1, 1), 6, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED)
    with pytest.raises(ValueError):
        generate_schedule(D(2020, 1, 1), D(2025, 1, 1), 6, NULL_CALENDAR, BDC.UNADJUSTED, BDC.UNADJUSTED, first_date=D(2026, 1, 1))


@given(
    issue=st.dates(min_value=D(2000, 1, 1), max_value=D(2040, 1, 1)),
    years=st.integers(1, 40),
    extra=st.integers(0, 200),
    tenor=st.sampled_from([1, 3, 6, 12]),
    conv=st.sampled_from(list(BDC)),
    term_conv=st.sampled_from(list(BDC)),
    cal=st.sampled_from([NULL_CALENDAR, WEEKENDS_ONLY, INDIA]),
    eom=st.booleans(),
)
def test_schedule_invariants(issue, years, extra, tenor, conv, term_conv, cal, eom) -> None:
    maturity = D(issue.year + years, issue.month, min(issue.day, 28)) + dt.timedelta(days=extra)
    s = generate_schedule(issue, maturity, tenor, cal, conv, term_conv, end_of_month=eom)
    assert all(a < b for a, b in zip(s.dates, s.dates[1:]))
    assert len(s.is_regular) == len(s.dates) - 1
    assert s.dates[0] == cal.adjust(issue, conv)
    # Inner dates fall on business days whenever an adjusting convention is used.
    if conv is not BDC.UNADJUSTED:
        assert all(cal.is_business_day(d) for d in s.dates[1:-1])
