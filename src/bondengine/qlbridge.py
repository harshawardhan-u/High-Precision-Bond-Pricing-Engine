"""Adapter to QuantLib, used only as an *independent oracle* (tests, benchmark).

The production engine never imports QuantLib; this module maps a
:class:`FixedRateBond` term sheet onto the equivalent QuantLib objects so the
two implementations can be compared number by number.

Known, documented divergence: with ``end_of_month=True`` *and* a non-``U``
accrual/maturity convention QuantLib also moves the issue date to month-end;
this engine keeps the contractual issue date. Parity tests therefore use EOM
only with unadjusted accrual dates.
"""

from __future__ import annotations

from functools import lru_cache

import QuantLib as ql

from .bond import FixedRateBond
from .calendar import BusinessDayConvention as BDC
from .calendar import get_calendar
from .cashflows import YieldConvention
from .dates import Date
from .daycount import DayCount

_BDC = {
    BDC.UNADJUSTED: ql.Unadjusted,
    BDC.FOLLOWING: ql.Following,
    BDC.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
    BDC.PRECEDING: ql.Preceding,
    BDC.MODIFIED_PRECEDING: ql.ModifiedPreceding,
}
_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qdate(d: Date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def day_counter(dc: DayCount) -> ql.DayCounter:
    return {
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365F: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
        DayCount.THIRTY_360: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
    }[dc]


@lru_cache(maxsize=None)
def calendar(name: str) -> ql.Calendar:
    if name == "NULL":
        return ql.NullCalendar()
    if name == "WEEKENDS":
        return ql.WeekendsOnly()
    ours = get_calendar(name)
    cal = ql.BespokeCalendar(f"BOND-ENGINE-{name}")
    for wd in sorted(ours.weekend):
        cal.addWeekend([ql.Monday, ql.Tuesday, ql.Wednesday, ql.Thursday, ql.Friday, ql.Saturday, ql.Sunday][wd])
    for h in sorted(ours.holidays):
        cal.addHoliday(qdate(h))
    return cal


def to_quantlib(bond: FixedRateBond) -> ql.Bond:
    cal = calendar(bond.calendar)
    if bond.frequency == 0:
        maturity = cal.adjust(qdate(bond.maturity_date), _BDC[bond.maturity_convention])
        return ql.ZeroCouponBond(
            bond.settlement_days, cal, 100.0, maturity, _BDC[bond.payment_convention], bond.redemption,
            cal.adjust(qdate(bond.issue_date), _BDC[bond.accrual_convention]),
        )
    schedule = ql.Schedule(
        qdate(bond.issue_date),
        qdate(bond.maturity_date),
        ql.Period(bond.tenor_months, ql.Months),
        cal,
        _BDC[bond.accrual_convention],
        _BDC[bond.maturity_convention],
        ql.DateGeneration.Backward,
        bond.end_of_month,
        qdate(bond.first_coupon_date) if bond.first_coupon_date else ql.Date(),
    )
    ex_period = ql.Period(bond.ex_coupon_days, ql.Days) if bond.ex_coupon_days else ql.Period()
    return ql.FixedRateBond(
        bond.settlement_days,
        100.0,
        schedule,
        [bond.coupon_rate],
        day_counter(bond.day_count),
        _BDC[bond.payment_convention],
        bond.redemption,
        qdate(bond.issue_date),
        cal,
        ex_period,
        ql.NullCalendar(),
        ql.Unadjusted,
        False,
    )


def yield_terms(bond: FixedRateBond, convention: YieldConvention) -> tuple[ql.DayCounter, int]:
    if convention is YieldConvention.XIRR:
        return ql.Actual365Fixed(), ql.Annual
    return day_counter(bond.day_count), _FREQ.get(bond.frequency, ql.Annual)


def clean_price(qb: ql.Bond, bond: FixedRateBond, y: float, settle: Date, convention: YieldConvention = YieldConvention.BOND) -> float:
    dc, freq = yield_terms(bond, convention)
    return ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, freq, qdate(settle))


def accrued(qb: ql.Bond, settle: Date) -> float:
    return ql.BondFunctions.accruedAmount(qb, qdate(settle))


def bond_yield(qb: ql.Bond, bond: FixedRateBond, clean: float, settle: Date, convention: YieldConvention = YieldConvention.BOND) -> float:
    dc, freq = yield_terms(bond, convention)
    price = ql.BondPrice(clean, ql.BondPrice.Clean)
    return ql.BondFunctions.bondYield(qb, price, dc, ql.Compounded, freq, qdate(settle), 1e-14, 1000, 0.05)


def risk(qb: ql.Bond, bond: FixedRateBond, y: float, settle: Date, convention: YieldConvention = YieldConvention.BOND) -> tuple[float, float, float]:
    dc, freq = yield_terms(bond, convention)
    rate = ql.InterestRate(y, dc, ql.Compounded, freq)
    s = qdate(settle)
    return (
        ql.BondFunctions.duration(qb, rate, ql.Duration.Macaulay, s),
        ql.BondFunctions.duration(qb, rate, ql.Duration.Modified, s),
        ql.BondFunctions.convexity(qb, rate, s),
    )


def cash_flows(qb: ql.Bond) -> list[tuple[Date, float]]:
    import datetime as dt

    return [(dt.date(cf.date().year(), cf.date().month(), cf.date().dayOfMonth()), cf.amount()) for cf in qb.cashflows()]
