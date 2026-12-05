"""Cash-flow construction: term sheet -> coupon leg -> settlement-date profile.

Two stages with different lifetimes (the core performance idea of the engine):

1. :func:`build_leg` (static, cached per term sheet): schedule, accrual periods,
   ICMA reference periods, payment dates, ex-coupon dates and coupon amounts.
   Term sheets never change intraday, so this runs once per bond.
2. :func:`compile_profile` (per settlement date, cached): the future cash flows
   as seen from a settlement date, their discount times and accrued interest.
   This is what the vectorised kernel consumes; market data (yields/prices)
   is applied to it thousands of times without touching Python date logic.

Conventions mirror QuantLib ``FixedRateBond`` / ``CashFlows::npv`` so the
engine is verifiable against an independent industry implementation:

* a cash flow paying *on* the settlement date belongs to the seller;
* inside the ex-coupon window the next coupon is excluded from the price and
  accrued interest is negative (buyer compensates seller);
* discount time is accumulated period by period with the yield day count and
  each coupon's reference period (ICMA "street" convention for ACT/ACT-ICMA
  and 30/360, exact XIRR timing for the ``XIRR`` convention).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from .bond import FixedRateBond
from .dates import Date, add_months
from .daycount import DayCount, year_fraction
from .schedule import Schedule, generate_schedule


class YieldConvention(str, Enum):
    """How a quoted yield maps to discount factors.

    BOND  compounded at the coupon frequency (annual for zero-coupon bonds),
          times measured with the bond's own day count (ICMA street convention).
    XIRR  annual compounding on exact ACT/365F times between settlement and each
          payment date - the XIRR yield used by retail bond platforms.
    """

    BOND = "BOND"
    XIRR = "XIRR"


def parse_yield_convention(value: object) -> YieldConvention:
    if isinstance(value, YieldConvention):
        return value
    try:
        return YieldConvention(str(value).strip().upper())
    except ValueError:
        raise ValueError(f"unknown yield convention {value!r}; expected BOND or XIRR") from None


@dataclass(frozen=True, slots=True)
class Coupon:
    accrual_start: Date
    accrual_end: Date
    ref_start: Date
    ref_end: Date
    payment_date: Date
    ex_coupon_date: Date | None
    rate: float
    amount: float  # per 100 face


@dataclass(frozen=True, slots=True)
class CashFlowLeg:
    bond: FixedRateBond
    schedule: Schedule
    coupons: tuple[Coupon, ...]
    redemption_date: Date
    redemption_amount: float  # per 100 face


@dataclass(frozen=True, slots=True)
class CashFlowProfile:
    """Future cash flows of one bond as seen from one settlement date."""

    bond_id: str
    settlement: Date
    pay_dates: tuple[Date, ...]
    amounts: tuple[float, ...]  # per 100 face; 0.0 for an ex-coupon flow
    times: tuple[float, ...]  # cumulative yield time (years) from settlement
    curve_times: tuple[float, ...]  # ACT/365F years from settlement (curve discounting)
    accrued: float  # per 100 face (negative inside the ex-coupon window)
    frequency: int  # yield compounding periods per year
    next_payment_date: Date
    maturity_payment_date: Date


# ~6.7 KB per cached leg: 131k legs ~ 0.9 GB worst case (see SUBMISSION scalability).
@lru_cache(maxsize=131072)
def build_leg(bond: FixedRateBond) -> CashFlowLeg:
    cal = bond.calendar_obj
    schedule = generate_schedule(
        effective=bond.issue_date,
        termination=bond.maturity_date,
        tenor_months=bond.tenor_months,
        calendar=cal,
        convention=bond.accrual_convention,
        termination_convention=bond.maturity_convention,
        end_of_month=bond.end_of_month,
        first_date=bond.first_coupon_date,
    )
    coupons: list[Coupon] = []
    if bond.frequency:
        tenor = bond.tenor_months
        n = schedule.periods
        for i in range(n):
            start, end = schedule.dates[i], schedule.dates[i + 1]
            if i == 0:
                if schedule.is_regular[0]:
                    ref_start, ref_end = start, end
                else:  # short/long first stub: notional regular period ending at `end`
                    ref_start = cal.adjust(add_months(end, -tenor), bond.accrual_convention)
                    ref_end = end
            elif i == n - 1 and not schedule.is_regular[i]:
                ref_start = start
                ref_end = cal.adjust(add_months(start, tenor), bond.accrual_convention)
            else:
                ref_start, ref_end = start, end
            payment = cal.adjust(end, bond.payment_convention)
            ex_date = payment - dt.timedelta(days=bond.ex_coupon_days) if bond.ex_coupon_days else None
            yf = year_fraction(bond.day_count, start, end, ref_start, ref_end)
            coupons.append(
                Coupon(start, end, ref_start, ref_end, payment, ex_date, bond.coupon_rate, 100.0 * bond.coupon_rate * yf)
            )
    redemption_date = cal.adjust(schedule.dates[-1], bond.payment_convention)
    return CashFlowLeg(bond, schedule, tuple(coupons), redemption_date, bond.redemption)


def settlement_date(bond: FixedRateBond, trade_date: Date) -> Date:
    return bond.calendar_obj.advance_business_days(trade_date, bond.settlement_days)


def _yield_terms(bond: FixedRateBond, convention: YieldConvention) -> tuple[DayCount, int]:
    if convention is YieldConvention.XIRR:
        return DayCount.ACT_365F, 1
    return bond.day_count, (bond.frequency or 1)


def accrued_interest(leg: CashFlowLeg, settlement: Date) -> float:
    """Accrued interest per 100 face (QuantLib ``CashFlows::accruedAmount``)."""
    bond = leg.bond
    next_pay = next((c.payment_date for c in leg.coupons if c.payment_date > settlement), None)
    if next_pay is None:
        return 0.0
    total = 0.0
    for c in leg.coupons:
        if c.payment_date != next_pay:
            continue
        if settlement <= c.accrual_start or settlement > c.payment_date:
            continue
        if c.ex_coupon_date is not None and settlement >= c.ex_coupon_date:
            end = max(settlement, c.accrual_end)
            total -= 100.0 * c.rate * year_fraction(bond.day_count, settlement, end, c.ref_start, c.ref_end)
        else:
            end = min(settlement, c.accrual_end)
            total += 100.0 * c.rate * year_fraction(bond.day_count, c.accrual_start, end, c.ref_start, c.ref_end)
    return total


@lru_cache(maxsize=262144)
def compile_profile(
    bond: FixedRateBond, settlement: Date, convention: YieldConvention = YieldConvention.BOND
) -> CashFlowProfile:
    leg = build_leg(bond)
    if settlement < bond.issue_date:
        raise ValueError(f"{bond.bond_id}: settlement {settlement} is before issue date {bond.issue_date}")
    if settlement >= leg.redemption_date:
        raise ValueError(f"{bond.bond_id}: settlement {settlement} is on/after final payment {leg.redemption_date}")

    yield_dc, freq = _yield_terms(bond, convention)
    pay_dates: list[Date] = []
    amounts: list[float] = []
    times: list[float] = []
    curve_times: list[float] = []
    last = settlement
    t = 0.0

    def step_time(pay: Date, coupon: Coupon | None) -> float:
        if coupon is not None:
            rs, re = coupon.ref_start, coupon.ref_end
            if last != coupon.accrual_start:
                return year_fraction(yield_dc, coupon.accrual_start, pay, rs, re) - year_fraction(
                    yield_dc, coupon.accrual_start, last, rs, re
                )
            return year_fraction(yield_dc, last, pay, rs, re)
        rs = add_months(pay, -12) if last == settlement else last
        return year_fraction(yield_dc, last, pay, rs, pay)

    for c in leg.coupons:
        if c.payment_date <= settlement:
            continue
        ex = c.ex_coupon_date is not None and settlement >= c.ex_coupon_date
        t += step_time(c.payment_date, c)
        pay_dates.append(c.payment_date)
        amounts.append(0.0 if ex else c.amount)
        times.append(t)
        curve_times.append((c.payment_date - settlement).days / 365.0)
        last = c.payment_date

    t += step_time(leg.redemption_date, None)
    pay_dates.append(leg.redemption_date)
    amounts.append(leg.redemption_amount)
    times.append(t)
    curve_times.append((leg.redemption_date - settlement).days / 365.0)

    return CashFlowProfile(
        bond_id=bond.bond_id,
        settlement=settlement,
        pay_dates=tuple(pay_dates),
        amounts=tuple(amounts),
        times=tuple(times),
        curve_times=tuple(curve_times),
        accrued=accrued_interest(leg, settlement),
        frequency=freq,
        next_payment_date=pay_dates[0],
        maturity_payment_date=leg.redemption_date,
    )


__all__ = [
    "CashFlowLeg",
    "CashFlowProfile",
    "Coupon",
    "YieldConvention",
    "accrued_interest",
    "build_leg",
    "compile_profile",
    "parse_yield_convention",
    "settlement_date",
]
