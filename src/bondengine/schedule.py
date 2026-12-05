"""Coupon schedule generation (backward from maturity, market standard for bonds).

Roll dates are generated as ``maturity - k * tenor`` from the *unadjusted*
maturity (never by repeated stepping, which would drift 31st -> 30th -> 28th),
so irregular periods ("stubs") can only appear at the front. Business-day
adjustment is applied afterwards, exactly as ISDA / QuantLib ``Schedule`` with
``DateGeneration::Backward`` does.

Invariants guaranteed by :func:`generate_schedule` (checked at construction):
* dates are strictly increasing;
* the first date is the (adjusted) issue date, the last the (adjusted) maturity;
* ``len(is_regular) == len(dates) - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .calendar import BusinessDayConvention, Calendar
from .dates import Date, add_months, is_month_end, month_end

U = BusinessDayConvention.UNADJUSTED


@dataclass(frozen=True, slots=True)
class Schedule:
    dates: tuple[Date, ...]
    is_regular: tuple[bool, ...]
    tenor_months: int
    calendar: Calendar
    convention: BusinessDayConvention

    def __post_init__(self) -> None:
        if len(self.dates) < 2:
            raise ValueError("schedule needs at least two dates")
        if len(self.is_regular) != len(self.dates) - 1:
            raise ValueError("is_regular must have one flag per period")
        if any(a >= b for a, b in zip(self.dates, self.dates[1:])):
            raise ValueError(f"schedule dates not strictly increasing: {self.dates}")

    @property
    def periods(self) -> int:
        return len(self.dates) - 1


def generate_schedule(
    effective: Date,
    termination: Date,
    tenor_months: int,
    calendar: Calendar,
    convention: BusinessDayConvention,
    termination_convention: BusinessDayConvention,
    end_of_month: bool = False,
    first_date: Date | None = None,
) -> Schedule:
    if termination <= effective:
        raise ValueError(f"maturity {termination} must be after issue {effective}")
    if tenor_months <= 0:
        # Zero-coupon: a single accrual period.
        dates = (calendar.adjust(effective, convention), calendar.adjust(termination, termination_convention))
        if dates[0] >= dates[1]:
            raise ValueError("issue and maturity collapse to the same business day")
        return Schedule(dates, (True,), 0, calendar, convention)
    if first_date is not None and not (effective < first_date < termination):
        raise ValueError(f"first coupon date {first_date} must lie strictly between issue and maturity")

    eom = end_of_month and is_month_end(termination)
    exit_date = first_date if first_date is not None else effective

    # Backward generation on unadjusted dates (dates[0] is the maturity).
    # `is_roll` marks generated roll dates; only those follow the EOM rule - an
    # explicit first-coupon date is contractual and must never be moved.
    dates: list[Date] = [termination]
    regular: list[bool] = []
    is_roll: list[bool] = [False]
    k = 1
    while True:
        temp = add_months(termination, -k * tenor_months)
        if eom:
            temp = month_end(temp)
        if temp < exit_date:
            if first_date is not None and calendar.adjust(dates[-1], convention) != calendar.adjust(first_date, convention):
                dates.append(first_date)
                regular.append(False)
                is_roll.append(False)
            break
        # Skip dates that would duplicate the previous one after adjustment.
        if calendar.adjust(dates[-1], convention) != calendar.adjust(temp, convention):
            dates.append(temp)
            regular.append(True)
            is_roll.append(True)
        k += 1
    if calendar.adjust(dates[-1], convention) != calendar.adjust(effective, convention):
        dates.append(effective)
        regular.append(False)
        is_roll.append(False)
    dates.reverse()
    regular.reverse()
    is_roll.reverse()

    # Business-day adjustment.
    def adjust_inner(d: Date, roll: bool) -> Date:
        if eom and roll:
            return month_end(d) if convention is U else calendar.end_of_month(d)
        return calendar.adjust(d, convention)

    if eom:
        last = month_end(dates[-1]) if termination_convention is U else calendar.end_of_month(dates[-1])
    else:
        last = calendar.adjust(dates[-1], termination_convention)
    adjusted = [
        calendar.adjust(dates[0], convention),
        *(adjust_inner(d, r) for d, r in zip(dates[1:-1], is_roll[1:-1])),
        last,
    ]

    # Safety net (as in QuantLib): drop a next-to-last / second date that
    # adjustment pushed onto or past its neighbour; the merged period is irregular.
    if len(adjusted) > 2 and adjusted[-2] >= adjusted[-1]:
        del adjusted[-2]
        del regular[-1]
        regular[-1] = False
    if len(adjusted) > 2 and adjusted[1] <= adjusted[0]:
        del adjusted[1]
        del regular[0]
        regular[0] = False
    # General pass: an interior boundary that collapsed onto its predecessor is
    # removed and the merged period flagged irregular (never a zero-length period).
    clean_dates, clean_regular, merged = [adjusted[0]], [], False
    for d, reg in zip(adjusted[1:], regular):
        if d <= clean_dates[-1]:
            merged = True
            continue
        clean_dates.append(d)
        clean_regular.append(reg and not merged)
        merged = False

    return Schedule(tuple(clean_dates), tuple(clean_regular), tenor_months, calendar, convention)
