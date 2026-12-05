"""Calendar-arithmetic primitives shared by every other module.

All dates are ``datetime.date`` (proleptic Gregorian, no time zone). Month
arithmetic follows the ISDA / QuantLib rule: the day-of-month is clamped to the
length of the target month (31-Jan + 1M = 28/29-Feb), never rolled over.
"""

from __future__ import annotations

import calendar as _calendar
import datetime as dt

Date = dt.date
ONE_DAY = dt.timedelta(days=1)


def is_leap(year: int) -> bool:
    return _calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return _calendar.monthrange(year, month)[1]


def is_month_end(d: Date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def month_end(d: Date) -> Date:
    return d.replace(day=days_in_month(d.year, d.month))


def add_months(d: Date, months: int) -> Date:
    """Shift ``d`` by ``months`` calendar months, clamping the day-of-month."""
    total = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    if not 1 <= year <= 9999:
        raise ValueError(f"date arithmetic out of range: {d} + {months}M")
    return dt.date(year, month, min(d.day, days_in_month(year, month)))


def parse_date(value: object) -> Date:
    """Parse an ISO-8601 ``YYYY-MM-DD`` string (or pass a date through)."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return dt.date.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid date {value!r}: expected YYYY-MM-DD") from exc
    raise ValueError(f"invalid date {value!r}: expected YYYY-MM-DD")


def parse_optional_date(value: object) -> Date | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return parse_date(value)
