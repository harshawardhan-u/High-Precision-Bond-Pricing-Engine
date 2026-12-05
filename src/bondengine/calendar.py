"""Business-day calendars and adjustment conventions.

A calendar is immutable data (weekend days + holiday set), so it is hashable,
thread-safe and can be shared by every compiled bond without locking.

Built-in calendars
------------------
``NULL``      every day is a business day (no adjustment ever happens).
``WEEKENDS``  Saturday/Sunday are holidays.
``IN``        Indian settlement calendar: weekends plus the fixed-date
              holidays observed by Mumbai settlement (Republic Day, Maharashtra
              Day, Independence Day, Gandhi Jayanti, Christmas). Lunar/festival
              holidays change every year, so they are loaded from data
              (``--holidays`` / :func:`register_calendar`), never hardcoded.
"""

from __future__ import annotations

import csv
import datetime as dt
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .dates import ONE_DAY, Date, month_end, parse_date


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "U"
    FOLLOWING = "F"
    MODIFIED_FOLLOWING = "MF"
    PRECEDING = "P"
    MODIFIED_PRECEDING = "MP"


_BDC_ALIASES = {
    "U": BusinessDayConvention.UNADJUSTED,
    "UNADJUSTED": BusinessDayConvention.UNADJUSTED,
    "NONE": BusinessDayConvention.UNADJUSTED,
    "F": BusinessDayConvention.FOLLOWING,
    "FOLLOWING": BusinessDayConvention.FOLLOWING,
    "MF": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MODIFIEDFOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "P": BusinessDayConvention.PRECEDING,
    "PRECEDING": BusinessDayConvention.PRECEDING,
    "MP": BusinessDayConvention.MODIFIED_PRECEDING,
    "MODIFIEDPRECEDING": BusinessDayConvention.MODIFIED_PRECEDING,
}


def parse_bdc(value: object) -> BusinessDayConvention:
    if isinstance(value, BusinessDayConvention):
        return value
    key = str(value).strip().upper().replace(" ", "").replace("_", "").replace("-", "")
    try:
        return _BDC_ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown business-day convention {value!r}; expected U, F, MF, P or MP") from None


@dataclass(frozen=True)
class Calendar:
    name: str
    weekend: frozenset[int] = frozenset({5, 6})  # date.weekday(): Mon=0 .. Sun=6
    holidays: frozenset[Date] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if len(self.weekend) >= 7 or not self.weekend <= set(range(7)):
            raise ValueError(f"calendar {self.name!r}: weekend must be a strict subset of 0..6")

    def is_business_day(self, d: Date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: Date, step: dt.timedelta) -> Date:
        # Bounded: a calendar with >= 1 business weekday reaches one within
        # 7 + len(holidays) steps; the guard turns a corrupt calendar into an
        # error instead of an infinite loop.
        for _ in range(7 + len(self.holidays) + 1):
            if self.is_business_day(d):
                return d
            d = d + step
        raise ValueError(f"calendar {self.name!r}: no business day reachable from {d}")

    def adjust(self, d: Date, convention: BusinessDayConvention) -> Date:
        if convention is BusinessDayConvention.UNADJUSTED:
            return d
        if convention is BusinessDayConvention.FOLLOWING:
            return self._roll(d, ONE_DAY)
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -ONE_DAY)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
            adj = self._roll(d, ONE_DAY)
            return adj if adj.month == d.month else self._roll(d, -ONE_DAY)
        if convention is BusinessDayConvention.MODIFIED_PRECEDING:
            adj = self._roll(d, -ONE_DAY)
            return adj if adj.month == d.month else self._roll(d, ONE_DAY)
        raise ValueError(f"unsupported convention {convention!r}")  # pragma: no cover

    def advance_business_days(self, d: Date, n: int) -> Date:
        """Move ``n`` business days (T+n settlement). ``n == 0`` rolls forward."""
        if n == 0:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        step = ONE_DAY if n > 0 else -ONE_DAY
        remaining = abs(n)
        while remaining:
            d = self._roll(d + step, step)
            remaining -= 1
        return d

    def is_end_of_month(self, d: Date) -> bool:
        """True if ``d`` is on/after the last business day of its month."""
        return self.adjust(d + ONE_DAY, BusinessDayConvention.FOLLOWING).month != d.month

    def end_of_month(self, d: Date) -> Date:
        return self.adjust(month_end(d), BusinessDayConvention.PRECEDING)


def _fixed_indian_holidays(first_year: int = 1990, last_year: int = 2100) -> frozenset[Date]:
    fixed = ((1, 26), (5, 1), (8, 15), (10, 2), (12, 25))
    return frozenset(dt.date(y, m, d) for y in range(first_year, last_year + 1) for (m, d) in fixed)


NULL_CALENDAR = Calendar("NULL", weekend=frozenset(), holidays=frozenset())
WEEKENDS_ONLY = Calendar("WEEKENDS")
INDIA = Calendar("IN", holidays=_fixed_indian_holidays())

_REGISTRY: dict[str, Calendar] = {c.name: c for c in (NULL_CALENDAR, WEEKENDS_ONLY, INDIA)}


def get_calendar(name: str) -> Calendar:
    key = str(name).strip().upper() or "WEEKENDS"
    try:
        return _REGISTRY[key]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}; known: {', '.join(sorted(_REGISTRY))}") from None


def register_calendar(calendar: Calendar) -> None:
    """Register (or replace) a calendar, e.g. one loaded from a holiday file."""
    _REGISTRY[calendar.name.upper()] = calendar


def load_holiday_file(path: str | Path, base: str = "IN") -> Calendar:
    """Extend ``base`` with dates from a CSV having a ``date`` column (YYYY-MM-DD)."""
    base_cal = get_calendar(base)
    extra: set[Date] = set()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            extra.add(parse_date(row["date"]))
    return Calendar(base_cal.name, base_cal.weekend, base_cal.holidays | frozenset(extra))
