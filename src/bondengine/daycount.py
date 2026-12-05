"""Day-count conventions (accrual fractions).

Every convention is a pure function ``(d1, d2, ref_start, ref_end) -> float``.
Reference-period arguments are only consulted by ACT/ACT (ICMA), which needs the
regular coupon period that contains the interval (ICMA Rule 251).

Semantics are kept operation-for-operation compatible with QuantLib so that the
engine can be verified against it to ~1e-12 (``tests/test_quantlib_parity.py``):

* ``ACT/360``, ``ACT/365F``     actual days / fixed denominator.
* ``ACT/ACT-ISDA``              days in each calendar year / that year's length.
* ``ACT/ACT-ICMA``              (days / days-in-reference-period) * period-length,
                                with recursive handling of long/short stubs.
* ``30/360``                    ISDA 30/360 "Bond Basis" (D1=31->30; D2=31->30 iff D1>=30).
* ``30E/360``                   Eurobond basis (both 31sts -> 30).
"""

from __future__ import annotations

import datetime as dt
import math
from enum import Enum

from .dates import Date, add_months, is_leap


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return self.value


_ALIASES: dict[str, DayCount] = {
    "ACT/360": DayCount.ACT_360,
    "A/360": DayCount.ACT_360,
    "ACTUAL/360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365": DayCount.ACT_365F,
    "ACT/365FIXED": DayCount.ACT_365F,
    "A/365F": DayCount.ACT_365F,
    "ACTUAL/365": DayCount.ACT_365F,
    "ACT/ACT-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACTISDA": DayCount.ACT_ACT_ISDA,
    "ACTUAL/ACTUAL-ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT-ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT-ISMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACTICMA": DayCount.ACT_ACT_ICMA,
    # Bare "ACT/ACT" on a bond term sheet conventionally means ICMA.
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
    "ACTUAL/ACTUAL": DayCount.ACT_ACT_ICMA,
    "30/360": DayCount.THIRTY_360,
    "30/360-BB": DayCount.THIRTY_360,
    "30/360-ISDA": DayCount.THIRTY_360,
    "30/360BONDBASIS": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
    "30/360-E": DayCount.THIRTY_E_360,
    "30E/360-EUROBOND": DayCount.THIRTY_E_360,
}


def parse_day_count(value: object) -> DayCount:
    if isinstance(value, DayCount):
        return value
    key = str(value).strip().upper().replace(" ", "").replace("_", "-").replace("(", "-").replace(")", "")
    try:
        return _ALIASES[key]
    except KeyError:
        valid = ", ".join(d.value for d in DayCount)
        raise ValueError(f"unknown day count {value!r}; expected one of: {valid}") from None


def _thirty_360_bond_basis(d1: Date, d2: Date) -> int:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _thirty_e_360(d1: Date, d2: Date) -> int:
    dd1 = 30 if d1.day == 31 else d1.day
    dd2 = 30 if d2.day == 31 else d2.day
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def day_count(dc: DayCount, d1: Date, d2: Date) -> int:
    """Numerator of the accrual fraction (calendar or 30/360 days)."""
    if dc is DayCount.THIRTY_360:
        return _thirty_360_bond_basis(d1, d2)
    if dc is DayCount.THIRTY_E_360:
        return _thirty_e_360(d1, d2)
    return (d2 - d1).days


def _act_act_isda(d1: Date, d2: Date) -> float:
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    y1, y2 = d1.year, d2.year
    dib1 = 366.0 if is_leap(y1) else 365.0
    dib2 = 366.0 if is_leap(y2) else 365.0
    total = float(y2 - y1 - 1)
    total += (dt.date(y1 + 1, 1, 1) - d1).days / dib1
    total += (d2 - dt.date(y2, 1, 1)).days / dib2
    return total


def _act_act_icma(d1: Date, d2: Date, ref_start: Date | None, ref_end: Date | None) -> float:
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -_act_act_icma(d2, d1, ref_start, ref_end)
    rs = ref_start if ref_start is not None else d1
    re = ref_end if ref_end is not None else d2
    if not (re > rs and re > d1):
        raise ValueError(f"ACT/ACT-ICMA: invalid reference period [{rs}, {re}] for [{d1}, {d2}]")
    # Rough period length in months (std::lround semantics: half away from zero).
    months = int(math.floor(12 * (re - rs).days / 365 + 0.5))
    if months == 0:
        rs, re, months = d1, add_months(d1, 12), 12
    period = months / 12.0

    if d2 <= re:
        if d1 >= rs:
            # rs <= d1 <= d2 <= re: plain fraction of one regular period.
            return period * (d2 - d1).days / (re - rs).days
        # Long first coupon: split at the (notional) previous coupon date.
        previous_ref = add_months(rs, -months)
        if d2 > rs:
            return _act_act_icma(d1, rs, previous_ref, rs) + _act_act_icma(rs, d2, rs, re)
        return _act_act_icma(d1, d2, previous_ref, rs)

    if rs > d1:
        # d1 < rs < re < d2: a long first coupon whose payment date rolls past
        # its accrual end (e.g. onto a Monday). QuantLib rejects this case; we
        # split at `re` and give each piece its own reference period - the
        # same rule ICMA applies to each piece individually.
        return _act_act_icma(d1, re, rs, re) + _act_act_icma(re, d2, re, add_months(re, months))
    # d2 beyond the reference period: rs <= d1 < re < d2, roll regular periods forward.
    total = _act_act_icma(d1, re, rs, re)
    i = 0
    while True:
        new_start = add_months(re, months * i)
        new_end = add_months(re, months * (i + 1))
        if d2 < new_end:
            break
        total += period
        i += 1
    total += _act_act_icma(new_start, d2, new_start, new_end)
    return total


def year_fraction(
    dc: DayCount,
    d1: Date,
    d2: Date,
    ref_start: Date | None = None,
    ref_end: Date | None = None,
) -> float:
    """Accrual year fraction between ``d1`` and ``d2`` (negative if d2 < d1)."""
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.THIRTY_360 or dc is DayCount.THIRTY_E_360:
        return day_count(dc, d1, d2) / 360.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_ICMA:
        return _act_act_icma(d1, d2, ref_start, ref_end)
    raise ValueError(f"unsupported day count {dc!r}")  # pragma: no cover
