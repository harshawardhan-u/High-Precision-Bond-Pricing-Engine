"""Term-sheet model for fixed-rate and zero-coupon bullet bonds.

A :class:`FixedRateBond` is immutable and validated on construction: an
instance that exists is internally consistent. Every convention is data, so a
new market (or an Indian G-Sec vs. a corporate NCD) needs a different term
sheet, not different code.

Units: ``coupon_rate`` is a decimal (7.25% -> 0.0725); ``redemption`` is a
percentage of face (100 = at par); all prices are per 100 of face value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

from .calendar import BusinessDayConvention, Calendar, get_calendar, parse_bdc
from .dates import Date, parse_date, parse_optional_date
from .daycount import DayCount, parse_day_count

VALID_FREQUENCIES = (0, 1, 2, 4, 12)  # 0 = zero-coupon


@dataclass(frozen=True, slots=True)
class FixedRateBond:
    bond_id: str
    issue_date: Date
    maturity_date: Date
    coupon_rate: float
    frequency: int
    day_count: DayCount
    face_value: float = 100.0
    redemption: float = 100.0
    calendar: str = "WEEKENDS"
    accrual_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    maturity_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    end_of_month: bool = False
    first_coupon_date: Date | None = None
    ex_coupon_days: int = 0
    settlement_days: int = 1

    def __post_init__(self) -> None:
        if not self.bond_id or not str(self.bond_id).strip():
            raise ValueError("bond_id must be non-empty")
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity {self.maturity_date} must be after issue {self.issue_date}")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"{self.bond_id}: frequency must be one of {VALID_FREQUENCIES}, got {self.frequency}")
        if not math.isfinite(self.coupon_rate) or not 0.0 <= self.coupon_rate <= 1.0:
            raise ValueError(f"{self.bond_id}: coupon rate must be in [0, 100%], got {self.coupon_rate!r}")
        if self.frequency == 0 and self.coupon_rate != 0.0:
            raise ValueError(f"{self.bond_id}: a zero-coupon bond (frequency 0) must have coupon rate 0")
        if not math.isfinite(self.face_value) or self.face_value <= 0:
            raise ValueError(f"{self.bond_id}: face value must be positive")
        if not math.isfinite(self.redemption) or self.redemption <= 0:
            raise ValueError(f"{self.bond_id}: redemption must be positive (% of face)")
        if not 0 <= self.ex_coupon_days <= 60:
            raise ValueError(f"{self.bond_id}: ex_coupon_days must be in [0, 60]")
        if not 0 <= self.settlement_days <= 10:
            raise ValueError(f"{self.bond_id}: settlement_days must be in [0, 10]")
        if self.first_coupon_date is not None:
            if self.frequency == 0:
                raise ValueError(f"{self.bond_id}: zero-coupon bond cannot have a first coupon date")
            if not self.issue_date < self.first_coupon_date < self.maturity_date:
                raise ValueError(f"{self.bond_id}: first coupon date must be strictly between issue and maturity")
        get_calendar(self.calendar)  # raises on unknown calendar

    @property
    def tenor_months(self) -> int:
        return 12 // self.frequency if self.frequency else 0

    @property
    def calendar_obj(self) -> Calendar:
        return get_calendar(self.calendar)

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "FixedRateBond":
        """Build from a CSV/JSON row. Units are encoded in column names (``*_pct``)."""

        def get(key: str, default: Any = None) -> Any:
            value = row.get(key, default)
            if isinstance(value, str) and not value.strip():
                return default
            return value

        def num(key: str, default: float | None = None) -> float:
            value = get(key, default)
            if value is None:
                raise ValueError(f"missing required field {key!r}")
            try:
                return float(value)
            except (TypeError, ValueError):
                raise ValueError(f"field {key!r} must be numeric, got {value!r}") from None

        def integer(key: str, default: int | None = None) -> int:
            value = num(key, default)
            if not value.is_integer():
                raise ValueError(f"field {key!r} must be an integer, got {value!r}")
            return int(value)

        def boolean(key: str, default: bool = False) -> bool:
            value = get(key, default)
            if isinstance(value, bool):
                return value
            text = str(value).strip().lower()
            if text in {"1", "true", "yes", "y", "t"}:
                return True
            if text in {"0", "false", "no", "n", "f"}:
                return False
            raise ValueError(f"field {key!r} must be boolean, got {value!r}")

        if get("bond_id") is None:
            raise ValueError("missing required field 'bond_id'")
        for required in ("issue_date", "maturity_date", "frequency", "day_count"):
            if get(required) is None:
                raise ValueError(f"missing required field {required!r}")
        if get("coupon_rate_pct") is None and get("coupon_rate") is None:
            raise ValueError("missing required field 'coupon_rate_pct'")
        coupon = num("coupon_rate_pct") / 100.0 if get("coupon_rate_pct") is not None else num("coupon_rate")
        return cls(
            bond_id=str(get("bond_id")).strip(),
            issue_date=parse_date(get("issue_date")),
            maturity_date=parse_date(get("maturity_date")),
            coupon_rate=coupon,
            frequency=integer("frequency"),
            day_count=parse_day_count(get("day_count")),
            face_value=num("face_value", 100.0),
            redemption=num("redemption_pct", 100.0),
            calendar=str(get("calendar", "WEEKENDS")).strip().upper(),
            accrual_convention=parse_bdc(get("accrual_convention", "U")),
            payment_convention=parse_bdc(get("payment_convention", "F")),
            maturity_convention=parse_bdc(get("maturity_convention", "U")),
            end_of_month=boolean("end_of_month", False),
            first_coupon_date=parse_optional_date(get("first_coupon_date")),
            ex_coupon_days=integer("ex_coupon_days", 0),
            settlement_days=integer("settlement_days", 1),
        )

    def to_mapping(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "coupon_rate":
                out["coupon_rate_pct"] = round(value * 100.0, 12)
                continue
            if f.name == "redemption":
                out["redemption_pct"] = value
                continue
            if hasattr(value, "isoformat"):
                value = value.isoformat()
            elif hasattr(value, "value"):
                value = value.value
            out[f.name] = value
        return out
