"""High-precision, deterministic, vectorised bond pricing engine."""

from .bond import FixedRateBond
from .calendar import BusinessDayConvention, Calendar, get_calendar
from .cashflows import YieldConvention, build_leg, compile_profile
from .curve import ZeroCurve
from .daycount import DayCount, year_fraction
from .engine import PricingEngine, PricingResult, Quote, QuoteType, price_single
from .kernel import BondBatch, analytics, dirty_price, solve_yield

__version__ = "1.0.0"

__all__ = [
    "BondBatch",
    "BusinessDayConvention",
    "Calendar",
    "DayCount",
    "FixedRateBond",
    "PricingEngine",
    "PricingResult",
    "Quote",
    "QuoteType",
    "YieldConvention",
    "ZeroCurve",
    "analytics",
    "build_leg",
    "compile_profile",
    "dirty_price",
    "get_calendar",
    "price_single",
    "solve_yield",
    "year_fraction",
]
