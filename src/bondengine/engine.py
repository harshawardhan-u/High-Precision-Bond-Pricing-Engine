"""High-level pricing engine: quotes in, one result per quote out.

Pipeline for a batch of market quotes::

    validate + compile (per quote, isolated)   ->  BondBatch (K x N arrays)
    price quotes -> solve yields (vectorised)  ->  analytics (vectorised)
    curve fair value + Z-spread (vectorised)   ->  results in input order

Invariants
----------
* exactly one :class:`PricingResult` per input quote, in input order;
* a bad quote (unknown bond, matured, NaN, unattainable price, ...) yields an
  ``ERROR`` row with a reason and never affects any other row;
* ``OK`` rows satisfy ``dirty == clean + accrued`` and reprice their own yield.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

from .bond import FixedRateBond
from .cashflows import CashFlowProfile, YieldConvention, compile_profile, parse_yield_convention, settlement_date
from .curve import ZeroCurve, curve_dirty_price, solve_z_spread
from .dates import Date
from .kernel import YIELD_CAP, YIELD_FLOOR_FRACTION, BondBatch, analytics, solve_yield


class QuoteError(ValueError):
    """A quote that cannot be priced; ``code`` is a stable machine-readable reason."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class QuoteType(str, Enum):
    YIELD_PCT = "YIELD_PCT"
    CLEAN_PRICE = "CLEAN_PRICE"
    DIRTY_PRICE = "DIRTY_PRICE"


def parse_quote_type(value: object) -> QuoteType:
    if isinstance(value, QuoteType):
        return value
    key = str(value).strip().upper()
    aliases = {"YIELD": QuoteType.YIELD_PCT, "YTM": QuoteType.YIELD_PCT, "CLEAN": QuoteType.CLEAN_PRICE, "DIRTY": QuoteType.DIRTY_PRICE}
    if key in aliases:
        return aliases[key]
    try:
        return QuoteType(key)
    except ValueError:
        raise ValueError(f"unknown quote type {value!r}; expected YIELD_PCT, CLEAN_PRICE or DIRTY_PRICE") from None


@dataclass(frozen=True)
class Quote:
    bond_id: str
    quote_type: QuoteType | None
    value: float
    settlement_date: Date | None = None
    trade_date: Date | None = None
    error: str | None = None  # parse error captured upstream (row is still reported)


@dataclass
class PricingResult:
    row: int
    bond_id: str
    status: str = "ERROR"
    error_code: str = ""
    error: str = ""
    settlement_date: str = ""
    quote_type: str = ""
    input_value: float = math.nan
    clean_price: float = math.nan
    dirty_price: float = math.nan
    accrued_interest: float = math.nan
    ytm_pct: float = math.nan
    macaulay_duration: float = math.nan
    modified_duration: float = math.nan
    convexity: float = math.nan
    dv01: float = math.nan
    price_yield_elasticity: float = math.nan
    curve_clean_price: float = math.nan
    z_spread_bp: float = math.nan
    next_payment_date: str = ""
    maturity_payment_date: str = ""
    solver_iterations: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EngineTimings:
    compile_s: float = 0.0
    solve_s: float = 0.0
    analytics_s: float = 0.0
    curve_s: float = 0.0
    quotes: int = 0
    priced: int = 0

    @property
    def total_s(self) -> float:
        return self.compile_s + self.solve_s + self.analytics_s + self.curve_s


@dataclass
class PricingEngine:
    bonds: Mapping[str, FixedRateBond]
    curve: ZeroCurve | None = None
    convention: YieldConvention = YieldConvention.BOND
    invalid_bonds: Mapping[str, str] = field(default_factory=dict)
    last_timings: EngineTimings = field(default_factory=EngineTimings)

    def __post_init__(self) -> None:
        self.convention = parse_yield_convention(self.convention)

    # -- per-quote validation & compilation (error isolation boundary) -------
    def _prepare(self, quote: Quote) -> tuple[FixedRateBond, CashFlowProfile]:
        if quote.error:
            raise QuoteError("BAD_INPUT_ROW", quote.error)
        if quote.bond_id in self.invalid_bonds:
            raise QuoteError("INVALID_TERM_SHEET", f"invalid term sheet: {self.invalid_bonds[quote.bond_id]}")
        bond = self.bonds.get(quote.bond_id)
        if bond is None:
            raise QuoteError("UNKNOWN_BOND", f"unknown bond_id {quote.bond_id!r}")
        if quote.quote_type is None:
            raise QuoteError("BAD_INPUT_ROW", "missing quote type")
        if not math.isfinite(quote.value):
            raise QuoteError("NON_FINITE_VALUE", f"quote value must be finite, got {quote.value!r}")
        if quote.settlement_date is not None:
            settle = quote.settlement_date
        elif quote.trade_date is not None:
            settle = settlement_date(bond, quote.trade_date)
        else:
            raise QuoteError("BAD_INPUT_ROW", "quote needs a settlement_date or a trade_date")
        try:
            profile = compile_profile(bond, settle, self.convention)
        except ValueError as exc:
            raise QuoteError("SETTLEMENT_OUT_OF_RANGE", str(exc)) from None
        if quote.quote_type is QuoteType.YIELD_PCT:
            y = quote.value / 100.0
            if not (YIELD_FLOOR_FRACTION * profile.frequency < y < YIELD_CAP):
                raise QuoteError("YIELD_OUT_OF_RANGE", f"yield {quote.value}% outside supported range")
        elif quote.value <= 0:
            raise QuoteError("NON_POSITIVE_PRICE", f"price must be positive, got {quote.value}")
        return bond, profile

    def price(self, quotes: Sequence[Quote]) -> list[PricingResult]:
        timings = EngineTimings(quotes=len(quotes))
        results = [
            PricingResult(row=i, bond_id=q.bond_id, quote_type=q.quote_type.value if q.quote_type else "", input_value=q.value)
            for i, q in enumerate(quotes)
        ]

        t0 = time.perf_counter()
        idx: list[int] = []
        profiles: list[CashFlowProfile] = []
        for i, q in enumerate(quotes):
            try:
                _, profile = self._prepare(q)
            except QuoteError as exc:
                results[i].error_code, results[i].error = exc.code, str(exc)
                continue
            idx.append(i)
            profiles.append(profile)
            results[i].settlement_date = profile.settlement.isoformat()
            results[i].next_payment_date = profile.next_payment_date.isoformat()
            results[i].maturity_payment_date = profile.maturity_payment_date.isoformat()
        timings.compile_s = time.perf_counter() - t0
        if not profiles:
            self.last_timings = timings
            return results

        batch = BondBatch.from_profiles(profiles)
        qtypes = [quotes[i].quote_type for i in idx]
        values = np.array([quotes[i].value for i in idx], dtype=float)
        is_yield = np.array([qt is QuoteType.YIELD_PCT for qt in qtypes])
        is_clean = np.array([qt is QuoteType.CLEAN_PRICE for qt in qtypes])

        # Yields: given directly, or solved from prices (vectorised).
        t0 = time.perf_counter()
        y = np.where(is_yield, values / 100.0, np.nan)
        ok = is_yield.copy()
        iters = np.zeros(len(idx), dtype=np.int64)
        price_rows = np.flatnonzero(~is_yield)
        if price_rows.size:
            target = values + np.where(is_clean, batch.accrued, 0.0)
            solved = solve_yield(batch, target, mask=~is_yield)
            y[price_rows] = solved.value[price_rows]
            ok[price_rows] = solved.converged[price_rows]
            iters[price_rows] = solved.iterations[price_rows]
            for r in price_rows[~solved.in_range[price_rows]]:
                results[idx[r]].error_code = "PRICE_NOT_ATTAINABLE"
                results[idx[r]].error = "price not attainable by any yield in the supported range"
            for r in price_rows[solved.in_range[price_rows] & ~solved.converged[price_rows]]:
                results[idx[r]].error_code = "NO_CONVERGENCE"
                results[idx[r]].error = "yield solver did not converge"
        timings.solve_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        a = analytics(batch, np.where(ok, y, 0.0))
        timings.analytics_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        curve_clean = np.full(len(idx), np.nan)
        zspread = np.full(len(idx), np.nan)
        if self.curve is not None:
            curve_clean = curve_dirty_price(batch, self.curve) - batch.accrued
            zs = solve_z_spread(batch, self.curve, np.where(ok, a.dirty, np.nan))
            zspread = np.where(zs.converged, zs.value * 1e4, np.nan)
        timings.curve_s = time.perf_counter() - t0

        for k, i in enumerate(idx):
            res = results[i]
            if not ok[k]:
                continue
            res.status = "OK"
            res.clean_price = float(a.clean[k])
            res.dirty_price = float(a.dirty[k])
            res.accrued_interest = float(a.accrued[k])
            res.ytm_pct = float(values[k]) if is_yield[k] else float(a.ytm[k] * 100.0)
            res.macaulay_duration = float(a.macaulay_duration[k])
            res.modified_duration = float(a.modified_duration[k])
            res.convexity = float(a.convexity[k])
            res.dv01 = float(a.dv01[k])
            res.price_yield_elasticity = float(a.elasticity[k])
            res.curve_clean_price = float(curve_clean[k])
            res.z_spread_bp = float(zspread[k])
            res.solver_iterations = int(iters[k])
        timings.priced = int(ok.sum())
        self.last_timings = timings
        return results


def price_single(
    bond: FixedRateBond,
    settlement: Date,
    quote_type: QuoteType | str,
    value: float,
    convention: YieldConvention | str = YieldConvention.BOND,
    curve: ZeroCurve | None = None,
) -> PricingResult:
    """Convenience scalar API (a batch of one through the same kernel)."""
    engine = PricingEngine({bond.bond_id: bond}, curve=curve, convention=parse_yield_convention(convention))
    quote = Quote(bond.bond_id, parse_quote_type(quote_type), float(value), settlement_date=settlement)
    return engine.price([quote])[0]
