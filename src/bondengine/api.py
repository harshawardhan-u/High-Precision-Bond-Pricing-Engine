"""HTTP API (FastAPI) and the single-page bond calculator UI.

Endpoints
---------
GET  /                  bond calculator web UI
GET  /health            liveness + version
POST /v1/price          one bond: analytics, cash-flow schedule, price-yield curve
POST /v1/price/batch    many term sheets + quotes through the vectorised engine
POST /v1/elasticity     demand elasticity from (price, quantity) observations

Concurrency: request handlers are stateless; the only shared state is the
memoised leg/profile caches (``functools.lru_cache``, thread-safe) holding
immutable objects, so concurrent requests can never observe partial updates.
"""

from __future__ import annotations

import datetime as dt
import math
from importlib import resources
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .bond import FixedRateBond
from .cashflows import build_leg, compile_profile, parse_yield_convention
from .elasticity import estimate_price_elasticity
from .engine import PricingEngine, Quote, parse_quote_type, price_single
from .kernel import BondBatch, dirty_price
from .precision import settlement_amount

app = FastAPI(
    title="High-Precision Bond Pricing Engine",
    version=__version__,
    description="Deterministic, vectorised fixed-income pricing with QuantLib-verified conventions.",
)

QuoteKind = Literal["YIELD_PCT", "CLEAN_PRICE", "DIRTY_PRICE"]
YieldBasis = Literal["BOND", "XIRR"]


class TermSheetIn(BaseModel):
    bond_id: str = "BOND"
    issue_date: dt.date
    maturity_date: dt.date
    coupon_rate_pct: float = Field(ge=0, le=100)
    frequency: int = 2
    day_count: str = "30/360"
    face_value: float = 100.0
    redemption_pct: float = 100.0
    calendar: str = "WEEKENDS"
    accrual_convention: str = "U"
    payment_convention: str = "F"
    maturity_convention: str = "U"
    end_of_month: bool = False
    first_coupon_date: dt.date | None = None
    ex_coupon_days: int = 0
    settlement_days: int = 1

    def to_bond(self) -> FixedRateBond:
        try:
            return FixedRateBond.from_mapping(self.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"invalid term sheet: {exc}") from None


class PriceRequest(BaseModel):
    term_sheet: TermSheetIn
    settlement_date: dt.date
    quote_type: QuoteKind = "YIELD_PCT"
    value: float
    yield_convention: YieldBasis = "BOND"
    quantity: int = Field(default=1, ge=0)


class QuoteIn(BaseModel):
    bond_id: str
    quote_type: QuoteKind
    value: float
    settlement_date: dt.date | None = None
    trade_date: dt.date | None = None


class BatchRequest(BaseModel):
    term_sheets: list[TermSheetIn]
    quotes: list[QuoteIn]
    yield_convention: YieldBasis = "BOND"


class ElasticityRequest(BaseModel):
    prices: list[float]
    quantities: list[float]
    modified_duration: float | None = None


def _json_safe(record: dict) -> dict:
    """NaN/inf are not valid JSON; missing analytics are reported as null."""
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in record.items()}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return resources.files("bondengine").joinpath("static/index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/v1/price")
def price(req: PriceRequest) -> dict:
    bond = req.term_sheet.to_bond()
    convention = parse_yield_convention(req.yield_convention)
    result = price_single(bond, req.settlement_date, req.quote_type, req.value, convention)
    if result.status != "OK":
        raise HTTPException(status_code=422, detail={"error_code": result.error_code, "error": result.error})

    leg = build_leg(bond)
    cashflows = [
        {
            "accrual_start": c.accrual_start.isoformat(),
            "accrual_end": c.accrual_end.isoformat(),
            "payment_date": c.payment_date.isoformat(),
            "ex_coupon_date": c.ex_coupon_date.isoformat() if c.ex_coupon_date else None,
            "amount_per_100": c.amount,
            "status": "paid" if c.payment_date <= req.settlement_date else "future",
        }
        for c in leg.coupons
    ]
    cashflows.append({
        "accrual_start": None, "accrual_end": None, "payment_date": leg.redemption_date.isoformat(),
        "ex_coupon_date": None, "amount_per_100": leg.redemption_amount, "status": "redemption",
    })

    # Price-yield curve +/-300bp around the solved yield, one vectorised call.
    profile = compile_profile(bond, req.settlement_date, convention)
    grid = result.ytm_pct / 100.0 + np.linspace(-0.03, 0.03, 49)
    grid = grid[grid > -0.99 * profile.frequency]
    curve_batch = BondBatch.from_profiles([profile] * grid.size)
    curve_clean = dirty_price(curve_batch, grid) - profile.accrued

    return {
        "result": _json_safe(result.to_dict()),
        "settlement_amount": str(settlement_amount(result.dirty_price, bond.face_value, req.quantity)),
        "cashflows": cashflows,
        "price_yield_curve": [{"ytm_pct": float(g * 100), "clean_price": float(p)} for g, p in zip(grid, curve_clean)],
    }


@app.post("/v1/price/batch")
def price_batch(req: BatchRequest) -> dict:
    bonds, invalid = {}, {}
    for ts in req.term_sheets:
        try:
            b = FixedRateBond.from_mapping(ts.model_dump())
            bonds[b.bond_id] = b
        except ValueError as exc:
            invalid[ts.bond_id] = str(exc)
    engine = PricingEngine(bonds, convention=parse_yield_convention(req.yield_convention), invalid_bonds=invalid)
    quotes = [Quote(q.bond_id, parse_quote_type(q.quote_type), q.value, q.settlement_date, q.trade_date) for q in req.quotes]
    results = engine.price(quotes)
    t = engine.last_timings
    return {
        "results": [_json_safe(r.to_dict()) for r in results],
        "timings_ms": {"compile": t.compile_s * 1e3, "solve": t.solve_s * 1e3, "analytics": t.analytics_s * 1e3},
    }


@app.post("/v1/elasticity")
def elasticity(req: ElasticityRequest) -> dict:
    try:
        est = estimate_price_elasticity(req.prices, req.quantities)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    out = {
        "n_obs": est.n_obs, "price_elasticity": est.elasticity, "std_error": est.std_error,
        "ci95": [est.ci95_low, est.ci95_high], "r_squared": est.r_squared,
    }
    if req.modified_duration is not None:
        out["demand_change_pct_per_bp"] = est.yield_semi_elasticity_per_bp(req.modified_duration)
    return out
