"""Deterministic synthetic market generator (seeded) for evaluation and stress tests.

Produces a realistic, convention-diverse universe (all day counts, frequencies,
calendars, stubs, EOM, ex-coupon windows, zero-coupon bonds), a Nelson-Siegel
zero curve, market quotes (yields and prices) and trade prints with a known
demand elasticity. A small fraction of rows is deliberately corrupted so the
error-isolation path is exercised on every run.

Bond identifiers are synthetic (``SYN...``) and do not refer to real securities.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np

from .bond import FixedRateBond
from .calendar import BusinessDayConvention, get_calendar
from .dates import add_months, is_month_end
from .daycount import DayCount
from .engine import price_single
from .io import write_rows

TERM_SHEET_COLUMNS = [
    "bond_id", "issue_date", "maturity_date", "coupon_rate_pct", "frequency", "day_count", "face_value",
    "redemption_pct", "calendar", "accrual_convention", "payment_convention", "maturity_convention",
    "end_of_month", "first_coupon_date", "ex_coupon_days", "settlement_days",
]
QUOTE_COLUMNS = ["bond_id", "trade_date", "settlement_date", "quote_type", "value"]
CURVE_COLUMNS = ["tenor", "zero_rate_pct"]
TRADE_COLUMNS = ["bond_id", "clean_price", "quantity"]
CURVE_TENORS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]
DEFAULT_AS_OF = dt.date(2026, 12, 7)


def nelson_siegel(t: np.ndarray, b0: float, b1: float, b2: float, tau: float) -> np.ndarray:
    x = t / tau
    load = (1 - np.exp(-x)) / x
    return b0 + b1 * load + b2 * (load - np.exp(-x))


def generate_curve(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed + 1)
    years = np.array([3 / 12, 6 / 12, 1, 2, 3, 5, 7, 10, 15, 20, 30], dtype=float)
    rates = nelson_siegel(years, 7.1 + rng.normal(0, 0.2), -0.8 + rng.normal(0, 0.2), 0.6 + rng.normal(0, 0.3), 2.5)
    return [{"tenor": tn, "zero_rate_pct": round(float(r), 4)} for tn, r in zip(CURVE_TENORS, rates)]


def _random_bond(rng: np.random.Generator, i: int, seed: int, as_of: dt.date) -> dict:
    freq = int(rng.choice([1, 2, 2, 2, 4, 12, 0], p=[0.2, 0.15, 0.15, 0.15, 0.15, 0.1, 0.1]))
    day_count = rng.choice([d.value for d in DayCount])
    tenor_years = int(rng.choice([1, 2, 3, 5, 7, 10, 15, 20, 30]))
    issue = as_of - dt.timedelta(days=int(rng.integers(0, 365 * 8)))
    maturity = add_months(issue, 12 * tenor_years)
    if rng.random() < 0.25:  # off-cycle maturity -> irregular first period
        maturity += dt.timedelta(days=int(rng.integers(1, 120)))
    while maturity <= as_of + dt.timedelta(days=10):
        maturity = add_months(maturity, 12)
    eom = bool(is_month_end(maturity) and rng.random() < 0.6)
    first_coupon = ""
    if freq and rng.random() < 0.05:
        cand = issue + dt.timedelta(days=int(rng.integers(20, 200)))
        if issue < cand < maturity:
            first_coupon = cand.isoformat()
    return {
        "bond_id": f"SYN{seed:03d}{i:06d}",
        "issue_date": issue.isoformat(),
        "maturity_date": maturity.isoformat(),
        "coupon_rate_pct": 0.0 if freq == 0 else round(float(rng.uniform(5.0, 12.5)), 2),
        "frequency": freq,
        "day_count": day_count,
        "face_value": float(rng.choice([1000.0, 100000.0, 1000000.0])),
        "redemption_pct": 100.0,
        "calendar": str(rng.choice(["IN", "IN", "WEEKENDS", "NULL"])),
        "accrual_convention": str(rng.choice(["U", "U", "U", "F", "MF"])),
        "payment_convention": str(rng.choice(["F", "F", "MF", "P"])),
        "maturity_convention": str(rng.choice(["U", "P", "F"])),
        "end_of_month": eom,
        "first_coupon_date": first_coupon,
        "ex_coupon_days": int(rng.choice([0, 0, 0, 7, 15])),
        "settlement_days": int(rng.choice([0, 1, 1, 2])),
    }


def generate_dataset(n: int, seed: int, as_of: dt.date = DEFAULT_AS_OF, corrupt: bool = True) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    curve_rows = generate_curve(seed)
    curve_t = np.array([3 / 12, 6 / 12, 1, 2, 3, 5, 7, 10, 15, 20, 30], dtype=float)
    curve_r = np.array([r["zero_rate_pct"] for r in curve_rows])

    sheets = [_random_bond(rng, i, seed, as_of) for i in range(n)]
    quotes: list[dict] = []
    trades: list[dict] = []
    for row in sheets:
        bond = FixedRateBond.from_mapping(row)
        cal = get_calendar(bond.calendar)
        trade_date = cal.adjust(as_of, BusinessDayConvention.PRECEDING)
        use_trade_date = rng.random() < 0.3
        settle = cal.advance_business_days(trade_date, bond.settlement_days) if use_trade_date else as_of
        years = (bond.maturity_date - as_of).days / 365.0
        ytm = float(np.interp(years, curve_t, curve_r)) + float(rng.uniform(0.3, 4.0))  # credit spread
        qtype = str(rng.choice(["YIELD_PCT", "CLEAN_PRICE", "DIRTY_PRICE"]))
        if qtype == "YIELD_PCT":
            value = round(ytm, 4)
            ref_clean = price_single(bond, settle, "YIELD_PCT", value).clean_price
        else:
            res = price_single(bond, settle, "YIELD_PCT", ytm)
            ref_clean = res.clean_price
            value = round(res.clean_price if qtype == "CLEAN_PRICE" else res.dirty_price, 6)
        quotes.append({
            "bond_id": bond.bond_id,
            "trade_date": trade_date.isoformat() if use_trade_date else "",
            "settlement_date": "" if use_trade_date else settle.isoformat(),
            "quote_type": qtype,
            "value": value,
        })
        if rng.random() < 0.3 and math.isfinite(ref_clean):
            elasticity = float(rng.uniform(-60.0, -15.0))
            base_qty = float(rng.uniform(50, 500))
            for _ in range(40):
                px = ref_clean * (1.0 + rng.normal(0.0, 0.004))
                qty = base_qty * (px / ref_clean) ** elasticity * math.exp(rng.normal(0.0, 0.15))
                trades.append({"bond_id": bond.bond_id, "clean_price": round(px, 6), "quantity": max(1, int(round(qty)))})

    if corrupt and n >= 20:
        bad_sheets = [
            dict(sheets[0], bond_id=f"BAD{seed:03d}A", maturity_date="2001-01-01", issue_date="2005-01-01"),
            dict(sheets[1], bond_id=f"BAD{seed:03d}B", frequency=3),
            dict(sheets[2], bond_id=f"BAD{seed:03d}C", day_count="ACT/999"),
        ]
        sheets.extend(bad_sheets)
        good = sheets[5]["bond_id"]
        quotes.extend([
            {"bond_id": f"BAD{seed:03d}A", "trade_date": "", "settlement_date": as_of.isoformat(), "quote_type": "YIELD_PCT", "value": 7.0},
            {"bond_id": "DOES-NOT-EXIST", "trade_date": "", "settlement_date": as_of.isoformat(), "quote_type": "YIELD_PCT", "value": 7.0},
            {"bond_id": good, "trade_date": "", "settlement_date": as_of.isoformat(), "quote_type": "CLEAN_PRICE", "value": -5.0},
            {"bond_id": good, "trade_date": "", "settlement_date": as_of.isoformat(), "quote_type": "CLEAN_PRICE", "value": "nan"},
            {"bond_id": good, "trade_date": "", "settlement_date": "2099-01-01", "quote_type": "YIELD_PCT", "value": 7.0},
            {"bond_id": good, "trade_date": "", "settlement_date": as_of.isoformat(), "quote_type": "SPREAD", "value": 1.0},
            {"bond_id": good, "trade_date": "", "settlement_date": "07/12/2026", "quote_type": "YIELD_PCT", "value": 7.0},
            {"bond_id": good, "trade_date": "", "settlement_date": as_of.isoformat(), "quote_type": "CLEAN_PRICE", "value": 1e-9},
        ])
    return {"term_sheets": sheets, "quotes": quotes, "zero_curve": curve_rows, "trades": trades}


def write_dataset(out_dir: str | Path, n: int, seed: int, as_of: dt.date = DEFAULT_AS_OF, corrupt: bool = True) -> dict[str, Path]:
    out = Path(out_dir)
    data = generate_dataset(n, seed, as_of, corrupt)
    paths = {
        "term_sheets": out / "term_sheets.csv",
        "quotes": out / "quotes.csv",
        "zero_curve": out / "zero_curve.csv",
        "trades": out / "trades.csv",
    }
    write_rows(paths["term_sheets"], TERM_SHEET_COLUMNS, data["term_sheets"])
    write_rows(paths["quotes"], QUOTE_COLUMNS, data["quotes"])
    write_rows(paths["zero_curve"], CURVE_COLUMNS, data["zero_curve"])
    write_rows(paths["trades"], TRADE_COLUMNS, data["trades"])
    return paths
