"""End-to-end batch run: input directory -> priced analytics + summary."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

from .calendar import load_holiday_file, register_calendar
from .cashflows import YieldConvention, parse_yield_convention
from .curve import ZeroCurve
from .elasticity import estimate_price_elasticity
from .engine import PricingEngine
from .io import read_quotes, read_term_sheets, read_trades, write_results, write_rows

ELASTICITY_COLUMNS = [
    "bond_id", "n_obs", "price_elasticity", "std_error", "ci95_low", "ci95_high", "r_squared",
    "modified_duration", "demand_change_pct_per_bp", "status", "error",
]


def run_pipeline(
    data_dir: str | Path,
    out_dir: str | Path,
    convention: YieldConvention | str = YieldConvention.BOND,
    holidays: str | Path | None = None,
) -> dict:
    data = Path(data_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    if holidays:
        register_calendar(load_holiday_file(holidays))

    t0 = time.perf_counter()
    bonds, bond_errors = read_term_sheets(data / "term_sheets.csv")
    quotes = read_quotes(data / "quotes.csv")
    curve = ZeroCurve.from_csv(data / "zero_curve.csv") if (data / "zero_curve.csv").exists() else None
    load_s = time.perf_counter() - t0

    engine = PricingEngine(bonds, curve=curve, convention=parse_yield_convention(convention), invalid_bonds=bond_errors)
    results = engine.price(quotes)
    write_results(out / "analytics.csv", results)

    # Demand elasticity per bond, linked to the priced modified duration.
    elasticity_rows = []
    trades_path = data / "trades.csv"
    if trades_path.exists():
        duration = {r.bond_id: r.modified_duration for r in results if r.status == "OK"}
        for bond_id, (prices, qtys) in sorted(read_trades(trades_path).items()):
            row: dict = {"bond_id": bond_id, "n_obs": len(prices), "status": "OK", "error": ""}
            try:
                est = estimate_price_elasticity(prices, qtys)
                row.update(
                    price_elasticity=est.elasticity, std_error=est.std_error, ci95_low=est.ci95_low,
                    ci95_high=est.ci95_high, r_squared=est.r_squared,
                )
                d = duration.get(bond_id, math.nan)
                row["modified_duration"] = d
                row["demand_change_pct_per_bp"] = est.yield_semi_elasticity_per_bp(d) if math.isfinite(d) else math.nan
            except ValueError as exc:
                row.update(status="ERROR", error=str(exc))
            elasticity_rows.append(row)
        write_rows(out / "demand_elasticity.csv", ELASTICITY_COLUMNS, elasticity_rows)

    ok = [r for r in results if r.status == "OK"]
    errors = Counter(r.error_code for r in results if r.status != "OK")
    t = engine.last_timings
    summary = {
        "inputs": {
            "data_dir": str(data),
            "term_sheets": len(bonds) + len(bond_errors),
            "invalid_term_sheets": len(bond_errors),
            "quotes": len(quotes),
            "curve_pillars": 0 if curve is None else int(curve.times.size),
            "yield_convention": engine.convention.value,
        },
        "outputs": {
            "analytics": str(out / "analytics.csv"),
            "demand_elasticity": str(out / "demand_elasticity.csv") if elasticity_rows else None,
            "rows": len(results),
            "ok": len(ok),
            "errors": len(results) - len(ok),
            "error_breakdown": dict(sorted(errors.items())),
            "elasticity_estimates": sum(1 for r in elasticity_rows if r["status"] == "OK"),
        },
        "timings_ms": {
            "load": round(load_s * 1e3, 3),
            "compile": round(t.compile_s * 1e3, 3),
            "yield_solve": round(t.solve_s * 1e3, 3),
            "analytics": round(t.analytics_s * 1e3, 3),
            "curve_and_zspread": round(t.curve_s * 1e3, 3),
            "end_to_end": round((time.perf_counter() - started) * 1e3, 3),
        },
        "invariants": {
            "one_row_per_quote": len(results) == len(quotes),
            "dirty_equals_clean_plus_accrued": all(
                abs(r.dirty_price - (r.clean_price + r.accrued_interest)) <= 1e-9 for r in ok
            ),
            "all_ok_rows_finite": all(
                math.isfinite(v) for r in ok for v in (r.clean_price, r.dirty_price, r.ytm_pct, r.modified_duration)
            ),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
