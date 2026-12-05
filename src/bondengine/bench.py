"""Reproducible performance + accuracy benchmark.

Measures, on a seeded synthetic universe:
* compile throughput (term sheet -> leg -> settlement profile),
* vectorised kernel throughput (price, full analytics, yield solve, Z-spread),
* single-bond latency percentiles through the same kernel,
* QuantLib baseline on a sample (speed-up and max absolute difference),
* float64 evaluation error vs a 50-digit Decimal reference.
"""

from __future__ import annotations

import datetime as dt
import os
import platform
import time

import numpy as np

from .bond import FixedRateBond
from .cashflows import build_leg, compile_profile
from .curve import ZeroCurve, solve_z_spread
from .kernel import BondBatch, analytics, dirty_price, solve_yield
from .precision import reference_dirty_price
from .synthetic import DEFAULT_AS_OF, _random_bond, generate_curve
from .curve import tenor_to_years


def _timed(fn, repeats: int) -> tuple[float, object]:
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def _pct(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values), q))


def run_benchmark(
    n: int = 100_000,
    seed: int = 11,
    as_of: dt.date = DEFAULT_AS_OF,
    quantlib_samples: int = 2000,
    latency_samples: int = 2000,
    repeats: int = 5,
) -> dict:
    rng = np.random.default_rng(seed)
    bonds = [FixedRateBond.from_mapping(_random_bond(rng, i, seed, as_of)) for i in range(n)]

    build_leg.cache_clear()
    compile_profile.cache_clear()
    t0 = time.perf_counter()
    profiles = [compile_profile(b, as_of) for b in bonds]  # cold: schedule + leg + profile
    cold_s = time.perf_counter() - t0
    next_day = as_of + dt.timedelta(days=1)
    t0 = time.perf_counter()
    for b in bonds:  # warm: legs cached, new settlement date (the daily path)
        try:
            compile_profile(b, next_day)
        except ValueError:
            pass
    warm_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = BondBatch.from_profiles(profiles)
    pack_s = time.perf_counter() - t0

    y = rng.uniform(0.04, 0.14, n)
    price_s, dirty = _timed(lambda: dirty_price(batch, y), repeats)
    analytics_s, _ = _timed(lambda: analytics(batch, y), repeats)
    solve_s, solved = _timed(lambda: solve_yield(batch, dirty), repeats)
    yield_err = float(np.nanmax(np.abs(solved.value - y)))

    curve_rows = generate_curve(seed)
    curve = ZeroCurve(
        np.array([tenor_to_years(r["tenor"]) for r in curve_rows]),
        np.array([r["zero_rate_pct"] / 100.0 for r in curve_rows]),
    )
    z_s, zres = _timed(lambda: solve_z_spread(batch, curve, dirty), max(1, repeats // 2))

    # Single-bond latency through the identical kernel path.
    pick = rng.choice(n, size=min(latency_samples, n), replace=False)
    lat_price, lat_solve = [], []
    for i in pick:
        p = profiles[i]
        yi = np.array([y[i]])
        t0 = time.perf_counter()
        b1 = BondBatch.from_profiles([p])
        a1 = analytics(b1, yi)
        lat_price.append((time.perf_counter() - t0) * 1e6)
        t0 = time.perf_counter()
        solve_yield(b1, a1.dirty)
        lat_solve.append((time.perf_counter() - t0) * 1e6)

    # Float64 evaluation error vs 50-digit reference.
    rel_err = 0.0
    for i in pick[:300]:
        single = BondBatch.from_profiles([profiles[i]])
        blk = single.blocks[0]
        ref = reference_dirty_price(blk.amounts[:, 0], blk.expo[:, 0], blk.freq[0], y[i])
        rel_err = max(rel_err, abs(float(ref) - dirty[i]) / float(ref))

    report: dict = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "threads": "single-threaded NumPy (no parallelism assumed)",
        },
        "universe": {
            "bonds": n,
            "seed": seed,
            "settlement": as_of.isoformat(),
            "cash_flows_total": int(batch.count.sum()),
            "max_cash_flows_per_bond": int(batch.count.max()),
            "blocks": len(batch.blocks),
            "padded_cells": batch.padded_cells,
            "padding_overhead_pct": round(100.0 * (batch.padded_cells / int(batch.count.sum()) - 1.0), 1),
        },
        "compile": {
            "cold_bonds_per_s": round(n / cold_s),
            "warm_next_day_bonds_per_s": round(n / warm_s),
            "pack_ms": round(pack_s * 1e3, 2),
        },
        "kernel_batch": {
            "price_ms": round(price_s * 1e3, 3),
            "price_bonds_per_s": round(n / price_s),
            "analytics_ms": round(analytics_s * 1e3, 3),
            "analytics_bonds_per_s": round(n / analytics_s),
            "yield_solve_ms": round(solve_s * 1e3, 3),
            "yield_solve_bonds_per_s": round(n / solve_s),
            "yield_solve_mean_iterations": round(float(solved.iterations.mean()), 3),
            "yield_solve_max_iterations": int(solved.iterations.max()),
            "yield_solve_all_converged": bool(solved.converged.all()),
            "yield_roundtrip_max_abs_error": yield_err,
            "zspread_ms": round(z_s * 1e3, 3),
            "zspread_all_converged": bool(zres.converged.all()),
        },
        "latency_single_bond_us": {
            "price_and_analytics": {q: round(_pct(lat_price, v), 2) for q, v in (("p50", 50), ("p95", 95), ("p99", 99))},
            "yield_solve": {q: round(_pct(lat_solve, v), 2) for q, v in (("p50", 50), ("p95", 95), ("p99", 99))},
        },
        "precision": {"max_rel_error_vs_50_digit_reference": rel_err, "samples": int(min(300, len(pick)))},
    }

    try:
        from . import qlbridge
    except ImportError:  # QuantLib is an optional (test/bench) dependency
        report["quantlib_baseline"] = "QuantLib not installed"
        return report

    sample = [int(i) for i in pick[:quantlib_samples]]
    qbonds = [qlbridge.to_quantlib(bonds[i]) for i in sample]
    t0 = time.perf_counter()
    ql_clean = [qlbridge.clean_price(qb, bonds[i], float(y[i]), as_of) for qb, i in zip(qbonds, sample)]
    ql_price_us = (time.perf_counter() - t0) / len(sample) * 1e6
    t0 = time.perf_counter()
    for qb, i, c in zip(qbonds, sample, ql_clean):
        qlbridge.bond_yield(qb, bonds[i], c, as_of)
    ql_yield_us = (time.perf_counter() - t0) / len(sample) * 1e6
    ours_clean = dirty[sample] - batch.accrued[sample]
    diffs = np.abs(ours_clean - np.asarray(ql_clean))
    # Documented divergence (see qlbridge): EOM rolling with adjusted conventions.
    divergent = np.array([
        bonds[i].end_of_month and (bonds[i].accrual_convention.value != "U" or bonds[i].maturity_convention.value != "U")
        for i in sample
    ])
    ours_price_us = price_s / n * 1e6
    ours_yield_us = solve_s / n * 1e6
    report["quantlib_baseline"] = {
        "samples": len(sample),
        "quantlib_price_us_per_bond": round(ql_price_us, 3),
        "engine_batch_price_us_per_bond": round(ours_price_us, 4),
        "price_speedup_x": round(ql_price_us / ours_price_us, 1),
        "quantlib_yield_us_per_bond": round(ql_yield_us, 3),
        "engine_batch_yield_us_per_bond": round(ours_yield_us, 4),
        "yield_speedup_x": round(ql_yield_us / ours_yield_us, 1),
        "max_abs_clean_price_diff": float(diffs[~divergent].max()) if (~divergent).any() else 0.0,
        "documented_eom_divergence_bonds": int(divergent.sum()),
    }
    return report
