"""Command-line entry point: ``python -m bondengine <command>``.

Commands
--------
run       price a data directory end to end (term sheets + quotes [+ curve, trades])
demo      what ``docker run`` executes: ``run`` on the sample data, then a benchmark
bench     performance / accuracy benchmark (JSON report)
generate  write a fresh seeded synthetic dataset (out-of-sample evaluation)
price     price one bond from command-line terms (handy for what-if questions)
serve     start the HTTP API + web UI
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .dates import parse_date


def _print_summary(summary: dict) -> None:
    inp, out, tm = summary["inputs"], summary["outputs"], summary["timings_ms"]
    print("== Bond pricing run ==")
    print(f"  term sheets : {inp['term_sheets']} ({inp['invalid_term_sheets']} invalid)")
    print(f"  quotes      : {inp['quotes']}  -> OK {out['ok']}, ERROR {out['errors']}")
    if out["error_breakdown"]:
        for code, count in out["error_breakdown"].items():
            print(f"      {code:<24} {count}")
    print(f"  yield basis : {inp['yield_convention']}, curve pillars: {inp['curve_pillars']}")
    print(f"  elasticity  : {out['elasticity_estimates']} bonds estimated")
    print("  timings (ms): " + ", ".join(f"{k}={v}" for k, v in tm.items()))
    print("  invariants  : " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in summary["invariants"].items()))
    print(f"  output      : {out['analytics']}")


def _print_bench(report: dict) -> None:
    kb, lat = report["kernel_batch"], report["latency_single_bond_us"]
    u = report["universe"]
    print("== Benchmark ==")
    print(f"  universe    : {u['bonds']} bonds, {u['cash_flows_total']:,} cash flows in {u['blocks']} blocks (padding overhead {u['padding_overhead_pct']}%)")
    print(f"  compile     : cold {report['compile']['cold_bonds_per_s']:,} bonds/s, warm next-day {report['compile']['warm_next_day_bonds_per_s']:,} bonds/s, pack {report['compile']['pack_ms']} ms")
    print(f"  price       : {kb['price_ms']} ms  ({kb['price_bonds_per_s']:,} bonds/s)")
    print(f"  analytics   : {kb['analytics_ms']} ms  ({kb['analytics_bonds_per_s']:,} bonds/s)")
    print(f"  yield solve : {kb['yield_solve_ms']} ms  ({kb['yield_solve_bonds_per_s']:,} bonds/s, mean {kb['yield_solve_mean_iterations']} it, all converged={kb['yield_solve_all_converged']})")
    print(f"  z-spread    : {kb['zspread_ms']} ms (all converged={kb['zspread_all_converged']})")
    print(f"  latency us  : price+risk {lat['price_and_analytics']}, yield {lat['yield_solve']}")
    print(f"  precision   : max rel err vs 50-digit Decimal = {report['precision']['max_rel_error_vs_50_digit_reference']:.2e}")
    qlb = report.get("quantlib_baseline")
    if isinstance(qlb, dict):
        print(f"  vs QuantLib : price {qlb['price_speedup_x']}x faster, yield {qlb['yield_speedup_x']}x faster, max |diff| {qlb['max_abs_clean_price_diff']:.2e}"
              f" ({qlb['documented_eom_divergence_bonds']} EOM-convention bonds excluded, see README)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bondengine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="price a data directory end to end")
    p_run.add_argument("--data", default="data/sample")
    p_run.add_argument("--out", default="out")
    p_run.add_argument("--yield-convention", default="BOND", choices=["BOND", "XIRR"])
    p_run.add_argument("--holidays", default=None, help="CSV with a 'date' column added to the IN calendar")

    p_demo = sub.add_parser("demo", help="sample-data run + benchmark (container default)")
    p_demo.add_argument("--data", default="data/sample")
    p_demo.add_argument("--out", default="out")
    p_demo.add_argument("--bench-size", type=int, default=50_000)

    p_bench = sub.add_parser("bench", help="performance / accuracy benchmark")
    p_bench.add_argument("--n", type=int, default=100_000)
    p_bench.add_argument("--seed", type=int, default=11)
    p_bench.add_argument("--quantlib-samples", type=int, default=2000)
    p_bench.add_argument("--out", default="out/bench.json")

    p_gen = sub.add_parser("generate", help="write a seeded synthetic dataset")
    p_gen.add_argument("--out", required=True)
    p_gen.add_argument("--n", type=int, default=500)
    p_gen.add_argument("--seed", type=int, default=7)
    p_gen.add_argument("--as-of", default="2026-12-07")
    p_gen.add_argument("--no-corrupt", action="store_true", help="omit deliberately invalid rows")

    p_price = sub.add_parser("price", help="price one bond from command-line terms")
    p_price.add_argument("--issue", required=True)
    p_price.add_argument("--maturity", required=True)
    p_price.add_argument("--coupon-pct", type=float, required=True)
    p_price.add_argument("--frequency", type=int, default=2)
    p_price.add_argument("--day-count", default="30/360")
    p_price.add_argument("--calendar", default="WEEKENDS")
    p_price.add_argument("--ex-coupon-days", type=int, default=0)
    p_price.add_argument("--settle", required=True)
    group = p_price.add_mutually_exclusive_group(required=True)
    group.add_argument("--yield-pct", type=float)
    group.add_argument("--clean", type=float)
    group.add_argument("--dirty", type=float)
    p_price.add_argument("--yield-convention", default="BOND", choices=["BOND", "XIRR"])
    p_price.add_argument("--cashflows", action="store_true", help="also print the cash-flow schedule")

    p_serve = sub.add_parser("serve", help="HTTP API + web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "run":
        from .pipeline import run_pipeline

        summary = run_pipeline(args.data, args.out, args.yield_convention, args.holidays)
        _print_summary(summary)
        return 0 if all(summary["invariants"].values()) else 1

    if args.command == "demo":
        from .bench import run_benchmark
        from .pipeline import run_pipeline

        started = time.perf_counter()
        summary = run_pipeline(args.data, args.out)
        _print_summary(summary)
        print()
        report = run_benchmark(n=args.bench_size, quantlib_samples=1000, latency_samples=1000, repeats=3)
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        _print_bench(report)
        print(f"\nDone in {time.perf_counter() - started:.1f}s. Reports: {args.out}/analytics.csv, summary.json, demand_elasticity.csv, bench.json")
        return 0 if all(summary["invariants"].values()) else 1

    if args.command == "bench":
        from .bench import run_benchmark

        report = run_benchmark(n=args.n, seed=args.seed, quantlib_samples=args.quantlib_samples)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        _print_bench(report)
        return 0

    if args.command == "generate":
        from .synthetic import write_dataset

        paths = write_dataset(args.out, args.n, args.seed, parse_date(args.as_of), corrupt=not args.no_corrupt)
        for name, path in paths.items():
            print(f"{name:12s} -> {path}")
        return 0

    if args.command == "price":
        from .bond import FixedRateBond
        from .cashflows import build_leg
        from .engine import price_single

        bond = FixedRateBond.from_mapping({
            "bond_id": "CLI", "issue_date": args.issue, "maturity_date": args.maturity,
            "coupon_rate_pct": args.coupon_pct, "frequency": args.frequency, "day_count": args.day_count,
            "calendar": args.calendar, "ex_coupon_days": args.ex_coupon_days,
        })
        if args.yield_pct is not None:
            qtype, value = "YIELD_PCT", args.yield_pct
        elif args.clean is not None:
            qtype, value = "CLEAN_PRICE", args.clean
        else:
            qtype, value = "DIRTY_PRICE", args.dirty
        res = price_single(bond, parse_date(args.settle), qtype, value, args.yield_convention)
        print(json.dumps(res.to_dict(), indent=2, default=str))
        if args.cashflows:
            leg = build_leg(bond)
            for c in leg.coupons:
                print(f"  {c.accrual_start} -> {c.accrual_end}  pay {c.payment_date}  coupon {c.amount:.10f}")
            print(f"  redemption {leg.redemption_date}  {leg.redemption_amount}")
        return 0 if res.status == "OK" else 2

    if args.command == "serve":
        import uvicorn

        uvicorn.run("bondengine.api:app", host=args.host, port=args.port, log_level="info")
        return 0

    parser.error(f"unknown command {args.command}")  # pragma: no cover
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
