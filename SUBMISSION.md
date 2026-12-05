**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Harshawardhan Umasankar
**Institution & Roll Identifier:** VIT Chennai | 23BCE1247
**GitHub Repository Link:** https://github.com/harshawardhan-u/High-Precision-Bond-Pricing-Engine
**Target Commit Hash:** be43c4e091602abbd1bc1976bfbec551200d6ac6 (code freeze; the next commit only fills this header)

## 1. Problem Definition
Turn term sheets and market quotes into exact, reproducible prices and risk for a large universe with mixed conventions (day counts, stubs, month-end rolls, holidays, accrued interest, ex-coupon). It must reprice the whole book on every tick, and one bad record must never corrupt a batch. Elasticity is delivered twice: price–yield elasticity (−D_mod·y) and demand elasticity estimated from trades.

## 2. Solution Approach with Use Case
1. Put `term_sheets.csv` and `quotes.csv` (optionally `zero_curve.csv`, `trades.csv`) in a folder.
2. Run `make run` or `bondengine run --data <dir>`.
3. Read `analytics.csv`: one row per quote, with prices, YTM, durations, convexity, DV01 and Z-spread, or an error code. `demand_elasticity.csv` and `summary.json` sit alongside.
4. For what-ifs, use the API or the web calculator.

Trade-offs:
- **NumPy, not Rust.** It already reaches 5M bonds/s and is easy to review; Rust is the next 10×.
- **QuantLib as test oracle only.** Independent verification, and we run 80× faster in batch.
- **float64 for analytics, `Decimal` for money.** Measured float64 error is 6e-16.

## 3. User Interface
`GET /` serves a calculator: term-sheet form, risk tiles, ±300bp price–yield curve and cash-flow schedule. OpenAPI docs are at `/docs`.

## 4. System Architecture & Technical Approach
- **Price:** P(y) = Σ CFⱼ(1+y/f)^(−f·tⱼ), with tⱼ accumulated per period in the yield day count using ICMA reference periods (QuantLib-compatible). An `XIRR` basis is optional.
- **Yield:** P is strictly decreasing and convex, so a bracketed Newton solver (bisection fallback) always converges. Mean 3.3 iterations, max 6.
- **Risk:** closed-form duration and convexity. Z-spread solves ΣCF·e^(−(r(t)+z)t). Demand: OLS on ln Q = a + ε ln P, with semi-elasticity −ε·D_mod.
- **Structure:** frozen (immutable, hashable) dataclasses. Each bond is compiled once (schedule → leg → profile, cached) and then priced many times. Cash flows sit in dense blocks bucketed by flow count. Fixed-order reductions make results bitwise deterministic.

## 5. Invariants, Concurrency & Edge Conditions
Invariants:
- one output per input, in order, with an error code on every failure;
- dirty = clean + accrued;
- schedules strictly increasing;
- yields reprice to 1e-14 relative;
- a bond alone is bitwise equal to the same bond inside a 1M batch;
- negative accrued inside the ex-coupon window;
- QuantLib parity ≤ 4e-12.

Concurrency: immutable data, stateless handlers, thread-safe caches.

Edge cases tested: stubs, leap and month-end dates, holiday rolls, settlement on a coupon date or one day before maturity, zero coupons, negative and 900% yields, unattainable prices, NaN/∞, duplicate IDs, corrupted out-of-sample data.

## 6. Empirical Benchmarks
Environment: single-thread NumPy 2.5.5, Python 3.12.10, 24-core AMD64, Windows 11. Synthetic universe of 100k bonds (2.29M flows), seed 11, yields 4–14%. Docker/Linux is about 10% faster.

| Metric | Result |
|---|---|
| Price batch | 19.5 ms (5.1M bonds/s) |
| Full risk | 35.7 ms |
| Yield from price | 279 ms (358k bonds/s) |
| Compile cold / next day | 4.7k / 33k bonds/s |
| Single bond p50 / p99 | 56 / 203 µs |
| vs QuantLib | price 80×, yield 17× faster; max \|Δ\| 3.2e-12 |
| vs 50-digit Decimal | 5.7e-16 |

## 7. Trade-Off Analysis & Scalability Limits
- Bucketing trades 30% padding for SIMD-friendly blocks; before bucketing, 94% of the cells were wasted.
- The leg cache costs about 6.7 KB per bond.
- Single-bond latency is overhead-bound, because the design favours throughput.

At 10× (1M bonds):
1. Cold compile takes about 3.5 min on one core. Fix: shard across processes and persist profiles (Arrow).
2. The cache grows to about 7 GB. Fix: columnar int32 date ordinals.
3. The kernel needs about 200 ms per pass. Fix: Rust/Numba with per-block threads.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus 5.5) for code, tests and docs. QuantLib 1.44 as the independent oracle.

**AI-introduced flaws, caught and fixed:**
1. The end-of-month rule moved an explicit off-cycle first-coupon date onto the next roll date, creating a zero-length period. The 400-bond parity sweep missed it; the 100k stress run tripped the schedule's increasing-dates invariant. Fix: apply EOM only to generated roll dates, plus a regression test.
2. ACT/ACT-ICMA crashed when a long first coupon was paid after its accrual end (it had copied QuantLib's limitation). Fix: split at the end of the reference period.
3. An absolute solver tolerance (1e-12) allowed yield errors of 6e-8 on deeply discounted bonds. Fix: relative tolerance.
4. Some generated tests asserted false properties (30/360 antisymmetry, simple-interest pull-to-par). Deriving them by hand showed the engine was right and the tests were wrong.
