# High-Precision Bond Pricing Engine

**Yubi Engineering Campus Challenge, Problem 1.** A deterministic, high-throughput pricing engine for fixed-rate and zero-coupon bonds. It covers term-sheet conventions, day-count fractions, cash-flow schedules, market-data ingestion (quotes and a zero curve), the full risk set, and price elasticity of demand. Every convention is verified number-for-number against QuantLib.

| | |
|---|---|
| Correctness | Matches QuantLib to **≤ 4e-12 per 100 face** on random term sheets covering every supported convention. Float64 error vs a 50-digit reference is **≤ 1e-15** relative. |
| Determinism | Bitwise-reproducible runs. A bond priced alone is **bitwise identical** to the same bond inside a 1M-bond batch. |
| Throughput | **~5M bonds/s** price, **~3M bonds/s** full risk, **~400k bonds/s** yield-from-price (single core, NumPy). **60–80× faster pricing and ~20× faster yield solving than QuantLib**. |
| Robustness | One output row per input row. Every bad row is isolated with a machine-readable error code. 117 tests, including Hypothesis property tests, gate the Docker build. |

---

## 1. One-command run

```bash
make run
```

Without `make`, the same thing as one line:

```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

This builds the image and runs the full test suite as a build gate, so the image cannot exist if an invariant fails. It then prices the sample evaluation data in `data/sample/`: 1,000 bonds, 1,008 quotes (8 of them deliberately corrupt), an 11-pillar zero curve and 12k trade prints. Next it estimates demand elasticity, and finally benchmarks a 50,000-bond universe against QuantLib. Expected wall time is **under 2 minutes**: about 20 s for the run itself, the rest is the image build.

To keep the reports, mount an output directory:

```bash
docker run --rm -v "$PWD/out:/app/out" yubi-bond-engine           # out/analytics.csv, summary.json, ...
```

| Command | What it does |
|---|---|
| `make test` | Builds only the test stage: unit, edge-case, property-based and QuantLib-parity tests |
| `make serve` | HTTP API + web calculator at <http://localhost:8000> (OpenAPI docs at `/docs`) |
| `make bench` | 100k-bond performance and accuracy benchmark |
| `docker run --rm -v "$PWD/eval:/eval" yubi-bond-engine generate --out /eval --n 5000 --seed 42` | Fresh **out-of-sample** dataset (any size or seed) |
| `docker run --rm -v "$PWD/eval:/eval" yubi-bond-engine run --data /eval --out /eval/out` | Price any data directory |
| `docker run --rm yubi-bond-engine price --issue 2024-01-15 --maturity 2034-01-15 --coupon-pct 7.18 --settle 2026-12-07 --yield-pct 7.05 --cashflows` | Ad-hoc single bond with its cash-flow schedule |

**Without Docker** (Python 3.12):

```bash
python -m venv .venv && .venv/bin/pip install --no-deps -r requirements.lock   # or: make local-install
PYTHONPATH=src .venv/bin/python -m pytest
PYTHONPATH=src .venv/bin/python -m bondengine demo
```

---

## 2. Architecture and execution flow

```
term_sheets.csv ─► FixedRateBond            immutable, validated on construction
                        │ build_leg()        cached per term sheet (static data)
                        ▼
                   Schedule ─► Coupons      backward roll from maturity, stubs, EOM,
                                            business days, ICMA reference periods,
                                            payment dates, ex-coupon (record) dates
quotes.csv ──────► compile_profile(bond, settlement)    cached per (bond, settlement)
                        ▼
                   CashFlowProfile          future flows, step-wise discount times,
                                            accrued interest
                        ▼ BondBatch.from_profiles: bucketed dense (K × n) blocks
                   Vectorised kernel        price · analytics · yield solve · Z-spread
zero_curve.csv ──►      │                   (NumPy, fixed-order reductions)
                        ▼
                   PricingResult ×N         OK, or ERROR with an error code, in input order
                        ▼
                   analytics.csv · summary.json
trades.csv ──────► log-log OLS ─► demand_elasticity.csv   (linked to modified duration)
```

**Compile once, price many.** Term sheets change rarely and market data changes constantly. All Python date logic (schedules, calendars, day counts) runs once per bond and is cached. Market updates then hit only the vectorised kernel. A 100k-bond universe reprices in ~20 ms.

| Module | Responsibility |
|---|---|
| `dates.py`, `calendar.py` | Month arithmetic (clamped), business-day calendars (`NULL`, `WEEKENDS`, `IN` + holiday files), F/MF/P/MP/U |
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT-ISDA, ACT/ACT-ICMA (stubs, reference periods), 30/360 bond basis, 30E/360 |
| `schedule.py` | Backward schedule generation, stubs, explicit first coupon, end-of-month rule |
| `bond.py` | Term-sheet model and validation (units live in column names: `*_pct`) |
| `cashflows.py` | Coupon leg, accrued interest, ex-coupon, settlement-date profile and discount times |
| `kernel.py` | Bucketed batch layout, price, analytics, safeguarded-Newton yield solver |
| `curve.py` | Zero curve (linear on zero rates, flat extrapolation), curve fair value, Z-spread |
| `elasticity.py` | Price elasticity of demand (log-log OLS, CI) → yield semi-elasticity via duration |
| `precision.py` | 50-digit `Decimal` reference pricer; exact `Decimal` settlement amounts |
| `engine.py`, `pipeline.py`, `io.py` | Quote validation, error isolation, batch orchestration, CSV I/O |
| `api.py`, `static/index.html` | FastAPI service and the single-page bond calculator |
| `synthetic.py`, `bench.py`, `qlbridge.py` | Seeded data generator, benchmark, QuantLib oracle adapter |

---

## 3. Financial conventions

* **Yield conventions.** `BOND` (default) compounds at the coupon frequency, with time measured step by step in the bond's day count. This is the ICMA "street" convention and is what QuantLib `BondFunctions` does. `XIRR` uses annual compounding on exact ACT/365F times to each payment date, the yield shown on retail bond platforms.
* **Dirty = clean + accrued.** Accrued interest uses the bond's day count and the coupon's reference period.
* **Payments vs accruals.** A coupon on a holiday is paid on the next business day (`payment_convention`), but its amount is computed on the unadjusted schedule (`accrual_convention = U`). Maturity can roll separately (`maturity_convention`, e.g. `P` = previous business day).
* **Settlement.** A flow paying *on* the settlement date belongs to the seller. Settlement is `trade_date + settlement_days` business days on the bond's calendar.
* **Ex-coupon / record date** (`ex_coupon_days`). Inside the window the next coupon goes to the seller, and accrued interest is negative.
* **Risk.** Macaulay and modified duration, convexity, DV01 and price–yield elasticity `(dP/P)/(dy/y) = −D_mod·y` are all closed-form; there is no bumping.
* **Indian market.** The `IN` calendar has weekends plus the fixed-date Mumbai settlement holidays. Festival holidays change every year, so they are loaded with `--holidays file.csv` rather than hardcoded. A G-Sec is simply `frequency=2, day_count=30/360`. Retail-platform yields use `--yield-convention XIRR`. Default settlement is T+1.

**Documented divergence from QuantLib.** With `end_of_month=true` combined with an adjusted (non-`U`) accrual or maturity convention, QuantLib moves the *issue date* to month-end. This engine keeps the contractual issue date. These bonds (~0.3% of the random universe) are reported separately in the benchmark. A long first coupon paid after its accrual end, which QuantLib rejects, is handled by splitting at the reference-period end.

---

## 4. Input schemas (CSV)

**`term_sheets.csv`.** Required: `bond_id, issue_date, maturity_date, coupon_rate_pct, frequency (0|1|2|4|12), day_count`. Optional, with defaults: `face_value=100, redemption_pct=100, calendar=WEEKENDS, accrual_convention=U, payment_convention=F, maturity_convention=U, end_of_month=false, first_coupon_date, ex_coupon_days=0, settlement_days=1`.

**`quotes.csv`.** Columns: `bond_id, quote_type (YIELD_PCT|CLEAN_PRICE|DIRTY_PRICE), value`, plus either `settlement_date` or `trade_date`.

**`zero_curve.csv`** (optional). Columns: `tenor` (3M/1Y/…) or `years`, and `zero_rate_pct` (continuous compounding).
**`trades.csv`** (optional). Columns: `bond_id, clean_price, quantity`.

Dates are ISO `YYYY-MM-DD`. Prices are per 100 face.

## 5. Outputs

`analytics.csv` has one row per quote, in input order. Columns: `status, error_code, error, settlement_date, clean_price, dirty_price, accrued_interest, ytm_pct, macaulay_duration, modified_duration, convexity, dv01, price_yield_elasticity, curve_clean_price, z_spread_bp, next_payment_date, maturity_payment_date, solver_iterations`. Floats are written with `repr`, which is lossless and makes the files byte-identical across runs.

Error codes: `INVALID_TERM_SHEET, UNKNOWN_BOND, BAD_INPUT_ROW, NON_FINITE_VALUE, NON_POSITIVE_PRICE, YIELD_OUT_OF_RANGE, SETTLEMENT_OUT_OF_RANGE, PRICE_NOT_ATTAINABLE, NO_CONVERGENCE`.

`demand_elasticity.csv` holds the price elasticity per bond with its standard error, 95% CI and R², plus `demand_change_pct_per_bp` (the yield semi-elasticity, `−ε·D_mod`). `summary.json` holds counts, an error breakdown, stage timings and run-level invariant checks. `bench.json` is the benchmark report.

## 6. HTTP API

```bash
curl -s localhost:8000/v1/price -H 'content-type: application/json' -d '{
  "term_sheet": {"issue_date":"2024-01-15","maturity_date":"2034-01-15","coupon_rate_pct":7.18,
                 "frequency":2,"day_count":"30/360","calendar":"IN","face_value":100000},
  "settlement_date":"2026-12-07","quote_type":"YIELD_PCT","value":7.05,"quantity":10}'
```

`POST /v1/price` returns analytics, the exact `Decimal` settlement amount, the cash-flow schedule and a ±300bp price–yield curve. `POST /v1/price/batch` runs many quotes through the vectorised engine. `POST /v1/elasticity` estimates demand elasticity. `GET /` serves the calculator UI.

## 7. Tests (`tests/`, 117 tests)

| File | Covers |
|---|---|
| `test_quantlib_parity.py` | 400 random term sheets × 2 yield conventions: clean price, accrued, Macaulay/modified duration, convexity, yield-from-price, cash-flow dates and amounts |
| `test_invariants.py` | Hypothesis properties: price↔yield round trip, strictly decreasing and convex price, dirty = clean + accrued, accrued bounds, Macaulay ≤ maturity, monotonic in coupon, order-independent results |
| `test_kernel.py` | Bitwise batch invariance (price and solver), repeatability, 50-digit precision, NaN/∞ isolation, masked solves |
| `test_pricing.py` | Closed forms, par bonds, ex-coupon, holiday rolls, pull to par, negative and extreme yields, invalid term sheets |
| `test_daycount.py`, `test_schedule.py` | Convention corner cases, stubs, EOM, regression tests for two bugs found by the stress run |
| `test_pipeline.py`, `test_api.py`, `test_curve_and_elasticity.py` | End-to-end runs on out-of-sample data with corruption, byte-identical outputs, API contract, Z-spread recovery, elasticity CI coverage |

`HYPOTHESIS_PROFILE=deep pytest tests/test_invariants.py` runs 5,000 examples per property.

## 8. Repository layout

```
├── README.md            this file
├── SUBMISSION.md        technical write-up (challenge template)
├── Dockerfile           pinned base image; test stage gates the runtime image
├── Makefile             make run | test | serve | bench
├── pyproject.toml       project metadata, exact pins
├── requirements.lock    full transitive lock (pip install --no-deps)
├── data/sample/         sample evaluation data (seeded, regenerable)
├── src/bondengine/      engine, API, UI
└── tests/               unit, edge-case, property and parity suites
```
