"""Vectorised pricing kernel: N bonds x K cash flows, NumPy, no Python per bond.

Data layout
-----------
Profiles are grouped into *blocks* of bonds with similar cash-flow counts
(power-of-two buckets: <=2, <=4, ..., <=512). Each block is a dense,
zero-padded ``(K, n)`` "cash-flow major" matrix: row ``j`` holds the j-th
future flow of every bond in the block. Bucketing bounds padding waste below
50% (a single 30y monthly bond would otherwise pad a whole 100k universe to
360 columns - measured 94% waste before bucketing).

A padded slot has amount 0 and time 0, so its discount factor is exactly 1 and
it contributes exactly ``+0.0`` to every sum.

Determinism and batch invariance
--------------------------------
Sums over cash flows are evaluated in a fixed row order (``acc += row_j``),
never with NumPy's pairwise ``sum`` (whose association depends on the padded
length). Each bond's arithmetic is therefore a function of its own cash flows
only - independent of batch size, block composition, padding or neighbours. A
bond priced alone is bitwise identical to the same bond inside a batch of a
million, and every run is bitwise reproducible (``tests/test_kernel.py``).

Yield solver
------------
Safeguarded Newton-Raphson: Newton steps while they stay inside a shrinking
bracket ``[lo, hi]`` (price is strictly decreasing in yield for positive cash
flows, so the root is unique), bisection otherwise - guaranteed convergence,
quadratic in practice. Converged bonds are frozen and compacted out of the
working set, so each bond's iteration path is independent of the batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .cashflows import CashFlowProfile

FloatArray = np.ndarray

#: Supported yield range (decimal). The lower bound keeps 1 + y/f > 0.
YIELD_FLOOR_FRACTION = -0.99  # times frequency
YIELD_CAP = 50.0  # 5000%
PRICE_RTOL = 1e-14  # relative price tolerance (= 1e-12 per 100 face at par)
MAX_ITER = 200
BUCKET_EDGES = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096)
_EPS = float(np.finfo(float).eps)


@dataclass(frozen=True)
class Block:
    rows: np.ndarray  # (n,) positions of these bonds in the parent batch
    amounts: FloatArray  # (K, n) per 100 face
    times: FloatArray  # (K, n) yield time, years
    expo: FloatArray  # (K, n) compounding periods = times * freq
    curve_times: FloatArray  # (K, n) ACT/365F years
    freq: FloatArray  # (n,)


@dataclass(frozen=True)
class BondBatch:
    blocks: tuple[Block, ...]
    freq: FloatArray  # (N,)
    accrued: FloatArray  # (N,)
    count: np.ndarray  # (N,) number of non-zero cash flows

    @property
    def size(self) -> int:
        return int(self.freq.shape[0])

    @property
    def padded_cells(self) -> int:
        return int(sum(b.amounts.size for b in self.blocks))

    @classmethod
    def from_profiles(cls, profiles: Sequence[CashFlowProfile]) -> "BondBatch":
        # Zero-amount flows (0% coupons, a coupon inside the ex-coupon window) are
        # dropped: times are cumulative, so the remaining flows are unaffected, and
        # 0 * overflowed-discount-factor can never produce a NaN.
        flows = [
            [(a, t, c) for a, t, c in zip(p.amounts, p.times, p.curve_times) if a != 0.0] for p in profiles
        ]
        n = len(profiles)
        count = np.fromiter((len(f) for f in flows), dtype=np.int64, count=n)
        freq = np.fromiter((p.frequency for p in profiles), dtype=float, count=n)
        accrued = np.fromiter((p.accrued for p in profiles), dtype=float, count=n)
        bucket = np.searchsorted(np.asarray(BUCKET_EDGES), count, side="left")
        blocks = []
        for b in np.unique(bucket):
            rows = np.flatnonzero(bucket == b)
            k = max(1, int(count[rows].max()))
            amounts = np.zeros((k, rows.size))
            times = np.zeros((k, rows.size))
            curve_times = np.zeros((k, rows.size))
            for col, r in enumerate(rows):
                f = flows[r]
                if f:
                    a, t, c = zip(*f)
                    m = len(f)
                    amounts[:m, col] = a
                    times[:m, col] = t
                    curve_times[:m, col] = c
            bf = freq[rows]
            blocks.append(Block(rows, amounts, times, times * bf, curve_times, bf))
        return cls(tuple(blocks), freq, accrued, count)


def ordered_sum(m: FloatArray) -> FloatArray:
    """Sum over axis 0 in fixed row order (deterministic, batch-invariant).

    For very narrow matrices a scalar loop is cheaper than K NumPy calls; it
    performs the identical sequence of IEEE-754 additions, so results are
    bitwise equal either way.
    """
    k, n = m.shape
    if n <= 4 and k > 8:
        out = np.empty(n)
        for j in range(n):
            acc = 0.0
            for v in m[:, j].tolist():
                acc += v
            out[j] = acc
        return out
    acc = np.zeros(n)
    for row in m:
        acc += row
    return acc


# --------------------------------------------------------------------------- #
# Block-level primitives (pure functions of dense arrays)
# --------------------------------------------------------------------------- #
def _pv(amounts: FloatArray, expo: FloatArray, freq: FloatArray, y: FloatArray) -> FloatArray:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return amounts * np.exp(-expo * np.log1p(y / freq))


def _price_deriv(amounts: FloatArray, expo: FloatArray, freq: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    pv = _pv(amounts, expo, freq, y)
    with np.errstate(over="ignore", invalid="ignore"):
        return ordered_sum(pv), -ordered_sum(pv * expo) / (freq * (1.0 + y / freq))


def _safeguarded_newton(fn, lo: FloatArray, hi: FloatArray, x0: FloatArray, target: FloatArray, arrays: tuple, tol: float, max_iter: int):
    """Vectorised bracketed Newton for a strictly decreasing function.

    ``fn(*arrays, x) -> (value, derivative)``; ``tol`` is relative to the target. ``arrays`` are (K, n) / (n,)
    per-element inputs that get compacted as elements converge.
    """
    n = x0.size
    x = x0.copy()
    converged = np.zeros(n, dtype=bool)
    iterations = np.zeros(n, dtype=np.int64)
    act = np.arange(n)
    xw, low, high, tgt = x0.copy(), lo.copy(), hi.copy(), target.copy()
    work = arrays
    for _ in range(max_iter):
        if act.size == 0:
            break
        value, deriv = fn(*work, xw)
        diff = value - tgt
        iterations[act] += 1
        done = np.abs(diff) <= tol * np.abs(tgt)
        too_high = diff > 0  # value too high -> root lies above xw
        low = np.where(too_high, xw, low)
        high = np.where(too_high, high, xw)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = xw - diff / deriv
        inside = (newton > low) & (newton < high)
        nxt = np.where(inside, newton, 0.5 * (low + high))
        stalled = np.abs(nxt - xw) <= 4.0 * _EPS * np.maximum(1.0, np.abs(xw))
        nxt = np.where(done, xw, nxt)
        x[act] = nxt
        finished = done | stalled
        converged[act[finished]] = True
        keep = ~finished
        if not keep.any():
            break
        act, xw, low, high, tgt = act[keep], nxt[keep], low[keep], high[keep], tgt[keep]
        work = tuple(a[..., keep] for a in work)
    return x, converged, iterations


def _solve_yield_block(amounts, expo, freq, target, tol, max_iter):
    lo = YIELD_FLOOR_FRACTION * freq
    hi = np.full(freq.size, YIELD_CAP)
    p_lo = ordered_sum(_pv(amounts, expo, freq, lo))
    p_hi = ordered_sum(_pv(amounts, expo, freq, hi))
    in_range = np.isfinite(target) & (target > 0) & (target < p_lo) & (target > p_hi)
    y = np.full(freq.size, np.nan)
    conv = np.zeros(freq.size, dtype=bool)
    iters = np.zeros(freq.size, dtype=np.int64)
    sel = np.flatnonzero(in_range)
    if sel.size:
        a, e, f, t = amounts[:, sel], expo[:, sel], freq[sel], target[sel]
        # Initial guess: a zero-coupon paying sum(CF) at the CF-weighted horizon.
        total = ordered_sum(a)
        horizon = ordered_sum(a * e) / total
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            guess = f * (np.power(total / t, 1.0 / horizon) - 1.0)
        span = hi[sel] - lo[sel]
        guess = np.clip(np.where(np.isfinite(guess), guess, 0.05), lo[sel] + 1e-9 * span, hi[sel] - 1e-9 * span)
        ys, cs, its = _safeguarded_newton(_price_deriv, lo[sel], hi[sel], guess, t, (a, e, f), tol, max_iter)
        y[sel], conv[sel], iters[sel] = ys, cs, its
    return y, conv, iters, in_range


# --------------------------------------------------------------------------- #
# Batch-level API
# --------------------------------------------------------------------------- #
def dirty_price(batch: BondBatch, y: FloatArray) -> FloatArray:
    """Dirty price per 100 face for yields ``y`` (decimal, shape (N,))."""
    y = np.asarray(y, dtype=float)
    out = np.empty(batch.size)
    for blk in batch.blocks:
        out[blk.rows] = ordered_sum(_pv(blk.amounts, blk.expo, blk.freq, y[blk.rows]))
    return out


def price_and_derivative(batch: BondBatch, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    y = np.asarray(y, dtype=float)
    price, deriv = np.empty(batch.size), np.empty(batch.size)
    for blk in batch.blocks:
        price[blk.rows], deriv[blk.rows] = _price_deriv(blk.amounts, blk.expo, blk.freq, y[blk.rows])
    return price, deriv


@dataclass(frozen=True)
class Analytics:
    dirty: FloatArray
    clean: FloatArray
    accrued: FloatArray
    ytm: FloatArray
    macaulay_duration: FloatArray
    modified_duration: FloatArray
    convexity: FloatArray
    dv01: FloatArray  # price change per 1bp, per 100 face (positive for long bonds)
    elasticity: FloatArray  # (dP/P) / (dy/y) = -D_mod * y


def analytics(batch: BondBatch, y: FloatArray) -> Analytics:
    """Full analytic risk set from yields (closed-form derivatives, no bumping)."""
    y = np.asarray(y, dtype=float)
    price, s1, s2 = np.empty(batch.size), np.empty(batch.size), np.empty(batch.size)
    for blk in batch.blocks:
        pv = _pv(blk.amounts, blk.expo, blk.freq, y[blk.rows])
        pve = pv * blk.expo
        price[blk.rows] = ordered_sum(pv)
        s1[blk.rows] = ordered_sum(pve)  # sum PV * E
        s2[blk.rows] = ordered_sum(pve * (blk.expo + 1.0))  # sum PV * E(E+1)
    base = batch.freq * (1.0 + y / batch.freq)  # f * (1 + y/f)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        macaulay = s1 / batch.freq / price
        dprice = -s1 / base
        modified = -dprice / price
        convexity = s2 / (base * base) / price
    return Analytics(
        dirty=price,
        clean=price - batch.accrued,
        accrued=batch.accrued.copy(),
        ytm=y.copy(),
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=-dprice * 1e-4,
        elasticity=-modified * y,
    )


@dataclass(frozen=True)
class SolveResult:
    value: FloatArray
    converged: np.ndarray  # bool
    iterations: np.ndarray  # int
    in_range: np.ndarray  # bool: target attainable inside the supported range


def solve_yield(
    batch: BondBatch,
    target_dirty: FloatArray,
    mask: np.ndarray | None = None,
    tol: float = PRICE_RTOL,
    max_iter: int = MAX_ITER,
) -> SolveResult:
    """Yield-to-maturity from dirty price for every bond (or only ``mask``-ed ones)."""
    target = np.asarray(target_dirty, dtype=float)
    n = batch.size
    y = np.full(n, np.nan)
    conv = np.zeros(n, dtype=bool)
    iters = np.zeros(n, dtype=np.int64)
    in_range = np.zeros(n, dtype=bool)
    for blk in batch.blocks:
        cols = np.arange(blk.rows.size) if mask is None else np.flatnonzero(mask[blk.rows])
        if cols.size == 0:
            continue
        full = cols.size == blk.rows.size
        a = blk.amounts if full else blk.amounts[:, cols]
        e = blk.expo if full else blk.expo[:, cols]
        f = blk.freq if full else blk.freq[cols]
        rows = blk.rows[cols]
        y[rows], conv[rows], iters[rows], in_range[rows] = _solve_yield_block(a, e, f, target[rows], tol, max_iter)
    return SolveResult(y, conv & in_range, iters, in_range)
