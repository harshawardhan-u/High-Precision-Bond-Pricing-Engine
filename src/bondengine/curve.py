"""Market zero curve and Z-spread pricing.

The curve is a set of pillars ``(t_i, r_i)``: ACT/365F year fractions and
continuously-compounded zero rates. Rates are interpolated linearly in ``t``
and extrapolated flat, so discount factors are positive, continuous and
deterministic for any horizon.

Z-spread ``z``: the constant spread (continuous compounding) over the curve
that reprices the bond, ``P = sum CF_j exp(-(r(t_j) + z) t_j)``. It is the
standard way to compare an issuer's bond with the sovereign (G-Sec) curve.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .kernel import BondBatch, SolveResult, _safeguarded_newton, ordered_sum

Z_FLOOR, Z_CAP = -0.5, 5.0
_TENOR = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([DWMY])\s*$", re.IGNORECASE)


def tenor_to_years(tenor: str) -> float:
    m = _TENOR.match(str(tenor))
    if not m:
        raise ValueError(f"invalid tenor {tenor!r}; expected e.g. 3M, 1Y, 10Y")
    n, unit = float(m.group(1)), m.group(2).upper()
    return {"D": n / 365.0, "W": 7 * n / 365.0, "M": n / 12.0, "Y": n}[unit]


@dataclass(frozen=True)
class ZeroCurve:
    times: np.ndarray
    rates: np.ndarray  # continuously compounded, decimal

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        r = np.asarray(self.rates, dtype=float)
        if t.ndim != 1 or t.shape != r.shape or t.size == 0:
            raise ValueError("curve needs matching, non-empty 1-D pillar arrays")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(r))):
            raise ValueError("curve pillars must be finite")
        if np.any(t <= 0) or np.any(np.diff(t) <= 0):
            raise ValueError("curve pillar times must be positive and strictly increasing")
        if np.any(r <= -0.5) or np.any(r >= 1.0):
            raise ValueError("curve zero rates outside (-50%, 100%)")
        object.__setattr__(self, "times", t)
        object.__setattr__(self, "rates", r)

    def zero_rate(self, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.times, self.rates)  # flat extrapolation at both ends

    def discount(self, t: np.ndarray) -> np.ndarray:
        return np.exp(-self.zero_rate(t) * t)

    @classmethod
    def from_csv(cls, path: str | Path) -> "ZeroCurve":
        """CSV with ``tenor`` (3M/1Y/...) or ``years``, and ``zero_rate_pct``."""
        times, rates = [], []
        with open(path, newline="", encoding="utf-8") as fh:
            for i, row in enumerate(csv.DictReader(fh), start=2):
                try:
                    t = float(row["years"]) if row.get("years") else tenor_to_years(row["tenor"])
                    r = float(row["zero_rate_pct"]) / 100.0
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}: line {i}: {exc}") from None
                if not (math.isfinite(t) and math.isfinite(r)):
                    raise ValueError(f"{path}: line {i}: non-finite pillar")
                times.append(t)
                rates.append(r)
        order = np.argsort(times, kind="stable")
        return cls(np.asarray(times)[order], np.asarray(rates)[order])


def _curve_price_deriv(amounts, t, r, z):
    with np.errstate(over="ignore", invalid="ignore"):
        pv = amounts * np.exp(-(r + z) * t)
        return ordered_sum(pv), -ordered_sum(pv * t)


def curve_dirty_price(batch: BondBatch, curve: ZeroCurve, z: np.ndarray | float = 0.0) -> np.ndarray:
    """Dirty price per 100 face discounting on the curve plus a parallel spread ``z``."""
    z = np.broadcast_to(np.asarray(z, dtype=float), (batch.size,))
    out = np.empty(batch.size)
    for blk in batch.blocks:
        t = blk.curve_times
        out[blk.rows] = _curve_price_deriv(blk.amounts, t, curve.zero_rate(t), z[blk.rows])[0]
    return out


def solve_z_spread(batch: BondBatch, curve: ZeroCurve, target_dirty: np.ndarray, tol: float = 1e-14, max_iter: int = 200) -> SolveResult:
    """Z-spread (decimal, continuous) that reprices each bond to ``target_dirty``."""
    target = np.asarray(target_dirty, dtype=float)
    n = batch.size
    z = np.full(n, np.nan)
    conv = np.zeros(n, dtype=bool)
    iters = np.zeros(n, dtype=np.int64)
    in_range = np.zeros(n, dtype=bool)
    for blk in batch.blocks:
        t = blk.curve_times
        r = curve.zero_rate(t)
        m = blk.rows.size
        lo, hi = np.full(m, Z_FLOOR), np.full(m, Z_CAP)
        tgt = target[blk.rows]
        p_lo = _curve_price_deriv(blk.amounts, t, r, lo)[0]
        p_hi = _curve_price_deriv(blk.amounts, t, r, hi)[0]
        ok = np.isfinite(tgt) & (tgt > 0) & (tgt < p_lo) & (tgt > p_hi)
        sel = np.flatnonzero(ok)
        rows = blk.rows[sel]
        in_range[blk.rows] = ok
        if sel.size == 0:
            continue
        zs, cs, its = _safeguarded_newton(
            _curve_price_deriv, lo[sel], hi[sel], np.zeros(sel.size), tgt[sel],
            (blk.amounts[:, sel], t[:, sel], r[:, sel]), tol, max_iter,
        )
        z[rows], conv[rows], iters[rows] = zs, cs, its
    return SolveResult(z, conv & in_range, iters, in_range)
