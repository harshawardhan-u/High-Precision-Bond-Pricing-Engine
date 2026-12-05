"""Price elasticity of demand, estimated from observed trades / RFQ fills.

Model (constant elasticity):  ln Q = a + e * ln P + noise
OLS gives the elasticity ``e`` with a standard error and a 95% confidence
interval (Student-t quantile via a Cornish-Fisher expansion - no SciPy).

Bond prices move little in percentage terms, so elasticities are large in
magnitude. The desk-relevant number is the **yield semi-elasticity of demand**,
the % change in demand per 1bp move in yield. By the chain rule

    d lnQ / dy = e * (d lnP / dy) = -e * D_mod      (per unit yield)

so it links the demand model to the pricing engine's modified duration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

_Z975 = 1.959963984540054


def t_quantile_975(dof: int) -> float:
    """Two-sided 95% Student-t critical value (Cornish-Fisher, |err| < 1e-3 for dof >= 3)."""
    if dof <= 0:
        return math.inf
    if dof == 1:  # closed form (Cauchy): tan(pi * (p - 1/2))
        return math.tan(math.pi * 0.475)
    if dof == 2:  # closed form: (2p - 1) * sqrt(2 / (4p(1 - p)))
        return 0.95 * math.sqrt(2.0 / (4 * 0.975 * 0.025))
    z = _Z975
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    v = float(dof)
    return z + g1 / v + g2 / v**2 + g3 / v**3 + g4 / v**4


@dataclass(frozen=True)
class ElasticityEstimate:
    n_obs: int
    elasticity: float
    std_error: float
    ci95_low: float
    ci95_high: float
    r_squared: float

    def yield_semi_elasticity_per_bp(self, modified_duration: float) -> float:
        """% change in demand for a +1bp yield move (price falls, demand reacts)."""
        return -self.elasticity * modified_duration * 1e-4 * 100.0


def estimate_price_elasticity(prices: Sequence[float], quantities: Sequence[float]) -> ElasticityEstimate:
    p = np.asarray(prices, dtype=float)
    q = np.asarray(quantities, dtype=float)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("prices and quantities must be 1-D and the same length")
    if p.size < 3:
        raise ValueError("need at least 3 observations to estimate an elasticity")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        raise ValueError("prices and quantities must be finite")
    if np.any(p <= 0) or np.any(q <= 0):
        raise ValueError("prices and quantities must be strictly positive (log model)")
    x, y = np.log(p), np.log(q)
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    if sxx <= 1e-18:
        raise ValueError("prices do not vary; elasticity is not identifiable")
    beta = float(np.sum((x - xm) * (y - ym)) / sxx)
    alpha = ym - beta * xm
    resid = y - (alpha + beta * x)
    dof = p.size - 2
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - ym) ** 2))
    se = math.sqrt(sse / dof / sxx) if dof > 0 else math.inf
    tq = t_quantile_975(dof)
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    return ElasticityEstimate(int(p.size), beta, se, beta - tq * se, beta + tq * se, r2)
