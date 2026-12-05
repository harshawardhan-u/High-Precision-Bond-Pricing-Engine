"""Zero curve, Z-spread and demand-elasticity estimation."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

from bondengine.cashflows import compile_profile
from bondengine.curve import ZeroCurve, curve_dirty_price, solve_z_spread, tenor_to_years
from bondengine.daycount import DayCount
from bondengine.elasticity import estimate_price_elasticity, t_quantile_975
from bondengine.kernel import BondBatch

from conftest import make_bond

D = dt.date
FLAT = ZeroCurve(np.array([0.5, 30.0]), np.array([0.07, 0.07]))


def test_tenor_parsing() -> None:
    assert tenor_to_years("6M") == 0.5 and tenor_to_years("10Y") == 10.0
    with pytest.raises(ValueError):
        tenor_to_years("ten years")


def test_curve_validation() -> None:
    with pytest.raises(ValueError):
        ZeroCurve(np.array([1.0, 1.0]), np.array([0.05, 0.06]))
    with pytest.raises(ValueError):
        ZeroCurve(np.array([1.0]), np.array([np.nan]))


def test_flat_extrapolation_and_interpolation() -> None:
    c = ZeroCurve(np.array([1.0, 2.0]), np.array([0.05, 0.07]))
    assert c.zero_rate(np.array([0.1, 1.5, 9.0])).tolist() == pytest.approx([0.05, 0.06, 0.07])


def test_zero_coupon_on_flat_curve() -> None:
    bond = make_bond(coupon_rate=0.0, frequency=0, day_count=DayCount.ACT_365F)
    settle = D(2025, 1, 15)
    batch = BondBatch.from_profiles([compile_profile(bond, settle)])
    t = (D(2030, 1, 15) - settle).days / 365.0
    assert curve_dirty_price(batch, FLAT)[0] == pytest.approx(100 * math.exp(-0.07 * t), rel=1e-14)


def test_z_spread_recovers_known_spread() -> None:
    bond = make_bond(maturity_date=D(2040, 1, 15))
    batch = BondBatch.from_profiles([compile_profile(bond, D(2026, 3, 9))])
    for z in (-0.01, 0.0, 0.0123, 0.35):
        target = curve_dirty_price(batch, FLAT, z)
        res = solve_z_spread(batch, FLAT, target)
        assert res.converged[0]
        assert res.value[0] == pytest.approx(z, abs=1e-12)


def test_elasticity_recovers_true_parameter() -> None:
    rng = np.random.default_rng(42)
    true_e = -35.0
    p = 100 * (1 + rng.normal(0, 0.005, 400))
    q = 200 * (p / 100) ** true_e * np.exp(rng.normal(0, 0.1, 400))
    est = estimate_price_elasticity(p, q)
    assert est.ci95_low < true_e < est.ci95_high
    assert abs(est.elasticity - true_e) < 4 * est.std_error
    # Demand falls when yields fall? No - when yields RISE prices fall and demand
    # (with negative price elasticity) RISES; the semi-elasticity is positive.
    assert est.yield_semi_elasticity_per_bp(6.0) > 0


def test_elasticity_input_validation() -> None:
    with pytest.raises(ValueError):
        estimate_price_elasticity([100, 100, 100], [1, 2, 3])  # no price variation
    with pytest.raises(ValueError):
        estimate_price_elasticity([100, 101], [1, 2])  # too few points
    with pytest.raises(ValueError):
        estimate_price_elasticity([100, -1, 102], [1, 2, 3])


def test_t_quantiles() -> None:
    assert t_quantile_975(1) == pytest.approx(12.7062, abs=1e-4)
    assert t_quantile_975(2) == pytest.approx(4.3027, abs=1e-4)
    assert t_quantile_975(10) == pytest.approx(2.2281, abs=1e-3)
    assert t_quantile_975(1000) == pytest.approx(1.9623, abs=1e-3)
