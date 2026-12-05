"""Kernel guarantees: batch invariance, determinism, precision, solver robustness."""

from __future__ import annotations

import datetime as dt

import numpy as np

from bondengine.bond import FixedRateBond
from bondengine.cashflows import compile_profile
from bondengine.kernel import BondBatch, analytics, dirty_price, ordered_sum, solve_yield
from bondengine.precision import reference_dirty_price
from bondengine.synthetic import DEFAULT_AS_OF, _random_bond


def _universe(n: int, seed: int = 99):
    rng = np.random.default_rng(seed)
    bonds = [FixedRateBond.from_mapping(_random_bond(rng, i, seed, DEFAULT_AS_OF)) for i in range(n)]
    profiles = [compile_profile(b, DEFAULT_AS_OF) for b in bonds]
    return profiles, rng.uniform(0.0, 0.2, n)


PROFILES, YIELDS = _universe(3000)
BATCH = BondBatch.from_profiles(PROFILES)


def test_bucketing_covers_every_bond_exactly_once() -> None:
    rows = np.concatenate([b.rows for b in BATCH.blocks])
    assert sorted(rows.tolist()) == list(range(len(PROFILES)))
    assert BATCH.padded_cells < 2 * int(BATCH.count.sum())


def test_batch_invariance_bitwise() -> None:
    """A bond priced alone == the same bond inside a large mixed batch, bit for bit."""
    full = analytics(BATCH, YIELDS)
    for i in range(0, len(PROFILES), 97):
        alone = analytics(BondBatch.from_profiles([PROFILES[i]]), YIELDS[i : i + 1])
        assert alone.dirty[0] == full.dirty[i]
        assert alone.modified_duration[0] == full.modified_duration[i]
        assert alone.convexity[0] == full.convexity[i]


def test_solver_batch_invariance_bitwise() -> None:
    target = dirty_price(BATCH, YIELDS)
    full = solve_yield(BATCH, target)
    assert full.converged.all()
    for i in range(0, len(PROFILES), 131):
        alone = solve_yield(BondBatch.from_profiles([PROFILES[i]]), target[i : i + 1])
        assert alone.value[0] == full.value[i]
        assert alone.iterations[0] == full.iterations[i]


def test_repeat_runs_bitwise_identical() -> None:
    a1, a2 = analytics(BATCH, YIELDS), analytics(BATCH, YIELDS)
    for f in ("dirty", "clean", "modified_duration", "convexity", "dv01"):
        assert np.array_equal(getattr(a1, f), getattr(a2, f))


def test_float64_error_vs_50_digit_reference() -> None:
    worst = 0.0
    for i in range(0, len(PROFILES), 23):
        single = BondBatch.from_profiles([PROFILES[i]])
        blk = single.blocks[0]
        ref = reference_dirty_price(blk.amounts[:, 0], blk.expo[:, 0], blk.freq[0], YIELDS[i])
        ours = dirty_price(single, YIELDS[i : i + 1])[0]
        worst = max(worst, abs(float(ref) - ours) / float(ref))
    assert worst < 1e-13


def test_ordered_sum_paths_agree_bitwise() -> None:
    rng = np.random.default_rng(3)
    m = rng.normal(size=(300, 3)) * 10.0 ** rng.integers(-8, 8, size=(300, 3))
    narrow = ordered_sum(m)  # scalar path (n <= 4)
    wide = ordered_sum(np.hstack([m, np.zeros((300, 5))]))[:3]  # vector path
    assert np.array_equal(narrow, wide)


def test_solver_flags_unattainable_targets_without_poisoning_batch() -> None:
    target = dirty_price(BATCH, YIELDS)
    target[5] = np.nan
    target[6] = -1.0
    target[7] = np.inf
    res = solve_yield(BATCH, target)
    assert not res.in_range[[5, 6, 7]].any()
    assert np.isnan(res.value[[5, 6, 7]]).all()
    others = np.setdiff1d(np.arange(len(PROFILES)), [5, 6, 7])
    assert res.converged[others].all()
    assert np.allclose(res.value[others], YIELDS[others], atol=1e-9)


def test_masked_solve_touches_only_masked_rows() -> None:
    target = dirty_price(BATCH, YIELDS)
    mask = np.zeros(len(PROFILES), dtype=bool)
    mask[::3] = True
    res = solve_yield(BATCH, target, mask=mask)
    assert res.converged[mask].all()
    assert np.isnan(res.value[~mask]).all()


def test_settlement_day_by_day_accrual_progression() -> None:
    bond = FixedRateBond.from_mapping({
        "bond_id": "P", "issue_date": "2024-01-15", "maturity_date": "2029-01-15",
        "coupon_rate_pct": 7.5, "frequency": 2, "day_count": "ACT/ACT-ICMA", "calendar": "NULL",
    })
    acc = [compile_profile(bond, dt.date(2024, 1, 15) + dt.timedelta(days=d)).accrued for d in range(182)]
    assert acc[0] == 0.0
    assert all(b > a for a, b in zip(acc, acc[1:]))
    assert acc[-1] < 3.75
