from __future__ import annotations

import datetime as dt
import os

import pytest
from hypothesis import HealthCheck, settings

from bondengine.bond import FixedRateBond
from bondengine.daycount import DayCount

# "ci" keeps the container build fast; "deep" is for local stress runs:
#   HYPOTHESIS_PROFILE=deep pytest tests/test_invariants.py
settings.register_profile("ci", max_examples=150, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
settings.register_profile("deep", max_examples=5000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


def make_bond(**overrides) -> FixedRateBond:
    base = dict(
        bond_id="TEST",
        issue_date=dt.date(2020, 1, 15),
        maturity_date=dt.date(2030, 1, 15),
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCount.THIRTY_360,
        calendar="NULL",
    )
    base.update(overrides)
    return FixedRateBond(**base)


@pytest.fixture
def bond_30360() -> FixedRateBond:
    return make_bond()
