"""Arbitrary-precision reference evaluation and exact settlement arithmetic.

* :func:`reference_dirty_price` evaluates the same discounting formula as the
  float64 kernel with 50 significant digits (``decimal``). Feeding it the
  kernel's own inputs isolates the kernel's floating-point evaluation error;
  the test suite and benchmark report it (typically < 1e-14 relative).
* :func:`settlement_amount` turns a price into money. Money is never a float:
  the consideration is computed in ``Decimal`` and rounded once, half-even, to
  the paisa/cent.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Sequence


def reference_dirty_price(
    amounts: Sequence[float], expo: Sequence[float], freq: float, ytm: float, digits: int = 50
) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = digits
        log_base = (Decimal(1) + Decimal(ytm) / Decimal(freq)).ln()
        total = Decimal(0)
        for a, e in zip(amounts, expo):
            total += Decimal(a) * (-(Decimal(e) * log_base)).exp()
        return +total


def settlement_amount(dirty_price_per_100: float | Decimal, face_value: float | Decimal, quantity: int = 1) -> Decimal:
    """Cash consideration = dirty% x face x quantity, rounded half-even to 0.01."""
    if quantity < 0:
        raise ValueError("quantity must be non-negative")
    with localcontext() as ctx:
        ctx.prec = 34
        price = Decimal(str(dirty_price_per_100)) if isinstance(dirty_price_per_100, float) else Decimal(dirty_price_per_100)
        face = Decimal(str(face_value)) if isinstance(face_value, float) else Decimal(face_value)
        raw = price * face * Decimal(quantity) / Decimal(100)
        return raw.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
