"""CSV ingestion and output. Units live in column names (``*_pct``).

Input files (see ``data/sample`` and README for full schemas):

* ``term_sheets.csv``  one row per bond (static data)
* ``quotes.csv``       market quotes: bond_id, settlement_date|trade_date, quote_type, value
* ``zero_curve.csv``   optional: tenor|years, zero_rate_pct (continuous compounding)
* ``trades.csv``       optional: bond_id, clean_price, quantity (demand elasticity)

Every malformed row is captured as an error *for that row*; ingestion never
aborts a whole file because of one bad record.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
from typing import Iterable

from .bond import FixedRateBond
from .dates import parse_optional_date
from .engine import PricingResult, Quote, parse_quote_type


def read_term_sheets(path: str | Path) -> tuple[dict[str, FixedRateBond], dict[str, str]]:
    """Returns (valid bonds by id, error message by id for invalid/duplicate rows)."""
    bonds: dict[str, FixedRateBond] = {}
    errors: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for line_no, row in enumerate(csv.DictReader(fh), start=2):
            bond_id = (row.get("bond_id") or "").strip() or f"<line {line_no}>"
            if bond_id in bonds or bond_id in errors:
                # Ambiguous reference data: refuse to price either version.
                bonds.pop(bond_id, None)
                errors[bond_id] = f"duplicate bond_id {bond_id!r} in term sheets (line {line_no})"
                continue
            try:
                bonds[bond_id] = FixedRateBond.from_mapping(row)
            except (ValueError, TypeError, OverflowError) as exc:
                errors[bond_id] = f"line {line_no}: {exc}"
    return bonds, errors


def read_quotes(path: str | Path) -> list[Quote]:
    quotes: list[Quote] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for line_no, row in enumerate(csv.DictReader(fh), start=2):
            bond_id = (row.get("bond_id") or "").strip()
            raw_value = (row.get("value") or "").strip()
            try:
                value = float(raw_value)
            except ValueError:
                value = math.nan
            try:
                if not bond_id:
                    raise ValueError("missing bond_id")
                qtype = parse_quote_type(row.get("quote_type", ""))
                if not raw_value:
                    raise ValueError("missing value")
                if math.isnan(value) and raw_value.lower() != "nan":
                    raise ValueError(f"value {raw_value!r} is not numeric")
                quotes.append(
                    Quote(
                        bond_id,
                        qtype,
                        value,
                        settlement_date=parse_optional_date(row.get("settlement_date")),
                        trade_date=parse_optional_date(row.get("trade_date")),
                    )
                )
            except ValueError as exc:
                quotes.append(Quote(bond_id, None, value, error=f"line {line_no}: {exc}"))
    return quotes


def read_trades(path: str | Path) -> dict[str, tuple[list[float], list[float]]]:
    data: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                p, q = float(row["clean_price"]), float(row["quantity"])
            except (KeyError, TypeError, ValueError):
                continue  # malformed trade prints are skipped (counted by caller via totals)
            if math.isfinite(p) and math.isfinite(q) and p > 0 and q > 0:
                prices, qtys = data[row["bond_id"].strip()]
                prices.append(p)
                qtys.append(q)
    return dict(data)


def _fmt(value: object) -> object:
    # repr() of a float is the shortest string that round-trips exactly:
    # output files are lossless and byte-for-byte deterministic.
    if isinstance(value, float):
        return "" if math.isnan(value) else repr(value)
    return value


RESULT_COLUMNS = [f.name for f in fields(PricingResult)]


def write_results(path: str | Path, results: Iterable[PricingResult]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in results:
            writer.writerow({k: _fmt(v) for k, v in r.to_dict().items()})


def write_rows(path: str | Path, columns: list[str], rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in columns})
