"""End-to-end: CSV in -> analytics out, error isolation, determinism, out-of-sample data."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from bondengine.cli import main
from bondengine.pipeline import run_pipeline
from bondengine.synthetic import write_dataset

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_sample_data_end_to_end(tmp_path: Path) -> None:
    summary = run_pipeline(SAMPLE, tmp_path)
    quotes = _rows(SAMPLE / "quotes.csv")
    results = _rows(tmp_path / "analytics.csv")
    assert len(results) == len(quotes)  # one row per quote, always
    assert [int(r["row"]) for r in results] == list(range(len(quotes)))
    assert all(summary["invariants"].values())
    assert summary["outputs"]["ok"] > 0.98 * len(quotes) - 10
    assert json.loads((tmp_path / "summary.json").read_text())["outputs"]["rows"] == len(quotes)


@pytest.mark.parametrize("seed", [101, 202])
def test_out_of_sample_dataset_with_corruption(tmp_path: Path, seed: int) -> None:
    data_dir = tmp_path / "data"
    write_dataset(data_dir, n=300, seed=seed)
    summary = run_pipeline(data_dir, tmp_path / "out")
    results = _rows(tmp_path / "out" / "analytics.csv")
    errors = [r for r in results if r["status"] == "ERROR"]
    # Every injected bad row is reported with a reason; every clean row prices.
    assert {r["error_code"] for r in errors} >= {
        "INVALID_TERM_SHEET", "UNKNOWN_BOND", "NON_POSITIVE_PRICE", "NON_FINITE_VALUE",
        "SETTLEMENT_OUT_OF_RANGE", "BAD_INPUT_ROW", "PRICE_NOT_ATTAINABLE",
    }
    assert all(r["error"] for r in errors)
    assert summary["outputs"]["ok"] == 300
    assert all(summary["invariants"].values())


def test_output_files_are_byte_identical_across_runs(tmp_path: Path) -> None:
    run_pipeline(SAMPLE, tmp_path / "a")
    run_pipeline(SAMPLE, tmp_path / "b")
    for name in ("analytics.csv", "demand_elasticity.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_xirr_convention_run(tmp_path: Path) -> None:
    summary = run_pipeline(SAMPLE, tmp_path, convention="XIRR")
    assert summary["inputs"]["yield_convention"] == "XIRR"
    assert all(summary["invariants"].values())


def test_duplicate_bond_ids_are_refused(tmp_path: Path) -> None:
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    header = "bond_id,issue_date,maturity_date,coupon_rate_pct,frequency,day_count\n"
    (data_dir / "term_sheets.csv").write_text(
        header + "X,2024-01-01,2030-01-01,7,2,30/360\nX,2024-01-01,2031-01-01,8,2,30/360\nY,2024-01-01,2030-01-01,7,2,30/360\n"
    )
    (data_dir / "quotes.csv").write_text(
        "bond_id,trade_date,settlement_date,quote_type,value\nX,,2026-01-05,YIELD_PCT,7\nY,,2026-01-05,YIELD_PCT,7\n"
    )
    run_pipeline(data_dir, tmp_path / "o")
    res = _rows(tmp_path / "o" / "analytics.csv")
    assert res[0]["status"] == "ERROR" and "duplicate" in res[0]["error"]
    assert res[1]["status"] == "OK"


def test_cli_price_command(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        "price", "--issue", "2024-01-15", "--maturity", "2034-01-15", "--coupon-pct", "7.18",
        "--frequency", "2", "--day-count", "30/360", "--calendar", "NULL", "--settle", "2027-01-15", "--yield-pct", "7.18",
    ])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["status"] == "OK"
    assert abs(out["clean_price"] - 100.0) < 1e-9  # coupon == yield on a coupon date -> par
