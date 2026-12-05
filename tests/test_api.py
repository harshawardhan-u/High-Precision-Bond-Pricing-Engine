"""HTTP API contract tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from bondengine.api import app

client = TestClient(app)
TERM_SHEET = {
    "issue_date": "2024-01-15", "maturity_date": "2034-01-15", "coupon_rate_pct": 7.18,
    "frequency": 2, "day_count": "30/360", "calendar": "IN", "face_value": 100000,
}


def test_health_and_ui() -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert "Bond Pricing Engine" in client.get("/").text


def test_price_from_yield_then_back() -> None:
    r = client.post("/v1/price", json={"term_sheet": TERM_SHEET, "settlement_date": "2026-12-07", "quote_type": "YIELD_PCT", "value": 7.05, "quantity": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    clean = body["result"]["clean_price"]
    assert body["cashflows"][-1]["status"] == "redemption"
    assert len(body["price_yield_curve"]) > 10
    assert body["result"]["curve_clean_price"] is None  # NaN serialised as null, never invalid JSON
    back = client.post("/v1/price", json={"term_sheet": TERM_SHEET, "settlement_date": "2026-12-07", "quote_type": "CLEAN_PRICE", "value": clean})
    assert abs(back.json()["result"]["ytm_pct"] - 7.05) < 1e-9


def test_invalid_term_sheet_is_422_with_reason() -> None:
    bad = dict(TERM_SHEET, maturity_date="2020-01-01")
    r = client.post("/v1/price", json={"term_sheet": bad, "settlement_date": "2026-12-07", "value": 7.0})
    assert r.status_code == 422 and "maturity" in r.text


def test_unpriceable_quote_is_422_with_code() -> None:
    r = client.post("/v1/price", json={"term_sheet": TERM_SHEET, "settlement_date": "2040-01-01", "value": 7.0})
    assert r.status_code == 422 and r.json()["detail"]["error_code"] == "SETTLEMENT_OUT_OF_RANGE"


def test_batch_endpoint_isolates_errors() -> None:
    r = client.post("/v1/price/batch", json={
        "term_sheets": [dict(TERM_SHEET, bond_id="A"), dict(TERM_SHEET, bond_id="B", frequency=3)],
        "quotes": [
            {"bond_id": "A", "quote_type": "YIELD_PCT", "value": 7.0, "settlement_date": "2026-12-07"},
            {"bond_id": "B", "quote_type": "YIELD_PCT", "value": 7.0, "settlement_date": "2026-12-07"},
            {"bond_id": "A", "quote_type": "CLEAN_PRICE", "value": 99.5, "trade_date": "2026-12-04"},
        ],
    })
    res = r.json()["results"]
    assert [x["status"] for x in res] == ["OK", "ERROR", "OK"]
    assert res[1]["error_code"] == "INVALID_TERM_SHEET"
    assert res[2]["settlement_date"] == "2026-12-07"  # T+1 from Friday skips the weekend


def test_elasticity_endpoint() -> None:
    r = client.post("/v1/elasticity", json={"prices": [99, 100, 101, 102], "quantities": [130, 100, 77, 60], "modified_duration": 6.5})
    body = r.json()
    assert body["price_elasticity"] < 0 and body["demand_change_pct_per_bp"] > 0
