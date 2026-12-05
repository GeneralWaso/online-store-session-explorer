from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


VALID_SESSION = {
    "Administrative": 4,
    "Administrative_Duration": 120.0,
    "Informational": 1,
    "Informational_Duration": 45.0,
    "ProductRelated": 32,
    "ProductRelated_Duration": 1400.0,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_predict_valid_with_default_headers():
    with TestClient(app) as client:
        res = client.post("/api/predict", json={"session": VALID_SESSION, "threshold": 0.22})
        assert res.status_code == 200
        body = res.json()
        assert 0.0 <= body["purchase_likelihood"] <= 1.0
        assert isinstance(body["predicted_purchase"], bool)
        assert len(body["top_drivers"]) == 3
        assert "message" in body["counterfactual_hint"]


def test_predict_allows_zero_duration_with_positive_pages():
    payload = {**VALID_SESSION, "ProductRelated": 3, "ProductRelated_Duration": 0.0}
    with TestClient(app) as client:
        res = client.post("/api/predict", json={"session": payload})
        assert res.status_code == 200


def test_predict_rejects_nonzero_duration_when_zero_pages():
    payload = {**VALID_SESSION, "ProductRelated": 0, "ProductRelated_Duration": 120.0}
    with TestClient(app) as client:
        res = client.post("/api/predict", json={"session": payload})
        assert res.status_code == 422


def test_predict_rejects_leaky_fields():
    payload = {**VALID_SESSION, "PageValues": 45.0}
    with TestClient(app) as client:
        res = client.post("/api/predict", json={"session": payload})
        assert res.status_code == 422


def test_predict_rejects_negative_and_invalid_enums():
    bad_neg = {**VALID_SESSION, "ProductRelated": -1}
    bad_month = {**VALID_SESSION, "Month": "Jan"}
    with TestClient(app) as client:
        assert client.post("/api/predict", json={"session": bad_neg}).status_code == 422
        assert client.post("/api/predict", json={"session": bad_month}).status_code == 422


def test_read_endpoints_match_artifacts():
    with TestClient(app) as client:
        assert client.get("/api/samples").status_code == 200
        fp = client.get("/api/misclassified?error_type=FP").json()
        assert fp["exported_count"] == 25
        assert all(ex["error_type"] == "FP" for ex in fp["examples"])

        info = client.get("/api/model-info").json()
        assert info["holdout"]["n_test"] == 2441
        assert "Tier_2a_Production" in info["tier_definitions"]

        holdout = client.get("/api/holdout-predictions").json()
        assert holdout["count"] == 2441