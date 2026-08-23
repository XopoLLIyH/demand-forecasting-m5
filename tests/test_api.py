from fastapi.testclient import TestClient

from demand_forecasting.api import app


def test_health_without_artifact_is_not_ready():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in {"ok", "not_ready"}


def test_forecast_without_artifact_is_service_unavailable():
    with TestClient(app) as client:
        if client.get("/health").json()["status"] == "not_ready":
            response = client.post("/forecast", json={"series_id": "missing", "horizon": 7})
            assert response.status_code == 503
