"""API skeleton tests for health and OpenAPI docs."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    """GET /health should return status ok and service name."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "inkarier-ai"}


def test_swagger_docs_available() -> None:
    """Swagger UI and OpenAPI schema endpoints should be reachable."""
    docs_response = client.get("/docs")
    assert docs_response.status_code == 200

    openapi_response = client.get("/openapi.json")
    assert openapi_response.status_code == 200
    assert openapi_response.json()["info"]["title"] == "INKARIER STAR Evidence Extractor"
