import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration


def test_ready_reports_ok_with_real_database(db_client: TestClient) -> None:
    response = db_client.get("/api/v1/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "checks": {"database": True}}
