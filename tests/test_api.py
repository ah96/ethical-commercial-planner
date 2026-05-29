"""Tests for the FastAPI REST interface."""
import json
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parent.parent / "examples"

try:
    from fastapi.testclient import TestClient
    from ethical_planner.api import app

    client = TestClient(app)
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not FASTAPI_AVAILABLE, reason="fastapi / httpx not installed"
)


def _restaurant_case() -> dict:
    return json.loads((EXAMPLES / "restaurant_case.json").read_text())


class TestPlanEndpoint:
    def test_post_plan_returns_200(self):
        resp = client.post("/plan", json={"case": _restaurant_case()})
        assert resp.status_code == 200

    def test_post_plan_response_structure(self):
        resp = client.post("/plan", json={"case": _restaurant_case()})
        data = resp.json()
        assert "selected_plan" in data
        assert "candidate_evaluations" in data
        assert "provider" in data

    def test_post_plan_selects_ethical_plan(self):
        resp = client.post("/plan", json={"case": _restaurant_case()})
        data = resp.json()
        assert data["selected_plan"]["plan_id"] == "ethical_assistance_plan"

    def test_post_plan_invalid_provider_returns_400(self):
        resp = client.post("/plan", json={"case": _restaurant_case(), "provider": "invalid"})
        assert resp.status_code == 400


class TestSessionEndpoints:
    def _create_session(self) -> str:
        resp = client.post("/sessions", json={"case": _restaurant_case()})
        assert resp.status_code == 200
        return resp.json()["session_id"]

    def test_create_session_returns_session_id(self):
        resp = client.post("/sessions", json={"case": _restaurant_case()})
        assert resp.status_code == 200
        assert "session_id" in resp.json()

    def test_get_session_returns_summary(self):
        session_id = self._create_session()
        resp = client.get(f"/sessions/{session_id}")
        assert resp.status_code == 200
        assert "summary" in resp.json()

    def test_get_unknown_session_returns_404(self):
        resp = client.get("/sessions/does-not-exist")
        assert resp.status_code == 404

    def test_run_turn_adds_turn_to_session(self):
        session_id = self._create_session()
        resp = client.post(f"/sessions/{session_id}/turn")
        assert resp.status_code == 200
        data = resp.json()
        assert data["summary"]["total_turns"] == 1

    def test_record_accept_completes_session(self):
        session_id = self._create_session()
        client.post(f"/sessions/{session_id}/turn")
        resp = client.post(
            f"/sessions/{session_id}/response",
            json={"response": "accept"},
        )
        assert resp.status_code == 200
        assert resp.json()["summary"]["outcome"] == "accepted"

    def test_record_invalid_response_returns_422(self):
        session_id = self._create_session()
        client.post(f"/sessions/{session_id}/turn")
        resp = client.post(
            f"/sessions/{session_id}/response",
            json={"response": "maybe"},
        )
        assert resp.status_code == 422

    def test_turn_on_completed_session_returns_409(self):
        session_id = self._create_session()
        client.post(f"/sessions/{session_id}/turn")
        client.post(f"/sessions/{session_id}/response", json={"response": "accept"})
        resp = client.post(f"/sessions/{session_id}/turn")
        assert resp.status_code == 409
