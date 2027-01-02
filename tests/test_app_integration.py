"""Full-application integration tests for create_app() wiring across Parts 1-6."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ggmate.config import Settings
from ggmate.main import create_app


def test_create_app_full_wiring_all_adapters_rag_scheduler_and_local_llm(tmp_path: Path) -> None:
    """Verify full app startup/shutdown with local LLM (no api_key), RAG, Scheduler, and all adapters."""
    cfg = Settings.model_validate(
        {
            "storage": {
                "database_url": f"sqlite+aiosqlite:///{(tmp_path / 'integration.db').as_posix()}",
                "secret_key": "integration-test-secret",
            },
            "guard": {"owner_ids": ["owner_1"]},
            "adapters": {
                "mock_cli": {"enabled": True},
                "onebot_v11": {"enabled": True, "access_token": "ob-token"},
                "qq_official": {
                    "enabled": True,
                    "mode": "webhook",
                    "app_id": "10001",
                    "client_secret": "test-qq-secret-12345",
                },
                "wechat_keaimao": {"enabled": True, "api_token": "wc-token"},
            },
            "llm": {
                "api_key": "",
                "base_url": "http://localhost:11434/v1",
                "model": "qwen2.5:7b",
            },
            "rag": {"enabled": True, "backend": "memory"},
            "scheduler": {"enabled": True},
            "push_api": {"enabled": True, "token": "push-secret"},
        }
    )

    app = create_app(cfg)
    assert app.state.agent is not None
    assert app.state.router.ai_fallback_handler is not None
    assert app.state.scheduler._summarizer is not None
    assert "scheduler" in app.state.registry.services
    assert "knowledge_base" in app.state.registry.services

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert set(body["adapters"]) == {
            "mock_cli",
            "onebot_v11",
            "qq_official",
            "wechat_keaimao",
        }
        assert {
            "system",
            "hoyo_query",
            "dps_calc",
            "hoyo_checkin",
            "wiki_rag",
            "scheduler",
            "session_reset",
        } <= set(body["plugins"])
        assert {
            "query_player_panel",
            "query_realtime_note",
            "calculate_dps",
            "run_checkin",
            "kb_search",
            "set_reminder",
        } <= set(body["tools"])

        # Verify owner-only /kb and /remind commands work through the wired app
        kb_resp = client.post(
            "/api/v1/mock/message",
            json={
                "user_id": "owner_1",
                "channel_id": "dm_owner",
                "chat_type": "private",
                "text": "/kb add Furina Guide | Furina scales with Max HP and Golden Troupe.",
            },
        )
        assert kb_resp.status_code == 200
        assert "Added document 'Furina Guide'" in kb_resp.json()["reply"]["segments"][0]["text"]

        remind_resp = client.post(
            "/api/v1/mock/message",
            json={
                "user_id": "user_1",
                "channel_id": "dm_u1",
                "chat_type": "private",
                "text": "/remind 30m Check resin",
            },
        )
        assert remind_resp.status_code == 200
        assert "Reminder #" in remind_resp.json()["reply"]["segments"][0]["text"]

        new_resp = client.post(
            "/api/v1/mock/message",
            json={
                "user_id": "user_1",
                "channel_id": "dm_u1",
                "chat_type": "private",
                "text": "/new",
            },
        )
        assert new_resp.status_code == 200
        assert "新对话" in new_resp.json()["reply"]["segments"][0]["text"]

        # Verify /api/v1/send dispatches to mock_cli with valid Bearer token
        push_resp = client.post(
            "/api/v1/send",
            headers={"Authorization": "Bearer push-secret"},
            json={
                "platform": "mock_cli",
                "chat_type": "private",
                "channel_id": "dm_u1",
                "text": "Active push test",
            },
        )
        assert push_resp.status_code == 200
        assert push_resp.json()["ok"] is True


def test_create_app_qq_ws_mode_starts_gateway_in_lifespan(tmp_path: Path, monkeypatch) -> None:
    """Verify QQ Official WS mode triggers start_ws_gateway(bus) during FastAPI lifespan."""
    cfg = Settings.model_validate(
        {
            "storage": {
                "database_url": f"sqlite+aiosqlite:///{(tmp_path / 'qq_ws.db').as_posix()}",
            },
            "adapters": {
                "mock_cli": {"enabled": True},
                "qq_official": {
                    "enabled": True,
                    "mode": "ws",
                    "app_id": "10001",
                    "client_secret": "test-qq-secret-12345",
                },
            },
            "rag": {"enabled": False},
            "scheduler": {"enabled": False},
        }
    )

    app = create_app(cfg)
    called: list[object] = []

    def _fake_start_ws_gateway(bus, *, intents=1 << 25):  # type: ignore[no-untyped-def]
        called.append(bus)
        return None

    monkeypatch.setattr(app.state.qq_adapter, "start_ws_gateway", _fake_start_ws_gateway)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert called == [app.state.bus]
