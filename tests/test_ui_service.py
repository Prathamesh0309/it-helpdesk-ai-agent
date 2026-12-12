import asyncio
import json
from datetime import date, timedelta
from types import SimpleNamespace

import config
import orchestrator
import ui_service as svc
from tests.test_orchestrator import GOOD, WEAK, FakeSession


def turn(monkeypatch, chunks, decision, query="my laptop is broken"):
    monkeypatch.setattr(orchestrator, "retrieve", lambda q, h: chunks)
    monkeypatch.setattr(orchestrator, "generate_answer", lambda q, c, h: "kb answer")
    monkeypatch.setattr(orchestrator, "decide_actions", lambda q, a, h: dict(decision))
    session = FakeSession()
    return session, asyncio.run(orchestrator.run_turn(session, query, "Asha", []))


def test_run_turn_returns_the_whole_story(monkeypatch):
    chunks = [{"text": "t", "source": "vpn.txt", "title": "VPN drops", "score": 0.81, "id": "x"}]
    decision = {"needs_ticket": True, "ticket_priority": "high", "needs_slack": False, "reasoning": "needs a human"}
    session, result = turn(monkeypatch, chunks, decision)
    assert result["answer"] == "kb answer" and "Actions Taken" in result["final_response"]
    assert result["answered_from_kb"] is True
    assert result["sources"][0] == {"source": "vpn.txt", "title": "VPN drops", "score": 0.81, "bm25": None, "text": "t"}
    assert [a["tool"] for a in result["actions"]] == ["create_ticket"]
    assert result["actions"][0]["args"]["priority"] == "high"
    assert set(result["timings_ms"]) == {"retrieve", "answer", "decide"}
    assert result["relevance_threshold"] == config.MIN_RELEVANCE


def test_weak_retrieval_is_reported_as_escalation(monkeypatch):
    _, result = turn(monkeypatch, WEAK, {"needs_ticket": False, "needs_slack": False, "reasoning": "ok"})
    assert result["answered_from_kb"] is False
    assert "below" in svc.guardrail_summary(result)


def test_guardrail_summary_when_answered(monkeypatch):
    _, result = turn(monkeypatch, GOOD, {"needs_ticket": False, "needs_slack": False, "reasoning": "ok"})
    assert "answered from the knowledge base" in svc.guardrail_summary(result)


def test_source_rows_flag_keyword_matches():
    result = {"sources": [{"source": "a.pdf", "title": "Sick Leave", "score": 0.7, "bm25": 3.2, "text": ""},
                          {"source": "b.txt", "title": "VPN", "score": None, "bm25": 1.0, "text": ""}]}
    rows = svc.source_rows(result)
    assert rows[0]["Similarity"] == "0.70" and rows[0]["Keyword match"] is True
    assert rows[1]["Similarity"] == "keyword only"


def test_ticket_ids_come_only_from_successful_create_calls():
    result = {"actions": [
        {"tool": "create_ticket", "args": {}, "result": json.dumps({"success": True, "ticket_id": "TKT-AAA111"})},
        {"tool": "check_ticket_status", "args": {}, "result": json.dumps({"success": True, "ticket_id": "TKT-BBB222"})},
        {"tool": "create_ticket", "args": {}, "result": "not json"},
    ]}
    assert svc.ticket_ids(result) == ["TKT-AAA111"]


def test_load_tickets_hides_other_sessions(monkeypatch, tmp_path):
    import mcp_server
    store = tmp_path / "tickets.json"
    store.write_text(json.dumps({
        "TKT-A": {"id": "TKT-A", "created_at": "2026-01-01 10:00:00"},
        "TKT-B": {"id": "TKT-B", "created_at": "2026-01-02 10:00:00"},
        "TKT-C": {"id": "TKT-C", "created_at": "2026-01-03 10:00:00"},
    }))
    monkeypatch.setattr(mcp_server, "TICKETS_FILE", str(store))
    assert [t["id"] for t in svc.load_tickets(["TKT-A", "TKT-B"])] == ["TKT-B", "TKT-A"]


def test_limiter_caps_each_session():
    limiter = svc.UsageLimiter(per_session=2, per_day=100)
    assert limiter.try_acquire(0)[0] and limiter.try_acquire(1)[0]
    allowed, reason = limiter.try_acquire(2)
    assert not allowed and "2-message limit" in reason


def test_limiter_caps_the_day_and_resets_tomorrow():
    clock = {"d": date(2026, 12, 11)}
    limiter = svc.UsageLimiter(per_session=99, per_day=2, today=lambda: clock["d"])
    assert limiter.try_acquire(0)[0] and limiter.try_acquire(0)[0]
    assert not limiter.try_acquire(0)[0]
    clock["d"] += timedelta(days=1)
    assert limiter.try_acquire(0)[0]


def test_denied_messages_do_not_count_against_the_day():
    limiter = svc.UsageLimiter(per_session=1, per_day=5)
    limiter.try_acquire(0)
    limiter.try_acquire(1)  # denied
    assert limiter.used_today == 1


def test_per_request_key_is_used_and_then_dropped(monkeypatch):
    seen = []

    class FakeClient:
        def __init__(self, api_key):
            self.api_key = api_key
            self.models = SimpleNamespace(generate_content=lambda **kw: seen.append(api_key) or SimpleNamespace(usage_metadata=None))

    monkeypatch.setattr(config.genai, "Client", FakeClient)
    monkeypatch.setattr(config, "gemini_client", FakeClient("default-key"))
    with config.use_api_key("visitor-key"):
        config.generate("m", "hi")
    config.generate("m", "hi")
    assert seen == ["visitor-key", "default-key"]


def test_missing_key_gives_a_clear_error(monkeypatch):
    import pytest
    monkeypatch.setattr(config, "gemini_client", None)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config.get_client()


def test_handle_message_truncates_long_questions(monkeypatch):
    captured = {}

    async def fake_run(query, employee, history):
        captured["q"] = query
        return {"final_response": "ok"}

    monkeypatch.setattr(svc, "_run", fake_run)
    monkeypatch.setattr(svc, "ensure_index", lambda: False)
    svc.handle_message("x" * 2000, "Asha", [])
    assert len(captured["q"]) == svc.MAX_QUESTION_CHARS


def test_action_summaries_read_like_english():
    ok = json.dumps({"success": True, "ticket_id": "TKT-1", "status": "open"})
    assert svc.action_summary({"tool": "create_ticket", "args": {"priority": "high"}, "result": ok}) == "Opened ticket TKT-1 (high priority)"
    assert svc.action_summary({"tool": "check_ticket_status", "args": {}, "result": ok}) == "Checked ticket TKT-1: open"
    missing = json.dumps({"success": False})
    assert "not found" in svc.action_summary({"tool": "check_ticket_status", "args": {"ticket_id": "TKT-9"}, "result": missing})
    assert svc.action_summary({"tool": "notify_slack", "args": {"channel": "it-help", "urgency": "urgent"}, "result": ok}) == "Posted to #it-help (urgent)"
