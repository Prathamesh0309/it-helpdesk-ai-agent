import os

from streamlit.testing.v1 import AppTest

import ui_service

APP = os.path.join(os.path.dirname(__file__), "..", "app.py")

RESULT = {
    "answer": "Set MTU to 1300.",
    "final_response": "Set MTU to 1300.\n\n--- Actions Taken ---\n• Ticket created: TKT-ABC123",
    "sources": [{"source": "vpn_and_accounts.txt", "title": "VPN keeps disconnecting", "score": 0.83, "bm25": 2.1, "text": "..."}],
    "answered_from_kb": True,
    "relevance_threshold": 0.62,
    "decision": {"reasoning": "Answer may not fully fix it."},
    "actions": [{"tool": "create_ticket", "args": {"priority": "medium"}, "result": '{"success": true, "ticket_id": "TKT-ABC123"}'}],
    "timings_ms": {"retrieve": 120, "answer": 900, "decide": 500},
}


def fresh():
    return AppTest.from_file(APP, default_timeout=30).run()


def test_app_loads_without_errors():
    at = fresh()
    assert not at.exception
    assert at.title[0].value == "IT Helpdesk Agent"


def test_asking_a_question_shows_answer_sources_and_ticket(monkeypatch):
    monkeypatch.setattr(ui_service, "handle_message", lambda *a, **k: RESULT)
    monkeypatch.setattr(ui_service, "load_tickets", lambda ids: [
        {"id": i, "priority": "medium", "status": "open", "issue": "q", "created_at": "2026-12-11 10:00:00"} for i in ids])
    at = fresh()
    at.chat_input[0].set_value("VPN keeps dropping").run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "Set MTU to 1300" in at.chat_message[1].markdown[0].value
    assert any("How the agent got there" in e.label for e in at.expander)
    assert any("Opened ticket TKT-ABC123" in x.value for x in at.success)
    assert "Actions Taken" not in at.chat_message[1].markdown[0].value
    assert at.session_state["tickets"] == ["TKT-ABC123"]


def test_shared_key_limit_is_enforced(monkeypatch):
    calls = []
    monkeypatch.setattr(ui_service, "handle_message", lambda *a, **k: calls.append(1) or RESULT)
    monkeypatch.setenv("DEMO_MESSAGES_PER_SESSION", "1")
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.session_state["shared_used"] = 99
    at.chat_input[0].set_value("hello").run()
    assert not calls
    assert any("limit" in w.value for w in at.warning)


def test_failures_are_shown_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("API key not valid")
    monkeypatch.setattr(ui_service, "handle_message", boom)
    at = fresh()
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert any("API key not valid" in e.value for e in at.error)
