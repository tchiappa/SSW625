"""Tests for the Gemini adapter's retry and fallback. Fake chats only; no API calls."""
from types import SimpleNamespace

import pytest
from google.genai import errors

from buddy import controller
from buddy.llm import GeminiSession, ModelError


def api_error(code):
    status = {503: "UNAVAILABLE", 504: "DEADLINE_EXCEEDED", 429: "RESOURCE_EXHAUSTED"}[code]
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": "fake", "status": status}})


def ok_response(name="inspect_case"):
    fc = SimpleNamespace(name=name, args={"case_id": "calculator", "reason": "r"}, id="1")
    return SimpleNamespace(function_calls=[fc], candidates=[])


class FakeChat:
    def __init__(self, model, outcomes):
        self.model = model
        self.outcomes = outcomes  # shared list, consumed in order
        self.sends = 0

    def send_message(self, parts):
        self.sends += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_session(monkeypatch, outcomes):
    chats = []

    def fake_make_chat(self, model):
        chat = FakeChat(model, outcomes)
        chats.append(chat)
        return chat

    monkeypatch.setattr(GeminiSession, "_make_chat", fake_make_chat)
    session = GeminiSession("fake-key", "prompt", controller.FUNCTION_DECLARATIONS,
                            model="primary", fallback_model="backup", retry_wait_seconds=0)
    return session, chats


def test_success_needs_no_retry(monkeypatch):
    session, chats = make_session(monkeypatch, [ok_response()])
    reply = session.send(text="go")
    assert reply.calls[0].name == "inspect_case"
    assert session.notes == [] and session.model_name == "primary"


def test_503_is_retried_once_then_succeeds(monkeypatch):
    session, chats = make_session(monkeypatch, [api_error(503), ok_response()])
    session.send(text="go")
    assert chats[0].sends == 2
    assert session.model_name == "primary"
    assert "retried once" in session.notes[0]


def test_first_call_switches_to_fallback_after_failed_retry(monkeypatch):
    session, chats = make_session(monkeypatch, [api_error(503), api_error(503), ok_response()])
    session.send(text="go")
    assert [c.model for c in chats] == ["primary", "backup"]
    assert session.model_name == "backup"
    assert "switched to backup" in session.notes[-1]


def test_504_on_first_call_switches_without_retry(monkeypatch):
    session, chats = make_session(monkeypatch, [api_error(504), ok_response()])
    session.send(text="go")
    assert chats[0].sends == 1
    assert session.model_name == "backup"


def test_no_model_switch_after_a_successful_call(monkeypatch):
    session, chats = make_session(monkeypatch, [ok_response(), api_error(503), api_error(503)])
    session.send(text="go")
    with pytest.raises(ModelError) as err:
        session.send(text="again")
    assert err.value.code == 503
    assert len(chats) == 1 and session.model_name == "primary"


def test_quota_error_is_not_retried_or_switched(monkeypatch):
    session, chats = make_session(monkeypatch, [api_error(429)])
    with pytest.raises(ModelError) as err:
        session.send(text="go")
    assert err.value.kind == "quota"
    assert len(chats) == 1 and chats[0].sends == 1


def test_fallback_also_failing_reports_error(monkeypatch):
    session, chats = make_session(monkeypatch, [api_error(503)] * 4)
    with pytest.raises(ModelError):
        session.send(text="go")
    assert [c.model for c in chats] == ["primary", "backup"]


def test_controller_shows_retry_and_switch_in_trace(monkeypatch):
    outcomes = [api_error(503), api_error(503), ok_response("inspect_case"),
                ok_response("run_checks"),
                SimpleNamespace(function_calls=[SimpleNamespace(
                    name="submit_report", id="3",
                    args={"key_requirement": "k", "finding": "f", "next_step": "n", "limitation": "l"})],
                    candidates=[])]
    session, _ = make_session(monkeypatch, outcomes)
    result = controller.run_investigation("calculator", None, lambda p, d: session)
    assert result.outcome == "complete"
    assert result.model_name == "backup"
    assert result.model_calls == 3
    notes = [s.result for s in result.trace if s.kind == "note"]
    assert len(notes) == 2 and "switched to backup" in notes[1]
