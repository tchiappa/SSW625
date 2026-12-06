"""Tests for OUR controller (not the supplied sample programs). Uses a scripted fake model; no API calls."""
import pytest

from buddy import controller
from buddy.controller import (DEFAULT_TASK, LAST_CALL_NOTE, MAX_MODEL_CALLS, MAX_TASK_CHARS,
                              MAX_TOOL_CALLS, run_investigation)
from buddy.llm import ModelError, ModelReply, ToolCall

REPORT = {"key_requirement": "divide(7, 2) must return 3.5", "finding": "f",
          "next_step": "n", "limitation": "l"}


def call(name, **args):
    return ToolCall(name=name, args=args, call_id=name)


def inspect(case="calculator"):
    return ModelReply(calls=[call("inspect_case", case_id=case, reason="read it")])


def checks(case="calculator"):
    return ModelReply(calls=[call("run_checks", case_id=case, reason="run it")])


def report(**overrides):
    return ModelReply(calls=[call("submit_report", **{**REPORT, **overrides})])


class FakeSession:
    model_name = "fake-model"

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def send(self, text=None, tool_responses=()):
        self.sent.append({"text": text, "responses": list(tool_responses)})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def run(replies, case="calculator", task=None):
    session = FakeSession(replies)
    result = run_investigation(case, task, lambda prompt, decls: session)
    return result, session


def test_normal_calculator_run_completes_with_real_evidence():
    result, session = run([inspect(), checks(), report()])
    assert result.outcome == "complete"
    assert (result.model_calls, result.tool_calls) == (3, 2)
    assert result.evidence["run_checks"]["status"] == "not_passed"
    assert "assert 3 == 3.5" in result.evidence["run_checks"]["output"]
    assert result.interpretation == REPORT
    # The real tool result reached the model before the report.
    sent_result = session.sent[2]["responses"][0].payload["result"]
    assert sent_result["status"] == "not_passed"


def test_working_case_reports_passed_status():
    result, _ = run([inspect("task_counter"), checks("task_counter"), report()], case="task_counter")
    assert result.outcome == "complete"
    assert result.evidence["run_checks"]["status"] == "passed"


def test_report_before_evidence_is_rejected_and_sent_back():
    result, session = run([report(), inspect(), checks(), report()])
    assert result.outcome == "complete"
    rejected = result.trace[0]
    assert rejected.kind == "rejected" and "inspect_case and run_checks" in rejected.result
    assert "error" in session.sent[1]["responses"][0].payload


def test_report_in_same_turn_as_tools_is_rejected():
    both = ModelReply(calls=inspect().calls + checks().calls + report().calls)
    result, _ = run([both, report()])
    assert result.outcome == "complete"
    assert result.model_calls == 2
    assert any("same turn" in s.result for s in result.trace)


def test_other_case_is_rejected_and_not_executed():
    result, _ = run([inspect("task_counter"), inspect(), checks(), report()])
    assert result.outcome == "complete"
    assert result.tool_calls == 2
    assert "locked to case 'calculator'" in result.trace[0].result


def test_unknown_tool_is_rejected():
    result, _ = run([ModelReply(calls=[call("delete_files", case_id="calculator")]),
                     inspect(), checks(), report()])
    assert result.trace[0].kind == "rejected" and "Unknown tool" in result.trace[0].result
    assert result.outcome == "complete"


def test_text_only_reply_is_treated_as_malformed():
    result, _ = run([ModelReply(text="Looks fine to me!"), inspect(), checks(), report()])
    assert result.trace[0].kind == "rejected"
    assert result.outcome == "complete"


def test_empty_report_fields_are_rejected():
    result, _ = run([inspect(), checks(), report(finding=" "), report()])
    assert any("finding" in s.result for s in result.trace if s.kind == "rejected")
    assert result.outcome == "complete"


def test_limits_stop_the_run_as_incomplete():
    result, session = run([inspect()] * 10)
    assert result.model_calls == MAX_MODEL_CALLS
    assert result.tool_calls == MAX_TOOL_CALLS
    assert result.outcome == "incomplete"
    assert result.interpretation is None
    assert result.trace[-1].kind == "stopped"


def test_last_call_warning_is_sent_on_final_model_call():
    _, session = run([inspect()] * 10)
    assert LAST_CALL_NOTE in session.sent[-1]["text"]
    assert all(LAST_CALL_NOTE not in (s["text"] or "") for s in session.sent[:-1])


def test_timeout_is_not_test_evidence(monkeypatch):
    monkeypatch.setitem(controller.TOOL_FUNCTIONS, "run_checks",
                        lambda c: {"case_id": c, "status": "timeout", "output": "Test run timed out."})
    result, _ = run([inspect(), checks(), report(), report(), report()])
    assert result.outcome == "incomplete"
    assert "timed out" in result.trace[1].result
    assert "run_checks" in result.trace[-1].result


def test_tool_crash_is_recorded_as_tool_problem(monkeypatch):
    def boom(case_id):
        raise RuntimeError("disk on fire")
    monkeypatch.setitem(controller.TOOL_FUNCTIONS, "inspect_case", boom)
    result, _ = run([inspect(), checks(), report(), report(), report()])
    assert result.trace[0].kind == "error"
    assert "not evidence about the program" in result.trace[0].result
    assert result.outcome == "incomplete"


def test_model_error_mid_run_is_reported_honestly():
    result, _ = run([inspect(), ModelError("quota", "Quota used up.")])
    assert result.outcome == "model_error"
    assert result.error_kind == "quota"
    assert result.interpretation is None


def test_missing_key_is_reported_without_calling_model():
    def factory(prompt, decls):
        raise ModelError("missing_key", "No key.")
    result = run_investigation("calculator", None, factory)
    assert result.outcome == "model_error" and result.error_kind == "missing_key"


def test_unsupported_case_never_reaches_model():
    def factory(prompt, decls):
        raise AssertionError("model should not be created")
    for case in ("average", "../etc", ""):
        assert run_investigation(case, None, factory).outcome == "invalid_case"


@pytest.mark.parametrize("task,expected", [
    (None, DEFAULT_TASK), ("   ", DEFAULT_TASK), ("x" * 900, "x" * MAX_TASK_CHARS),
])
def test_task_text_is_cleaned(task, expected):
    result, _ = run([inspect(), checks(), report()], task=task)
    assert result.task == expected
