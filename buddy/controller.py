"""The bounded agent loop.

The model only *requests* actions. This controller validates every request, runs the
supplied tools itself, records the trace, enforces the limits, and refuses to finish
until both tools have produced real evidence.
"""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import tools
from buddy.llm import ModelError, ToolResponse

SUPPORTED_CASES = ("calculator", "task_counter")
MAX_TOOL_CALLS = 4
MAX_MODEL_CALLS = 5
MAX_TASK_CHARS = 500
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."
REPORT_FIELDS = ("key_requirement", "finding", "next_step", "limitation")

TOOL_FUNCTIONS = {"inspect_case": tools.inspect_case, "run_checks": tools.run_checks}

_CASE_PARAM = {"type": "string", "enum": list(SUPPORTED_CASES),
               "description": "The case selected by the application."}
_REASON_PARAM = {"type": "string", "description": "One sentence: why you are taking this step."}
_TEXT = {"type": "string"}

# Our copy of the supplied tool descriptions (tools.TOOL_DESCRIPTIONS), limited to the
# supported cases and with a required reason, plus submit_report as the final-answer action.
FUNCTION_DECLARATIONS = [
    {
        "name": "inspect_case",
        "description": "Read a bundled classroom case's requirements, source, and tests.",
        "parameters": {"type": "object",
                       "properties": {"case_id": _CASE_PARAM, "reason": _REASON_PARAM},
                       "required": ["case_id", "reason"]},
    },
    {
        "name": "run_checks",
        "description": "Execute supplied tests for one bundled case and return actual pytest output.",
        "parameters": {"type": "object",
                       "properties": {"case_id": _CASE_PARAM, "reason": _REASON_PARAM},
                       "required": ["case_id", "reason"]},
    },
    {
        "name": "submit_report",
        "description": ("Finish the investigation and hand over your interpretation. "
                        "Only allowed after inspect_case and run_checks have returned results."),
        "parameters": {"type": "object",
                       "properties": {
                           "key_requirement": {**_TEXT, "description": "The written requirement most relevant to the result."},
                           "finding": {**_TEXT, "description": "The most important finding, 2-4 beginner-friendly sentences."},
                           "next_step": {**_TEXT, "description": "One concrete next step for the developer."},
                           "limitation": {**_TEXT, "description": "One honest limitation of this investigation."},
                       },
                       "required": list(REPORT_FIELDS)},
    },
]

LAST_CALL_NOTE = ("This is your last turn. Call submit_report now if you have results from "
                  "both inspect_case and run_checks.")


@dataclass
class TraceStep:
    number: int
    kind: str          # tool | report | rejected | error | stopped | note
    action: str
    reason: str
    result: str
    next: str


@dataclass
class RunResult:
    case_id: str
    task: str
    model_name: str
    started_at: str
    outcome: str = "incomplete"   # complete | incomplete | model_error | invalid_case
    trace: list = field(default_factory=list)
    evidence: dict = field(default_factory=lambda: {"inspect_case": None, "run_checks": None})
    interpretation: dict = None
    model_calls: int = 0
    tool_calls: int = 0
    error: str = None
    error_kind: str = None

    def to_dict(self):
        return asdict(self)


def clean_task(task):
    task = (task or "").strip()
    return task[:MAX_TASK_CHARS] if task else DEFAULT_TASK


def has_test_evidence(run):
    checks = run.evidence["run_checks"]
    return bool(checks) and checks.get("status") in ("passed", "not_passed")


def missing_evidence(run):
    missing = []
    if not run.evidence["inspect_case"]:
        missing.append("inspect_case")
    if not has_test_evidence(run):
        missing.append("run_checks")
    return missing


def run_investigation(case_id, task, session_factory, model_name="unknown"):
    """Run one bounded investigation.

    session_factory(system_prompt, function_declarations) -> ModelSession.
    Never raises for model or tool problems; they are recorded in the RunResult.
    """
    from buddy.persona import system_prompt

    task = clean_task(task)
    run = RunResult(case_id=case_id, task=task, model_name=model_name,
                    started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def step(kind, action, reason, result, next_):
        run.trace.append(TraceStep(len(run.trace) + 1, kind, action, reason, result, next_))

    if case_id not in SUPPORTED_CASES:
        run.outcome, run.error_kind = "invalid_case", "invalid_case"
        run.error = f"Unsupported case '{case_id}'. Choose one of: {', '.join(SUPPORTED_CASES)}."
        return run

    try:
        session = session_factory(system_prompt(), FUNCTION_DECLARATIONS)
        run.model_name = getattr(session, "model_name", model_name)
    except ModelError as exc:
        return _model_failed(run, exc, step)

    pending_text = (f"Case to investigate: {case_id}\n"
                    f'Visitor\'s request: """{task}"""\n'
                    "Begin the investigation.")
    pending_responses = []
    notes_shown = 0

    def show_service_notes():
        # Surface retries / model switches from the session so the trace stays honest.
        nonlocal notes_shown
        notes = getattr(session, "notes", [])
        for note in notes[notes_shown:]:
            step("note", "(model service)", "", note, "Continuing.")
        notes_shown = len(notes)
        run.model_name = getattr(session, "model_name", run.model_name)

    while run.model_calls < MAX_MODEL_CALLS:
        if MAX_MODEL_CALLS - run.model_calls == 1:
            pending_text = f"{pending_text}\n\n{LAST_CALL_NOTE}" if pending_text else LAST_CALL_NOTE
        try:
            reply = session.send(text=pending_text, tool_responses=pending_responses)
        except ModelError as exc:
            show_service_notes()
            return _model_failed(run, exc, step)
        show_service_notes()
        run.model_calls += 1
        pending_text, pending_responses = None, []

        if not reply.calls:
            step("rejected", "(no action)", reply.text[:200] or "(no reason given)",
                 "The reply was not a tool request or a report.",
                 "Asked the detective to use a tool or submit_report.")
            pending_text = "Your last reply did not call a function. Call inspect_case, run_checks, or submit_report."
            continue

        report_call = None
        for call in reply.calls:
            if call.name == "submit_report":
                report_call = call
            else:
                pending_responses.append(_handle_tool(run, call, step))

        if report_call is None:
            continue

        problem = None
        if pending_responses:
            problem = "Report rejected: you requested tools in the same turn. Review their results first."
        elif missing_evidence(run):
            problem = ("Report rejected: you must get real results from "
                       + " and ".join(missing_evidence(run)) + " before reporting.")
        else:
            fields = {k: str(report_call.args.get(k) or "").strip()[:1200] for k in REPORT_FIELDS}
            empty = [k for k, v in fields.items() if not v]
            if empty:
                problem = "Report rejected: these fields are empty: " + ", ".join(empty) + "."
            else:
                run.interpretation = fields
                run.outcome = "complete"
                step("report", "submit_report", "Both tools returned evidence.",
                     "Report accepted.", "Investigation complete; showing the report.")
                return run

        step("rejected", "submit_report", "(tried to close the case)", problem,
             "Sent back to the detective.")
        pending_responses.append(ToolResponse(report_call, {"error": problem}))

    run.outcome = "incomplete"
    missing = missing_evidence(run)
    why = ("missing evidence from " + " and ".join(missing)) if missing else "no accepted report"
    step("stopped", "(limit reached)", f"Used {run.model_calls} model calls and {run.tool_calls} tool runs.",
         f"Stopped with {why}.", "Showing an incomplete investigation.")
    return run


def _handle_tool(run, call, step):
    reason = str(call.args.get("reason") or "").strip() or "(no reason given)"

    def reject(problem):
        step("rejected", call.name or "(unnamed)", reason, problem, "Sent back to the detective.")
        return ToolResponse(call, {"error": problem})

    if call.name not in TOOL_FUNCTIONS:
        return reject(f"Unknown tool '{call.name}'. Available: inspect_case, run_checks, submit_report.")
    requested = call.args.get("case_id")
    if requested != run.case_id:
        return reject(f"Rejected: this investigation is locked to case '{run.case_id}', not '{requested}'.")
    if run.tool_calls >= MAX_TOOL_CALLS:
        return reject(f"Rejected: the limit of {MAX_TOOL_CALLS} tool runs is reached. Call submit_report.")

    run.tool_calls += 1
    try:
        result = TOOL_FUNCTIONS[call.name](run.case_id)
    except Exception as exc:  # noqa: BLE001 - a tool failure is evidence of a tool problem, not a bug
        problem = f"The tool failed to run ({type(exc).__name__}: {exc}). This is not evidence about the program."
        step("error", call.name, reason, problem, "Sent back to the detective.")
        return ToolResponse(call, {"error": problem})

    run.evidence[call.name] = result
    step("tool", call.name, reason, summarize(call.name, result), "Result sent back to the detective.")
    return ToolResponse(call, {"result": result})


def summarize(tool_name, result):
    if tool_name == "inspect_case":
        n_tests = result["test_code"].count("\ndef test_")
        return (f"Read {len(result['requirements'])} requirements, "
                f"{len(result['source_code'].splitlines())} lines of source, and {n_tests} tests.")
    status = result.get("status")
    if status == "timeout":
        return "The test run timed out, so there is no test result (a tool problem, not a confirmed bug)."
    lines = [l for l in result.get("output", "").strip().splitlines() if l.strip()]
    return f"Tests {status.replace('_', ' ')} (exit code {result.get('exit_code')}): {lines[-1] if lines else 'no output'}"


def _model_failed(run, exc, step):
    run.outcome, run.error_kind, run.error = "model_error", exc.kind, exc.message
    step("error", "(model call)", "", exc.message, "Stopped. No live result was produced.")
    return run
