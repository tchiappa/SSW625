import json
from pathlib import Path

import streamlit as st
from google import genai
from google.genai import errors

import tools

MODEL = "gemini-3.5-flash-lite"
MAX_MODEL_CALLS = 5
MAX_TOOL_CALLS = 4
REQUEST_TIMEOUT_MS = 120_000

ROOT = Path(__file__).parent
REPLAY_DIR = ROOT / "replays"

SUPPORTED_CASES = ("calculator", "task_counter")
DEFAULT_TASK = "Explain what the test expected and what actually happened, for someone new to Python."

BUDDY_NAME = st.secrets["BUDDY_NAME"]
API_KEY = st.secrets.get("GEMINI_API_KEY")
SYSTEM_PROMPT = (ROOT / "system_prompt.txt").read_text().replace("{buddy_name}", BUDDY_NAME)
CONFIG = {"system_instruction": SYSTEM_PROMPT,
          "tools": [{"function_declarations": tools.TOOL_DESCRIPTIONS}]}
CLIENT = genai.Client(api_key=API_KEY, http_options={"timeout": REQUEST_TIMEOUT_MS}) if API_KEY else None

TOOLS = {"inspect_case": tools.inspect_case, "run_checks": tools.run_checks}


# ---------- The agent loop (runs when "Run my buddy" is clicked) ----------

def run_buddy():
    case_id = st.session_state.case_id
    task = st.session_state.task
    if CLIENT is None:
        save_investigation(make_investigation(case_id, task, [], {}, error="No Gemini API key is configured for this app. "
                                                         "Use Replay a saved run in the sidebar."))
        return
    if (case_id, task) in completed_investigations():
        save_investigation(completed_investigations()[(case_id, task)], source="cached")
        return

    history = []
    trace = []
    evidence = {}  # tool name -> its real result
    model_calls = 0
    tool_calls = 0
    reply_text = ""
    next_request = [{"text": f"Case ID: {case_id}\n\n{task}"}]  # what to send next; starts with the visitor's request

    while next_request and model_calls < MAX_MODEL_CALLS:
        history.append({"role": "user", "parts": next_request})
        try:
            reply = call_model(history)
        except Exception as error:
            save_investigation(make_investigation(case_id, task, trace, evidence, error=model_error_message(error)))
            return
        model_calls += 1
        history.append(reply)

        reply_text = "".join(part.text for part in reply.parts if part.text)
        next_request = []  # filled only by tool calls below; if it stays empty, the loop ends
        for part in reply.parts:
            if part.function_call:
                call = part.function_call
                if tool_calls < MAX_TOOL_CALLS:
                    response = run_tool(call, case_id)
                else:
                    response = {"error": f"The limit of {MAX_TOOL_CALLS} tool calls is reached."}
                tool_calls += 1
                if "result" in response:
                    evidence[call.name] = response["result"]
                trace.append(trace_step(f"{call.name}({dict(call.args or {})})", reply_text, summarize(response),
                                        "The error was sent back to Gemini." if "error" in response
                                        else "Result sent back to Gemini."))
                next_request.append({"function_response": {"id": call.id, "name": call.name, "response": response}})

    # After the loop: Gemini's last reply is its final answer, accepted only if both tools gave results.
    missing = [name for name in TOOLS if name not in evidence]
    answer = None
    if next_request:
        trace.append(trace_step("stopped", "", f"Used all {MAX_MODEL_CALLS} model calls without a final answer. "
                                "Results from the last tool calls were not sent to Gemini.",
                                "Showing an incomplete investigation."))
    elif missing:
        trace.append(trace_step("final answer", "", f"Refused: Gemini answered before getting results from "
                                f"{' and '.join(missing)}.", "Showing an incomplete investigation."))
    elif not reply_text.strip():
        trace.append(trace_step("final answer", "", "Refused: the final reply was empty.",
                                "Showing an incomplete investigation."))
    else:
        answer = reply_text
        trace.append(trace_step("final answer", "", "Accepted: both tools ran. The answer itself is not checked, "
                                "so compare it with the evidence.", "Showing the report."))

    investigation = make_investigation(case_id, task, trace, evidence, answer=answer)
    if answer:
        completed_investigations()[(case_id, task)] = investigation
    save_investigation(investigation)


# ---------- Talking to Gemini ----------

def call_model(contents):
    response = CLIENT.models.generate_content(model=MODEL, contents=contents, config=CONFIG)
    if not response.candidates or not response.candidates[0].content or not response.candidates[0].content.parts:
        raise ValueError("Gemini returned no usable reply; it may have been blocked")
    return response.candidates[0].content


def model_error_message(error):
    if isinstance(error, errors.APIError) and error.code == 429:
        return "The free Gemini quota is used up for now. Try again later, or use Replay a saved run in the sidebar."
    return f"The Gemini call failed ({error}). Try again shortly, or use Replay a saved run in the sidebar."


# ---------- Running a tool ----------

def run_tool(function_call, case_id):
    args = function_call.args or {}
    if function_call.name not in TOOLS:
        return {"error": f"Unknown tool: {function_call.name}. Use inspect_case or run_checks."}
    if args.get("case_id") != case_id:
        return {"error": f"Wrong case: this investigation is only for {case_id}. "
                         f"Call the tool again with case_id {case_id}."}
    try:
        return {"result": TOOLS[function_call.name](case_id)}
    except Exception as error:
        return {"error": f"The tool failed to run ({error}). This is a tool problem, not evidence about the program."}


def summarize(response):
    if "error" in response:
        return response["error"]
    output = response["result"]
    if "requirements" in output:
        return f"Read {len(output['requirements'])} requirements, the source code, and the tests."
    if output["status"] == "timeout":
        return "The tests did not finish (timed out). That is not a pass and not a confirmed bug."
    if output["exit_code"] not in (0, 1):
        return (f"The tests did not run properly (exit code {output['exit_code']}). "
                "That is a tool problem, not a pass and not a confirmed bug.")
    return f"Tests {output['status'].replace('_', ' ')} (exit code {output['exit_code']}): {last_line(output['output'])}"


def last_line(text):
    lines = text.strip().splitlines()
    return lines[-1] if lines else "(no output)"


# ---------- The investigation record (what is shown, cached, and saved as a replay) ----------

def trace_step(action, reason, result, next_step):
    return {"action": action, "reason": reason, "result": result, "next": next_step}


def make_investigation(case_id, task, trace, evidence, answer=None, error=None):
    return {"case_id": case_id, "task": task, "trace": trace, "evidence": evidence, "answer": answer, "error": error}


# ---------- Cache, replay, and reset ----------

# This visitor's finished live investigations, keyed by (case, request). Reset clears them.
def completed_investigations():
    return st.session_state.setdefault("completed_investigations", {})


# Store the investigation for the page to show. source is live, cached, or replay.
def save_investigation(investigation, source="live"):
    st.session_state.investigation = investigation
    st.session_state.source = source


def show_replay():
    path = REPLAY_DIR / f"{st.session_state.replay_choice}.json"
    save_investigation(json.loads(path.read_text()), source="replay")


def reset():
    st.session_state.clear()
    st.session_state.case_id = SUPPORTED_CASES[0]
    st.session_state.task = DEFAULT_TASK


# ---------- Showing an investigation ----------

def show_trace(investigation):
    st.subheader("Activity trace")
    for number, step in enumerate(investigation["trace"], start=1):
        with st.container(border=True):
            st.markdown(f"**{number}. {step['action']}**")
            if step["reason"]:
                st.markdown(f"**Reason:** {step['reason']}")
            st.markdown(f"**Result:** {step['result']}")
            st.markdown(f"**Next:** {step['next']}")


def show_report(investigation):
    st.subheader(f"Report: {investigation['case_id']}")
    inspected = investigation["evidence"].get("inspect_case")
    checks = investigation["evidence"].get("run_checks")

    with st.container(border=True):
        st.markdown("#### Observed evidence")
        st.caption("Taken directly from the tools, not written by the AI.")
        if inspected:
            st.markdown("**Written requirements:**")
            st.markdown("\n".join(f"- {rule}" for rule in inspected["requirements"]))
        else:
            st.markdown("**Written requirements:** not collected")
        if checks and checks["status"] == "timeout":
            st.markdown("**Test status:** the tests did not finish (timed out). "
                        "That is a tool problem: not a pass and not a confirmed bug.")
        elif checks and checks["exit_code"] not in (0, 1):
            st.markdown(f"**Test status:** the tests did not run properly (exit code {checks['exit_code']}). "
                        "That is a tool problem: not a pass and not a confirmed bug.")
        elif checks:
            st.markdown(f"**Test status:** {checks['status'].replace('_', ' ')} (exit code {checks['exit_code']})")
            st.caption("Exit code 0 means every test passed; 1 means at least one test failed. "
                       "Lines starting with E show what a test expected and what it actually got.")
            st.markdown("**Test output excerpt:**")
            st.code(output_excerpt(checks["output"]), language="text")
        else:
            st.markdown("**Test status:** not run in this investigation")

    with st.container(border=True):
        st.markdown("#### Interpretation and suggestions")
        st.caption("Written by the AI from the evidence above. Check it against the evidence.")
        if investigation["answer"]:
            st.markdown(investigation["answer"])
        else:
            st.warning("Investigation incomplete: there is no accepted final answer.")


# The failure lines and the summary line from pytest output.
def output_excerpt(output):
    lines = [line for line in output.splitlines() if line.startswith(("E ", "FAILED"))]
    return "\n".join(lines + [last_line(output)])


# ---------- The page ----------

st.set_page_config(page_title=BUDDY_NAME, page_icon="🔍")
st.title(BUDDY_NAME)
st.write(
    "This app checks whether a small Python program does what its requirements say. "
    "An AI agent reads the code, runs the supplied tests, and explains the result for a beginner."
)

st.selectbox("Program", SUPPORTED_CASES, key="case_id")
st.text_area("How should it explain the results?", DEFAULT_TASK, key="task")

left, right = st.columns(2)
left.button("Run my buddy", on_click=run_buddy, type="primary", width="stretch")
right.button("Reset", on_click=reset, width="stretch")

with st.sidebar:
    st.header("Replay a saved run")
    st.caption("Shows a run recorded earlier from a live run of this app, for when Gemini is unavailable. "
               "A replay is not a fresh run.")
    replay_names = sorted(path.stem for path in REPLAY_DIR.glob("*.json"))
    st.selectbox("Saved run", replay_names, key="replay_choice")
    st.button("Show replay", on_click=show_replay)

if "investigation" in st.session_state:
    investigation = st.session_state.investigation
    if st.session_state.source == "replay":
        st.warning("REPLAY: this is a saved earlier run, not a fresh run.")
    elif st.session_state.source == "cached":
        st.info("Cached: this is the result of an identical earlier live run, not a fresh run.")
    if investigation["error"]:
        st.error(investigation["error"])
    show_trace(investigation)
    show_report(investigation)
