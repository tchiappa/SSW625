import streamlit as st
from google import genai

import tools

MODEL = "gemini-3.5-flash-lite"
MAX_MODEL_CALLS = 5

SYSTEM_PROMPT = open("system_prompt.txt").read().replace("{buddy_name}", st.secrets["BUDDY_NAME"])
CONFIG = {"system_instruction": SYSTEM_PROMPT,
          "tools": [{"function_declarations": tools.TOOL_DESCRIPTIONS}]}
CLIENT = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

SUPPORTED_CASES = ("calculator", "task_counter")
DEFAULT_TASK = "Explain what the test expected and what actually happened, for someone new to Python."


def call_model(contents):
    return CLIENT.models.generate_content(model=MODEL, contents=contents, config=CONFIG)


def run_tool(function_call):
    case_id = function_call.args.get("case_id")
    if case_id != st.session_state.case_id:
        return {"error": f"Wrong case: this investigation is only for {st.session_state.case_id}. "
                         f"Call the tool again with case_id {st.session_state.case_id}."}

    if function_call.name == "inspect_case":
        output = tools.inspect_case(case_id)
    elif function_call.name == "run_checks":
        output = tools.run_checks(case_id)
    else:
        return {"error": "Unknown tool: " + function_call.name + ". Use inspect_case or run_checks."}
    return {"result": output}


def run_buddy():
    history = []
    model_calls = 0
    result = ""
    next_request = [{"text": f"Case ID: {st.session_state.case_id}\n\n{st.session_state.task}"}]  # parts to send on the next model call; starts with the user prompt
    while next_request and model_calls < MAX_MODEL_CALLS:
        history.append({"role": "user", "parts": next_request})
        response = call_model(history)
        model_calls += 1
        reply = response.candidates[0].content
        history.append(reply)
        next_request = []  # empty unless a tool call below adds its result
        for part in reply.parts:  # each piece of Gemini's reply, in order
            if part.text:
                result += part.text + "\n"
            elif part.function_call:  # a tool request
                tool_response = run_tool(part.function_call)
                next_request.append({"function_response": {"id": part.function_call.id, "name": part.function_call.name,
                                                            "response": tool_response}})
    st.session_state.result = result
    st.session_state.response_json = response.model_dump_json(exclude_none=True)


def reset():
    st.session_state.clear()
    st.session_state.case_id = SUPPORTED_CASES[0]
    st.session_state.task = DEFAULT_TASK


st.title(st.secrets["BUDDY_NAME"])
st.write(
    "This app checks whether a small Python program does what its requirements say. "
    "An AI agent reads the code, runs the supplied tests, and explains the result for a beginner."
)

st.selectbox("Program", SUPPORTED_CASES, key="case_id")
st.text_area("How should it explain the results?", DEFAULT_TASK, max_chars=500, key="task")

st.button("Run my buddy", on_click=run_buddy)

st.button("Reset", on_click=reset)

if "result" in st.session_state:
    st.text(st.session_state.result)
    st.json(st.session_state.response_json)