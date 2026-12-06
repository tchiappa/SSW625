import streamlit as st

SUPPORTED_CASES = ("calculator", "task_counter")
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."


def run_buddy():
    st.session_state.result = f"Run clicked: {st.session_state.case_id} / {st.session_state.task}"


def reset():
    st.session_state.clear()
    st.session_state.case_id = SUPPORTED_CASES[0]


st.title(st.secrets["BUDDY_NAME"])
st.write(
    "This app checks whether a small Python program does what its requirements say. "
    "An AI agent reads the code, runs the supplied tests, and explains the result for a beginner."
)

st.selectbox("Program", SUPPORTED_CASES, key="case_id")
st.text_area("Your request", DEFAULT_TASK, max_chars=500, key="task")

st.button("Run my buddy", on_click=run_buddy)

st.button("Reset", on_click=reset)

if "result" in st.session_state:
    st.write(st.session_state.result)