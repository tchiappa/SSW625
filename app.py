import streamlit as st
from google import genai

MODEL = "gemini-3.5-flash-lite"

SUPPORTED_CASES = ("calculator", "task_counter")
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."


def run_buddy():
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    response = client.models.generate_content(model=MODEL, contents=st.session_state.task)
    st.session_state.result = response.text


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