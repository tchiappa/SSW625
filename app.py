import streamlit as st

SUPPORTED_CASES = ("calculator", "task_counter")
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."

st.title(st.secrets["BUDDY_NAME"])
st.write(
    "I investigate a small bundled Python program by reading its requirements and code and running its tests. "
    "Then I explain the most important result in plain language, based only on that evidence."
)

case_id = st.selectbox("Case", SUPPORTED_CASES)
task = st.text_area("Your request", DEFAULT_TASK, max_chars=500)

run_clicked = st.button("Run my buddy")
reset_clicked = st.button("Reset")
