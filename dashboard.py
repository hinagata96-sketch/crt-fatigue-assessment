"""Local Streamlit viewer for Brain Focus Challenge assessment exports."""
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from results import charts
from experiment import TASK_TITLE

st.set_page_config(page_title=TASK_TITLE, layout="wide")
st.title(TASK_TITLE)
components.html(Path(__file__).with_name("crt_browser.html").read_text(encoding="utf-8"),
                height=1060, scrolling=True)
root = Path(__file__).resolve().parent / "results"
sessions = sorted(
    (path.parent for path in root.glob("*/features.csv")
     if (path.parent / "trials.csv").is_file()),
    reverse=True,
)
if not sessions:
    st.stop()

st.subheader("Assessment results")
st.sidebar.button("Refresh results")
folder = st.selectbox("Assessment export", sessions, format_func=lambda path: path.name)
try:
    trials = pd.read_csv(folder / "trials.csv")
    features = pd.read_csv(folder / "features.csv",
                           dtype={"participant_id": str, "session_id": str}).iloc[0]
except (OSError, ValueError, IndexError) as error:
    st.error(f"Could not read this assessment export: {error}")
    st.stop()

st.subheader(f"Participant {features['participant_id']} · Session {features['session_id']}")
st.caption(f"{features['elapsed_s']:.1f} / {features['assessment_duration_s']} s · "
           f"{features['completion_status']} · {features['fatigue_label']}")
if pd.notna(features.get("fatigue_score")):
    prior_label = features.get("fatigue_self_label")
    self_rating = f" · Participant-selected level: {prior_label}" if pd.notna(prior_label) else ""
    st.caption(f"Fatigue rating: {features['fatigue_score']:.0f}/10 · "
               f"Fatigue level: {features['fatigue_label']}{self_rating}")
metrics = [
    ("Mean RT", "mean_rt_ms", " ms"), ("RT SD", "std_rt_ms", " ms"),
    ("Accuracy", "accuracy_pct", "%"), ("Correct", "correct_count", ""),
    ("Incorrect", "incorrect_count", ""), ("Missed", "missed_count", ""),
    ("Premature", "premature_count", ""),
]
for column, (label, key, unit) in zip(st.columns(len(metrics)), metrics):
    value = features[key]
    display = "—" if pd.isna(value) else f"{value:.1f}{unit}" if unit else str(int(value))
    column.metric(label, display)

st.pyplot(charts((trials, None, features.where(features.notna(), None).to_dict())).figure)
for column, filename in zip(st.columns(3), ("trials.csv", "features.csv", "events.csv")):
    path = folder / filename
    if path.is_file():
        column.download_button(f"Download {filename}", path.read_bytes(), filename, "text/csv")
