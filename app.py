"""Optional Streamlit frontend for the local teaching model."""
import json
from pathlib import Path
import streamlit as st
from serve import predict

st.title("Readmission model lab")
st.caption("Fictional inputs only. This historical benchmark is unsuitable for clinical use.")
example = json.loads(Path(__file__).with_name("example.json").read_text())
with st.form("demo"):
    row = {}
    for k, v in example.items():
        row[k] = st.number_input(k.replace("_", " ").capitalize(),
                                1 if k == "time_in_hospital" else 0,
                                14 if k == "time_in_hospital" else 500, v)
    if st.form_submit_button("Calculate illustrative score"):
        st.metric("Logistic score", f"{predict(row)['demo_score']:.1%}")
