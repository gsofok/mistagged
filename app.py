"""Mistagged: upload a labeled CSV and see which rows probably have the wrong label."""
from pathlib import Path

import pandas as pd
import streamlit as st

from detect import rank_suspicious

DEMO = Path(__file__).with_name("demo.csv")

st.set_page_config(page_title="Mistagged", layout="wide")
st.title("Mistagged")
st.write("Find the bad labels in your dataset before they break your model.")

source = st.radio("Data", ["Demo: breast cancer data with hidden mistakes", "Upload my own CSV"], horizontal=True)
file = DEMO if source.startswith("Demo") else st.file_uploader("Labeled CSV file", type="csv")
if file is None:
    st.stop()

try:
    table = pd.read_csv(file)
    label = st.selectbox("Which column is the label?", table.columns, index=len(table.columns) - 1)
    with st.spinner("Checking every row..."):
        ranked = st.cache_data(rank_suspicious)(table, label)
except ValueError as error:
    st.error(f"Could not check this file. {error}")
    st.stop()

flagged = ranked[ranked["suggested_label"] != ranked[label]]
# +2 turns a row number into its line in the file: counting starts at 1 and line 1 is the header.
flagged.insert(0, "line", flagged.index + 2)
flagged = flagged[["line", "suspicion", label, "suggested_label", *table.columns.drop(label)]]

checked, suspicious = st.columns(2)
checked.metric("Rows checked", len(table))
suspicious.metric("Rows to review", len(flagged))

if flagged.empty:
    st.success("No suspicious labels found.")
    st.stop()

st.subheader("Rows to review, most suspicious first")
st.caption("A high score means the label is worth checking, not that it is definitely wrong.")
st.dataframe(flagged, hide_index=True, column_config={
    "line": "Line in file",
    "suspicion": st.column_config.ProgressColumn("Suspicion", format="percent", min_value=0, max_value=1),
    label: "Current label",
    "suggested_label": "Suggested label",
})
st.download_button("Download this list", flagged.to_csv(index=False), "rows_to_review.csv", "text/csv")
