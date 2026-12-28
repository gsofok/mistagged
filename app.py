"""Mistagged: upload a labeled CSV and see which rows probably have the wrong label."""
from pathlib import Path

import pandas as pd
import streamlit as st

from detect import rank_suspicious

UPLOAD = "Upload my own CSV"
DEMOS = {"Demo: breast cancer": "demo.csv", "Demo: handwritten digits": "demo_digits.csv"}

st.set_page_config(page_title="Mistagged")
st.title("Mistagged")
st.markdown("#### Find the bad labels in your dataset before they break your model.")

source = st.radio("Data", [*DEMOS, UPLOAD], horizontal=True)
if source == UPLOAD:
    file = st.file_uploader("Labeled CSV file", type="csv")
else:
    file = Path(__file__).with_name(DEMOS[source])
    st.write("Real data in which we changed 5% of the labels on purpose, to see if Mistagged finds them.")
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

if flagged.empty:
    st.success(f"No suspicious labels found in {len(table):,} rows.")
    st.stop()

st.divider()
st.header(f":red[{len(flagged):,} of {len(table):,} labels] need checking")
st.write("Most suspicious first. A high score means the label is worth checking, not that it is definitely wrong.")

main_columns = ["line", "suspicion", label, "suggested_label"]
show_all = st.toggle("Show every column")
st.dataframe(
    # Only the main columns are colored: Streamlit refuses to color very large tables.
    flagged if show_all else flagged[main_columns].style
    .set_properties(subset=[label], color="#FF7D66", font_weight="bold")
    .set_properties(subset=["suggested_label"], color="#4FD1B5", font_weight="bold"),
    hide_index=True,
    row_height=48,
    height=540,
    column_config={
        "line": "Line in file",
        "suspicion": st.column_config.ProgressColumn(
            "Suspicion", format="percent", min_value=0, max_value=1, color="red"),
        label: "Current label",
        "suggested_label": "Suggested label",
    },
)
st.download_button("Download this list", flagged.to_csv(index=False), "rows_to_review.csv", "text/csv", type="primary")
