"""Mistagged: upload a labeled CSV and see which rows probably have the wrong label."""
from pathlib import Path

import pandas as pd
import streamlit as st

from detect import corrected_csv, explain_row, rank_suspicious
from drawing import draw_decision, draw_digit

UPLOAD = "Upload my own CSV"
DIGITS = "Demo: handwritten digits"
# Streamlit refuses to color very large tables. The download always has every row.
MAX_SHOWN = 1000
DEMOS = {"Demo: breast cancer": "demo.csv", DIGITS: "demo_digits.csv"}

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
        ranked = st.cache_data(show_spinner=False)(rank_suspicious)(table, label)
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

# Row number -> True (accepted) or False (rejected). Each file and label column keeps its own decisions.
review = f"{getattr(file, 'file_id', source)} {label}"
decisions = st.session_state.setdefault(review, {})
accepted = [row for row, accept in decisions.items() if accept]
if decisions:
    st.progress(len(decisions) / len(flagged),
                f"{len(decisions)} of {len(flagged):,} checked, {len(accepted)} changed")
new_labels = flagged.loc[accepted, "suggested_label"].to_dict()
flagged = flagged.drop(index=list(decisions))

to_review = flagged.to_csv(index=False)
if flagged.empty:
    st.success("You checked every flagged label.")
else:
    main_columns = ["line", "suspicion", label, "suggested_label"]
    if source == DIGITS and label == "label":
        pixels = flagged.filter(like="pixel")
        flagged.insert(1, "picture", [draw_digit(row) for _, row in pixels.iterrows()])
        main_columns.insert(1, "picture")
    table_view = st.dataframe(
        flagged[main_columns].head(MAX_SHOWN).style
        .set_properties(subset=[label], color="#FF7D66", font_weight="bold")
        .set_properties(subset=["suggested_label"], color="#4FD1B5", font_weight="bold"),
        hide_index=True,
        row_height=80 if "picture" in main_columns else 48,
        height=440,
        on_select="rerun",
        key=f"{review} {len(decisions)}",  # a new key clears the tick, so the next row comes up
        selection_mode="single-row",
        column_config={
            "line": "Line in file",
            "picture": st.column_config.ImageColumn("Picture"),
            "suspicion": st.column_config.ProgressColumn(
                "Suspicion", format="percent", min_value=0, max_value=1, color="red"),
            label: "Current label",
            "suggested_label": "Suggested label",
        },
    )
    selected = table_view.selection.rows
    row = flagged.index[selected[0] if selected else 0]
    st.header("Is this label wrong?")
    st.write(f"Line {row + 2} is labeled `{table.loc[row, label]}`. Mistagged suggests "
             f"`{flagged.loc[row, 'suggested_label']}`. You can also tick another row in the table.")
    with st.container(horizontal=True):
        st.button("Accept", type="primary", on_click=decisions.__setitem__, args=(row, True))
        st.button("Reject", on_click=decisions.__setitem__, args=(row, False))
    st.subheader("How the model decided")
    chances, pushes = st.cache_data(show_spinner=False)(explain_row)(table, label, row)
    picture = table.loc[row].filter(like="pixel") if "picture" in main_columns else None
    st.image(draw_decision(chances, pushes, table.loc[row, label], picture), width="stretch")
    st.caption("Each line is a clue the model used, and thicker lines are stronger clues. "
               "Green clues point to the suggested label, red ones to the current label.")

with st.container(horizontal=True):
    st.button("Undo last decision", disabled=not decisions, on_click=decisions.popitem)
    st.download_button("Download corrected CSV", lambda: corrected_csv(file, label, new_labels),
                       f"{Path(file.name).stem}_corrected.csv", "text/csv", disabled=not new_labels)
    st.download_button("Download rows left to check", to_review, "rows_to_review.csv", "text/csv",
                       disabled=flagged.empty)

if source in DEMOS and label == "label":
    st.header("Does fixing the labels help?")
    st.write("We trained four common models twice: on the labels as they are, "
             "and after a person checked every flagged row and fixed the wrong ones.")
    results = pd.read_csv(Path(__file__).with_name("comparison.csv"))
    results = results[results["data"] == Path(DEMOS[source]).stem]
    for column, result in zip(st.columns(2) * 2, results.itertuples()):
        change = round(100 * (result.checked - result.before), 1)
        column.metric(result.model, f"{result.checked:.1%}", f"{change:+.1f} points (was {result.before:.1%})",
                      delta_color="normal" if change else "off", border=True)
    st.caption("Accuracy on rows the models never saw, averaged over 20 random splits. This assumes the person "
               "always knows the right label. Accepting every suggestion without checking gave lower accuracy.")
