"""Mistagged: upload a labeled CSV and see which rows probably have the wrong label."""
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from detect import corrected_csv, explain_row, rank_suspicious
from drawing import draw_decision, draw_digit, draw_hero

UPLOAD = "Upload my own CSV"
DIGITS = "Demo: handwritten digits"
# Streamlit refuses to color very large tables. The download always has every row.
MAX_SHOWN = 1000
# Rows of the digits demo that read 3 1 4 1 5 9 2. The last one is labeled 7, one of the mistakes we hid.
HERO_ROWS = [1551, 116, 942, 862, 954, 129, 368]
# The first demo is the one that opens.
DEMOS = {DIGITS: "demo_digits.csv", "Demo: breast cancer": "demo.csv"}


def tag(color, value):
    """Show a label as colored text, with symbols such as * or $ shown as they are."""
    plain = re.sub(r"([!-/:-@\[-`{-~])", r"\\\1", str(value))
    return f":{color}-background[{plain}]"


@st.cache_data(show_spinner=False)
def hero():
    return draw_hero(pd.read_csv(Path(__file__).with_name(DEMOS[DIGITS])).loc[HERO_ROWS])


@st.cache_data(show_spinner="Drawing the digits...")
def digit_pictures(table, rows):
    """Draw all the pictures once, so that Accept and Reject stay fast."""
    return pd.Series({row: draw_digit(table.loc[row]) for row in rows})


st.set_page_config(page_title="Mistagged", page_icon=":material/sell:")
st.title("Mistagged")
st.markdown("##### Find the bad labels before they break your model")
st.image(hero(), width="stretch")

source = st.segmented_control("Data", [*DEMOS, UPLOAD], default=next(iter(DEMOS)), required=True)
if source == UPLOAD:
    file = st.file_uploader("Labeled CSV file", type="csv")
else:
    file = Path(__file__).with_name(DEMOS[source])
    st.write("Real data in which we changed 5% of the labels on purpose, to see if Mistagged finds them.")
if file is None:
    st.stop()

try:
    table = pd.read_csv(file)
    if len(table.columns) == 1:
        raise ValueError("It has only one column. Save it with commas between the columns, not semicolons or tabs.")
    if taken := sorted({"line", "suspicion", "suggested_label"} & set(table.columns)):
        raise ValueError(f"Mistagged adds its own columns with these names, so rename yours first: {', '.join(taken)}.")
    label = "label"
    if source == UPLOAD:
        label = st.selectbox("Which column is the label?", table.columns, index=len(table.columns) - 1)
        st.caption("The label is the answer someone gave each row, such as cat or dog. It is often the last column.")
    with st.spinner("Checking every row..."):
        ranked = st.cache_data(show_spinner=False)(rank_suspicious)(table, label)
except UnicodeDecodeError:
    st.error("Could not read the letters in this file. In Excel, save it as \"CSV UTF-8\" and try again.")
    st.stop()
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

st.header(f":red[{len(flagged):,} of {len(table):,} labels] need checking")
st.write("Most suspicious first. A high score means the label is worth checking, not that it is definitely wrong. "
         "Tick any row to look at it below.")

# Row number -> the new label, or None when the current label stays. Each file and label column keeps its own decisions.
review = f"{getattr(file, 'file_id', source)} {label}"
decisions = st.session_state.setdefault(review, {})
new_labels = {row: new_label for row, new_label in decisions.items() if new_label is not None}
if decisions:
    st.progress(len(decisions) / len(flagged),
                f"{len(decisions)} of {len(flagged):,} checked, {len(new_labels)} changed")
all_rows = list(flagged.index)
flagged = flagged.drop(index=list(decisions))

to_review = flagged.to_csv(index=False)
content = file.getvalue() if source == UPLOAD else file.read_bytes()
corrected = corrected_csv(content.decode("utf-8-sig"), table, label, new_labels) if new_labels else ""
if flagged.empty:
    st.success("You checked every flagged label.")
    st.button("Undo last decision", type="tertiary", on_click=decisions.popitem)
else:
    main_columns = ["line", "suspicion", label, "suggested_label"]
    if source == DIGITS and label == "label":
        flagged.insert(1, "picture", digit_pictures(table.filter(like="pixel"), all_rows))
        main_columns.insert(1, "picture")
    table_view = st.dataframe(
        flagged[main_columns].head(MAX_SHOWN).assign(suspicion=lambda rows: 100 * rows["suspicion"]).style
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
                "Suspicion", format="%.1f%%", min_value=0, max_value=100, color="red"),
            label: st.column_config.Column("Current label", alignment="left"),
            "suggested_label": st.column_config.Column("Suggested label", alignment="left"),
        },
    )
    selected = table_view.selection.rows
    row = flagged.index[selected[0] if selected else 0]
    current, suggested = flagged.loc[row, label], flagged.loc[row, "suggested_label"]
    st.header("Is this label wrong?")
    st.write(f"Line {row + 2} is labeled {tag('red', current)} and Mistagged suggests {tag('green', suggested)}")
    with st.container(horizontal=True):
        # Dark text, because white is hard to read on the bright green.
        st.button(':color[Accept]{foreground="#0E1614"}', type="primary",
                  on_click=decisions.__setitem__, args=(row, suggested))
        st.button("Reject", on_click=decisions.__setitem__, args=(row, None))
        # Sometimes the label and the suggestion are both wrong.
        others = [name for name in pd.factorize(table[label], sort=True)[1] if name not in (current, suggested)]
        if others:
            menu = f"{review} other label {row}"
            st.selectbox("Choose another label", others, index=None, key=menu, placeholder="Choose another label",
                         label_visibility="collapsed", width=240,
                         on_change=lambda: decisions.__setitem__(row, st.session_state[menu]))
        st.button("Undo last decision", type="tertiary", disabled=not decisions, on_click=decisions.popitem)
    st.subheader("How the model decided")
    chances, pushes = st.cache_data(show_spinner=False)(explain_row)(table, label, row)
    picture = table.loc[row].filter(like="pixel") if "picture" in main_columns else None
    st.image(draw_decision(chances, pushes, current, picture), width="stretch")
    if picture is not None:
        st.write("The digit is split into squares, named like a chessboard. Each string starts in a square that was "
                 "a strong clue. Empty squares count too, because missing ink is also a clue.")
    st.caption("Thicker strings are stronger clues. Green strings lead to the suggested label, "
               "red ones to the current label.")

with st.container(horizontal=True):
    st.download_button("Download corrected CSV", corrected,
                       f"{Path(file.name).stem}_corrected.csv", "text/csv", on_click="ignore", disabled=not new_labels)
    st.download_button("Download rows left to check", to_review, "rows_to_review.csv", "text/csv",
                       on_click="ignore", disabled=flagged.empty)

if source in DEMOS and label == "label":
    st.header("Does fixing the labels help?")
    st.write("We trained four common models twice: on the labels as they are, "
             "and after a person checked every flagged row and fixed the wrong ones.")
    results = pd.read_csv(Path(__file__).with_name("comparison.csv"))
    results = results[results["data"] == Path(DEMOS[source]).stem]
    for column, result in zip(st.columns(2) * 2, results.itertuples()):
        change = round(100 * (result.checked - result.before), 1)
        column.metric(result.model, f"{result.checked:.1%}", f"{change:+.1f} points (was {result.before:.1%})",
                      delta_color="normal" if abs(change) >= 0.5 else "off", border=True)
    st.caption("Accuracy on rows the models never saw, averaged over 20 random splits. This assumes the person "
               "always knows the right label. Accepting every suggestion without checking gave lower accuracy.")
