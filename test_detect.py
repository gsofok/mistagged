"""Hide wrong labels in 10 different ways and count how many the detector finds."""
import io

import pandas as pd
from sklearn.datasets import load_breast_cancer

from detect import corrected_csv, explain_row, rank_suspicious
from drawing import draw_decision

clean = load_breast_cancer(as_frame=True).frame
found = []
for seed in range(10):
    table = clean.copy()
    flipped = table.sample(frac=0.05, random_state=seed).index
    table.loc[flipped, "target"] = 1 - table.loc[flipped, "target"]
    top = rank_suspicious(table, "target").index[:len(flipped)]
    found.append(len(set(top) & set(flipped)))
print(f"Hidden: {len(flipped)}. Found in the top {len(flipped)}: {found}")
print(f"Average: {sum(found) / len(found) / len(flipped):.0%} (random guessing: 5%)")
assert min(found) > len(flipped) / 2

# Messy tables work: text columns, an ID column and missing values.
messy = pd.DataFrame({
    "id": [f"row{i}" for i in range(40)],
    "size": [1.0, 9.0] * 19 + [None, 9.0],
    "color": ["red", "blue"] * 19 + ["red", None],
    "label": ["cat", "dog"] * 20,
})
messy.loc[6, "label"] = "dog"
worst = rank_suspicious(messy, "label").iloc[0]
assert worst.name == 6 and worst["suggested_label"] == "cat"

# The explanation agrees with the ranking, for two labels and for messy tables.
for data, column in ((table, "target"), (messy, "label")):
    ranked = rank_suspicious(data, column)
    row = ranked.index[0]
    chances, pushes = explain_row(data, column, row)
    assert abs(1 - chances[data.loc[row, column]] - ranked.loc[row, "suspicion"]) < 1e-9
    assert list(pushes.index) == list(chances.index)

# Fixing labels changes only those labels. Codes, blanks and spellings stay as they were in the file.
messy_csv = "id,note,note,label\n007,NA,\"a, b\",TRUE\n008,,,FALSE\n009,0,1.50,TRUE\n"
fixed = corrected_csv(messy_csv + "\n", pd.read_csv(io.StringIO(messy_csv)), "label", {2: False})
assert fixed == messy_csv.replace("1.50,TRUE", "1.50,FALSE")

# In the picture of a digit, a string starts in the middle of the square its clue came from.
names = [f"pixel{i + 1}" for i in range(784)]
clue = pd.DataFrame(0.0, index=[3, 8], columns=names)
clue.loc[8, names[5 * 28 + 13]] = 1  # row 6, column 14 of the picture is in square B4
drawing = draw_decision(pd.Series({3: 0.1, 8: 0.9}), clue, 3, pd.Series(0, index=names))
assert drawing.count('r="6"') == 1 and f'cx="{30 + 3.5 * 400 / 7:.1f}" cy="{80 + 1.5 * 400 / 7:.1f}" r="6"' in drawing

# Unusable label columns get a clear error.
for bad in (messy.assign(label="cat"), messy.assign(label=messy["id"]), messy.assign(label=None), messy[["label"]]):
    try:
        rank_suspicious(bad, "label")
    except ValueError:
        continue
    raise AssertionError("expected a ValueError")
print("All checks passed.")
