"""Hide wrong labels in 10 different ways and count how many the detector finds."""
import pandas as pd
from sklearn.datasets import load_breast_cancer

from detect import rank_suspicious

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

# Unusable label columns get a clear error.
for bad in (messy.assign(label="cat"), messy.assign(label=messy["id"]), messy.assign(label=None), messy[["label"]]):
    try:
        rank_suspicious(bad, "label")
    except ValueError:
        continue
    raise AssertionError("expected a ValueError")
print("All checks passed.")
