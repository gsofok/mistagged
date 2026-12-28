"""Make the demo datasets with wrong labels hidden in them, plus their answer keys."""
import random

import pandas as pd
from sklearn.datasets import fetch_openml, load_breast_cancer


def hide_mistakes(table, name):
    """Give 5% of the rows a wrong label, then save the table and the correct labels of the changed rows."""
    names = sorted(table["label"].unique())
    # The fixed seeds make the "random" choices the same every run, so results can be compared.
    chooser = random.Random(42)
    flipped = table.sample(frac=0.05, random_state=42).index.sort_values()
    original = table["label"].copy()
    table.loc[flipped, "label"] = [chooser.choice([n for n in names if n != old]) for old in original[flipped]]

    # Self-check: exactly the chosen rows changed, and nothing else.
    assert list(table.index[table["label"] != original]) == list(flipped)

    table.to_csv(f"{name}.csv", index=False)
    answers = pd.DataFrame({"row": flipped, "correct_label": original[flipped].to_numpy()})
    answers.to_csv(f"{name}_answers.csv", index=False)
    print(f"Saved {len(table)} rows to {name}.csv, {len(flipped)} with a wrong label.")


cancer = load_breast_cancer(as_frame=True)
hide_mistakes(cancer.data.assign(label=cancer.target.map({0: "malignant", 1: "benign"})), "demo")

# The first run downloads MNIST (about 15 MB). 2,000 of its 70,000 pictures keep the demo fast.
mnist = fetch_openml("mnist_784", version=1, as_frame=True)
digits = pd.concat([mnist.data, mnist.target.astype(int).rename("label")], axis=1)
hide_mistakes(digits.sample(2000, random_state=42).reset_index(drop=True), "demo_digits")
