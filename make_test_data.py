"""Make the demo datasets with wrong labels hidden in them, plus their answer keys."""
import random

from sklearn.datasets import load_breast_cancer, load_digits


def hide_mistakes(table, name):
    """Give 5% of the rows a wrong label, then save the table and the list of changed rows."""
    names = sorted(table["label"].unique())
    # The fixed seeds make the "random" choices the same every run, so results can be compared.
    chooser = random.Random(42)
    flipped = table.sample(frac=0.05, random_state=42).index.sort_values()
    original = table["label"].copy()
    table.loc[flipped, "label"] = [chooser.choice([n for n in names if n != old]) for old in original[flipped]]

    # Self-check: exactly the chosen rows changed, and nothing else.
    assert list(table.index[table["label"] != original]) == list(flipped)

    table.to_csv(f"{name}.csv", index=False)
    flipped.to_frame(name="row").to_csv(f"{name}_answers.csv", index=False)
    print(f"Saved {len(table)} rows to {name}.csv, {len(flipped)} with a wrong label.")


cancer = load_breast_cancer(as_frame=True)
hide_mistakes(cancer.data.assign(label=cancer.target.map({0: "malignant", 1: "benign"})), "demo")

digits = load_digits(as_frame=True)
hide_mistakes(digits.data.assign(label=digits.target), "demo_digits")
