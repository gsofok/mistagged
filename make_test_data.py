"""Make a demo dataset with wrong labels hidden in it, plus the answer key."""
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
table = data.data
table["label"] = data.target.map({0: "malignant", 1: "benign"})

# random_state makes the "random" choice the same every run, so results can be compared.
flipped = table.sample(frac=0.05, random_state=42).index.sort_values()
original = table["label"].copy()
table.loc[flipped, "label"] = original[flipped].map({"malignant": "benign", "benign": "malignant"})

# Self-check: exactly the chosen rows changed, and nothing else.
assert list(table.index[table["label"] != original]) == list(flipped)

table.to_csv("demo.csv", index=False)
flipped.to_frame(name="row").to_csv("demo_answers.csv", index=False)
print(f"Saved {len(table)} rows to demo.csv, {len(flipped)} with a wrong label.")
