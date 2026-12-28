"""Measure whether fixing the labels Mistagged flags makes other models more accurate."""
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from detect import rank_suspicious

SPLITS = 20
MODELS = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision tree": DecisionTreeClassifier(random_state=0),
    "Nearest neighbor": make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "Random forest": RandomForestClassifier(random_state=0),
}


def compare_once(data, seed):
    """Train on 70% of the rows, then test on the other 30%, where every label is correct."""
    table = pd.read_csv(f"{data}.csv")
    answers = pd.read_csv(f"{data}_answers.csv", index_col="row")["correct_label"]
    correct = table["label"].copy()
    correct[answers.index] = answers
    train, test = train_test_split(table.index, test_size=0.3, random_state=seed, stratify=correct)

    # Mistagged sees only the training rows, so the test stays fair.
    ranked = rank_suspicious(table.loc[train], "label")
    flagged = ranked[ranked["suggested_label"] != ranked["label"]]
    before = table["label"].copy()
    checked = before.copy()  # a person looks at every flagged row and always knows the right label
    checked[flagged.index] = correct[flagged.index]
    unchecked = before.copy()  # every suggestion is accepted without looking
    unchecked[flagged.index] = flagged["suggested_label"]

    features = table.drop(columns="label")
    return [{"data": data, "model": name, **{
        version: (model.fit(features.loc[train], labels[train]).predict(features.loc[test]) == correct[test]).mean()
        for version, labels in (("before", before), ("checked", checked), ("unchecked", unchecked))}}
        for name, model in MODELS.items()]


if __name__ == "__main__":
    # Two processors stay free, so the computer remains usable.
    runs = Parallel(n_jobs=-3)(delayed(compare_once)(data, seed)
                               for data in ("demo_digits", "demo") for seed in range(SPLITS))
    results = pd.DataFrame([result for run in runs for result in run])
    average = results.groupby(["data", "model"], sort=False).mean()
    average.to_csv("comparison.csv", float_format="%.4f")
    print((average * 100).round(1))
