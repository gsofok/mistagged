"""Find the rows in a labeled table that are most likely to have the wrong label."""
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FOLDS = 5


def make_model():
    # shortcut: long free text is treated as a category, add a text vectorizer if text datasets matter.
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        # Rare values share one column, so an ID column cannot create thousands of them.
        (OneHotEncoder(min_frequency=FOLDS, handle_unknown="infrequent_if_exist"),
         make_column_selector(dtype_exclude="number")),
    )
    return make_pipeline(prepare, LogisticRegression(max_iter=1000))


def rank_suspicious(table, label_column):
    """Return the table sorted from most to least suspicious, keeping the original row numbers."""
    labels = table[label_column]
    features = table.drop(columns=label_column)
    if labels.isna().any():
        raise ValueError(f"{labels.isna().sum()} rows have no label. Fill them in or remove them first.")
    if labels.nunique() < 2:
        raise ValueError("The label column needs at least 2 different labels.")
    if labels.value_counts().min() < FOLDS:
        raise ValueError(f"Every label needs at least {FOLDS} rows. Did you pick the right label column?")
    if features.empty:
        raise ValueError("The table needs at least one column besides the label.")

    codes, names = pd.factorize(labels, sort=True)
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=0)
    # Each row is scored by a model that never saw that row.
    chances = cross_val_predict(make_model(), features, codes, cv=folds, method="predict_proba")

    result = table.copy()
    result.insert(0, "suspicion", 1 - chances[range(len(codes)), codes])
    result.insert(1, "suggested_label", names[chances.argmax(axis=1)])
    return result.sort_values("suspicion", ascending=False)
