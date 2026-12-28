"""Find the rows in a labeled table that are most likely to have the wrong label."""
import csv
import io

import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

FOLDS = 5
SPLITTER = StratifiedKFold(FOLDS, shuffle=True, random_state=0)
# On tables this small, many threads slow each other down: 19 seconds instead of 2 on the digits demo.
one_thread = threadpool_limits.wrap(limits=1)


def make_model():
    # shortcut: long free text is treated as a category, add a text vectorizer if text datasets matter.
    # The cap stops one extreme value, such as a pixel that is almost always black, from deciding alone.
    cap = FunctionTransformer(np.clip, kw_args={"a_min": -3, "a_max": 3}, feature_names_out="one-to-one")
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), cap),
         make_column_selector(dtype_include="number")),
        # Rare values share one column, so an ID column cannot create thousands of them.
        (OneHotEncoder(min_frequency=FOLDS, handle_unknown="infrequent_if_exist"),
         make_column_selector(dtype_exclude="number")),
    )
    # A high alpha keeps the model simple. Without it, the model memorizes the wrong labels in wide tables
    # such as pictures: on MNIST it found about 60% of the hidden mistakes instead of 77%.
    return make_pipeline(prepare, LogisticRegression(alpha=100, max_iter=1000))


@one_thread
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
    # Each row is scored by a model that never saw that row.
    chances = cross_val_predict(make_model(), features, codes, cv=SPLITTER, method="predict_proba")

    result = table.copy()
    result.insert(0, "suspicion", 1 - chances[range(len(codes)), codes])
    result.insert(1, "suggested_label", names[chances.argmax(axis=1)])
    return result.sort_values("suspicion", ascending=False)


@one_thread
def explain_row(table, label_column, row):
    """Show how the model that scored this row decided.

    Returns the chance of each label, and how strongly each input pushed towards each label.
    """
    features = table.drop(columns=label_column)
    codes, names = pd.factorize(table[label_column], sort=True)
    position = table.index.get_loc(row)
    train = next(train for train, test in SPLITTER.split(features, codes) if position in test)
    model = make_model().fit(features.iloc[train], codes[train])

    one_row = features.iloc[[position]]
    chances = pd.Series(model.predict_proba(one_row)[0], index=names)
    prepare, classifier = model[0], model[-1]
    inputs = prepare.transform(one_row)
    inputs = inputs.toarray()[0] if hasattr(inputs, "toarray") else inputs[0]
    weights = classifier.coef_
    if len(names) == 2:  # With two labels the model stores one set of weights; the other is its opposite.
        weights = [-weights[0] / 2, weights[0] / 2]
    input_names = [name.split("__", 1)[1] for name in prepare.get_feature_names_out()]
    return chances, pd.DataFrame(weights * inputs, index=names, columns=input_names)


def corrected_csv(text, table, label_column, new_labels):
    """Return the CSV text with new_labels (row number -> label) put in and every other value untouched."""
    # Plain text cells keep values such as 007 or NA exactly as they were. Pandas skips blank lines, so skip them too.
    header, *rows = [cells for cells in csv.reader(io.StringIO(text, newline=""))
                     if len(cells) > 1 or "".join(cells).strip()]
    assert len(rows) == len(table), "the text and the table must have the same rows"
    position = table.columns.get_loc(label_column)
    spelling = {label: cells[position] for label, cells in zip(table[label_column], rows)}
    for row, new_label in new_labels.items():
        rows[row][position] = spelling[new_label]
    result = io.StringIO()
    csv.writer(result, lineterminator="\n").writerows([header, *rows])
    return result.getvalue()
