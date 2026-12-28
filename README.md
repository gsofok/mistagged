# Mistagged

Find the bad labels in your dataset before they break your model.

Mistagged is a dataset health scanner for machine learning. Upload a labeled
CSV and it flags the rows most likely to be mislabeled, then retrains your
model with and without them so you can see the accuracy difference.

## Run it

```bash
git clone https://github.com/gsofok/mistagged.git
cd mistagged
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## How it works

---

## Demo data

`demo.csv` is based on the Breast Cancer Wisconsin (Diagnostic) dataset:

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5DW2B. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Changes:** we added readable labels and deliberately flipped 5% of them to
test Mistagged. Do not use this file for medical purposes.

## Built with

Python, scikit-learn, pandas, Streamlit. AI assistance: Claude

Made for the 12 Days of AI hackathon.