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

`demo_digits.csv` is 2,000 pictures from MNIST, a dataset of handwritten digits.
Each row is a 28 by 28 picture, stored as 784 pixel values:

LeCun, Y., Cortes, C., & Burges, C. The MNIST database of handwritten digits.
Downloaded from OpenML: https://www.openml.org/d/554.

**Changes:** we deliberately changed 5% of the labels in both files to test
Mistagged, and wrote the cancer labels as words. Do not use these files for
medical purposes.

## Built with

Python, scikit-learn, pandas, Streamlit. AI assistance: Claude

Made for the 12 Days of AI hackathon.