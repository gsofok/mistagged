![Mistagged: seven handwritten digits with label tags. The last one is a 2, but its tag says 7.](banner.png)

# Mistagged

**[Watch the video (2:39)](https://youtu.be/YEQxrHEsMHA)**

Find the bad labels in your dataset before they break your model.

Machine learning models learn from labeled examples. When some labels are wrong,
the model learns the mistakes too. Mistagged reads a labeled CSV, lists the rows
most likely to have the wrong label, shows why it suspects them, and lets a
person accept or reject each suggestion. Then you download the corrected file.

Track: **AI for People**

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/gsofok/mistagged.git
cd mistagged
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## How it works

1. **Split the rows into 5 groups.** A simple model (logistic regression) learns
   from 4 groups and predicts the labels of the fifth. This repeats until every
   row has been scored by a model that never saw it.
2. **Score each label.** Suspicion is 100% minus the chance the model gives to the
   current label. If the model prefers a different label, the row is flagged.
3. **Show the reason.** For each flagged row, a diagram shows the strongest clues
   for the suggested label and for the current one. Digits are split into a grid,
   so you can see which part of the picture each clue came from.
4. **A person decides.** Accept the suggestion, reject it, or choose another label,
   then download the corrected CSV. Only the labels you changed are different.

## Does it work?

We hid wrong labels in 5% of the rows and checked whether Mistagged found them:

| Demo | Rows | Wrong labels | Flagged rows | Wrong labels among them |
|---|---|---|---|---|
| Handwritten digits | 2,000 | 100 | 348 | 99 |
| Breast cancer | 569 | 28 | 52 | 27 |

Then we trained four common models before and after fixing the flagged labels, and
tested them on rows they never saw (average of 20 random splits):

| Model | Digits before | Digits after | Cancer before | Cancer after |
|---|---|---|---|---|
| Logistic regression | 79.8% | 87.1% | 95.9% | 97.2% |
| Decision tree | 64.0% | 68.7% | 87.0% | 92.3% |
| Nearest neighbor | 80.1% | 83.9% | 90.5% | 95.1% |
| Random forest | 90.2% | 90.3% | 95.9% | 95.5% |

Run `python compare.py` to repeat this test.

## Limits

- **It needs a person.** Many flagged labels are correct, and sometimes the label
  is wrong but so is the suggestion. Accepting every suggestion without looking
  gave lower accuracy than checking them.
- **The test above assumes the person is always right.** Real people are not.
- **The wrong labels were random.** Real mistakes can follow a pattern, which
  makes them harder to find. The settings were also chosen on these two datasets.
- **Some models gain little.** Random forest already copes well with wrong labels.
- **It works on tables.** Pictures must be stored as pixel columns, and long text
  is not supported well.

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

Python, scikit-learn, pandas, Streamlit.

**Use of AI:** I used Claude, an AI assistant, for coding, testing and writing.

Made for the 12 Days of AI hackathon.
