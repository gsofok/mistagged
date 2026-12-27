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

## Built with

Python, scikit-learn, pandas, Streamlit. AI assistance: Claude

Made for the 12 Days of AI hackathon.