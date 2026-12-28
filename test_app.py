"""Open the app without a browser and check the demo and upload paths."""
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception and not app.error
assert "of 569 labels" in app.header[0].value

# A column that cannot be a label shows a message instead of crashing.
app.selectbox[0].select("mean radius").run()
assert not app.exception and len(app.error) == 1

app.radio[0].set_value("Demo: handwritten digits").run()
assert not app.exception and "of 2,000 labels" in app.header[0].value
assert app.dataframe[0].value["picture"].str.startswith("data:image/png").all()

app.radio[0].set_value("Upload my own CSV").run()
assert not app.exception and not app.header
print("All checks passed.")
