"""Open the app without a browser and check the demo and upload paths."""
import pandas as pd
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception and not app.error
assert "of 569 labels" in app.header[0].value

# Accept, reject and undo. Each decision removes that row from the table.
def lines():
    return list(app.dataframe[0].value["line"])

def click(name):
    next(button for button in app.button if button.label == name).click().run()
    assert not app.exception

first, second, third = lines()[:3]
click("Accept")
assert lines()[0] == second
click("Reject")
assert lines()[0] == third and len(lines()) == 50
decisions = app.session_state["Demo: breast cancer label"]
assert decisions == {first - 2: True, second - 2: False}
click("Undo last decision")
assert lines()[0] == second

# The demos already know which column is the label.
assert not app.selectbox

app.radio[0].set_value("Demo: handwritten digits").run()
assert len(app.metric) == 4
assert not app.exception and "of 2,000 labels" in app.header[0].value
assert app.dataframe[0].value["picture"].str.startswith("data:image/png").all()

app.radio[0].set_value("Upload my own CSV").run()
assert not app.exception and not app.header and not app.metric

# An uploaded file can be reviewed to the end. Files the app cannot use show a message instead of crashing.
def upload(content):
    app.file_uploader[0].set_value(("mine.csv", content, "text/csv")).run()
    assert not app.exception

rows = [f"{i},{i % 2 * 9 + i % 5},{'dog' if i % 2 or i == 8 else 'cat'}" for i in range(60)]
good = "\n".join(["id,size,animal", *rows])
upload(good.encode())
assert lines() == [10]
click("Accept")
assert "checked every" in app.success[0].value
click("Undo last decision")
assert lines() == [10]
app.selectbox[0].select("id").run()  # a column that cannot be a label
assert not app.exception and len(app.error) == 1
for bad in (good.replace("size", "line").encode(), good.replace(",", ";").encode(), good.encode("utf-16"), b""):
    upload(bad)
    assert len(app.error) == 1 and not app.dataframe

# The app says that checking the suggestions beats accepting them all. Make sure the results still show that.
results = pd.read_csv("comparison.csv")
assert len(results) == 8 and (results["checked"] > results["unchecked"]).all()
print("All checks passed.")
