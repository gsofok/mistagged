"""Open the app without a browser and check the demo and upload paths."""
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=60).run()
assert not app.exception and not app.error
assert app.metric[0].value == "569"
assert 0 < int(app.metric[1].value) < 100

# A column that cannot be a label shows a message instead of crashing.
app.selectbox[0].select("mean radius").run()
assert not app.exception and len(app.error) == 1

app.radio[0].set_value("Upload my own CSV").run()
assert not app.exception and not app.metric
print("All checks passed.")
