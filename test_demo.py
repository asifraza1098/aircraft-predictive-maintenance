from store import LOCKED, metrics, query
from streamlit.testing.v1 import AppTest


def test_policy():
    data = query("SELECT * FROM audit")
    assert len(data) == 3200 and data.unit_id.nunique() == 15
    assert metrics(data, LOCKED)["cost"] == 464
    assert metrics(data, 0.5)["missed"] > metrics(data, LOCKED)["missed"]


def test_life():
    df = query("SELECT * FROM life")
    assert (
        len(df) == 100
        and abs(df.eval("prediction-actual").abs().mean() - 18.071255) < 1e-5
    )


def test_dashboard():
    app = AppTest.from_file("app.py", default_timeout=90).run()
    assert not app.exception
    for i, page in enumerate([b.label for b in app.sidebar.button]):
        app.sidebar.button[i].click().run()
        assert app.title[0].value == page
        print(page, flush=True)
        assert not app.exception
        if i == 2:
            app.main.radio[0].set_value("50% reference").run()
            assert not app.exception and any(
                format(metrics(query("SELECT * FROM audit"), 0.5)["cost"], ",")
                in x.value
                for x in app.markdown
            )
        if i == 5:
            app.main.radio[0].set_value("Upload CSV").run()
            assert not app.exception


if __name__ == "__main__":
    test_policy()
    test_life()
    test_dashboard()
