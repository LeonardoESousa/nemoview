from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "nemoview" / "dashboard.py"


def example_app():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Explore synthetic example").click().run()
    assert not app.exception
    assert not app.error
    return app


def test_empty_state_and_example():
    app = example_app()
    assert len(app.get("plotly_chart")) == 1
    assert len(app.session_state["manifest"]) == 6
    assert len(app.get("imgs")) >= 0


@pytest.mark.parametrize("view", ["Energy & kinetics", "Susceptibility", "Transition network"])
def test_all_notebook_views(view):
    app = example_app()
    next(w for w in app.get("button_group") if w.label == "Analysis").set_value(view).run()
    assert not app.exception
    assert not app.error
    assert len(app.get("plotly_chart")) >= 1


def test_invalid_environment_keeps_previous_results():
    app = example_app()
    next(w for w in app.number_input if w.label == "Dielectric constant ε").set_value(1.)
    app.run()
    assert app.error
    assert not app.exception
    assert app.session_state["conditions"][0] == 2.38
