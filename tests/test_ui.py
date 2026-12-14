"""Drive the Streamlit app headlessly (skipped when streamlit is not installed)."""
import pytest

from conftest import ROOT

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_generate_then_edit_in_the_ui():
    app = AppTest.from_file(str(ROOT / "ui" / "app_streamlit.py"), default_timeout=30).run()
    assert not app.exception
    app.chat_input[0].set_value("Start → Collect Info → Valid? → Save or Retry").run()
    assert "generate" in app.chat_message[1].markdown[0].value
    assert any("Valid?" in c.value for c in app.code)
    app.chat_input[0].set_value("connect 'Retry' to 'Collect Info'").run()
    assert "edit" in app.chat_message[1].markdown[0].value
    assert any("n5 --> n2" in c.value for c in app.code)
