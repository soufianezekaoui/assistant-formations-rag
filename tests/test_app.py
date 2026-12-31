from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


def test_web_app_answers_a_question(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("RETRIEVER", "bm25")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    app.chat_input[0].set_value("Combien coûte la formation Docker ?").run()
    assert not app.exception
    assert any("1 790 € HT" in block.value for block in app.markdown)
