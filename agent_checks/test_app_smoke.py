"""Smoke checks for the Streamlit page (no real model is called)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def test_home_page_controls():
    at = AppTest.from_file(APP).run()
    assert not at.exception
    assert at.selectbox[0].value == "calculator"
    assert "explain the most important result" in at.text_area[0].value
    assert {"Run my buddy", "Reset"} <= {b.label for b in at.button}


def test_missing_credential_gives_helpful_error_not_fake_success():
    at = AppTest.from_file(APP).run()
    _button(at, "Run my buddy").click().run()
    assert not at.exception
    assert any("No model credential" in e.value for e in at.error)
    assert not at.success


def test_simulated_outage_and_reset():
    at = AppTest.from_file(APP).run()
    at.checkbox[0].check().run()
    at.text_area[0].input("Suggest one next test").run()
    _button(at, "Run my buddy").click().run()
    assert any("Simulated outage" in e.value for e in at.error)
    _button(at, "Reset").click().run()
    assert "explain the most important result" in at.text_area[0].value
    assert not at.error


def test_switching_case_hides_old_result():
    at = AppTest.from_file(APP).run()
    at.checkbox[0].check().run()
    _button(at, "Run my buddy").click().run()
    at.selectbox[0].select("task_counter").run()
    assert any("hidden" in i.value for i in at.info)


def test_replay_is_labeled_and_renders_report(tmp_path, monkeypatch):
    import json
    import sys
    sys.path.insert(0, str(Path(APP).parent))
    from agent import run_buddy
    from test_agent_loop import final, scripted, tool

    run = run_buddy("calculator", "x", scripted(tool("inspect_case", "calculator"), tool("run_checks", "calculator"),
                                                final("not_passed")), "p", model_name="scripted-test-model")
    replay_dir = Path(APP).parent / "replays"
    replay_dir.mkdir(exist_ok=True)
    f = replay_dir / "zz_scripted_test_only.json"
    f.write_text(json.dumps(run))
    try:
        at = AppTest.from_file(APP).run()
        at.selectbox[1].select(f).run()
        _button(at, "Show saved replay").click().run()
        assert not at.exception
        html = " ".join(m.value for m in at.markdown)
        assert "SAVED REPLAY" in html and "NOT a fresh run" in html
        assert any("test_fractional_division" in c.value for c in at.code)
    finally:
        f.unlink()
