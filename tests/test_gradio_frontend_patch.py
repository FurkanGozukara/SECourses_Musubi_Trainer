"""The page speed-ups: Gradio's slow frontend functions are served replaced, and quiet events share one progress target."""

import gradio as gr
import pytest
from fastapi.testclient import TestClient

from musubi_tuner_gui import gradio_frontend_patch as patch
from musubi_tuner_gui.page_compression import app_kwargs


@pytest.fixture()
def fresh():
    patch.patched_files.cache_clear()
    yield
    patch.patched_files.cache_clear()


def test_every_replacement_fits_the_installed_gradio(fresh):
    """Fails after a Gradio update that changed these functions: the page still works, but loads several times slower."""
    text = "".join(content.decode("utf-8") for content, _etag in patch.patched_files().values())
    for pattern, original, replacement in patch.REPLACEMENTS:
        assert replacement in text, f"{pattern}: Gradio's code changed, see gradio_frontend_patch.py"
        assert original not in text


def test_the_replaced_files_are_served_and_the_others_are_not_touched(fresh):
    with gr.Blocks() as demo:
        gr.Textbox("x")
    app, _, _ = demo.launch(prevent_thread_lock=True, app_kwargs=app_kwargs())
    try:
        client = TestClient(app)
        assert patch.patched_files()
        for name, (content, etag) in patch.patched_files().items():
            plain = client.get(f"/assets/{name}", headers={"Accept-Encoding": "identity"})
            assert plain.status_code == 200 and plain.content == content
            assert plain.headers["content-type"].startswith("text/javascript") and plain.headers["etag"] == etag
            packed = client.get(f"/assets/{name}", headers={"Accept-Encoding": "br"})
            assert packed.headers.get("content-encoding") == "br" and packed.content == content
            assert client.get(f"/assets/{name}", headers={"If-None-Match": etag}).status_code == 304
        assert client.get("/assets/does-not-exist.js").status_code == 404
        assert "gradio" in client.get("/").text
    finally:
        demo.close()


def test_it_can_be_turned_off(fresh, monkeypatch):
    monkeypatch.setenv("MUSUBI_GRADIO_PATCH", "0")
    assert patch.patched_files() == {}


def test_quiet_events_report_to_the_sink():
    from musubi_tuner_gui.unified.app import quiet_hidden_progress

    with gr.Blocks() as demo:
        sink = gr.HTML("")
        other = gr.HTML("")
        box, button = gr.Textbox(), gr.Button()
        button.click(lambda: "a", outputs=[box], show_progress="hidden")
        button.click(lambda: "a", outputs=[box], show_progress="hidden", show_progress_on=[other])
        button.click(lambda: "a", outputs=[box])
    quiet_hidden_progress(demo, sink)
    hidden, own, visible = demo.fns.values()
    assert hidden.show_progress_on == [sink] and own.show_progress_on == [other] and not visible.show_progress_on
    targets = [dep["show_progress_on"] for dep in demo.get_config_file()["dependencies"]]
    assert targets == [[sink._id], [other._id], None]
