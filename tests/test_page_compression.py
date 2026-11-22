"""The page and /config go out compressed (Gradio only compresses paths with a file extension); events do not."""

import gzip

import brotli
import gradio as gr
from fastapi.testclient import TestClient

from musubi_tuner_gui.page_compression import app_kwargs


def _client():
    with gr.Blocks() as demo:
        gr.Textbox("x" * 20000, label="big")
    app, _, _ = demo.launch(prevent_thread_lock=True, app_kwargs=app_kwargs())
    return demo, TestClient(app)


def test_page_and_config_are_compressed():
    demo, client = _client()
    try:
        for path in ("/", "/config"):
            plain = client.get(path, headers={"Accept-Encoding": "identity"})
            br = client.get(path, headers={"Accept-Encoding": "br"})
            gz = client.get(path, headers={"Accept-Encoding": "gzip"})
            assert plain.status_code == br.status_code == gz.status_code == 200
            assert br.headers.get("content-encoding") == "br" and gz.headers.get("content-encoding") == "gzip"
            assert int(br.headers["content-length"]) < len(plain.content) // 3
            # the client decodes: the content is the same page
            assert br.content == plain.content == gz.content
    finally:
        demo.close()
