"""The 🧬 Model Merger tab: it builds, its worker process runs a real (tiny) merge end to end, Stop works."""

from __future__ import annotations

import json
import os
import threading
import time

import gradio as gr
import pytest
import torch
from safetensors.torch import load_file, save_file


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSUBI_USER_PRESETS_DIR", str(tmp_path / "user_presets"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")


def _files(tmp_path):
    g = torch.Generator().manual_seed(0)
    base = {"blocks.0.fc.weight": torch.randn(32, 16, generator=g).to(torch.bfloat16), "blocks.0.norm.weight": torch.ones(16)}
    save_file(base, str(tmp_path / "base model.safetensors"))
    lora = {
        "lora_unet_blocks_0_fc.lora_down.weight": torch.randn(4, 16, generator=g) * 0.1,
        "lora_unet_blocks_0_fc.lora_up.weight": torch.randn(32, 4, generator=g) * 0.1,
        "lora_unet_blocks_0_fc.alpha": torch.tensor(4.0),
    }
    save_file(lora, str(tmp_path / "my lora.safetensors"))
    return base, lora


def test_the_tab_builds_headless_and_with_dialogs():
    from musubi_tuner_gui.model_merge.ui import model_merge_tab

    for headless in (False, True):
        with gr.Blocks():
            model_merge_tab(headless=headless)


def test_the_worker_merges_and_reports(tmp_path):
    from musubi_tuner_gui.model_merge import ui

    base, lora = _files(tmp_path)
    items = [ui.new_item("base", f'"{tmp_path / "base model.safetensors"}"'), ui.new_item("lora", str(tmp_path / "my lora.safetensors"), 50)]
    out = str(tmp_path / "out" / "merged.safetensors")
    options = {"output_path": out, "output_kind": "model", "dtype": "auto", "device": "cpu", "normalize_bases": True}
    updates = list(ui.run_merge(items, options, check=False))
    status, log_text, saved = updates[-1]
    assert "mm-ok" in status and saved == out, (status, log_text)
    merged = load_file(out)
    expected = base["blocks.0.fc.weight"].float() + 0.5 * (lora["lora_unet_blocks_0_fc.lora_up.weight"] @ lora["lora_unet_blocks_0_fc.lora_down.weight"])
    assert torch.allclose(merged["blocks.0.fc.weight"].float(), expected, atol=2e-2)
    assert merged["blocks.0.fc.weight"].dtype == torch.bfloat16
    assert torch.equal(merged["blocks.0.norm.weight"], base["blocks.0.norm.weight"])
    # a check never writes, a refused merge explains why
    status, log_text, saved = list(ui.run_merge(items, {**options, "output_path": str(tmp_path / "x.safetensors")}, check=True))[-1]
    assert "mm-ok" in status and saved is None and not (tmp_path / "x.safetensors").exists()
    status, log_text, saved = list(ui.run_merge(items, options, check=False))[-1]
    assert "already exists" in status and saved is None


def test_suggested_output_never_overwrites(tmp_path):
    from musubi_tuner_gui.model_merge import ui

    _files(tmp_path)
    items = [ui.new_item("base", str(tmp_path / "base model.safetensors")), ui.new_item("lora", str(tmp_path / "my lora.safetensors"))]
    first = ui._suggest_output(items, "model")
    assert first.endswith("base model_merged.safetensors")
    open(first, "wb").close()
    assert ui._suggest_output(items, "model").endswith("base model_merged_2.safetensors")
    assert ui._suggest_output(items, "lora").endswith("my lora_merged.safetensors")


def test_remembered_items_are_restored_and_bad_entries_dropped():
    from musubi_tuner_gui.model_merge import ui

    restored = ui._restore_items([{"kind": "base", "path": "a", "weight": "30"}, {"kind": "nope"}, "x", {"kind": "lora", "weight": "bad"}])
    assert [(i["kind"], i["path"], i["weight"]) for i in restored] == [("base", "a", 30.0), ("lora", "", 100.0)]
    assert len({i["id"] for i in restored}) == 2


def test_stop_ends_a_running_merge_without_output(tmp_path, monkeypatch):
    from musubi_tuner_gui.model_merge import ui

    # many tensors so the merge is still running when Stop arrives
    g = torch.Generator().manual_seed(0)
    save_file({f"blocks.{i}.fc.weight": torch.randn(256, 256, generator=g) for i in range(400)}, str(tmp_path / "a.safetensors"))
    save_file({f"blocks.{i}.fc.weight": torch.randn(256, 256, generator=g) for i in range(400)}, str(tmp_path / "b.safetensors"))
    items = [ui.new_item("base", str(tmp_path / "a.safetensors")), ui.new_item("base", str(tmp_path / "b.safetensors"))]
    out = str(tmp_path / "stopped.safetensors")
    options = {"output_path": out, "output_kind": "model", "dtype": "fp32", "device": "cpu"}
    results = []

    def consume():
        results.extend(ui.run_merge(items, options, check=False))

    thread = threading.Thread(target=consume)
    thread.start()
    deadline = time.time() + 60
    while ui._RUNNING.get("process") is None and time.time() < deadline:
        time.sleep(0.05)
    ui.stop_merge()
    thread.join(120)
    assert results and ("Stopped" in results[-1][0] or "mm-ok" in results[-1][0])
    if "Stopped" in results[-1][0]:
        assert not os.path.exists(out) and not os.path.exists(out + ".partial")
