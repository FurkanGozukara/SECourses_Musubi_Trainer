"""📈 LoRA Post-Hoc EMA (Tools): finding a run's checkpoints, the weights, the merge and the tab."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from musubi_tuner_gui import lora_ema as E

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _save(path, value: float, steps: int | None, *, extra_key: bool = False, alpha: float = 4.0):
    tensors = {
        "lora_unet_a.lora_down.weight": torch.full((4, 8), value, dtype=torch.bfloat16),
        "lora_unet_a.lora_up.weight": torch.full((8, 4), -value, dtype=torch.float32),
        "lora_unet_a.alpha": torch.tensor(alpha),
        "lora_unet_a.dora_scale": torch.full((1, 8), 1.0 + value, dtype=torch.float32),
    }
    if extra_key:
        tensors["lora_unet_b.lora_down.weight"] = torch.zeros(2, 2)
    metadata = {"ss_steps": str(steps)} if steps is not None else {}
    save_file(tensors, str(path), metadata=metadata)


def _run_folder(tmp_path, *, wan=False, comfy=False):
    for epoch in (1, 2, 3, 4):
        _save(tmp_path / f"my_lora-{epoch:06d}.safetensors", float(epoch), epoch * 100)
        if wan:
            _save(tmp_path / f"my_lora-{epoch:06d}_high_noise.safetensors", 10.0 + epoch, epoch * 100)
        if comfy:
            _save(tmp_path / f"my_lora-{epoch:06d}.comfy.safetensors", 20.0 + epoch, epoch * 100)
    # the final save repeats epoch 4 (same step): left out
    _save(tmp_path / "my_lora.safetensors", 4.0, 400)
    if wan:
        _save(tmp_path / "my_lora_high_noise.safetensors", 14.0, 400)
    _save(tmp_path / "other-step00000050.safetensors", 1.0, 50)
    _save(tmp_path / "other-step00000100.safetensors", 2.0, 100)
    _save(tmp_path / "single-000001.safetensors", 1.0, 10)  # one checkpoint: not a run
    (tmp_path / "notes.txt").write_text("x")
    return tmp_path


def test_runs_are_found_grouped_and_ordered(tmp_path):
    runs = {run.stem: run for run in E.find_runs(str(_run_folder(tmp_path)))}
    assert set(runs) == {"my_lora", "other"}
    assert [os.path.basename(c.path) for c in runs["my_lora"].checkpoints] == [f"my_lora-{e:06d}.safetensors" for e in (1, 2, 3, 4)]
    assert [c.step for c in runs["other"].checkpoints] == [50, 100]


def test_a_final_save_after_the_last_numbered_one_is_kept(tmp_path):
    for epoch in (1, 2):
        _save(tmp_path / f"run-{epoch:06d}.safetensors", float(epoch), epoch * 10)
    _save(tmp_path / "run.safetensors", 3.0, 25)
    (run,) = E.find_runs(str(tmp_path))
    assert [c.final for c in run.checkpoints] == [False, False, True]


def test_ema_outputs_are_not_taken_as_checkpoints(tmp_path):
    _run_folder(tmp_path)
    _save(tmp_path / "my_lora_ema.safetensors", 9.0, 400)
    _save(tmp_path / "my_lora_ema-000001.safetensors", 9.0, 400)
    assert {run.stem for run in E.find_runs(str(tmp_path))} == {"my_lora", "other"}


def _recursion(values, mode, **kwargs):
    """The scripts' recursion on scalars (power mode with the oldest selected file at t = 1)."""
    state = values[0]
    if mode == E.POWER:
        gamma = E.sigma_rel_to_gamma(kwargs["sigma_rel"])
        for t, value in enumerate(values[1:], start=2):
            b = (1 - 1 / t) ** (gamma + 1)
            state = state * b + value * (1 - b)
    else:
        beta, beta2 = kwargs["beta"], kwargs.get("beta2") or kwargs["beta"]
        n = len(values) - 1
        for i, value in enumerate(values[1:]):
            b = beta + (beta2 - beta) * (i / (n - 1)) if n > 1 else beta
            state = state * b + value * (1 - b)
    return state


@pytest.mark.parametrize(
    "mode,kwargs",
    [(E.POWER, {"sigma_rel": 0.2}), (E.POWER, {"sigma_rel": 0.05}), (E.FIXED, {"beta": 0.9}), (E.FIXED, {"beta": 0.8, "beta2": 0.95})],
)
@pytest.mark.parametrize("count", [2, 3, 7])
def test_weights_equal_the_recursion(mode, kwargs, count):
    weights = E.ema_weights(count, mode, **kwargs)
    assert sum(weights) == pytest.approx(1.0)
    values = [float(i * i + 1) for i in range(count)]
    assert sum(w * v for w, v in zip(weights, values)) == pytest.approx(_recursion(values, mode, **kwargs))


def test_power_ema_gives_every_selected_checkpoint_a_weight():
    weights = E.ema_weights(3, E.POWER, sigma_rel=0.2)
    assert all(w > 0 for w in weights) and weights == sorted(weights)  # newer weighs more


def test_out_of_range_settings_are_refused():
    with pytest.raises(ValueError):
        E.ema_weights(4, E.POWER, sigma_rel=0.5)
    with pytest.raises(ValueError):
        E.ema_weights(4, E.FIXED, beta=1.0)


def test_merge_is_the_weighted_average_in_each_tensor_dtype(tmp_path):
    (run, _) = sorted(E.find_runs(str(_run_folder(tmp_path))), key=lambda r: r.stem)
    selected = run.checkpoints[-3:]
    weights = E.ema_weights(3, E.POWER, sigma_rel=0.2)
    out = tmp_path / "out" / "ema.safetensors"
    E.merge([c.path for c in selected], weights, str(out), info={"mode": E.POWER})
    expected = sum(w * v for w, v in zip(weights, (2.0, 3.0, 4.0)))
    with safe_open(str(out), framework="pt") as handle:
        down = handle.get_tensor("lora_unet_a.lora_down.weight")
        up = handle.get_tensor("lora_unet_a.lora_up.weight")
        assert down.dtype == torch.bfloat16 and up.dtype == torch.float32
        assert torch.allclose(up, torch.full_like(up, -expected))
        assert torch.allclose(down.float(), torch.full((4, 8), expected), atol=0.02)
        assert torch.allclose(handle.get_tensor("lora_unet_a.dora_scale"), torch.full((1, 8), 1.0 + expected))
        assert float(handle.get_tensor("lora_unet_a.alpha")) == 4.0
        record = json.loads(handle.metadata()["ss_post_hoc_ema"])
        assert record["files"] == [os.path.basename(c.path) for c in selected] and record["mode"] == E.POWER
        assert handle.metadata()["ss_steps"] == "400"  # the newest file's metadata
    assert not os.path.exists(str(out) + ".partial")


def test_checkpoints_of_different_runs_are_refused(tmp_path):
    _save(tmp_path / "a.safetensors", 1.0, 1)
    _save(tmp_path / "b.safetensors", 2.0, 2, extra_key=True)
    _save(tmp_path / "c.safetensors", 2.0, 2, alpha=8.0)
    with pytest.raises(ValueError, match="other tensors"):
        E.merge([str(tmp_path / "a.safetensors"), str(tmp_path / "b.safetensors")], [0.5, 0.5], str(tmp_path / "o.safetensors"))
    with pytest.raises(ValueError, match="alpha differs"):
        E.merge([str(tmp_path / "a.safetensors"), str(tmp_path / "c.safetensors")], [0.5, 0.5], str(tmp_path / "o.safetensors"))


def test_high_noise_and_comfy_siblings_get_their_own_outputs(tmp_path):
    runs = {run.stem: run for run in E.find_runs(str(_run_folder(tmp_path, wan=True, comfy=True)))}
    run = runs["my_lora"]
    jobs = E.plan_outputs(run, run.checkpoints[-2:], str(tmp_path / "x.safetensors"))
    outputs = sorted(os.path.basename(output) for _, output in jobs)
    assert outputs == ["x.comfy.safetensors", "x.safetensors", "x_high_noise.safetensors"]
    high = next(files for files, output in jobs if output.endswith("_high_noise.safetensors"))
    assert [os.path.basename(f) for f in high] == ["my_lora-000003_high_noise.safetensors", "my_lora-000004_high_noise.safetensors"]


def test_worker_writes_every_output(tmp_path):
    run = next(r for r in E.find_runs(str(_run_folder(tmp_path, wan=True))) if r.stem == "my_lora")
    output = str(tmp_path / "ema.safetensors")
    recipe = {"jobs": E.plan_outputs(run, run.checkpoints, output), "weights": E.ema_weights(4, E.POWER, sigma_rel=0.2), "info": {}}
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe), encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "musubi_tuner_gui.lora_ema", str(path)], cwd=APP, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    done = [json.loads(line)["output"] for line in result.stdout.splitlines() if '"done"' in line]
    assert sorted(os.path.basename(p) for p in done) == ["ema.safetensors", "ema_high_noise.safetensors"]


def test_the_tab_creates_the_file_and_refuses_to_overwrite(tmp_path):
    from musubi_tuner_gui import lora_ema_gui as G

    folder = str(_run_folder(tmp_path))
    run_update, slider, table, output = G.find(folder, E.POWER, 0.2, 0.9, None)
    assert run_update["value"] in ("my_lora", "other") and "Weight" in table
    status = G.create(folder, "my_lora", 3, E.POWER, 0.2, 0.9, None, str(tmp_path / "res.safetensors"), False)
    assert status.startswith("✅") and os.path.isfile(tmp_path / "res.safetensors")
    again = G.create(folder, "my_lora", 3, E.POWER, 0.2, 0.9, None, str(tmp_path / "res.safetensors"), False)
    assert "exists" in again
    into_source = G.create(folder, "my_lora", 3, E.POWER, 0.2, 0.9, None, str(tmp_path / "my_lora-000004.safetensors"), True)
    assert "one of the checkpoints" in into_source


def test_the_tab_builds_headless():
    import gradio as gr

    from musubi_tuner_gui.lora_ema_gui import lora_ema_tab

    with gr.Blocks():
        lora_ema_tab(headless=True)
