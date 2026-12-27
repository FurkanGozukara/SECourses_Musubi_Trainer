"""Kandinsky S2V (speech to video): Task s2v of the Kandinsky 6 spec and its own unified card."""

from __future__ import annotations

import os

import pytest
import toml

from musubi_tuner_gui import checkpoint_skip
from musubi_tuner_gui import image_models_gui as m
from musubi_tuner_gui.full_finetune_gui import FULL_FINE_TUNING_MODE, LORA_TRAINING_MODE
from musubi_tuner_gui.unified import links
from musubi_tuner_gui.unified import presets as P
from musubi_tuner_gui.unified.backends import get_backend
from musubi_tuner_gui.unified.dataset_tools import dataset_profile, prepare_dataset
from musubi_tuner_gui.unified.registry import get_entry

SCRIPTS = os.path.join(os.path.dirname(m.scriptdir), "SECourses_Musubi_Trainer", "musubi-tuner", "src", "musubi_tuner")


def _parameters(tmp_path, **overrides):
    """Only the files S2V needs exist: the run must not ask for the Kandinsky 6 audio VAE, vocoder or Qwen2.5-VL."""
    values = {**m.architecture_defaults(m.KANDINSKY_6), "task": "s2v", "training_mode": LORA_TRAINING_MODE, **m.S2V_RECIPE}
    dit = tmp_path / "models" / m.S2V_LITE_DIT
    dit.parent.mkdir(parents=True, exist_ok=True)
    dit.write_bytes(b"x")
    values["dit"] = str(dit)
    for key in ("vae", "text_encoder_clip", "text_encoder_omni"):
        folder = tmp_path / "models" / key
        folder.mkdir(exist_ok=True)
        values[key] = str(folder)
    values.update(audio_vae="", vocoder="", text_encoder_qwen="")
    dataset = tmp_path / "dataset.toml"
    dataset.write_text('[general]\nresolution = [768, 512]\n[[datasets]]\nvideo_directory = "x"\n', encoding="utf-8")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("a man talks --i face.png --ra voice.wav\n", encoding="utf-8")
    values.update(
        dataset_config_mode="Use TOML File", dataset_config=str(dataset), output_dir=str(tmp_path / "out"), output_name="unit",
        sample_prompts=str(prompts), sample_every_n_epochs=1,
    )
    values.update(overrides)
    return [(key, values.get(key)) for key in m.param_keys(m.KANDINSKY_6)]


def _run(tmp_path, **overrides):
    config = tmp_path / "run.toml"
    return m.prepare_workflow("kandinsky6", _parameters(tmp_path, **overrides), str(config), python_cmd="python"), toml.load(config)


def test_task_s2v_runs_the_s2v_scripts_with_only_its_own_files(tmp_path):
    workflow, data = _run(tmp_path, caching_teo_low_vram=True, caching_latent_vae_memory_gb=6)
    latent, text, train = workflow.latent_cache_command, workflow.text_cache_command, workflow.train_command
    names = ("kandinsky6_s2v_cache_latents.py", "kandinsky6_s2v_cache_text_encoder_outputs.py", "kandinsky6_s2v_train_network.py")
    for command, name in zip((latent, text, train), names):
        script = next(part for part in command if part.endswith(".py") and "kandinsky" in part)
        assert os.path.basename(script) == name and os.path.isfile(script)
    assert "--text_encoder_omni" in latent and "--audio_vae" not in latent
    assert latent[latent.index("--vae_tiling_memory_gb") + 1] == "6"
    assert "--text_encoder_omni" in text and "--text_encoder_clip" in text and "--low_vram_text_encoding" in text
    assert data["task"] == "s2v" and data["network_module"] == "networks.lora_kandinsky_s2v"
    assert data["scheduler_scale"] == 10.0 and data["low_vram_text_encoding"] is True
    assert data["dit"].endswith("kandinsky_s2v_lite.safetensors")
    assert not m.K6_ONLY_RUN_KEYS & data.keys() and "caching_teo_low_vram" not in data


def test_kandinsky6_runs_stay_as_they_were(tmp_path):
    values = dict(_parameters(tmp_path, task="t2av", scheduler_scale=1.0))
    for key in ("audio_vae", "vocoder", "text_encoder_qwen"):
        values[key] = str(tmp_path / "models")
    config = tmp_path / "run.toml"
    workflow = m.prepare_workflow("kandinsky6", list(values.items()), str(config), python_cmd="python")
    data = toml.load(config)
    assert any(part.endswith("kandinsky6_train_network.py") for part in workflow.train_command)
    assert data["network_module"] == "networks.lora_kandinsky6"
    assert "text_encoder_omni" not in data and "low_vram_text_encoding" not in data


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"training_mode": FULL_FINE_TUNING_MODE}, "LoRA"),
        ({"fp8_base": True}, "FP8"),
        ({"compile": True}, "Compile"),
        ({"num_frames": 129}, "125"),
        ({"num_frames": 124}, "4\\*n\\+1"),
        ({"blocks_to_swap": 29}, "28"),
        ({"discrete_flow_shift": 3.0}, "Scheduler Scale"),
        ({"scheduler_scale": 0}, "Scheduler Scale"),
        ({"text_encoder_omni": ""}, "Qwen2.5-Omni"),
    ],
)
def test_settings_the_trainer_refuses_stop_before_start(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, **changes)


def test_block_counts_and_pro_limit(tmp_path):
    params = dict(_parameters(tmp_path))
    assert checkpoint_skip.block_count("kandinsky6", params) == 36
    assert checkpoint_skip.block_count("kandinsky6", {**params, "dit": "x/kandinsky_s2v_pro.safetensors"}) == 68
    m.KANDINSKY_S2V.validate({**params, "dit": "x/kandinsky_s2v_pro.safetensors", "blocks_to_swap": 56}, False)


def test_switching_the_task_switches_the_released_dit_only(tmp_path):
    s2v = tmp_path / m.S2V_LITE_DIT
    k6 = tmp_path / m.K6_LITE / "transformer" / "diffusion_pytorch_model.safetensors"
    for path in (s2v, k6):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"x")
    same = lambda left, right: os.path.normcase(os.path.normpath(left)) == os.path.normcase(os.path.normpath(str(right)))  # noqa: E731
    assert same(m.switch_kandinsky_dit("s2v", str(k6), str(tmp_path)), s2v)
    assert same(m.switch_kandinsky_dit("s2v", "", str(tmp_path)), s2v)
    assert same(m.switch_kandinsky_dit("t2av", str(s2v), str(tmp_path)), k6)
    assert m.switch_kandinsky_dit("s2v", "D:/mine/my_s2v.safetensors", str(tmp_path)) is None
    assert m.switch_kandinsky_dit("r2av", str(k6), str(tmp_path)) is None
    assert m.switch_kandinsky_dit("s2v", str(k6), str(tmp_path / "empty")) == ""


def test_card_fixes_the_task_and_follows_its_model_file(tmp_path, monkeypatch):
    entry = get_entry("kandinsky_s2v")
    keys = set(m.param_keys(m.KANDINSKY_6))
    assert {**entry.fixed, **entry.default_overrides}.keys() <= keys and entry.locked_keys <= keys
    assert {key: entry.default_overrides[key] for key in m.S2V_RECIPE} == m.S2V_RECIPE
    dit = tmp_path / m.S2V_LITE_DIT
    dit.parent.mkdir(parents=True)
    dit.write_bytes(b"x")
    monkeypatch.setattr(links, "_model_dir", lambda _key: str(tmp_path))
    values = {"task": "s2v", "dit": f"Training_Models_Kandinsky_6/{m.K6_LITE}/transformer/diffusion_pytorch_model.safetensors", "scheduler_scale": 7.0}
    changes = links.on_load("kandinsky6", entry.fixed, entry.default_overrides, values, preset_loaded=True)
    assert set(changes) == {"dit"} and changes["dit"].endswith("kandinsky_s2v_lite.safetensors")
    assert [choice[1] for choice in get_entry("kandinsky6").choice_overrides["task"]] == ["t2av", "ti2av", "r2av"]


def test_presets_name_their_card(tmp_path):
    for task, card in (("s2v", "kandinsky_s2v"), ("t2av", "kandinsky6")):
        path = tmp_path / f"{task}.toml"
        module = "networks.lora_kandinsky_s2v" if task == "s2v" else "networks.lora_kandinsky6"
        path.write_text(toml.dumps({"network_module": module, "task": task}), encoding="utf-8")
        found = P.identify_preset(str(path))
        assert (found.entry_key if hasattr(found, "entry_key") else found[1]) == card
    assert P._name_hint("D:/x/Kandinsky_S2V_man.toml") == "kandinsky_s2v"


def test_folder_datasets_take_videos_only(tmp_path):
    parent = tmp_path / "data"
    for folder, name in (("1_talk", "a.mp4"), ("1_photos", "b.png")):
        (parent / folder).mkdir(parents=True)
        (parent / folder / name).write_bytes(b"x")
    (parent / "1_talk" / "still.png").write_bytes(b"x")
    values = {**dict(_parameters(tmp_path)), "dataset_config_mode": "Generate from Folder Structure", "parent_folder_path": str(parent), "output_dir": str(tmp_path)}
    messages = prepare_dataset("kandinsky6", values)
    datasets = toml.load(values["dataset_config"])["datasets"]
    assert len(datasets) == 1 and datasets[0]["video_directory"].endswith("1_talk") and datasets[0]["target_frames"] == [125]
    assert any("not images" in line for line in messages)
    assert dataset_profile("kandinsky6", values) == "video_only" and dataset_profile("kandinsky6", {"task": "t2av"}) == "video"


def test_unified_backend_knows_the_new_settings():
    specs = {spec.key: spec for spec in get_backend("kandinsky6").specs}
    assert specs["text_encoder_omni"].kind == "folder" and specs["text_encoder_omni"].section == "model"
    assert "s2v" in str(specs["task"].choices) and "caching_teo_low_vram" in specs
