"""MiniMax H3 Image and MiniMax H3 Image Edit: run TOMLs, training adapter, dataset rules, cards."""

import os
import sys

import pytest
import toml

from musubi_tuner_gui import image_models_gui as image_models
from musubi_tuner_gui.full_finetune_gui import FULL_FINE_TUNING_MODE
from musubi_tuner_gui.unified import presets, registry

KEY = "minimax_h3_image"
ADAPTER = "minimax_h3_image_training_adapter_v1.safetensors"


def _touch(path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return str(path)


def _parameters(tmp_path, **overrides):
    spec = image_models.get_spec(KEY)
    full = overrides.get("training_mode") == FULL_FINE_TUNING_MODE
    values = dict(image_models.architecture_defaults(spec, full))
    for item in spec.model_paths:
        values[item.key] = _touch(tmp_path / "models" / (spec.full_model_files.get(item.key, item.filename) if full else item.filename))
    dataset = tmp_path / "dataset.toml"
    dataset.write_text('[general]\nresolution = [1024, 1024]\n[[datasets]]\nimage_directory = "x"\n', encoding="utf-8")
    values.update(dataset_config_mode="Use TOML File", dataset_config=str(dataset), output_dir=str(tmp_path / "out"), output_name="unit", sample_prompts="")
    values.update(overrides)
    return [(key, values.get(key)) for key in image_models.param_keys(spec)]


def _run(tmp_path, **overrides):
    config = tmp_path / "run.toml"
    workflow = image_models.prepare_workflow(KEY, _parameters(tmp_path, **overrides), str(config), python_cmd="python")
    return workflow, toml.load(config), config


def _trainer_args(module_name: str, config, monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "musubi-tuner", "src"))
    import importlib

    module = importlib.import_module(module_name)
    from musubi_tuner.training.parser_common import setup_parser_common

    if hasattr(module, "create_parser"):
        parser, parse_args = module.create_parser(), module.parse_args
    else:
        parser, parse_args = module.minimax_h3_image_setup_parser(setup_parser_common()), module.parse_args
    monkeypatch.setattr(sys, "argv", ["train", "--config_file", str(config)])  # read_config_from_file parses sys.argv again
    return parse_args(parser)


def test_lora_run_merges_the_adapter_for_training_only(tmp_path, monkeypatch):
    workflow, data, config = _run(tmp_path)
    assert [os.path.basename(path) for path in data["base_weights"]] == [ADAPTER]
    assert data["base_weights_multiplier"] == [1.0] and data["base_weights_sample_multiplier"] == [0.0]
    assert "training_adapter_path" not in data and "training_adapter" not in data
    assert data["convrot_int8"] is True and "fp8_base" not in data
    args = _trainer_args("musubi_tuner.minimax_h3_image_train_network", config, monkeypatch)
    assert args.convrot_int8 and args.base_weights_sample_multiplier == [0.0] and args.text_encoder_blocks_to_swap == 50
    assert args.network_module == "networks.lora_minimax_h3" and args.weighting_scheme == "none" and args.vae_dtype == "float16"

    text = workflow.commands[1]
    assert text[text.index("--text_encoder_blocks_to_swap") + 1] == "50"
    assert text[1].endswith("minimax_h3_image_cache_text_encoder_outputs.py")
    latent = workflow.commands[0]
    assert latent[1].endswith("minimax_h3_image_cache_latents.py")
    for command in (latent, text):
        assert os.path.isfile(command[1])


def test_fine_tuning_run_keeps_the_adapter_beside_the_weights(tmp_path, monkeypatch):
    workflow, data, config = _run(tmp_path, training_mode=FULL_FINE_TUNING_MODE, blocks_to_swap=20)
    assert os.path.basename(data["training_adapter"]) == ADAPTER
    assert not data.get("base_weights") and "convrot_int8" not in data and "network_module" not in data
    assert data["block_swap_trainable_ring"] is True and data["use_pinned_memory_for_block_swap"] is True
    assert any(str(part).endswith("minimax_h3_image_train.py") for part in workflow.train_command)
    args = _trainer_args("musubi_tuner.minimax_h3_image_train", config, monkeypatch)
    assert args.training_adapter == data["training_adapter"] and args.full_bf16 and args.fused_backward_pass


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"dataset_batch_size": 2}, "one image per step"),
        ({"blocks_to_swap": 49}, "between 0 and 48"),
        ({"text_encoder_blocks_to_swap": 51}, "between 0 and 50"),
    ],
)
def test_refused_settings(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        _run(tmp_path, **overrides)


def test_fine_tuning_refuses_the_int8_dit(tmp_path):
    dit = _touch(tmp_path / "models" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    with pytest.raises(ValueError, match="trains BF16 weights"):
        _run(tmp_path, training_mode=FULL_FINE_TUNING_MODE, dit=dit)
    _run(tmp_path, dit=dit)  # LoRA training takes it


def test_fine_tuning_without_the_bf16_dit_names_its_download(tmp_path):
    entry = next(entry for entry in registry.ENTRIES if entry.key == KEY)
    assert "minimax_h3_image_bf16" in [key for _label, key in entry.download_bundles]
    for dit in ("", str(tmp_path / "minimax_h3_image_pruned_bf16.safetensors")):
        with pytest.raises(ValueError, match="minimax_h3_image_bf16"):
            _run(tmp_path, training_mode=FULL_FINE_TUNING_MODE, dit=dit)


def test_downloads_hold_the_files_the_presets_name():
    """The LoRA presets need the first download only; the fine-tuning presets need the BF16 one besides."""
    import importlib.util

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script = os.path.join(root, "Download_Train_Models.py")
    if not os.path.isfile(script):
        pytest.skip("no downloader next to the app")
    module_spec = importlib.util.spec_from_file_location("download_train_models_h3_image", script)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    files = {key: {item["local"] for item in module.MODEL_CONFIGS[key]["files"]} for key in ("minimax_h3_image", "minimax_h3_image_bf16")}
    checked = 0
    for entry in registry.ENTRIES:
        if entry.key not in ("minimax_h3_image", "minimax_h3_image_edit"):
            continue
        for mode in entry.modes:
            wanted = files["minimax_h3_image"] | (files["minimax_h3_image_bf16"] if mode == "full" else set())
            for item in presets.shipped_presets(entry, mode):
                data = toml.load(item.path)
                named = {data[key].rsplit("/", 1)[1] for key in ("dit", "vae", "text_encoder", "training_adapter_path")}
                assert named <= wanted and ("bf16" in data["dit"]) == (mode == "full"), item.path
                checked += 1
    assert checked or not presets.shipped_presets(next(entry for entry in registry.ENTRIES if entry.key == KEY), "lora")


def test_edit_dataset_caps_the_references_at_the_training_resolution(tmp_path):
    from PIL import Image

    folder = tmp_path / "data" / "1_edit"
    (folder / "control_images").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(folder / "a.png")
    Image.new("RGB", (64, 96)).save(folder / "control_images" / "a_0.png")
    (folder / "a.txt").write_text("make it red", encoding="utf-8")
    spec = image_models.get_spec(KEY)
    values = dict(_parameters(tmp_path, parent_folder_path=str(tmp_path / "data"), use_control_images=True,
                              dataset_resolution_width=1536, dataset_resolution_height=1536))
    path, _ = image_models.create_dataset_config(spec, values)
    dataset = toml.load(path)["datasets"][0]
    assert list(dataset["control_resolution"]) == [1536, 1536] and dataset["control_directory"].endswith("control_images")


def test_presets_are_told_apart_from_the_video_model(tmp_path):
    entries = {entry.key: entry for entry in registry.ENTRIES}
    assert entries["minimax_h3_image_edit"].modes == ("lora",)
    for data, expected in (
        ({"network_module": "networks.lora_minimax_h3", "vae": "a", "use_control_images": False}, "minimax_h3_image"),
        ({"network_module": "networks.lora_minimax_h3", "vae": "a", "use_control_images": True}, "minimax_h3_image_edit"),
        ({"network_module": "networks.lora_minimax_h3", "video_vae": "a", "audio_vae": "b"}, "minimax_h3"),
    ):
        path = tmp_path / "mine.toml"
        path.write_text(toml.dumps(data), encoding="utf-8")
        assert presets.identify_preset(str(path)).entry_key == expected
