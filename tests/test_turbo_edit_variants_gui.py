"""Qwen-Image 2.1 Turbo, Krea 2 Turbo and Krea 2 Edit (V39): training adapters, run TOMLs, edit datasets, links, cards."""

import os
import sys

import pytest
import toml

from musubi_tuner_gui import image_models_gui as image_models
from musubi_tuner_gui import modern_image_lora_gui as modern
from musubi_tuner_gui.full_finetune_gui import FULL_FINE_TUNING_MODE, LORA_TRAINING_MODE
from musubi_tuner_gui.unified import links, presets, registry


def _touch(path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return str(path)


def _dataset_toml(tmp_path) -> str:
    dataset = tmp_path / "dataset.toml"
    dataset.write_text('[general]\nresolution = [512, 512]\n[[datasets]]\nimage_directory = "x"\n', encoding="utf-8")
    return str(dataset)


# ------------------------------------------------------------------------------------------------ Qwen-Image 2.1 Turbo
def _qwen_parameters(tmp_path, **overrides):
    spec = image_models.get_spec("qwen_image_21")
    full = overrides.get("training_mode") == FULL_FINE_TUNING_MODE
    values = dict(image_models.architecture_defaults(spec, full))
    for item in spec.model_paths:
        if item.key != image_models.TRAINING_ADAPTER_KEY:
            values[item.key] = _touch(tmp_path / "models" / item.filename)
    values.update(dataset_config_mode="Use TOML File", dataset_config=_dataset_toml(tmp_path), output_dir=str(tmp_path / "out"),
                  output_name="unit", sample_prompts="")
    values.update(overrides)
    return [(key, values.get(key)) for key in image_models.param_keys(spec)]


def test_qwen21_turbo_merges_the_adapter_for_training_and_leaves_it_out_of_samples(tmp_path, monkeypatch):
    adapter = _touch(tmp_path / "models" / "qwen_image_2_turbo_training_adapter_v1.safetensors")
    other = _touch(tmp_path / "models" / "style.safetensors")
    config = tmp_path / "run.toml"
    params = _qwen_parameters(tmp_path, dit_variant="turbo", training_adapter_path=adapter, base_weights=[other], base_weights_multiplier=[0.5])
    image_models.prepare_workflow("qwen_image_21", params, str(config), python_cmd="python")
    data = toml.load(config)
    assert data["dit_variant"] == "turbo"
    assert [os.path.normcase(path) for path in data["base_weights"]] == [os.path.normcase(other), os.path.normcase(adapter)]
    assert data["base_weights_multiplier"] == [0.5, 1.0]
    assert data["base_weights_sample_multiplier"] == [0.5, 0.0]  # the adapter only: samples show Turbo with the LoRA
    assert "training_adapter_path" not in data

    # the trainer reads them as its argparse types (Guardrails 15 / 20)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "musubi-tuner", "src"))
    from musubi_tuner.qwen_image_21_train_network import setup_parser
    from musubi_tuner.training.parser_common import read_config_from_file

    parser = setup_parser()
    monkeypatch.setattr(sys, "argv", ["train", "--config_file", str(config)])  # read_config_from_file parses sys.argv again
    args = read_config_from_file(parser.parse_args(), parser)
    assert args.dit_variant == "turbo" and args.base_weights_sample_multiplier == [0.5, 0.0]


def test_qwen21_base_model_refuses_the_turbo_adapter(tmp_path):
    adapter = _touch(tmp_path / "models" / "qwen_image_2_turbo_training_adapter_v1.safetensors")
    with pytest.raises(ValueError, match="Turbo"):
        image_models.prepare_workflow("qwen_image_21", _qwen_parameters(tmp_path, dit_variant="base", training_adapter_path=adapter),
                                      str(tmp_path / "run.toml"), python_cmd="python")


def test_qwen21_turbo_fine_tuning_trains_the_turbo_dit_without_the_adapter(tmp_path):
    adapter = _touch(tmp_path / "models" / "qwen_image_2_turbo_training_adapter_v1.safetensors")
    config = tmp_path / "run.toml"
    params = _qwen_parameters(tmp_path, training_mode=FULL_FINE_TUNING_MODE, dit_variant="turbo", training_adapter_path=adapter)
    image_models.prepare_workflow("qwen_image_21", params, str(config), python_cmd="python")
    data = toml.load(config)
    assert data["dit_variant"] == "turbo" and not data.get("base_weights") and "base_weights_sample_multiplier" not in data


def test_qwen21_lora_without_turbo_keeps_base_weights_strengths(tmp_path):
    config = tmp_path / "run.toml"
    image_models.prepare_workflow("qwen_image_21", _qwen_parameters(tmp_path), str(config), python_cmd="python")
    data = toml.load(config)
    assert data["dit_variant"] == "base" and "base_weights_sample_multiplier" not in data


def test_a_saved_turbo_preset_keeps_the_adapter_in_its_own_field(tmp_path, monkeypatch):
    """Folded into base_weights on save, the adapter would stay merged after a switch to the base model."""
    adapter = _touch(tmp_path / "models" / "qwen_image_2_turbo_training_adapter_v1.safetensors")
    monkeypatch.setattr(image_models, "gr", type("G", (), {"Info": staticmethod(lambda *a, **k: None), "Warning": staticmethod(lambda *a, **k: None),
                                                            "Error": staticmethod(lambda *a, **k: None), "update": staticmethod(lambda **k: k)}))
    path = tmp_path / "preset.toml"
    image_models.save_configuration("qwen_image_21", False, str(path), _qwen_parameters(tmp_path, dit_variant="turbo", training_adapter_path=adapter))
    data = toml.load(path)
    assert os.path.normcase(data["training_adapter_path"]) == os.path.normcase(adapter)
    assert not data.get("base_weights") and "base_weights_sample_multiplier" not in data

    krea_path = tmp_path / "krea.toml"
    krea_adapter = _touch(tmp_path / "models" / "krea2_turbo_training_adapter_v1.safetensors")
    monkeypatch.setattr(modern, "gr", type("G", (), {"Info": staticmethod(lambda *a, **k: None), "Warning": staticmethod(lambda *a, **k: None),
                                                     "Error": staticmethod(lambda *a, **k: None), "update": staticmethod(lambda **k: k)}))
    modern.save_modern_configuration("krea2", False, str(krea_path), _krea_parameters(tmp_path, dit_variant="turbo", training_adapter_path=krea_adapter))
    data = toml.load(krea_path)
    assert os.path.normcase(data["training_adapter_path"]) == os.path.normcase(krea_adapter) and not data.get("base_weights")


def test_the_turbo_adapter_is_never_a_default_path(tmp_path, monkeypatch):
    spec = image_models.get_spec("qwen_image_21")
    monkeypatch.setattr(image_models.os.path, "exists", lambda path: True)
    assert image_models._default_model_paths(spec)[image_models.TRAINING_ADAPTER_KEY] == ""


# ------------------------------------------------------------------------------------------------ Krea 2 Turbo / Edit
def _krea_parameters(tmp_path, **overrides):
    spec = modern.get_architecture("krea2")
    values = dict(modern._architecture_defaults(spec))
    for key in ("dit", "vae", "text_encoder"):
        values[key] = _touch(tmp_path / "models" / f"{key}.safetensors")
    values.update(dataset_config_mode="Use TOML File", dataset_config=_dataset_toml(tmp_path), output_dir=str(tmp_path / "out"),
                  output_name="unit", sample_prompts="", training_mode=LORA_TRAINING_MODE, fp8_base=False, fp8_scaled=False,
                  blocks_to_swap=0, block_swap_h2d_only=False, turbo_dit="")
    values.update(overrides)
    return [(key, values.get(key)) for key in modern.MODERN_IMAGE_PARAM_KEYS]


def test_krea2_turbo_lora_run_toml(tmp_path, monkeypatch):
    adapter = _touch(tmp_path / "models" / "krea2_turbo_training_adapter_v1.safetensors")
    config = tmp_path / "run.toml"
    modern.prepare_modern_image_workflow("krea2", _krea_parameters(tmp_path, dit_variant="turbo", training_adapter_path=adapter),
                                         str(config), python_cmd="python")
    data = toml.load(config)
    assert data["dit_variant"] == "turbo"  # the LoRA trainer samples a Turbo DiT with its fixed schedule
    assert [os.path.normcase(path) for path in data["base_weights"]] == [os.path.normcase(adapter)]
    assert data["base_weights_multiplier"] == [1.0] and data["base_weights_sample_multiplier"] == [0.0]
    for key in ("training_adapter_path", "use_control_images", "control_directory_name"):
        assert key not in data, key

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "musubi-tuner", "src"))
    from musubi_tuner.krea2_train_network import krea2_setup_parser
    from musubi_tuner.training.parser_common import read_config_from_file, setup_parser_common

    parser = krea2_setup_parser(setup_parser_common())
    monkeypatch.setattr(sys, "argv", ["train", "--config_file", str(config)])  # read_config_from_file parses sys.argv again
    args = read_config_from_file(parser.parse_args(), parser)
    assert args.dit_variant == "turbo" and args.base_weights_sample_multiplier == [0.0]


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"dit_variant": "raw", "training_adapter_path": "ADAPTER"}, "Turbo"),
        ({"dit_variant": "turbo", "turbo_dit": "TURBO"}, "Turbo DiT"),
        ({"use_control_images": True, "dataset_batch_size": 2}, "batch"),
    ],
)
def test_krea2_refuses_conflicting_settings(tmp_path, overrides, match):
    paths = {"ADAPTER": _touch(tmp_path / "models" / "adapter.safetensors"), "TURBO": _touch(tmp_path / "models" / "turbo.safetensors")}
    overrides = {key: paths.get(value, value) if isinstance(value, str) else value for key, value in overrides.items()}
    with pytest.raises(ValueError, match=match):
        modern.prepare_modern_image_workflow("krea2", _krea_parameters(tmp_path, **overrides), str(tmp_path / "run.toml"), python_cmd="python")


@pytest.mark.parametrize("variant,dit_name", [("turbo", "Krea_2_Raw_Base.safetensors"), ("raw", "Krea_2_Turbo_BF16.safetensors")])
def test_krea2_dit_variant_must_match_the_checkpoint_name(tmp_path, variant, dit_name):
    dit = _touch(tmp_path / "models" / dit_name)
    with pytest.raises(ValueError, match="DiT Variant"):
        modern.prepare_modern_image_workflow("krea2", _krea_parameters(tmp_path, dit=dit, dit_variant=variant), str(tmp_path / "run.toml"),
                                             python_cmd="python")


def test_ideogram_ignores_the_krea_edit_and_adapter_settings(tmp_path):
    spec = modern.get_architecture("ideogram4")
    values = dict(modern._architecture_defaults(spec))
    for key in ("dit", "vae", "text_encoder"):
        values[key] = _touch(tmp_path / "models" / f"{key}.safetensors")
    values.update(dataset_config_mode="Use TOML File", dataset_config=_dataset_toml(tmp_path), output_dir=str(tmp_path / "out"),
                  output_name="unit", sample_prompts="", use_control_images=True, training_adapter_path=str(tmp_path / "missing.safetensors"))
    config = tmp_path / "run.toml"
    modern.prepare_modern_image_workflow("ideogram4", [(key, values.get(key)) for key in modern.MODERN_IMAGE_PARAM_KEYS], str(config),
                                         python_cmd="python")
    data = toml.load(config)
    assert not data.get("base_weights") and "dit_variant" not in data


def _edit_dataset(tmp_path, with_controls=True):
    from PIL import Image

    folder = tmp_path / "data" / "1_ohwx"
    folder.mkdir(parents=True)
    Image.new("RGB", (640, 480), (200, 100, 50)).save(folder / "a.png")
    (folder / "a.txt").write_text("make it blue", encoding="utf-8")
    if with_controls:
        (folder / "control_images").mkdir()
        Image.new("RGB", (480, 640), (10, 20, 30)).save(folder / "control_images" / "a_0.png")
    return str(tmp_path / "data")


def test_krea2_edit_dataset_keeps_the_reference_framing(tmp_path):
    parent = _edit_dataset(tmp_path)
    path, _ = modern._create_dataset_config(
        modern.get_architecture("krea2"), parent_folder_path=parent, resolution_width=1024, resolution_height=1024, caption_extension=".txt",
        create_missing_captions=False, caption_strategy="folder_name", batch_size=1, enable_bucket=True, bucket_no_upscale=False,
        cache_directory="cache_dir", output_dir=str(tmp_path / "out"), use_control_images=True, control_directory_name="control_images",
    )
    entry = toml.load(path)["datasets"][0]
    assert entry["control_directory"].replace("\\", "/").endswith("1_ohwx/control_images")
    assert list(entry["control_resolution"]) == [1024, 1024]
    assert modern._toml_has_controls(path)


def test_krea2_edit_dataset_needs_the_reference_folder(tmp_path):
    parent = _edit_dataset(tmp_path, with_controls=False)
    with pytest.raises(ValueError, match="control_images"):
        modern._create_dataset_config(
            modern.get_architecture("krea2"), parent_folder_path=parent, resolution_width=1024, resolution_height=1024,
            caption_extension=".txt", create_missing_captions=False, caption_strategy="folder_name", batch_size=1, enable_bucket=True,
            bucket_no_upscale=False, cache_directory="cache_dir", output_dir=str(tmp_path / "out"), use_control_images=True,
        )


def test_krea2_text_to_image_dataset_takes_no_references(tmp_path):
    parent = _edit_dataset(tmp_path)
    path, _ = modern._create_dataset_config(
        modern.get_architecture("krea2"), parent_folder_path=parent, resolution_width=1024, resolution_height=1024, caption_extension=".txt",
        create_missing_captions=False, caption_strategy="folder_name", batch_size=1, enable_bucket=True, bucket_no_upscale=False,
        cache_directory="cache_dir", output_dir=str(tmp_path / "out"),
    )
    assert not modern._toml_has_controls(path)


def test_krea2_edit_dataset_check_pairs_references_and_the_finder_skips_it():
    from musubi_tuner_gui.unified.dataset_inspector import control_settings

    # Check dataset pairs the reference folder and requires it, and the Best Checkpoint Finder (no references in its
    # test prompts) skips the run, as for the other edit cards
    assert control_settings("krea2", {"use_control_images": True, "control_directory_name": "refs"}) == ("refs", True)
    assert control_settings("krea2", {"use_control_images": False, "control_directory_name": "control_images"}) == ("", False)


# ------------------------------------------------------------------------------------------------ links and cards
@pytest.mark.parametrize(
    "backend,dit_files,adapter_file,base_sampling",
    [
        ("qwen_image_21", links.QWEN21_DIT_FILES, links.QWEN21_TURBO_ADAPTER, {"sample_steps": 30, "sample_cfg_scale": 4.0}),
        ("krea2", links.KREA2_DIT_FILES, links.KREA2_TURBO_ADAPTER, {"sample_steps": 28, "sample_cfg_scale": 5.5}),
    ],
)
def test_dit_variant_link_switches_files_adapter_and_sampling(tmp_path, monkeypatch, backend, dit_files, adapter_file, base_sampling):
    for name in (*dit_files, adapter_file):
        _touch(tmp_path / name)
    monkeypatch.setattr(links, "_model_dir", lambda key: str(tmp_path))
    monkeypatch.setattr(links, "_modern_model_dir", lambda key: str(tmp_path))
    link = next(item for item in links.LINKS if item.backend == backend and item.trigger == "dit_variant")
    assert link.on_load
    base_dit = str(tmp_path / dit_files[0])
    turbo = link.apply({"dit_variant": "turbo", "dit": base_dit, "training_adapter_path": "", "sample_steps": 30, "sample_cfg_scale": 4.0})
    assert os.path.normcase(turbo["dit"]) == os.path.normcase(str(tmp_path / dit_files[1]))
    assert os.path.normcase(turbo["training_adapter_path"]) == os.path.normcase(str(tmp_path / adapter_file))
    assert turbo["sample_steps"] == 8 and turbo["sample_cfg_scale"] == 1.0
    back = link.apply({"dit_variant": "base" if backend == "qwen_image_21" else "raw", "dit": turbo["dit"],
                       "training_adapter_path": turbo["training_adapter_path"], "sample_steps": 8, "sample_cfg_scale": 1.0})
    assert os.path.normcase(back["dit"]) == os.path.normcase(base_dit) and back["training_adapter_path"] == ""
    assert {key: back[key] for key in base_sampling} == base_sampling
    # the user's own sample settings stay
    custom = link.apply({"dit_variant": "raw", "dit": base_dit, "training_adapter_path": "", "sample_steps": 40, "sample_cfg_scale": 6.0})
    assert "sample_steps" not in custom and "sample_cfg_scale" not in custom


def test_turbo_variant_link_clears_a_missing_checkpoint_but_names_the_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(links, "_modern_model_dir", lambda key: str(tmp_path))
    changes = links._krea2_variant({"dit_variant": "turbo", "dit": str(tmp_path / links.KREA2_DIT_FILES[0]), "training_adapter_path": ""})
    assert changes["dit"] == "" and changes["training_adapter_path"] == str(tmp_path / links.KREA2_TURBO_ADAPTER)


@pytest.mark.parametrize("variant,adapter_file", [(links._krea2_variant, links.KREA2_TURBO_ADAPTER), (links._qwen21_variant, links.QWEN21_TURBO_ADAPTER)])
def test_a_turbo_preset_loaded_before_its_download_keeps_the_adapter(tmp_path, monkeypatch, variant, adapter_file):
    """Emptied, the path stayed empty after the download and the Turbo LoRA trained without its adapter, with no message."""
    monkeypatch.setattr(links, "_model_dir", lambda key: str(tmp_path))
    monkeypatch.setattr(links, "_modern_model_dir", lambda key: str(tmp_path))
    preset = f"Training_Models_X/{adapter_file}"
    values = {"dit_variant": "turbo", "dit": "Training_Models_X/turbo.safetensors", "training_adapter_path": preset}
    assert "training_adapter_path" not in variant(values)
    _touch(tmp_path / adapter_file)  # downloaded to the model folder: the next load finds it there
    assert variant(values)["training_adapter_path"] == str(tmp_path / adapter_file)


def test_start_names_a_missing_adapter_and_warns_about_an_empty_one(tmp_path, monkeypatch):
    missing = str(tmp_path / "models" / "missing_adapter.safetensors")
    warnings = []
    for module in (image_models, modern):
        monkeypatch.setattr(module.log, "warning", lambda text, *args: warnings.append(text % args if args else text))
    runs = (
        lambda **extra: image_models.prepare_workflow("qwen_image_21", _qwen_parameters(tmp_path, **extra), str(tmp_path / "q.toml"), python_cmd="python"),
        lambda **extra: modern.prepare_modern_image_workflow("krea2", _krea_parameters(tmp_path, **extra), str(tmp_path / "k.toml"), python_cmd="python"),
    )
    for run in runs:
        with pytest.raises(ValueError, match="does not exist"):
            run(dit_variant="turbo", training_adapter_path=missing)
        warnings.clear()
        run(dit_variant="turbo", training_adapter_path="")
        assert sum("WITHOUT its training adapter" in text for text in warnings) == 1
        warnings.clear()
        run(training_adapter_path="")  # the base model needs none
        assert not any("training adapter" in text for text in warnings)


def test_cards_fix_their_variants():
    entries = registry.ENTRY_BY_KEY
    assert entries["qwen_image_21_turbo"].fixed["dit_variant"] == "turbo" and entries["qwen_image_21"].fixed["dit_variant"] == "base"
    assert entries["krea2_turbo"].fixed == {"dit_variant": "turbo", "use_control_images": False}
    assert entries["krea2_edit"].fixed["use_control_images"] is True and entries["krea2"].fixed["use_control_images"] is False
    for key in ("qwen_image_21_turbo", "krea2_turbo", "krea2_edit"):
        assert entries[key].modes == ("lora",)


@pytest.mark.parametrize(
    "backend,data,expected",
    [
        ("qwen_image_21", {"dit_variant": "turbo"}, "qwen_image_21_turbo"),
        ("qwen_image_21", {"dit_variant": "base"}, "qwen_image_21"),
        ("krea2", {"use_control_images": True}, "krea2_edit"),
        ("krea2", {"dit_variant": "turbo", "network_module": "networks.lora_krea2"}, "krea2_turbo"),
        ("krea2", {"dit_variant": "turbo", "training_mode": "Full Fine-Tuning"}, "krea2"),
        ("krea2", {"dit_variant": "raw", "network_module": "networks.lora_krea2"}, "krea2"),
    ],
)
def test_presets_identify_the_variant_cards(backend, data, expected):
    assert presets._entry_for_backend(backend, data) == expected
