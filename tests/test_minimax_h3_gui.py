"""Tests for the MiniMax H3 trainer tab plumbing (no GPU / no real models needed).

Covers the AI_TRAINER_GUARDRAILS rules that apply to a LoRA-only trainer:
- Guardrail 1: no empty/rootish logging_dir in the runtime TOML; enabled logging
  resolves under output_dir/logs.
- Save/load round-trip through the canonical MINIMAX_H3_PARAM_KEYS list.
- Command construction: teacher matching flips the latent cache task to fl2va and
  adds --teacher_conditions to TE caching; the guidance loss auto-wires the uncond
  cache; disabled guidance never leaks scale keys into the run TOML.
"""

import os
import sys

import pytest
import toml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from musubi_tuner_gui.dataset_config_generator import (
    generate_minimax_h3_dataset_config_from_folders,
    round_frames_to_minimax_h3,
    round_sample_frames_to_minimax_h3,
)
from musubi_tuner_gui.minimax_h3_lora_gui import (
    MINIMAX_H3_DEFAULTS,
    MINIMAX_H3_PARAM_KEYS,
    build_minimax_h3_cache_commands,
    open_minimax_h3_configuration,
    _enhance_sample_prompts,
    prepare_minimax_h3_workflow,
    save_minimax_h3_configuration,
)


def _base_parameters(tmp_path, **overrides):
    values = dict(MINIMAX_H3_DEFAULTS)
    dit = tmp_path / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    video_vae = tmp_path / "minimax_h3_video_vae_fp16.safetensors"
    audio_vae = tmp_path / "minimax_h3_audio_vae_fp32.safetensors"
    text_encoder = tmp_path / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    dataset = tmp_path / "dataset.toml"
    for f in (dit, video_vae, audio_vae, text_encoder):
        f.write_bytes(b"stub")
    dataset.write_text("[general]\nresolution = [512, 512]\n[[datasets]]\nvideo_directory = 'x'\n", encoding="utf-8")
    output_dir = tmp_path / "out"
    output_dir.mkdir(exist_ok=True)
    values.update(
        {
            "dit": str(dit),
            "video_vae": str(video_vae),
            "audio_vae": str(audio_vae),
            "text_encoder": str(text_encoder),
            "dataset_config_mode": "Use TOML File",
            "dataset_config": str(dataset),
            "output_dir": str(output_dir),
            "output_name": "h3-test",
        }
    )
    values.update(overrides)
    return [(key, values[key]) for key in MINIMAX_H3_PARAM_KEYS]


def _run_toml(tmp_path, parameters):
    config_path = str(tmp_path / "out" / "h3-test-run.toml")
    workflow = prepare_minimax_h3_workflow(parameters, config_path)
    with open(config_path, "r", encoding="utf-8") as handle:
        return workflow, toml.load(handle)


def test_frame_rounding_follows_17n_plus_5():
    assert round_frames_to_minimax_h3(124) == 124
    assert round_frames_to_minimax_h3(125) == 124
    assert round_frames_to_minimax_h3(140) == 124
    assert round_frames_to_minimax_h3(141) == 141
    assert round_frames_to_minimax_h3(345) == 345
    assert round_frames_to_minimax_h3(39) == 39
    assert round_frames_to_minimax_h3(38) == 22
    assert round_frames_to_minimax_h3(1) == 5
    assert round_frames_to_minimax_h3(None) == 124


def test_runtime_toml_has_no_logging_keys_when_logging_disabled(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path))
    assert "logging_dir" not in data
    assert "log_with" not in data


def test_runtime_toml_resolves_tensorboard_logging_under_output_dir(tmp_path):
    parameters = _base_parameters(tmp_path, log_with="tensorboard", logging_dir="")
    workflow, data = _run_toml(tmp_path, parameters)
    assert data["log_with"] == "tensorboard"
    logging_dir = data["logging_dir"].replace("\\", "/")
    assert logging_dir.endswith("out/logs")


def test_runtime_toml_core_contents(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path))
    assert data["task"] == "t2va"
    assert data["network_module"] == "networks.lora_minimax_h3"
    assert data["network_dim"] == 128
    assert data["network_alpha"] == 128
    assert data["blocks_to_swap"] == 48
    assert data["block_swap_h2d_only"] is True
    assert data["text_encoder_blocks_to_swap"] == 50
    # guidance loss enabled by default -> scale + auto uncond cache present
    assert data["h3_guidance_loss_scale"] == 4.0
    assert data["h3_guidance_loss_uncond_cache"].endswith("h3-test_h3_uncond_space.safetensors")
    # audio guidance scale left at "same as video" -> omitted
    assert "h3_guidance_loss_scale_audio" not in data
    # GUI-only keys must never leak
    for forbidden in (
        "cache_latents",
        "cache_text_encoder_outputs",
        "caching_latent_device",
        "caching_teo_device",
        "dataset_resolution_width",
        "allow_experimental_duration",
        "parent_folder_path",
        "sample_steps",
        "sample_seed",
        "width",
        "height",
        "sample_num_frames",
    ):
        assert forbidden not in data, forbidden
    # store_true flags that are False are omitted
    for absent_flag in ("convrot_int8", "prune_adaln", "video_only", "h3_teacher_matching", "nvfp4_scaled_mm", "disable_mmap"):
        assert absent_flag not in data, absent_flag
    # timestep sampling family is left to the backend defaults (uniform enforced by H3)
    assert "timestep_sampling" not in data
    assert "fp8_base" not in data


def test_runtime_toml_keeps_fractional_alpha_and_warmup_ratio(tmp_path):
    # int() made alpha 0.5 into 0 (= alpha equal to the rank) and a 10% warmup into no warmup; the backend
    # reads a TOML float warmup as a ratio, so whole step counts must stay ints
    _workflow, data = _run_toml(
        tmp_path, _base_parameters(tmp_path, network_alpha=0.5, lr_warmup_steps=0.1, lr_decay_steps=50.0)
    )
    assert data["network_alpha"] == 0.5
    assert data["lr_warmup_steps"] == 0.1
    assert data["lr_decay_steps"] == 50 and isinstance(data["lr_decay_steps"], int)


def test_cache_commands_default_flow(tmp_path):
    param_dict = dict(_base_parameters(tmp_path))
    latent, text = build_minimax_h3_cache_commands(param_dict, python_cmd="python")
    latent_line = " ".join(latent)
    text_line = " ".join(text)
    assert "minimax_h3_cache_latents.py" in latent_line
    assert "--task t2va" in latent_line
    assert "--video_vae" in latent_line and "--audio_vae" in latent_line
    assert "--cache_seed 42" in latent_line
    assert "--skip_existing" in latent_line
    assert "--allow_experimental_duration" not in latent_line
    assert "minimax_h3_cache_text_encoder_outputs.py" in text_line
    assert "--text_cache_dtype bf16" in text_line
    assert "--text_encoder_blocks_to_swap 50" in text_line
    # guidance loss default-enabled -> uncond output is written during TE caching
    assert "--uncond_output" in text_line
    assert "--teacher_conditions" not in text_line


def test_teacher_matching_switches_latent_cache_task_and_te_conditions(tmp_path):
    parameters = _base_parameters(
        tmp_path,
        h3_teacher_matching=True,
        h3_guidance_loss_scale=0.0,
    )
    param_dict = dict(parameters)
    latent, text = build_minimax_h3_cache_commands(param_dict, python_cmd="python")
    latent_line = " ".join(latent)
    text_line = " ".join(text)
    assert "--task fl2va" in latent_line  # teacher needs the first/last condition latents
    assert "--task t2va" in text_line
    assert "--teacher_conditions first,last" in text_line
    assert "--uncond_output" not in text_line  # guidance disabled

    workflow, data = _run_toml(tmp_path, parameters)
    assert data["h3_teacher_matching"] is True
    assert data["task"] == "t2va"
    for forbidden in ("h3_guidance_loss_scale", "h3_guidance_loss_scale_audio", "h3_guidance_loss_uncond_cache"):
        assert forbidden not in data, forbidden


def test_ref_teacher_keeps_t2va_latent_cache_and_tags_te_command(tmp_path):
    parameters = _base_parameters(
        tmp_path,
        h3_teacher_matching=True,
        h3_teacher_conditions="ref",
        h3_guidance_loss_scale=0.0,
    )
    param_dict = dict(parameters)
    latent, text = build_minimax_h3_cache_commands(param_dict, python_cmd="python")
    latent_line = " ".join(latent)
    text_line = " ".join(text)
    assert "--task t2va" in latent_line  # ref teacher: target latents double as the reference
    assert "--task fl2va" not in latent_line
    assert "--teacher_conditions ref" in text_line

    workflow, data = _run_toml(tmp_path, parameters)
    assert data["h3_teacher_matching"] is True
    assert data["h3_teacher_conditions"] == "ref"


def test_teacher_matching_and_guidance_are_mutually_exclusive(tmp_path):
    parameters = _base_parameters(tmp_path, h3_teacher_matching=True, h3_guidance_loss_scale=4.0)
    with pytest.raises(Exception, match="mutually exclusive"):
        prepare_minimax_h3_workflow(parameters, str(tmp_path / "out" / "run.toml"))


def test_experimental_duration_flag_reaches_latent_cache_only(tmp_path):
    parameters = _base_parameters(tmp_path, allow_experimental_duration=True, dataset_num_frames=39)
    param_dict = dict(parameters)
    latent, _ = build_minimax_h3_cache_commands(param_dict, python_cmd="python")
    assert "--allow_experimental_duration" in " ".join(latent)
    workflow, data = _run_toml(tmp_path, parameters)
    assert "allow_experimental_duration" not in data  # trainer does not accept it


def test_short_frames_without_experimental_flag_is_rejected(tmp_path):
    parameters = _base_parameters(tmp_path, dataset_num_frames=39, allow_experimental_duration=False)
    with pytest.raises(Exception, match="Allow Experimental Duration"):
        prepare_minimax_h3_workflow(parameters, str(tmp_path / "out" / "run.toml"))


def test_fp8_flags_are_rejected(tmp_path):
    parameters = _base_parameters(tmp_path)
    parameters.append(("fp8_base", True))
    with pytest.raises(Exception, match="FP8"):
        prepare_minimax_h3_workflow(parameters, str(tmp_path / "out" / "run.toml"))


def test_save_load_round_trip(tmp_path):
    parameters = _base_parameters(
        tmp_path,
        network_dim=64,
        network_alpha=32,
        blocks_to_swap=20,
        h3_guidance_loss_scale=3.0,
        task="fl2va",
    )
    saved_path = str(tmp_path / "preset.toml")
    result_path, _status = save_minimax_h3_configuration(False, saved_path, parameters)
    assert result_path == saved_path
    assert os.path.isfile(saved_path)

    # Load into a GUI showing pure defaults; every saved value must come back.
    defaults = [(key, MINIMAX_H3_DEFAULTS[key]) for key in MINIMAX_H3_PARAM_KEYS]
    loaded = open_minimax_h3_configuration(False, saved_path, defaults)
    loaded_values = dict(zip(MINIMAX_H3_PARAM_KEYS, loaded[2:]))
    assert loaded_values["network_dim"] == 64
    assert loaded_values["network_alpha"] == 32
    assert loaded_values["blocks_to_swap"] == 20
    assert loaded_values["h3_guidance_loss_scale"] == 3.0
    assert loaded_values["task"] == "fl2va"
    assert loaded_values["network_module"] == "networks.lora_minimax_h3"


def test_dataset_generator_h3_rules(tmp_path):
    parent = tmp_path / "data"
    sub = parent / "3_mystyle"
    sub.mkdir(parents=True)
    (sub / "clip.mp4").write_bytes(b"stub")
    images_only = parent / "1_pictures"
    images_only.mkdir()
    (images_only / "img.png").write_bytes(b"stub")

    config, messages = generate_minimax_h3_dataset_config_from_folders(
        parent_folder=str(parent),
        resolution=(512, 512),
        num_frames=130,  # rounds down to 124
        allow_experimental_duration=False,
    )
    assert config["general"]["batch_size"] == 1
    assert config["general"]["resolution"] == [512, 512]
    # a folder of images trains too, one frame each: no frame settings
    assert len(config["datasets"]) == 2
    image_entry, entry = config["datasets"]
    assert "image_directory" in image_entry and "target_frames" not in image_entry
    assert entry["target_frames"] == [124]
    assert entry["num_repeats"] == 3
    assert "source_fps" not in entry and "target_fps" not in entry
    joined = "\n".join(messages)
    assert "adjusted from 130 to 124" in joined
    assert "1 images" in joined and "one frame each" in joined


def test_dataset_generator_rejects_non_32px_resolution(tmp_path):
    parent = tmp_path / "data"
    sub = parent / "1_x"
    sub.mkdir(parents=True)
    (sub / "clip.mp4").write_bytes(b"stub")
    with pytest.raises(ValueError, match="multiples of 32"):
        generate_minimax_h3_dataset_config_from_folders(
            parent_folder=str(parent),
            resolution=(500, 512),
        )


# ---------------------------------------------------------------------------------------- images, clips, both
def _dataset(tmp_path, *kinds, extra=""):
    lines = ["[general]", "resolution = [512, 512]"]
    for kind in kinds:
        lines += ["[[datasets]]", f"{kind}_directory = 'x_{kind}'", extra]
    path = tmp_path / "media.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _media(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"stub")


def test_images_only_run_trains_one_frame_without_sound(tmp_path):
    # the released minimum clip length does not apply to images
    parameters = _base_parameters(tmp_path, dataset_config=_dataset(tmp_path, "image"), dataset_num_frames=39)
    workflow, data = _run_toml(tmp_path, parameters)
    assert data["one_frame"] is True and data["video_only"] is True
    assert "--one_frame" in workflow.latent_cache_command and "--one_frame" in workflow.text_cache_command
    assert "h3_sample_output" not in data and "use_control_images" not in data


def test_mixed_run_keeps_the_audio_loss(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path, dataset_config=_dataset(tmp_path, "video", "image")))
    assert data["one_frame"] is True and "video_only" not in data
    assert "--one_frame" in workflow.latent_cache_command and "--one_frame" in workflow.text_cache_command


def test_clips_run_has_no_one_frame_flag(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path))
    assert "one_frame" not in data
    assert "--one_frame" not in workflow.latent_cache_command + workflow.text_cache_command


def test_generator_splits_a_mixed_folder_with_its_own_image_cache(tmp_path):
    parent = tmp_path / "data"
    _media(parent / "2_both", "a.mp4", "b.png")
    config, _ = generate_minimax_h3_dataset_config_from_folders(str(parent), (512, 512))
    clips, images = config["datasets"]
    assert clips["cache_directory"].endswith("/cache_dir") and images["cache_directory"].endswith("/cache_dir_images")
    assert clips["num_repeats"] == images["num_repeats"] == 2
    assert (parent / "2_both" / "b.txt").read_text(encoding="utf-8") == "both"


def test_generator_control_images_follow_the_task(tmp_path):
    parent = tmp_path / "data"
    _media(parent / "1_edit", "a.png")
    _media(parent / "1_edit" / "control_images", "a.png")
    make = lambda **kw: generate_minimax_h3_dataset_config_from_folders(str(parent), (512, 512), **kw)[0]["datasets"][0]  # noqa: E731
    timed = make(task="fl2va", use_control_images=True, control_image_indices=(0,), control_target_index=24)
    assert timed["fp_1f_clean_indices"] == [0] and timed["fp_1f_target_index"] == 24 and "control_directory" in timed
    reference = make(task="ref2va", use_control_images=True)
    assert "control_directory" in reference and "fp_1f_clean_indices" not in reference
    assert "control_directory" not in make()  # off: the folder is ignored
    with pytest.raises(ValueError, match="FL2VA task"):
        make(use_control_images=True)
    with pytest.raises(ValueError, match="Choose the T2VA task"):
        make(task="fl2va")


def test_toml_dataset_is_checked_against_the_task(tmp_path):
    parameters = _base_parameters(tmp_path, task="fl2va", dataset_config=_dataset(tmp_path, "image"))
    with pytest.raises(Exception, match="Use the T2VA task"):
        prepare_minimax_h3_workflow(parameters, str(tmp_path / "out" / "run.toml"))
    parameters = _base_parameters(
        tmp_path, dataset_config=_dataset(tmp_path, "image"), h3_teacher_matching=True, h3_guidance_loss_scale=0.0
    )
    with pytest.raises(Exception, match="subject_ref"):
        prepare_minimax_h3_workflow(parameters, str(tmp_path / "out" / "run.toml"))


def test_subject_reference_teacher_caches_references_for_a_t2va_student(tmp_path):
    dataset = _dataset(tmp_path, "image", extra="control_directory = 'refs'")
    parameters = _base_parameters(
        tmp_path, dataset_config=dataset, h3_teacher_matching=True, h3_teacher_conditions="subject_ref", h3_guidance_loss_scale=0.0
    )
    workflow, data = _run_toml(tmp_path, parameters)
    latent, text = " ".join(workflow.latent_cache_command), " ".join(workflow.text_cache_command)
    assert "--task ref2va" in latent and "--task t2va" in text and "--teacher_conditions subject_ref" in text
    assert data["task"] == "t2va" and data["h3_teacher_conditions"] == "subject_ref"


# ---------------------------------------------------------------------------------------- sample prompts
def _enhanced(tmp_path, lines, **overrides):
    prompts = tmp_path / "prompts" / "p.txt"
    prompts.parent.mkdir(exist_ok=True)
    prompts.write_text("\n".join(lines) + "\n", encoding="utf-8")
    parameters = _base_parameters(tmp_path, sample_prompts=str(prompts), **overrides)
    values, _ = _enhance_sample_prompts(dict(parameters), parameters)
    with open(values["sample_prompts"], encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle if not line.startswith("#")]


def test_images_only_run_samples_single_images(tmp_path):
    images = _dataset(tmp_path, "image")
    assert "--f 1 " in _enhanced(tmp_path, ["a dog"], dataset_config=images)[0]
    assert "--f 124 " in _enhanced(tmp_path, ["a dog"], dataset_config=images, h3_sample_output="video")[0]
    assert "--f 124 " in _enhanced(tmp_path, ["a dog"])[0]
    assert "--f 39" in _enhanced(tmp_path, ["a dog --f 39"], dataset_config=images)[0]  # the line's own length wins


def test_image_and_video_samples_keep_the_prompt_numbers(tmp_path):
    lines = _enhanced(tmp_path, ["a dog", "a cat --f 39", "a bird"], h3_sample_output="image and video", sample_num_frames=39)
    assert [line.split(" --")[0] for line in lines] == ["a dog", "a cat", "a bird", "a dog", "a bird"]
    assert ["--f 1 " in line for line in lines] == [True, False, True, False, False]


def test_single_image_edit_prompt_gets_its_time_places_and_absolute_paths(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "src.png").write_bytes(b"stub")
    line = _enhanced(tmp_path, ["make it red --i src.png"], h3_sample_output="image", task="fl2va")[0]
    assert "--of target_index=24,control_index=0" in line
    assert (tmp_path / "prompts" / "src.png").as_posix() in line
    assert "--of" not in _enhanced(tmp_path, ["a dog"], h3_sample_output="image")[0]


def test_sample_frames_of_one_stays_an_image():
    assert [round_sample_frames_to_minimax_h3(value) for value in (1, 5, 38, 124, None)] == [1, 5, 22, 124, 124]


# ---------------------------------------------------------------------------------------- training adapter
def _int8_header(path):
    import json
    import struct

    header = json.dumps({"blocks.0.weight": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"0")
    return str(path)


def test_training_adapter_is_merged_and_left_out_of_the_samples(tmp_path):
    adapter = tmp_path / "minimax_h3_training_adapter_v3.safetensors"
    adapter.write_bytes(b"stub")
    parameters = _base_parameters(tmp_path, training_adapter_path=str(adapter), h3_guidance_loss_scale=0.0)
    workflow, data = _run_toml(tmp_path, parameters)
    assert data["base_weights"] == [str(adapter)]
    assert data["base_weights_multiplier"] == [1.0] and data["base_weights_sample_multiplier"] == [0.0]
    assert "h3_guidance_loss_scale" not in data and "--uncond_output" not in workflow.text_cache_command


def test_a_missing_training_adapter_names_its_bundle_and_the_alternative(tmp_path):
    missing = str(tmp_path / "minimax_h3_ref2va_training_adapter_v3.safetensors")
    with pytest.raises(Exception, match="Ref2VA Transformer and Training Adapter.*clear the Training Adapter Path"):
        prepare_minimax_h3_workflow(_base_parameters(tmp_path, training_adapter_path=missing, h3_guidance_loss_scale=0.0), str(tmp_path / "run.toml"))


def test_every_training_adapter_comes_with_its_bundles():
    from musubi_tuner_gui import minimax_h3_lora_gui as module

    script = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Download_Train_Models.py")
    if not os.path.isfile(script):
        pytest.skip("Download_Train_Models.py is not installed next to the app")
    text = open(script, encoding="utf-8").read()
    for family, adapter in module.MINIMAX_H3_ADAPTER_FILENAMES.items():
        dit = "fasth3_omniref_8step" if family == "omni" else f"minimax_h3_{family}_pruned"
        bundles = [part.split('"default_dir"')[0] for part in text.split('"files": [')[1:]]
        bundles = [part for part in bundles if f"diffusion_models/{dit}" in part]
        assert bundles and all(adapter in part for part in bundles)
        assert any(f'"name": "{module.MINIMAX_H3_ADAPTER_BUNDLES[adapter]}' in part for part in bundles)


def test_training_adapter_refuses_the_guidance_loss_and_takes_int8_files(tmp_path):
    adapter = tmp_path / "minimax_h3_training_adapter_v3.safetensors"
    adapter.write_bytes(b"stub")
    run = str(tmp_path / "out" / "run.toml")
    with pytest.raises(Exception, match="Guidance Loss Scale to 0"):
        prepare_minimax_h3_workflow(_base_parameters(tmp_path, training_adapter_path=str(adapter)), run)
    int8 = _int8_header(tmp_path / "int8.safetensors")
    _, data = _run_toml(tmp_path, _base_parameters(tmp_path, training_adapter_path=str(adapter), h3_guidance_loss_scale=0.0, dit=int8))
    assert data["dit"] == int8 and data["base_weights"] == [str(adapter)]  # the trainer runs it beside the INT8 layers


# ---------------------------------------------------------------------------------------- fine-tuning
FULL = {
    "training_mode": "Full Fine-Tuning",
    "optimizer_type": "AdaFactor",
    "optimizer_args": "scale_parameter=False relative_step=False warmup_init=False",
    "learning_rate": 1e-5,
    "max_grad_norm": 0.0,
}


def test_full_fine_tuning_runs_its_own_script(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path, blocks_to_swap=20, **FULL))
    assert any(str(part).endswith("minimax_h3_train.py") for part in workflow.train_command)
    assert data["training_mode"] == "Full Fine-Tuning" and data["full_bf16"] is True and data["fused_backward_pass"] is True
    assert data["block_swap_trainable_ring"] is True and data["use_pinned_memory_for_block_swap"] is True
    assert data["h3_guidance_loss_scale"] == 4.0
    for key in ("network_module", "network_dim", "network_args", "block_swap_h2d_only", "base_weights", "convrot_int8"):
        assert key not in data, key


def test_full_fine_tuning_without_block_swap_drops_the_ring(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path, blocks_to_swap=0, **FULL))
    assert data["block_swap_trainable_ring"] is False
    workflow, _ = _run_toml(tmp_path, _base_parameters(tmp_path, blocks_to_swap=0, **{**FULL, "fused_backward_pass": False}))
    assert "--no-fused_backward_pass" in workflow.train_command


def test_full_fine_tuning_refuses_int8_and_teacher_matching(tmp_path):
    run = str(tmp_path / "out" / "run.toml")
    with pytest.raises(Exception, match="cannot use the ConvRot INT8 DiT"):
        prepare_minimax_h3_workflow(_base_parameters(tmp_path, dit=_int8_header(tmp_path / "int8.safetensors"), **FULL), run)
    with pytest.raises(Exception, match="Full Fine-Tuning uses the guidance loss"):
        prepare_minimax_h3_workflow(_base_parameters(tmp_path, h3_teacher_matching=True, h3_guidance_loss_scale=0.0, **FULL), run)


def test_lora_run_carries_no_fine_tuning_keys(tmp_path):
    _workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path))
    assert data["training_mode"] == "LoRA Training"
    for key in ("full_bf16", "fused_backward_pass", "adafactor_triton", "block_swap_trainable_ring", "mem_eff_save"):
        assert key not in data, key


def test_training_mode_round_trip_and_older_presets(tmp_path):
    # Guardrail 2: a run TOML of a fine-tune reloads as one; a preset saved before V41 stays the LoRA it was
    _workflow, _data = _run_toml(tmp_path, _base_parameters(tmp_path, blocks_to_swap=20, **FULL))
    shown = [(key, MINIMAX_H3_DEFAULTS[key]) for key in MINIMAX_H3_PARAM_KEYS]
    loaded = open_minimax_h3_configuration(False, str(tmp_path / "out" / "h3-test-run.toml"), shown)
    assert dict(zip(MINIMAX_H3_PARAM_KEYS, loaded[2:]))["training_mode"] == "Full Fine-Tuning"

    old = tmp_path / "old.toml"
    old.write_text('network_module = "networks.lora_minimax_h3"\nnetwork_dim = 64\n', encoding="utf-8")
    shown = [(key, {"training_mode": "Full Fine-Tuning", "training_adapter_path": "x.safetensors", "use_control_images": True}.get(key, value)) for key, value in shown]
    values = dict(zip(MINIMAX_H3_PARAM_KEYS, open_minimax_h3_configuration(False, str(old), shown)[2:]))
    assert values["training_mode"] == "LoRA Training" and values["network_dim"] == 64
    assert values["training_adapter_path"] == "" and values["use_control_images"] is False


def test_memory_mapping_option_uses_the_backend_name(tmp_path):
    workflow, data = _run_toml(tmp_path, _base_parameters(tmp_path, disable_mmap=True))
    assert "--disable_numpy_memmap" in workflow.latent_cache_command and "--disable_numpy_memmap" in workflow.text_cache_command
    assert "--disable_mmap" not in workflow.latent_cache_command and data["disable_numpy_memmap"] is True


def test_tab_builds():
    import gradio as gr

    from musubi_tuner_gui.minimax_h3_lora_gui import minimax_h3_lora_tab

    with gr.Blocks():
        minimax_h3_lora_tab(headless=True, config={})


def test_images_only_presets_are_never_pre_selected_over_clip_presets(tmp_path):
    """A clip run with an images preset's 1024 px would not fit the tier the preset names."""
    from musubi_tuner_gui import preset_library

    folder = tmp_path / "MiniMax_H3_Training_Configs" / "LoRA_Training"
    folder.mkdir(parents=True)
    for name in ("12_GB_GPUs_10.4_GB_Quality_1_Images", "12_GB_GPUs_9.5_GB_Quality_4"):
        (folder / f"{name}.toml").write_text("# description: x\ntask = \"t2va\"\n", encoding="utf-8")
    entries = preset_library.list_presets([str(tmp_path / "MiniMax_H3_Training_Configs")])
    assert len(entries) == 2
    assert preset_library.default_preset(entries, 12).path.endswith("Quality_4.toml")


@pytest.mark.parametrize("disable_prompt_enhancement", [False, True])
@pytest.mark.parametrize("options, named", [("--g 4", "--g"), ("--l 3.5 --n blurry", "--l, --n"), ("--w 768 --n", "--n"), ("--cn clip.mp4", "--cn")])
def test_sample_prompts_with_options_h3_refuses_stop_before_the_caching(tmp_path, options, named, disable_prompt_enhancement):
    prompts = tmp_path / "prompts.txt"
    prompts.write_text(f"# guidance: --g 4\na man reads --d 7\na man walks {options}\n", encoding="utf-8")
    parameters = _base_parameters(tmp_path, sample_prompts=str(prompts), disable_prompt_enhancement=disable_prompt_enhancement)
    with pytest.raises(ValueError, match=rf"^Line 3 of the sample prompts file uses {named}\. "):
        _enhance_sample_prompts(dict(parameters), parameters)
