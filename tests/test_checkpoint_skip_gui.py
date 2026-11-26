"""Partial gradient checkpointing (``gradient_checkpointing_skip_blocks``, Skip Checkpointing on Last N Blocks) in the GUI.

Every trainer tab and the kohya FLUX.1 backend have the setting next to gradient checkpointing, bounded by the model's
checkpointed block count; presets keep it (Save / Load); the runtime TOML each trainer reads gets it as an int under its
argparse dest; Start / Print Command / Save refuse it with block swap, without gradient checkpointing, with LTX's
blockwise checkpointing, above the model's block count and as a fraction; the classic train paths refuse block swap
too. CPU only: nothing is trained, model files are empty placeholders.
"""

from __future__ import annotations

import glob
import os
import re
import sys

import pytest
import toml

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (APP_DIR, TESTS_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import musubi_tuner_gui.torch_compat  # noqa: E402,F401
from media_fixtures import caption, write_image, write_video, write_wav  # noqa: E402

from musubi_tuner_gui import checkpoint_skip  # noqa: E402
from musubi_tuner_gui.unified import presets as P  # noqa: E402
from musubi_tuner_gui.unified.backends import get_backend, install_quiet_toasts  # noqa: E402
from musubi_tuner_gui.unified.param_spec import ALL_MODES, LORA  # noqa: E402
from musubi_tuner_gui.unified.registry import ENTRIES  # noqa: E402
from musubi_tuner_gui.unified.runner import install_runner  # noqa: E402
from musubi_tuner_gui.unified.schema import SECTION_KEYS, arg_type, build_param_specs, legacy_entry, legacy_keys, load_schema  # noqa: E402

KEY = checkpoint_skip.KEY
OPTIONAL_MODEL_FILES = {"turbo_dit", "unconditional_dit", "training_adapter_path", "gemma_safetensors", "network_weights", "base_weights", "dit_high_noise", "resume"}
CASES = []
for _entry in ENTRIES:
    for _mode in _entry.modes:
        if KEY in get_backend(_entry.backend).spec_map() and not any(case[0].backend == _entry.backend and case[1] == _mode for case in CASES):
            CASES.append((_entry, _mode))
IDS = [f"{entry.key}-{mode}" for entry, mode in CASES]


@pytest.fixture(scope="module", autouse=True)
def _app_like(tmp_path_factory):
    install_quiet_toasts()
    install_runner()
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUSUBI_USER_PRESETS_DIR", str(tmp_path_factory.mktemp("user_presets")))
        patch.chdir(tmp_path_factory.mktemp("cwd"))  # the classic print path appends to ./logs/print_command.txt
        yield


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    image = root / "images" / "1_ohwx"
    video = root / "videos" / "1_clip"
    audio = root / "audio" / "1_voice"
    for folder in (image, video, audio):
        folder.mkdir(parents=True)
    caption(write_image(str(image / "a.png"), size=(512, 512)), "ohwx")
    caption(write_video(str(video / "b.mp4"), frames=22, audio_seconds=1.0), "clip")
    caption(write_wav(str(audio / "c.wav")), "voice")
    return {"image": root / "images", "video": root / "videos", "audio": root / "audio"}


def _defaults(entry, mode: str) -> dict:
    backend = get_backend(entry.backend)
    values = backend.defaults(mode)
    values.update(entry.default_overrides)
    values.update(entry.fixed)
    if "training_mode" in values:
        values["training_mode"] = backend.mode_value(mode)
    return values


def _without_block_swap(values: dict) -> dict:
    values.update(blocks_to_swap=0, gradient_checkpointing=True)
    for key in ("block_swap_h2d_only", "blockwise_checkpointing", "ltx2_block_swap_trainable_ring", "use_pinned_memory_for_block_swap"):
        if key in values:
            values[key] = False
    if "blocks_to_checkpoint" in values:  # LTX: its own block range and activation offload refuse skipped blocks
        values.update(blocks_to_checkpoint=-1, gradient_checkpointing_cpu_offload=False)
    return values


def _run_values(entry, mode: str, datasets, tmp_path) -> tuple[dict, object]:
    """Values a print-only run accepts (the recommended preset, placeholder model files, a real dataset folder)."""
    backend = get_backend(entry.backend)
    values = backend.defaults(mode)
    preset = P.recommended_preset(entry, mode, P.AUTO_TIER)
    if preset:
        values = backend.load(preset, values).values
    values.update(entry.fixed)
    if "training_mode" in values:
        values["training_mode"] = backend.mode_value(mode)
    models = tmp_path / "models"
    models.mkdir()
    for spec in backend.specs:
        if spec.key in entry.fixed:
            continue
        if spec.key in OPTIONAL_MODEL_FILES:
            values[spec.key] = ""
        elif spec.kind == "file" and spec.section == "model":
            target = models / f"{spec.key}.safetensors"
            target.touch()
            values[spec.key] = str(target)
        elif spec.kind == "folder" and spec.section == "model":
            (models / spec.key).mkdir()
            values[spec.key] = str(models / spec.key)
    kind = "audio" if entry.fixed.get("ltx2_mode") == "audio" else "video" if entry.backend == "minimax_h3" else "image"
    out = tmp_path / "out dir"
    out.mkdir()
    values.update(dataset_config_mode="Generate from Folder Structure", parent_folder_path=str(datasets[kind]), output_dir=str(out), sample_prompts="")
    if entry.backend == "minimax_h3":
        values.update(dataset_num_frames=22, allow_experimental_duration=True)
    return values, out


def _runtime_toml(backend, values, out) -> dict:
    text = backend.print_command(values)
    written = [path for path in glob.glob(str(out / "*.toml")) if "dataset" not in os.path.basename(path).lower()]
    shown = re.findall(r"end of toml config file: (.+?\.toml)", text or "")
    runtime = sorted(written, key=os.path.getmtime)[-1] if written else (shown[-1].strip() if shown else None)
    assert runtime, f"no runtime TOML in the command preview:\n{(text or '')[-2000:]}"
    return toml.load(runtime)


def _skip_problems(problems: list[str], label: str) -> list[str]:
    return [problem for problem in problems if problem.startswith(label)]


# --------------------------------------------------------------------------------------------- the field
def test_every_trainer_tab_has_the_setting_next_to_gradient_checkpointing():
    assert SECTION_KEYS["memory"].index(KEY) == SECTION_KEYS["memory"].index("gradient_checkpointing") + 1
    for name in load_schema()["backends"]:
        assert KEY in legacy_keys(name), name
        entry = legacy_entry(name, KEY)
        count = checkpoint_skip.max_block_count(name)
        assert count and count > 0, name
        assert (entry["cls"], entry["minimum"], entry["maximum"], entry["step"], entry["value"]) == ("Slider", 0, count, 1, 0), (name, entry)
        assert entry["label"] == checkpoint_skip.LABEL and f"0-{count}" in entry["info"], (name, entry["info"])
        # the training scripts declare it: int, default 0 (Guardrail 20: the GUI key is the dest)
        assert {k: v for k, v in (arg_type(name, KEY) or {}).items() if k in ("type", "default")} == {"type": "int", "default": 0}, name
        spec = next(spec for spec in build_param_specs(name) if spec.key == KEY)
        assert (spec.section, spec.kind, spec.advanced, spec.modes) == ("memory", "slider", False, ALL_MODES), name
    flux1 = get_backend("kohya:flux1_dev").spec_map()[KEY]
    assert (flux1.kind, flux1.minimum, flux1.maximum, flux1.section) == ("slider", 0, checkpoint_skip.max_block_count("kohya:flux1_dev"), "memory")


def test_variant_block_counts():
    assert checkpoint_skip.block_count("flux", {"model_family": "FLUX.2", "model_version": "dev"}) == 56
    assert checkpoint_skip.block_count("flux", {"model_family": "FLUX Klein", "model_version": "klein-base-4b"}) == 25
    assert checkpoint_skip.block_count("flux", {"model_family": "FLUX Klein", "model_version": "klein-9b"}) == 32
    assert checkpoint_skip.block_count("wan", {"task": "t2v-1.3B"}) == 30 and checkpoint_skip.block_count("wan", {"task": "i2v-A14B"}) == 40
    assert checkpoint_skip.block_count("anima", {}) == checkpoint_skip.max_block_count("anima")  # the checkpoint decides
    for name, counts in checkpoint_skip.BLOCK_COUNTS.items():
        assert checkpoint_skip.max_block_count(name) == (counts if isinstance(counts, int) else max(counts.values()))


def test_parse_and_runtime_value():
    assert [checkpoint_skip.parse_skip(value) for value in (None, "", " 4 ", 4.0, "1,000", 0)] == [0, 0, 4, 4, 1000, 0]
    for bad in ("2.5", 2.5, -1, "x", True):
        with pytest.raises(ValueError):
            checkpoint_skip.parse_skip(bad)
    assert checkpoint_skip.runtime_value(" 7 ") == 7 and isinstance(checkpoint_skip.runtime_value(7.0), int)


# --------------------------------------------------------------------------------------------- presets
@pytest.mark.parametrize("entry, mode", CASES, ids=IDS)
def test_presets_keep_the_setting(entry, mode, tmp_path):
    backend = get_backend(entry.backend)
    values = _without_block_swap(_defaults(entry, mode))
    count = checkpoint_skip.block_count(entry.backend, values)
    values[KEY] = count  # the largest value the model takes
    label = backend.spec_map()[KEY].label
    assert not _skip_problems(backend.check_values(values, mode), label)
    path = str(tmp_path / "preset.toml")
    backend.save(path, values)
    saved = toml.load(path)
    assert saved[KEY] == count and isinstance(saved[KEY], int), saved.get(KEY)
    loaded = backend.load(path, backend.defaults(mode)).values
    assert backend.trainer_value(KEY, loaded[KEY]) == count
    # a preset saved before the setting existed loads as 0 (every block checkpointed)
    del saved[KEY]
    with open(path, "w", encoding="utf-8") as handle:
        toml.dump(saved, handle)
    assert backend.trainer_value(KEY, backend.load(path, backend.defaults(mode)).values.get(KEY)) in (0, None)


# --------------------------------------------------------------------------------------------- runtime TOML
@pytest.mark.parametrize("entry, mode", CASES, ids=IDS)
def test_runtime_toml_gets_an_int_under_the_dest(entry, mode, datasets, tmp_path):
    backend = get_backend(entry.backend)
    values, out = _run_values(entry, mode, datasets, tmp_path)
    _without_block_swap(values)
    skip = min(4, checkpoint_skip.block_count(entry.backend, values))
    values[KEY] = f"  {skip} "  # typed as text
    assert backend.check(values, mode) == []
    data = _runtime_toml(backend, values, out)
    assert data.get(KEY) == skip and type(data[KEY]) is int, data.get(KEY)


# --------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("entry, mode", CASES, ids=IDS)
def test_start_print_and_save_refuse_what_the_trainer_refuses(entry, mode):
    backend = get_backend(entry.backend)
    label = backend.spec_map()[KEY].label
    base = _without_block_swap(_defaults(entry, mode))
    count = checkpoint_skip.block_count(entry.backend, base)

    swapped = {**base, KEY: 2, "blocks_to_swap": 4}
    problems = _skip_problems(backend.check_values(swapped, mode), label)
    assert problems and "cannot be combined" in problems[0] and backend.spec_map()["blocks_to_swap"].label in problems[0], problems
    assert _skip_problems(backend.check(swapped, mode), label) == problems  # Start / Print Command list it once

    off = {**base, KEY: 2, "gradient_checkpointing": False}
    assert any("needs" in problem for problem in _skip_problems(backend.check_values(off, mode), label))

    too_many = {**base, KEY: count + 1}
    assert any(f"checkpoints {count} blocks" in problem for problem in _skip_problems(backend.check_values(too_many, mode), label))

    for bad in ("2.5", "-1"):
        assert backend.check_values({**base, KEY: bad}, mode), bad
    assert not _skip_problems(backend.check_values({**base, KEY: 0, "blocks_to_swap": 4}, mode), label)


def test_variant_bounds_and_ltx_blockwise_checkpointing():
    flux = get_backend("flux")
    values = _without_block_swap(flux.defaults(LORA))
    label = flux.spec_map()[KEY].label
    klein_4b = {**values, "model_family": "FLUX Klein", "model_version": "klein-base-4b", KEY: 30}
    assert any("FLUX.2 Klein 4B checkpoints 25 blocks" in problem for problem in flux.check_values(klein_4b, LORA))
    assert not _skip_problems(flux.check_values({**values, "model_family": "FLUX.2", "model_version": "dev", KEY: 30}, LORA), label)
    wan = get_backend("wan")
    values = _without_block_swap(wan.defaults(LORA))
    assert any("Wan 1.3B checkpoints 30 blocks" in problem for problem in wan.check_values({**values, "task": "t2v-1.3B", KEY: 35}, LORA))
    assert not _skip_problems(wan.check_values({**values, "task": "t2v-14B", KEY: 35}, LORA), wan.spec_map()[KEY].label)
    k6 = get_backend("kandinsky6")
    values = _without_block_swap(k6.defaults(LORA))
    assert any("Kandinsky 6 Lite checkpoints 36 blocks" in problem for problem in k6.check_values({**values, "model_variant": "lite", KEY: 40}, LORA))
    assert not _skip_problems(k6.check_values({**values, "model_variant": "pro", KEY: 68}, LORA), k6.spec_map()[KEY].label)
    ltx = get_backend("ltx2")
    values = _without_block_swap(ltx.defaults(LORA))
    label = ltx.spec_map()[KEY].label
    assert not _skip_problems(ltx.check_values({**values, KEY: 2}, LORA), label)
    for key, value in (("blockwise_checkpointing", True), ("blocks_to_checkpoint", 8), ("gradient_checkpointing_cpu_offload", True)):
        problems = _skip_problems(ltx.check_values({**values, KEY: 2, key: value}, LORA), label)
        assert any(ltx.spec_map()[key].label in problem for problem in problems), (key, problems)
    assert "Blocks to checkpoint at -1" in checkpoint_skip.info_text("ltx2")


@pytest.mark.parametrize("entry, mode", CASES, ids=IDS)
def test_the_classic_train_path_refuses_block_swap(entry, mode, datasets, tmp_path):
    """The trainer modules' own validation (the classic tabs and the VRAM lab's print-command path) refuses it as well."""
    backend = get_backend(entry.backend)
    values, _out = _run_values(entry, mode, datasets, tmp_path)
    _without_block_swap(values)
    values.update({KEY: 2, "blocks_to_swap": 4})
    with pytest.raises(Exception, match="cannot be combined"):
        backend.print_command(values)


def test_vram_panel_watches_the_setting():
    from musubi_tuner_gui.unified import vram_advice

    assert KEY in vram_advice.WATCHED_KEYS
    more = vram_advice.advise("qwen_image", {KEY: 0}, {KEY: 6})
    assert [(direction, size) for direction, size, _text in more] == [(vram_advice.MORE, vram_advice.BIG)]
    assert "6 more blocks keep their activations" in more[0][2]
    less = vram_advice.advise("qwen_image", {KEY: 6}, {KEY: 2})
    assert [direction for direction, _size, _text in less] == [vram_advice.LESS]
    assert vram_advice.advise("qwen_image", {KEY: 3}, {KEY: " 3 "}) == []


def test_the_unified_field_is_a_slider_bounded_per_model():
    """The workspace shows one shared field: a 0..count slider whose bounds and help text follow the selected model card
    (FLUX.2 Klein 4B: 25, although its trainer also runs FLUX.2 dev with 56)."""
    from musubi_tuner_gui.unified.registry import CATEGORIES
    from musubi_tuner_gui.unified.workspace import Workspace

    seen = set()
    for category in CATEGORIES:
        workspace = Workspace(category, headless=True)
        for entry in ENTRIES:
            if entry.category != category or KEY not in get_backend(entry.backend).spec_map():
                continue
            item = workspace.fields[workspace.backend_uid[entry.backend][KEY]]
            spec = item.per_backend[entry.backend]
            props = workspace.field_props(item, spec, entry, 0)
            count = checkpoint_skip.card_block_count(entry.backend, entry)
            assert (item.kind, item.section, props["minimum"], props["maximum"], props["value"]) == ("slider", "memory", 0, count, 0), entry.key
            assert props["label"] == checkpoint_skip.LABEL and f"0-{count}" in props["info"], (entry.key, props["info"])
            seen.add(entry.backend)
            if entry.key in ("flux2_klein_4b", "flux2_klein_9b", "flux2_dev", "wan21", "kandinsky6"):
                assert count == {"flux2_klein_4b": 25, "flux2_klein_9b": 32, "flux2_dev": 56, "wan21": 40, "kandinsky6": 68}[entry.key]
    assert {"kohya:flux1_dev", "kohya:sdxl", "flux", "wan", "ltx2", "kandinsky6"} <= seen
