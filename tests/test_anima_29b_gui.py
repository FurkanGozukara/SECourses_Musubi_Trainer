"""Anima 2.9B (Anima-Base grown from 28 to 40 blocks): its card, its checkpoint, and limits that follow the DiT file."""

import json
import os
import struct
import sys

import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)
sys.path.insert(0, os.path.dirname(APP_DIR))

from musubi_tuner_gui import checkpoint_skip  # noqa: E402
from musubi_tuner_gui import image_models_gui as m  # noqa: E402
from musubi_tuner_gui.unified import links, presets, registry  # noqa: E402
from musubi_tuner_gui.unified.backends import get_backend  # noqa: E402
from musubi_tuner_gui.unified.param_spec import FULL, LORA  # noqa: E402

BASE, GROWN = "anima-base-v1.0.safetensors", "Anima-2.9B-preview-v1.safetensors"
SWAP_KEY, SKIP_KEY = "blocks_to_swap", checkpoint_skip.KEY


def _dit(path, blocks: int, prefix="net."):
    """A safetensors file whose header names ``blocks`` DiT blocks."""
    header = {f"{prefix}blocks.{i}.mlp.layer1.weight": {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]} for i in range(blocks)}
    header[f"{prefix}llm_adapter.blocks.99.mlp.0.weight"] = {"dtype": "BF16", "shape": [0], "data_offsets": [2 * blocks, 2 * blocks]}
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(2 * blocks))
    return str(path)


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(links, "_model_dir", lambda key: str(tmp_path))
    return tmp_path


def _load(card_key: str, mode=LORA, preset_values=None):
    """The values of a card as Workspace loads them."""
    card = registry.ENTRY_BY_KEY[card_key]
    values = {**get_backend("anima").defaults(mode), **card.default_overrides, **(preset_values or {}), **card.fixed}
    values.update(links.on_load("anima", card.fixed, card.default_overrides, values, preset_values is not None))
    return values


def test_block_count_comes_from_the_checkpoint(tmp_path):
    count = checkpoint_skip.block_count
    assert count("anima", {"dit": _dit(tmp_path / "a.safetensors", 28)}) == 28
    assert count("anima", {"dit": _dit(tmp_path / "Anima-Gem-2.9B-v3.safetensors", 40, "model.diffusion_model.")}) == 40
    grown = _dit(tmp_path / "my_model.safetensors", 40)
    assert count("anima", {"dit": grown, "model_variant": "2B"}) == 40  # the file wins over the setting
    assert checkpoint_skip.model_name("anima", {"dit": grown}) == "Anima 2.9B"
    assert count("anima", {"dit": _dit(tmp_path / "other.safetensors", 52)}) == 52
    # without a readable file: the variant, the released names, else the largest
    assert [count("anima", {"dit": dit, "model_variant": v}) for dit, v in ((BASE, "auto"), (GROWN, "auto"), ("", "2.9B"), ("", "2B"), ("x", ""))] == [28, 40, 40, 28, 40]


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("blocks", [28, 40])
def test_block_swap_stops_two_blocks_below_the_checkpoint(tmp_path, blocks, full):
    dit = _dit(tmp_path / "dit.safetensors", blocks)
    m.ANIMA.validate({"dit": dit, SWAP_KEY: blocks - 2}, full)
    with pytest.raises(ValueError, match=f"has {blocks} blocks, so at most {blocks - 2}"):
        m.ANIMA.validate({"dit": dit, SWAP_KEY: blocks - 1}, full)


@pytest.mark.parametrize("mode", [LORA, FULL])
def test_skip_checkpointing_follows_the_checkpoint(tmp_path, mode):
    backend = get_backend("anima")
    for blocks in (28, 40):
        values = {**backend.defaults(mode), "dit": _dit(tmp_path / f"{blocks}.safetensors", blocks), SWAP_KEY: 0, "gradient_checkpointing": True}
        assert not backend.checkpoint_skip_problems({**values, SKIP_KEY: blocks}, mode)
        assert f"checkpoints {blocks} blocks" in backend.checkpoint_skip_problems({**values, SKIP_KEY: blocks + 1}, mode)[0]


def test_each_card_starts_on_its_own_checkpoint(models):
    base, grown = _dit(models / BASE, 28), _dit(models / GROWN, 40)
    assert os.path.normcase(_load("anima_29b", preset_values={"dit": base})["dit"]) == os.path.normcase(grown)
    gem = _dit(models / "Anima-Gem-2.9B-v3.safetensors", 40)
    assert _load("anima_29b", preset_values={"dit": gem})["dit"] == gem  # a file the user picked stays
    (models / GROWN).rename(models / "moved.safetensors")
    assert _load("anima_29b", preset_values={"dit": base})["dit"] == ""  # never the 28-block model


def test_the_anima_card_changes_no_file(models):
    # V39.4 already trained the 2.9B file from this card: such presets keep it
    for name, blocks in ((BASE, 28), (GROWN, 40), ("mine.safetensors", 28)):
        dit = _dit(models / name, blocks)
        assert _load("anima", preset_values={"dit": dit})["dit"] == dit


def test_presets_find_their_card(tmp_path):
    entry = presets._entry_for_backend
    assert entry("anima", {"dit": f"Training_Models_Anima/{BASE}"}) == "anima" and entry("anima", {}) == "anima"
    assert entry("anima", {"dit": f"D:\\models\\{GROWN}"}) == "anima_29b" and entry("anima", {"model_variant": "2.9B"}) == "anima_29b"
    assert presets._name_hint(str(tmp_path / "my_anima_2.9B_run.toml")) == "anima_29b" and presets._name_hint(str(tmp_path / "anima_run.toml")) == "anima"


def test_the_variant_stays_out_of_the_run_toml():
    spec = m.get_spec("anima")
    values = {**m.architecture_defaults(spec), "model_variant": "2.9B"}
    assert "model_variant" in m.run_config_exclusions(spec, [(key, values.get(key)) for key in m.param_keys(spec)])


def test_download_bundles():
    import Download_Train_Models as downloads

    card = registry.ENTRY_BY_KEY["anima_29b"]
    for _label, key in card.download_bundles:
        bundle = downloads.MODEL_CONFIGS[key]
        assert bundle["default_dir"] == card.model_folder == registry.ENTRY_BY_KEY["anima"].model_folder and key in downloads.MODEL_MENU
    # the files the card loads by default, beside the Anima bundle's shared text encoder and VAE
    names = {item["local"] for item in downloads.MODEL_CONFIGS["anima_29b"]["files"]}
    assert names == {GROWN} | {p.filename for p in m.ANIMA.model_paths if p.key != "dit"} and m.ANIMA_DIT_FILES["2.9B"][0] == GROWN
    assert downloads.MODEL_CONFIGS["anima_29b_int8"]["files"][0]["local"] == m.ANIMA_DIT_FILES["2.9B"][1]
