"""Wan latent caching gets --clip only for the tasks whose DiT reads CLIP features: the script turns on --i2v by itself
when --clip is given, so a text-to-video run would load CLIP and encode every clip twice."""

import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from musubi_tuner_gui import wan_lora_gui
from musubi_tuner_gui.unified.workspace import CLIP_TASKS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "musubi-tuner" / "src"))


def _latent_command(monkeypatch, tmp_path, **settings):
    commands = []
    monkeypatch.setattr(wan_lora_gui, "print_command_and_toml", lambda command, _config: commands.append([str(part) for part in command]))
    dataset = tmp_path / "dataset.toml"
    dataset.write_text("[[datasets]]\nimage_directory = 'images'\n", encoding="utf-8")
    parameters = {
        "training_mode": "LoRA Training", "dataset_config_mode": "Use TOML File", "dataset_config": str(dataset),
        "dit": str(tmp_path / "dit.safetensors"), "dit_high_noise": "", "vae": str(tmp_path / "vae.safetensors"),
        "t5": str(tmp_path / "t5.safetensors"), "clip": str(tmp_path / "clip.safetensors"), "output_name": "wan-clip",
        "network_module": "networks.lora_wan", "caching_latent_device": "cuda", "caching_latent_batch_size": 1,
        "caching_latent_skip_existing": True, "caching_teo_skip_existing": False, "dynamo_backend": "no", "additional_parameters": "",
        **settings,
    }  # fmt: skip
    wan_lora_gui.train_wan_model(True, True, list(parameters.items()))
    found = [command for command in commands if any("wan_cache_latents.py" in part for part in command)]
    assert len(found) == 1, commands
    return found[0]


@pytest.mark.parametrize(
    ("task", "clip", "i2v"),
    [
        ("t2v-14B", False, False),
        ("t2v-1.3B", False, False),
        ("t2i-14B", False, False),
        ("t2v-A14B", False, False),
        ("t2v-1.3B-FC", False, False),  # Fun-Control text-to-video reads the control latents only
        ("t2v-14B-FC", False, False),
        ("i2v-A14B", False, True),  # Wan 2.2 I2V reads the first-frame latents, no CLIP features
        ("i2v-14B", True, True),
        ("flf2v-14B", True, True),
        ("i2v-14B-FC", True, True),
    ],
)
def test_clip_goes_to_latent_caching_only_for_tasks_that_read_it(monkeypatch, tmp_path, task, clip, i2v):
    command = _latent_command(monkeypatch, tmp_path, task=task)
    assert ("--clip" in command) is clip
    assert ("--i2v" in command) is i2v
    assert (task in wan_lora_gui.WAN_CLIP_TASKS) is clip


def test_one_frame_caching_keeps_clip(monkeypatch, tmp_path):
    command = _latent_command(monkeypatch, tmp_path, task="i2v-A14B", one_frame=True)  # the script asserts a CLIP model there
    assert "--clip" in command and "--one_frame" in command


def test_the_unified_page_shows_the_clip_field_for_the_same_tasks():
    assert tuple(CLIP_TASKS) == wan_lora_gui.WAN_CLIP_TASKS


def test_text_to_video_batches_with_old_clip_caches_give_the_same_latents(tmp_path):
    """Caches an older GUI made with --clip hold two extra entries; they also share batches with new caches without them."""
    from musubi_tuner.dataset.bucket import BucketBatchManager
    from musubi_tuner.dataset.image_video_dataset import ItemInfo

    torch.manual_seed(0)
    latents = [torch.randn(16, 3, 8, 8) for _ in range(2)]

    def batch(folder, extra):
        folder.mkdir()
        items = []
        for index, latent in enumerate(latents):
            entries = {"latents_3x8x8_float32": latent}
            if index in extra:
                entries |= {"latents_image_3x8x8_float32": torch.randn(20, 3, 8, 8), "clip_float16": torch.randn(257, 1280).half()}
            item = ItemInfo(str(index), "", (64, 64), (64, 64))
            item.latent_cache_path, item.text_encoder_output_cache_path = str(folder / f"{index}.safetensors"), str(folder / f"{index}_te.safetensors")
            save_file(entries, item.latent_cache_path)
            save_file({"varlen_t5_float32": torch.full((4, 8), float(index))}, item.text_encoder_output_cache_path)
            items.append(item)
        return BucketBatchManager({(64, 64): items}, batch_size=2)[0]

    new = batch(tmp_path / "new", ())
    for name, extra in (("old", (0, 1)), ("mixed", (0,))):
        got = batch(tmp_path / name, extra)
        assert torch.equal(got["latents"], new["latents"]) and got["latents"].shape[0] == 2
        assert all(torch.equal(a, b) for a, b in zip(got["t5"], new["t5"], strict=True))
