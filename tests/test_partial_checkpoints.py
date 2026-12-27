"""The trainers write `<name>.partial` before `<name>`: the app's checkpoint tools must not take one for a checkpoint."""

import torch
from safetensors.torch import save_file

from musubi_tuner_gui import lora_ema
from musubi_tuner_gui.best_checkpoint import samples
from musubi_tuner_gui.model_merge import safetensors_io
from musubi_tuner_gui.unified import runner


def test_the_checkpoint_tools_ignore_partial_files(tmp_path):
    for epoch in (1, 2):
        save_file({"a": torch.ones(2)}, str(tmp_path / f"m-{epoch:06d}.safetensors"))
    (tmp_path / "m-000003.safetensors.partial").write_bytes(b"half")
    (tmp_path / "m.safetensors.partial").write_bytes(b"half")
    (run,) = lora_ema.find_runs(str(tmp_path))
    assert [checkpoint.epoch for checkpoint in run.checkpoints] == [1, 2]
    assert samples.checkpoint_for(str(tmp_path), "m", 2).endswith("m-000002.safetensors")
    assert samples.checkpoint_for(str(tmp_path), "m", 3) is None
    assert not safetensors_io.SHARD_RE.match("m-00001-of-00002.safetensors.partial")
    assert not runner.MODEL_FILE_RE.search("m-000003.safetensors.partial")


def test_the_low_space_warning_is_no_saved_checkpoint():
    line = "The save of Model_x-000010.safetensors may fail: 0.4 GB of memory free, about 1.7 GB needed. Please close other programs now; trying to save anyway."
    assert not runner.CHECKPOINT_RE.search(line)
