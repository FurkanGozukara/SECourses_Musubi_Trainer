import os
import subprocess
import sys

from musubi_tuner_gui.common_gui import setup_environment


def test_training_environment_deprioritizes_cudnn_sdpa_by_default(monkeypatch):
    # torch 2.13 prefers cuDNN SDPA on compute capability 9.x / 10.x (H100, H200, B200); its NaN gradients make the
    # training environment opt out unless the user set the variable
    monkeypatch.delenv("TORCH_CUDNN_SDPA_DEPRIORITIZED", raising=False)

    env = setup_environment()

    assert env["TORCH_CUDNN_SDPA_DEPRIORITIZED"] == "1"


def test_training_environment_keeps_an_explicit_cudnn_sdpa_choice(monkeypatch):
    monkeypatch.setenv("TORCH_CUDNN_SDPA_DEPRIORITIZED", "0")

    env = setup_environment()

    assert env["TORCH_CUDNN_SDPA_DEPRIORITIZED"] == "0"


def _value_after_import(env_value):
    env = {k: v for k, v in os.environ.items() if k != "TORCH_CUDNN_SDPA_DEPRIORITIZED"}
    if env_value is not None:
        env["TORCH_CUDNN_SDPA_DEPRIORITIZED"] = env_value
    code = "import os, musubi_tuner; print(os.environ.get('TORCH_CUDNN_SDPA_DEPRIORITIZED'))"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def test_musubi_tuner_import_sets_the_cudnn_sdpa_default_for_direct_script_runs():
    # scripts started without the GUI (accelerate launch, CLI) import the package before their first SDPA call
    assert _value_after_import(None) == "1"
    assert _value_after_import("0") == "0"


def test_training_environment_gives_freed_ram_back_on_windows(monkeypatch):
    # torch's CPU allocator on Windows (mimalloc) kept the RAM of freed tensors until a later allocation cleared it
    monkeypatch.delenv("MIMALLOC_PURGE_DELAY", raising=False)
    assert setup_environment().get("MIMALLOC_PURGE_DELAY") == ("0" if os.name == "nt" else None)

    monkeypatch.setenv("MIMALLOC_PURGE_DELAY", "10")  # the user's own value stays
    assert setup_environment()["MIMALLOC_PURGE_DELAY"] == "10"
