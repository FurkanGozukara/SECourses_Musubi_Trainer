"""Run control in the unified UI (musubi_tuner_gui/unified/run_control.py, monitor.py): every unified run asks its trainer
for the kohya run-control files, the live monitor shows Save now / Sample now / Save state / Pause / Resume / Stop after
saving for a running job, writes the command files and shows the trainer's answers, and a finished run's card lists the
highest-loss training files from loss.jsonl. Fake run folders only; nothing is trained."""

from __future__ import annotations

import json
import os
import sys
import time

import pytest

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from musubi_tuner_gui.unified import monitor  # noqa: E402
from musubi_tuner_gui.unified import run_control as RC  # noqa: E402


@pytest.fixture(autouse=True)
def _private_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSUBI_USER_PRESETS_DIR", str(tmp_path / "user_presets"))


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle)


def make_run(tmp_path, *, state="running", step=12, sample_prompts="prompts.txt", run_id="20261126-010000-1", started_at=None,
             loss_log=None, name="my_lora"):
    output = tmp_path / "out dir"
    run_dir = output / f"{name}_run"
    status = {
        "schema_version": 1, "run_id": run_id, "state": state, "started_at": started_at or time.time(),
        "progress": {"global_step": step, "max_train_steps": 100}, "paused_since": None,
    }  # fmt: skip
    if loss_log is not None:
        status["loss_log"] = loss_log
    _write_json(str(run_dir / "status.json"), status)
    _write_json(str(run_dir / "manifest.json"), {"run_id": run_id, "args": {"sample_prompts": sample_prompts}})
    return output, run_dir


def snapshot_for(output, *, active=True, started_at=None, name="my_lora"):
    return {
        "job_id": 3,
        "active": active,
        "after_only": False,
        "started_at": started_at or time.time() - 60,
        "meta": {"output_dir": f'  "{output}"  ', "output_name": name},  # as typed: quotes and padding are cleaned
    }


def buttons(html):
    import re

    return re.findall(r'data-rc="([a-z_]+)"', html)


def test_a_running_job_gets_every_button(tmp_path):
    output, _ = make_run(tmp_path)
    key, html = RC.panel(snapshot_for(output))
    assert key and buttons(html) == ["save", "sample", "save_state", "pause", "stop"]
    assert 'data-run="20261126-010000-1"' in html and "step 12" in html
    assert RC.panel(snapshot_for(output))[0] == key  # unchanged files: the same key, nothing re-sent


def test_sample_now_needs_sample_prompts(tmp_path):
    output, _ = make_run(tmp_path, sample_prompts=None)
    assert "sample" not in buttons(RC.panel(snapshot_for(output))[1])
    ok, message = RC.send_command(snapshot_for(output), "sample")
    assert not ok and "no sample prompts" in message


def test_a_paused_job_offers_resume_and_holds_the_others(tmp_path):
    output, _ = make_run(tmp_path, state="paused")
    html = RC.panel(snapshot_for(output))[1]
    assert buttons(html) == ["save", "sample", "save_state", "resume", "stop"]
    assert html.count("disabled") == 3 and "GPU memory freed" in html


def _paused_with_swap(tmp_path, *, maximum=38, **block_swap):
    output, run_dir = make_run(tmp_path, state="paused")
    with open(run_dir / "status.json", encoding="utf-8") as handle:
        status = json.load(handle)
    status["block_swap"] = {"blocks_to_swap": 12, "changeable": True, "reason": None, **block_swap}
    _write_json(str(run_dir / "status.json"), status)
    snapshot = snapshot_for(output)
    snapshot["meta"]["max_blocks_to_swap"] = maximum
    return snapshot, run_dir


def _commands(run_dir):
    folder = run_dir / "commands"
    return [json.loads((folder / name).read_text(encoding="utf-8")) for name in sorted(os.listdir(folder))] if folder.exists() else []


def test_a_paused_job_can_resume_with_another_block_swap(tmp_path):
    snapshot, run_dir = _paused_with_swap(tmp_path)
    html = RC.panel(snapshot)[1]
    assert buttons(html) == ["save", "sample", "save_state", "resume", "stop"] and html.count("disabled") == 3
    assert '<input type="number" class="ud-rc-blocks" min="0" max="38" step="1" value="12">' in html
    assert html.index('data-rc="resume"') < html.index("ud-rc-blocks") < html.index('data-rc="stop"')
    ok, message = RC.send_command(snapshot, "resume", None, "20")
    assert ok and "with Blocks to Swap 20" in message
    assert _commands(run_dir) == [{"command": "resume", "blocks_to_swap": 20}]


@pytest.mark.parametrize("value", [None, "", " ", "12", 12, "12.0"])
def test_an_unchanged_block_swap_box_is_a_plain_resume(tmp_path, value):
    snapshot, run_dir = _paused_with_swap(tmp_path)
    assert RC.send_command(snapshot, "resume", None, value)[0]
    assert _commands(run_dir) == [{"command": "resume"}]


@pytest.mark.parametrize("value, problem", [("-1", "whole number"), ("2.5", "whole number"), ("this text", "whole number"),
                                            ("nan", "whole number"), ("inf", "whole number"), ("39", "at most 38")])  # fmt: skip
def test_a_number_that_cannot_be_used_is_not_sent(tmp_path, value, problem):
    snapshot, run_dir = _paused_with_swap(tmp_path)
    ok, message = RC.send_command(snapshot, "resume", None, value)
    assert not ok and problem in message and "still paused" in message
    assert _commands(run_dir) == []


def test_the_block_swap_box_needs_a_trainer_that_can_change_it(tmp_path):
    snapshot, run_dir = _paused_with_swap(tmp_path, changeable=False, reason="the model is split over <2> GPUs")
    html = RC.panel(snapshot)[1]
    assert "ud-rc-blocks" not in html and "stays at 12 in this run: the model is split over &lt;2&gt; GPUs" in html
    ok, message = RC.send_command(snapshot, "resume", None, "20")
    assert not ok and "split over <2> GPUs" in message and _commands(run_dir) == []
    assert RC.send_command(snapshot, "resume", None, "12")[0]

    output, _ = make_run(tmp_path / "older trainer", state="paused")  # writes no block_swap
    html = RC.panel(snapshot_for(output))[1]
    assert "Blocks to Swap" not in html and "resume" in buttons(html)


def test_other_commands_never_carry_the_block_swap(tmp_path):
    snapshot, run_dir = _paused_with_swap(tmp_path)
    assert RC.send_command(snapshot, "stop", None, "20")[0]
    assert _commands(run_dir) == [{"command": "stop", "save": True, "save_state": True}]


def test_a_running_job_has_no_block_swap_box(tmp_path):
    snapshot, run_dir = _paused_with_swap(tmp_path)
    with open(run_dir / "status.json", encoding="utf-8") as handle:
        status = json.load(handle)
    _write_json(str(run_dir / "status.json"), {**status, "state": "running", "updated": 1})
    assert "ud-rc-blocks" not in RC.panel(snapshot)[1]


def test_a_changed_block_swap_is_shown_with_the_answer(tmp_path):
    output, run_dir = make_run(tmp_path)
    record = {
        "run_id": "20261126-010000-1", "command": {"command": "resume", "blocks_to_swap": 20}, "status": "ok", "step": 12,
        "result": {"paused_sec": 34.2, "block_swap": {"from": 0, "to": 20}, "gradient_checkpointing_skip_blocks": {"from": 9, "to": 0}},
    }  # fmt: skip
    _write_json(str(run_dir / "commands" / "done" / "1_resume.json"), record)
    assert "after 34 s, Blocks to Swap 0 → 20, Skip Checkpointing 9 → 0" in RC.panel(snapshot_for(output))[1]


def test_no_panel_without_run_control_files_or_for_an_older_run(tmp_path):
    assert RC.panel(snapshot_for(tmp_path / "nothing")) == ("", "")
    output, _ = make_run(tmp_path, started_at=time.time() - 3600)  # an earlier run in the same output folder
    assert RC.panel(snapshot_for(output, started_at=time.time() - 60)) == ("", "")
    assert RC.panel({"job_id": 0, "meta": {}}) == ("", "")


def test_commands_are_written_atomically_and_checked_first(tmp_path):
    output, run_dir = make_run(tmp_path)
    snapshot = snapshot_for(output)
    ok, message = RC.send_command(snapshot, "save")
    assert ok and "runs after the current step" in message
    ok, _ = RC.send_command(snapshot, "stop")
    assert ok
    files = sorted(os.listdir(run_dir / "commands"))
    assert [name.split("_", 1)[1] for name in files] == ["save.json", "stop.json"]  # no .tmp left behind
    with open(run_dir / "commands" / files[1], encoding="utf-8") as handle:
        assert json.load(handle) == {"command": "stop", "save": True, "save_state": True}

    assert RC.send_command(snapshot, "resume") == (False, "The training is not paused.")
    assert not RC.send_command(snapshot, "rm")[0]
    assert "another one" in RC.send_command(snapshot, "save", run_id="an-old-run")[1]
    assert "not running" in RC.send_command(snapshot_for(output, active=False), "save")[1]
    assert "pending" not in RC.panel(snapshot)[1] and "2 commands waiting" in RC.panel(snapshot)[1]


def test_a_relative_output_folder_resolves_like_the_trainers(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "APP_DIR", str(tmp_path / "app"))
    output, run_dir = make_run(tmp_path)
    os.makedirs(tmp_path / "app")
    snapshot = snapshot_for(output)
    snapshot["meta"]["output_dir"] = "../out dir"  # relative to the app folder (kohya resolves ../ there)
    found = RC.find_run(snapshot["meta"], snapshot["started_at"])
    assert found is not None and os.path.normcase(found[0]) == os.path.normcase(str(run_dir))


def test_answers_of_this_run_are_shown(tmp_path):
    output, run_dir = make_run(tmp_path)
    done = run_dir / "commands" / "done"
    answers = [
        ("1_save.json", {"run_id": "20261126-010000-1", "command": {"command": "save"}, "status": "ok", "step": 10,
                         "result": {"path": str(output / "my_lora-step00000010.safetensors")}}),
        ("2_sample.json", {"run_id": "20261126-010000-1", "command": {"command": "sample"}, "status": "error", "step": 11,
                           "error": "the prompt `a fish` is not in the prompt file"}),
        ("3_pause.json", {"run_id": "20261126-010000-1", "command": {"command": "pause"}, "status": "ok", "step": 12,
                          "result": {"vram_before": [{"allocated_mb": 20480}], "vram_after": [{"allocated_mb": 512}]}}),
        ("0_stop.json", {"run_id": "an-older-run", "command": None, "status": "expired", "error": "sent before"}),
    ]  # fmt: skip
    for index, (name, record) in enumerate(answers):
        _write_json(str(done / name), record)
        os.utime(done / name, (1000 + index, 1000 + index))
    html = RC.panel(snapshot_for(output))[1]
    assert "my_lora-step00000010.safetensors" in html and "not in the prompt file" in html
    assert "20.0 → 0.5 GB" in html and "sent before" not in html


def _loss_rows(run_id, rows):
    lines = [json.dumps({"run_id": "older", "ts": 1}), json.dumps({"step": 1, "epoch": 1, "image": "old.png", "timestep": 500, "loss": 9.0})]
    lines.append(json.dumps({"run_id": run_id, "ts": 2}))
    lines += [json.dumps(row) for row in rows]
    return "\n".join(lines) + '\n{"step": 9, "ima'  # the last line may be incomplete


def test_a_finished_run_lists_its_highest_loss_files(tmp_path):
    output, run_dir = make_run(tmp_path, state="finished")
    rows = []
    for epoch in (1, 2, 3):
        for t in (100, 900):
            base = 0.1 if t == 100 else 0.4
            rows.append({"step": epoch, "epoch": epoch, "image": "/data/easy.png", "timestep": t, "loss": base})
            rows.append({"step": epoch, "epoch": epoch, "image": "/data/hard.png", "timestep": t, "loss": base * (3.0 - 0.5 * epoch)})
    rows.append({"step": 4, "epoch": 3, "image": "/data/once.png", "timestep": 500, "loss": 5.0})  # one sample: too few
    (run_dir / "loss.jsonl").write_text(_loss_rows("20261126-010000-1", rows), encoding="utf-8")
    hardest = RC.hardest_files(str(run_dir), "20261126-010000-1")
    assert [item["image"] for item in hardest] == ["/data/hard.png", "/data/easy.png"]
    assert hardest[0]["mean_residual"] > 0 > hardest[1]["mean_residual"] and hardest[0]["slope"] < 0
    html = RC.panel(snapshot_for(output, active=False))[1]
    assert "Highest-loss training files" in html and "hard.png" in html and "falling" in html
    assert buttons(html) == []  # nothing to control after the run


def test_a_trainer_without_per_sample_loss_says_so(tmp_path):
    output, _ = make_run(tmp_path, state="finished", loss_log={"enabled": False, "reason": "Kandinsky6NetworkTrainer computes its own loss"})
    assert "No per-file loss for this trainer: Kandinsky6NetworkTrainer" in RC.panel(snapshot_for(output, active=False))[1]


def test_a_killed_trainer_is_not_offered_commands(tmp_path):
    output, _ = make_run(tmp_path, state="running")
    info = RC.run_info(snapshot_for(output, active=False))
    assert info["state"] == "aborted" and not info["live"]


def test_the_monitor_sends_the_panel_only_when_it_changed(tmp_path, monkeypatch):
    output, run_dir = make_run(tmp_path)

    class FakeRunner:
        def snapshot(self):
            return {**snapshot_for(output), "version": 1, "log_version": 1, "progress_line": "", "status": "running"}

        def log_text(self, count):
            return ""

        log_tail = log_text

    monkeypatch.setattr(monitor, "RUNNER", FakeRunner())
    monkeypatch.setattr(monitor, "render_dashboard", lambda snapshot: "<div></div>")
    first = monitor.monitor_poll([-1, -1, -1])
    assert "data-rc=" in first["rc"] and first["rk"]
    again = monitor.monitor_poll([1, first["dv"], 1, first["rk"]])
    assert "rc" not in again and again["rk"] == first["rk"]

    sent = monitor.run_control_send(["pause", "20261126-010000-1"])
    assert sent["ok"] and os.listdir(run_dir / "commands")[0].endswith("_pause.json")
    assert "rc" in monitor.monitor_poll([1, first["dv"], 1, first["rk"]])  # "1 command waiting"
    assert not monitor.run_control_send(None)["ok"]
    html = monitor.build_monitor("root").value
    assert '<div class="mon-rc">' in html and "data-rc=" in html


def test_monitor_script_wires_the_buttons():
    script = monitor.MONITOR_JS
    assert "server.run_control_send([command, panel ? panel.dataset.run : null, blocks])" in script
    assert "server.monitor_poll([refresh ? -1 : version, downloadVersion, logVersion, rcKey])" in script
    assert "rcConfirmUntil" in script  # Stop after saving asks a second click


def test_every_unified_musubi_run_asks_for_run_control(tmp_path, monkeypatch):
    from musubi_tuner_gui import common_gui
    from musubi_tuner_gui.unified import backends

    written = []
    original = common_gui.SaveConfigFileToRun
    monkeypatch.setattr(common_gui, "SaveConfigFileToRun", lambda parameters, *a, **k: written.append(list(parameters)))
    backends.install_toml_type_gate()
    try:
        common_gui.SaveConfigFileToRun([("output_name", "x")])  # the classic UI: unchanged
        with backends.trainer_scope("zimage"):
            common_gui.SaveConfigFileToRun([("output_name", "x")])
            common_gui.SaveConfigFileToRun([("output_name", "x"), ("run_control", False)])  # a value already there stays
    finally:
        monkeypatch.setattr(common_gui, "SaveConfigFileToRun", original)
    assert written == [[("output_name", "x")], [("output_name", "x"), ("run_control", True)], [("output_name", "x"), ("run_control", False)]]


@pytest.mark.parametrize("model", ["flux1_dev", "sdxl"])
def test_kohya_lora_runs_ask_for_run_control_and_fine_tuning_does_not(tmp_path, model):
    import test_kohya_backend as tkb
    from musubi_tuner_gui.unified import kohya_backend as kb

    _path, lora = tkb._runtime_toml(kb.train_kohya_model(model, tkb._values(tmp_path, model, "lora"), print_only=True))
    _path, full = tkb._runtime_toml(kb.train_kohya_model(model, tkb._values(tmp_path, model, "full"), print_only=True))
    assert lora["run_control"] is True and "run_control" not in full
