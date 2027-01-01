"""Run control in the live monitor: buttons for a running training and the per-file losses of a finished one.

Every unified run writes ``run_control = true`` into its runtime TOML (the musubi gate in ``backends.install_toml_type_gate``,
the sd-scripts runs in ``kohya_backend``). A trainer whose loop supports it (the fork's ``training/run_control.py``,
premium sd-scripts' ``library/run_control.py``, both kohya-ss sd-scripts 0.13.0's format) then keeps
``<output_dir>/<output_name>_run/``: ``status.json`` (state, step, last outputs), ``manifest.json``, ``events.jsonl``,
``loss.jsonl`` (one line per training sample) and ``commands/``. The monitor shows the buttons only while such a run's
``status.json`` says it is running or paused, writes command files into ``commands/`` (a temporary name, then a rename,
as kohya's ``run_control_cli.py``) and shows the trainer's answers from ``commands/done/``.

Blocks to Swap of a paused run: a trainer that can change it says so in ``status.json`` (``block_swap``: the count in use,
``changeable``, else the reason). The panel then has a number box beside Resume; another number goes into the command as
``blocks_to_swap``. The trainer decides: a number it cannot use is an error answer and the training stays paused.

Performance: the monitor polls once per second; this module stats a few files per poll, reads ``status.json`` only when
it changed and ``loss.jsonl`` once per finished run (cached by size and time). Nothing here runs a Gradio event.
"""

from __future__ import annotations

import html
import json
import math
import os
import threading
import time
import zlib
from collections import defaultdict

from .values import clean_path

RUN_CONTROL_KEY = "run_control"
RUN_DIR_SUFFIX = "_run"
STATUS_FILE = "status.json"
MANIFEST_FILE = "manifest.json"
LOSS_FILE = "loss.jsonl"
COMMANDS_DIR = "commands"
DONE_DIR = "done"
FINAL_STATES = ("finished", "stopped", "failed", "interrupted", "aborted")
LIVE_STATES = ("starting", "running", "paused")
RESULTS_SHOWN = 3
HARDEST_SHOWN = 5
LOSS_BINS = 10
LOSS_MIN_COUNT = 2
LOSS_FILE_MAX_BYTES = 64 * 1024 * 1024  # a longer log is not read by the monitor (tools/analyze_run_loss.py reads any)

APP_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# command -> (button label, the command file's content, tooltip)
COMMANDS = {
    "save": ("💾 Save now", {"command": "save"}, "Save the LoRA / model now, named after the current step (<name>-step00001234). The training continues."),
    "sample": ("🖼️ Sample now", {"command": "sample"}, "Generate the sample prompts now with the current weights (file numbers from 100). The training continues."),
    "save_state": ("📦 Save state", {"command": "save_state"}, "Save the training state now (optimizer, step), for a later resume. The training continues."),
    "pause": ("⏸️ Pause", {"command": "pause"}, "Move the model to RAM (in fine-tuning the optimizer's state too) and wait: the GPU memory is free until you press Resume. The process stays."),
    "resume": ("▶️ Resume", {"command": "resume"}, "Move the model back and continue exactly where the training paused."),
    "stop": (
        "⏹️ Stop after saving",
        {"command": "stop", "save": True, "save_state": True},
        "Save the model and the state named after the current step, then end the training normally (no final-name model).",
    ),
}
STATE_LABELS = {
    "starting": "starting",
    "running": "running",
    "paused": "⏸️ paused — GPU memory freed",
    "finished": "finished",
    "stopped": "stopped by command",
    "failed": "failed",
    "interrupted": "interrupted",
    "aborted": "ended early",
}


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def run_dir_candidates(output_dir: str, output_name: str) -> list[str]:
    """Where a trainer started from the GUI writes ``<output_name>_run``: an absolute output folder as it is, a relative
    one against the GUI's folder and the trainers' folders (kohya resolves ``../`` against the app folder)."""
    name = str(output_name or "").strip()
    folder = clean_path(output_dir) if output_dir else ""
    if not name or not folder:
        return []
    if os.path.isabs(folder):
        bases = [folder]
    else:
        bases = [os.path.abspath(folder)] + [
            os.path.normpath(os.path.join(root, folder)) for root in (APP_DIR, os.path.join(APP_DIR, "musubi-tuner"), os.path.join(APP_DIR, "sd-scripts"))
        ]
    seen, result = set(), []
    for base in bases:
        path = os.path.join(base, name + RUN_DIR_SUFFIX)
        if os.path.normcase(path) not in seen:
            seen.add(os.path.normcase(path))
            result.append(path)
    return result


class _FileCache:
    """JSON files read once per change (size + mtime); a file another process is replacing is read on the next poll."""

    def __init__(self):
        self._entries: dict[str, tuple[tuple, object]] = {}
        self._lock = threading.Lock()

    def read(self, path: str):
        try:
            stat = os.stat(path)
        except OSError:
            return None
        key = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            cached = self._entries.get(path)
        if cached is not None and cached[0] == key:
            return cached[1]
        try:
            with open(path, encoding="utf-8") as handle:  # open briefly: the trainer renames over it (Windows)
                value = json.load(handle)
        except (OSError, ValueError):
            return cached[1] if cached is not None else None
        with self._lock:
            if len(self._entries) > 256:
                self._entries.clear()
            self._entries[path] = (key, value)
        return value


_FILES = _FileCache()
_LOSS_CACHE: dict[str, tuple[tuple, list]] = {}
_LOSS_LOCK = threading.Lock()


def find_run(meta: dict, started_at: float | None) -> tuple[str, dict] | None:
    """The run folder and status of the job in ``meta``: a status.json written after the job started."""
    for run_dir in run_dir_candidates(meta.get("output_dir", ""), meta.get("output_name", "")):
        status = _FILES.read(os.path.join(run_dir, STATUS_FILE))
        if not isinstance(status, dict):
            continue
        if started_at and (status.get("started_at") or 0) < started_at - 5:
            continue  # an earlier run in the same folder
        return run_dir, status
    return None


def _results(run_dir: str, run_id: str) -> tuple[list[dict], int]:
    """The newest answers of this run in commands/done, and the number of commands still waiting."""
    commands = os.path.join(run_dir, COMMANDS_DIR)
    done = os.path.join(commands, DONE_DIR)
    pending = 0
    try:
        with os.scandir(commands) as it:
            pending = sum(1 for entry in it if entry.name.endswith(".json") and entry.is_file())
    except OSError:
        pass
    entries = []
    try:
        with os.scandir(done) as it:
            entries = sorted(
                ((entry.stat().st_mtime, entry.path) for entry in it if entry.name.endswith(".json") and entry.is_file()), reverse=True
            )[:12]
    except OSError:
        pass
    results = []
    for _mtime, path in entries:
        record = _FILES.read(path)
        if isinstance(record, dict) and record.get("run_id") == run_id:
            results.append(record)
    results.sort(key=lambda record: record.get("finished_at") or 0, reverse=True)  # the trainer's own clock
    return results[:RESULTS_SHOWN], pending


def _has_sample_prompts(run_dir: str) -> bool:
    manifest = _FILES.read(os.path.join(run_dir, MANIFEST_FILE))
    args = manifest.get("args", {}) if isinstance(manifest, dict) else {}
    return bool(args.get("sample_prompts") or args.get("use_precached_sample_prompts"))


def run_info(snapshot: dict) -> dict | None:
    """What the monitor shows for the snapshot's job, or None when the job writes no run-control files."""
    meta = snapshot.get("meta") or {}
    if not snapshot.get("job_id") or snapshot.get("after_only") or not meta.get("output_name"):
        return None
    found = find_run(meta, snapshot.get("started_at"))
    if found is None:
        return None
    run_dir, status = found
    state = str(status.get("state") or "")
    if not snapshot.get("active") and state in LIVE_STATES:
        state = "aborted"  # the process is gone; a killed trainer cannot write its last status
    run_id = str(status.get("run_id") or "")
    results, pending = _results(run_dir, run_id)
    return {
        "run_dir": run_dir,
        "run_id": run_id,
        "state": state,
        "live": state in LIVE_STATES and bool(snapshot.get("active")),
        "step": (status.get("progress") or {}).get("global_step"),
        "samples": _has_sample_prompts(run_dir),
        "results": results,
        "pending": pending,
        "loss_log": status.get("loss_log") or {"enabled": True},
        "block_swap": status.get("block_swap") if isinstance(status.get("block_swap"), dict) else None,
        "max_blocks_to_swap": meta.get("max_blocks_to_swap"),
    }


# ------------------------------------------------------------------------------------------------ commands


def _new_blocks_to_swap(info: dict, value) -> tuple[int | None, str]:
    """(the number for the command, problem). None: the box is empty or still shows the number in use."""
    text = str(value if value is not None else "").strip()
    if not text:
        return None, ""
    try:
        number = float(text)
        blocks = int(number)
    except (ValueError, OverflowError):
        blocks = number = None
    if blocks is None or blocks != number or blocks < 0:
        return None, f"Blocks to Swap must be a whole number of 0 or more, not {text}. The training is still paused."
    swap = info.get("block_swap") or {}
    if blocks == int(swap.get("blocks_to_swap") or 0):
        return None, ""
    if not swap.get("changeable"):
        return None, f"Blocks to Swap cannot change in this run: {swap.get('reason') or 'its trainer does not support it'}."
    maximum = info.get("max_blocks_to_swap")
    if isinstance(maximum, (int, float)) and blocks > maximum:
        return None, f"Blocks to Swap can be at most {int(maximum)} for this model, not {blocks}. The training is still paused."
    return blocks, ""


def send_command(snapshot: dict, command: str, run_id: str | None = None, blocks_to_swap=None) -> tuple[bool, str]:
    """Write ``command`` for the running job. Refuses what the trainer would refuse right away. ``blocks_to_swap`` is what the
    box beside Resume holds."""
    if command not in COMMANDS:
        return False, f"Unknown command: {command}"
    info = run_info(snapshot)
    if info is None:
        return False, "This run has no run control (its trainer writes no status files)."
    if run_id and run_id != info["run_id"]:
        return False, "That run has ended; the monitor now shows another one."
    if not info["live"]:
        return False, f"The training is not running (state: {info['state'] or 'unknown'})."
    paused = info["state"] == "paused"
    if command == "resume" and not paused:
        return False, "The training is not paused."
    if command == "pause" and paused:
        return False, "The training is already paused."
    if command == "sample" and not info["samples"]:
        return False, "This run has no sample prompts."
    label, content, _tip = COMMANDS[command]
    content = dict(content)
    if command == "resume":
        blocks, problem = _new_blocks_to_swap(info, blocks_to_swap)
        if problem:
            return False, problem
        if blocks is not None:
            content["blocks_to_swap"] = blocks
            label += f" with Blocks to Swap {blocks}"
    folder = os.path.join(info["run_dir"], COMMANDS_DIR)
    name = f"{time.time_ns()}_{command}.json"
    try:
        os.makedirs(folder, exist_ok=True)
        temporary = os.path.join(folder, name + ".tmp")  # the trainer reads *.json only: never a half-written file
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(content, handle)
        os.replace(temporary, os.path.join(folder, name))
    except OSError as exc:
        return False, f"Could not write the command: {exc}"
    if "blocks_to_swap" in content:
        return True, f"{label}: sent, the model is being placed again."
    waits = " (runs when the training is resumed)" if paused and command not in ("resume", "stop", "pause") else ""
    return True, f"{label}: sent, runs after the current step{waits}."


# ------------------------------------------------------------------------------------------------ loss.jsonl


def hardest_files(run_dir: str, run_id: str, top: int = HARDEST_SHOWN) -> list[dict]:
    """The training files with the highest mean residual in this run's loss.jsonl (kohya's tools/analyze_run_loss.py:
    loss / mean loss of the samples in the same timestep bin - 1), with their count and trend per epoch."""
    path = os.path.join(run_dir, LOSS_FILE)
    try:
        stat = os.stat(path)
    except OSError:
        return []
    if stat.st_size > LOSS_FILE_MAX_BYTES:
        return []
    key = (stat.st_size, stat.st_mtime_ns, run_id, top)
    with _LOSS_LOCK:
        cached = _LOSS_CACHE.get(path)
    if cached is not None and cached[0] == key:
        return cached[1]
    rows = []
    current = None
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # the last line may be incomplete
                if "run_id" in record and "image" not in record:
                    current = record.get("run_id")
                    continue
                if current == run_id:
                    rows.append(record)
    except OSError:
        return []
    result = _rank_files(rows, top)
    with _LOSS_LOCK:
        if len(_LOSS_CACHE) > 16:
            _LOSS_CACHE.clear()
        _LOSS_CACHE[path] = (key, result)
    return result


def _rank_files(rows: list[dict], top: int) -> list[dict]:
    rows = [
        r for r in rows
        if isinstance(r.get("loss"), (int, float)) and math.isfinite(r["loss"]) and r.get("image") is not None
    ]  # fmt: skip
    if not rows:
        return []
    timesteps = [r["timestep"] for r in rows if isinstance(r.get("timestep"), (int, float))]
    low, high = (min(timesteps), max(timesteps)) if timesteps else (0.0, 0.0)
    width = (high - low) / LOSS_BINS if high > low else 0.0

    def bin_of(record):
        t = record.get("timestep")
        if not isinstance(t, (int, float)) or width <= 0:
            return 0
        return min(LOSS_BINS - 1, int((t - low) / width))

    sums, counts = defaultdict(float), defaultdict(int)
    for r in rows:
        b = bin_of(r)
        sums[b] += r["loss"]
        counts[b] += 1
    per_file = defaultdict(list)
    for r in rows:
        mean = sums[bin_of(r)] / counts[bin_of(r)]
        if mean > 0:
            per_file[str(r["image"])].append((r.get("epoch"), r["loss"] / mean - 1.0))
    ranked = []
    for image, values in per_file.items():
        if len(values) < LOSS_MIN_COUNT:
            continue
        residuals = [v for _e, v in values]
        by_epoch = defaultdict(list)
        for epoch, value in values:
            if isinstance(epoch, int):
                by_epoch[epoch].append(value)
        slope = None
        if len(by_epoch) >= 3:  # residual change per epoch (least squares over the epoch means)
            xs = sorted(by_epoch)
            ys = [sum(by_epoch[x]) / len(by_epoch[x]) for x in xs]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            den = sum((x - mx) ** 2 for x in xs)
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None
        ranked.append({"image": image, "mean_residual": sum(residuals) / len(residuals), "count": len(values), "slope": slope})
    ranked.sort(key=lambda item: item["mean_residual"], reverse=True)
    return ranked[:top]


# ------------------------------------------------------------------------------------------------ HTML


def _result_line(record: dict) -> str:
    command = record.get("command") or {}
    name = command.get("command") if isinstance(command, dict) else None
    label = COMMANDS.get(name, (name or "command", None, None))[0]
    status = record.get("status")
    step = record.get("step")
    when = f" at step {step}" if step is not None else ""
    if status == "ok":
        result = record.get("result") or {}
        detail = ""
        if result.get("path"):
            detail = os.path.basename(str(result["path"]))
        elif result.get("files"):
            files = result["files"]
            detail = f"{len(files)} sample{'s' if len(files) != 1 else ''}: " + ", ".join(os.path.basename(str(f)) for f in files[:3])
            if len(files) > 3:
                detail += ", …"
        elif result.get("checkpoint") or result.get("state"):
            detail = ", ".join(os.path.basename(str(result[k])) for k in ("checkpoint", "state") if result.get(k))
        elif result.get("vram_after") is not None:
            after = sum((d.get("allocated_mb") or 0) for d in result.get("vram_after") or [])
            before = sum((d.get("allocated_mb") or 0) for d in result.get("vram_before") or [])
            detail = f"GPU memory {before / 1024:.1f} → {after / 1024:.1f} GB allocated"
        elif result.get("paused_sec") is not None:
            detail = f"after {float(result['paused_sec']):.0f} s"
            for key, name in (("block_swap", "Blocks to Swap"), ("gradient_checkpointing_skip_blocks", "Skip Checkpointing")):
                if isinstance(result.get(key), dict):
                    detail += f", {name} {result[key].get('from')} → {result[key].get('to')}"
        if result.get("warning"):
            detail += f" ({result['warning']})"
        return f'<li class="ud-rc-ok">✅ {_esc(label)}{_esc(when)}{": " + _esc(detail) if detail else ""}</li>'
    if status == "expired":
        return f'<li class="ud-rc-warn">⌛ {_esc(label)}: not run ({_esc(record.get("error") or "expired")})</li>'
    return f'<li class="ud-rc-bad">❌ {_esc(label)}{_esc(when)}: {_esc(record.get("error") or "failed")}</li>'


def _hardest_html(items: list[dict]) -> str:
    if not items:
        return ""
    rows = []
    for item in items:
        slope = item.get("slope")
        trend = "" if slope is None else (" · falling" if slope < -0.01 else " · rising" if slope > 0.01 else " · flat")
        rows.append(
            f'<li><code title="{_esc(item["image"])}">{_esc(os.path.basename(item["image"]))}</code> '
            f'<b>{item["mean_residual"] * 100:+.0f}%</b> <span class="ud-rc-dim">over {item["count"]} steps{trend}</span></li>'
        )
    return (
        '<div class="ud-rc-hard"><div class="ud-rc-sub">🔎 Highest-loss training files '
        '<span class="ud-rc-dim">(loss against the run\'s average at the same noise level; a file that stays high may have'
        " a caption that does not fit it)</span></div>"
        f'<ol>{"".join(rows)}</ol></div>'
    )


def _block_swap_html(info: dict) -> tuple[str, str]:
    """(the number box beside Resume, the note of a run that cannot change its block swap) of a paused run."""
    swap = info.get("block_swap")
    if not swap:
        return "", ""  # a trainer without the setting
    current = int(swap.get("blocks_to_swap") or 0)
    if not swap.get("changeable"):
        reason = swap.get("reason") or "its trainer does not support it"
        return "", f'<div class="ud-rc-dim">Blocks to Swap stays at {current} in this run: {_esc(reason)}</div>'
    maximum = info.get("max_blocks_to_swap")
    limit = f' max="{int(maximum)}"' if isinstance(maximum, (int, float)) else ""
    tip = "Resume uses this number. More blocks: less GPU memory, slower steps. Fewer blocks: more GPU memory, faster steps."
    return (
        f'<label class="ud-rc-swap" title="{_esc(tip)}"><span>Blocks to Swap</span>'
        f'<input type="number" class="ud-rc-blocks" min="0"{limit} step="1" value="{current}"></label>',
        "",
    )


def render(info: dict | None) -> str:
    if info is None:
        return ""
    state = info["state"]
    paused = state == "paused"
    buttons = []
    swap_note = ""
    if info["live"]:
        order = ["save", "sample", "save_state", "resume" if paused else "pause", "stop"]
        for command in order:
            if command == "sample" and not info["samples"]:
                continue
            label, _content, tip = COMMANDS[command]
            waits = paused and command in ("save", "sample", "save_state")
            classes = "ud-rc-btn" + (" ud-rc-stop" if command == "stop" else "") + (" ud-rc-primary" if command == "resume" else "")
            disabled = ' disabled title="Runs only after Resume"' if waits else f' title="{_esc(tip)}"'
            buttons.append(f'<button type="button" class="{classes}" data-rc="{command}"{disabled}>{_esc(label)}</button>')
            if command == "resume":
                swap_box, swap_note = _block_swap_html(info)
                if swap_box:
                    buttons.append(swap_box)
    pending = info["pending"]
    head_bits = [f'<span class="ud-rc-state ud-rc-state-{_esc(state)}">{_esc(STATE_LABELS.get(state, state))}</span>']
    if info.get("step") is not None:
        head_bits.append(f'<span class="ud-rc-dim">step {int(info["step"]):,}</span>')
    if pending and info["live"]:
        head_bits.append(f'<span class="ud-rc-dim">⏳ {pending} command{"s" if pending != 1 else ""} waiting for the next step</span>')
    results = "".join(_result_line(record) for record in info["results"])
    loss_note = ""
    loss_log = info.get("loss_log") or {}
    hardest = ""
    if state in FINAL_STATES:
        if loss_log.get("enabled", True):
            hardest = _hardest_html(hardest_files(info["run_dir"], info["run_id"]))
        elif loss_log.get("reason"):
            loss_note = f'<div class="ud-rc-dim">No per-file loss for this trainer: {_esc(loss_log["reason"])}</div>'
    if not buttons and not results and not hardest and not loss_note:
        return ""
    return (
        f'<div class="ud-rc" data-run="{_esc(info["run_id"])}">'
        f'<div class="ud-rc-head"><span class="ud-rc-title">🎛️ Run control</span>{"".join(head_bits)}'
        '<span class="ud-rc-msg"></span></div>'
        + (f'<div class="ud-rc-btns">{"".join(buttons)}</div>' if buttons else "")
        + swap_note
        + (f'<ul class="ud-rc-results">{results}</ul>' if results else "")
        + hardest
        + loss_note
        + "</div>"
    )


def panel(snapshot: dict) -> tuple[str, str]:
    """(version key, HTML) of the run-control panel for the monitor; the key changes only when the HTML does."""
    try:
        text = render(run_info(snapshot))
    except Exception:  # the panel must never break the monitor
        text = ""
    return (f"{zlib.crc32(text.encode('utf-8')):08x}" if text else ""), text
