"""📈 LoRA Post-Hoc EMA tab (Tools): average the checkpoints of one training run into one LoRA.

The checkpoints of a run (``<name>-000010.safetensors``, ``<name>-step00000500.safetensors``, ``<name>.safetensors``) are
found in a folder; the table shows each checkpoint's weight in the average before anything is written. The merge runs in a
worker process (``python -m musubi_tuner_gui.lora_ema``) on the CPU, so the app never holds the tensors. Wan 2.2
high-noise expert files and Qwen-Image 2.1's ComfyUI copies of the same saves are averaged with the same weights into
matching files. Logic and tests: ``lora_ema.py``, ``tests/test_lora_ema.py``.
"""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import tempfile

import gradio as gr

from . import lora_ema as E
from .custom_logging import setup_logging

log = setup_logging()

MODE_CHOICES = [
    ("Power EMA (EDM2 σ_rel) — newer checkpoints weigh more; σ_rel sets how wide the average is", E.POWER),
    ("Fixed beta — the oldest selected checkpoint is the base, each newer one enters with 1 − beta", E.FIXED),
]
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _clean(path) -> str:
    from .unified.values import clean_path

    return clean_path(path or "")


def _runs(folder: str) -> list[E.Run]:
    return E.find_runs(_clean(folder))


def _run_by_stem(folder: str, stem: str) -> E.Run | None:
    return next((run for run in _runs(folder) if run.stem == stem), None)


def _selection(run: E.Run, last_n) -> list[E.Checkpoint]:
    try:
        count = int(last_n or 0)
    except (TypeError, ValueError):
        count = 0
    count = max(2, min(len(run.checkpoints), count or len(run.checkpoints)))
    return run.checkpoints[-count:]


def _weights(count: int, mode: str, sigma_rel, beta, beta2) -> list[float]:
    beta2_value = None if beta2 in (None, "") else float(beta2)
    return E.ema_weights(count, mode, sigma_rel=float(sigma_rel or 0.2), beta=float(beta if beta is not None else 0.9), beta2=beta2_value)


def table_html(run: E.Run | None, selected: list[E.Checkpoint], weights: list[float] | None, problem: str = "") -> str:
    if run is None:
        return "<div class='ema-note'>Pick a folder with the checkpoints of a training run (Save Every N Epochs / Steps).</div>"
    rows = []
    for index, checkpoint in enumerate(selected):
        weight = E.format_weight(weights[index]) if weights else "—"
        bar = f"<div class='ema-bar' style='width:{(weights[index] * 100 if weights else 0):.1f}%'></div>"
        rows.append(
            f"<tr><td>{html.escape(os.path.basename(checkpoint.path))}</td><td>{html.escape(checkpoint.label)}</td>"
            f"<td style='text-align:right'>{weight}</td><td style='width:35%'>{bar}</td></tr>"
        )
    extra = []
    if any(kind[0] for kind in run.siblings):
        extra.append("The high-noise expert files of the same saves are averaged with the same weights (<code>…_high_noise.safetensors</code>).")
    if any(kind[1] for kind in run.siblings):
        extra.append("The ComfyUI copies of the same saves are averaged too (<code>….comfy.safetensors</code>).")
    note = "".join(f"<div class='ema-note'>{text}</div>" for text in extra)
    warning = f"<div class='ema-problem'>⚠️ {html.escape(problem)}</div>" if problem else ""
    return (
        "<style>.ema-table{width:100%;border-collapse:collapse}.ema-table td,.ema-table th{padding:4px 8px;"
        "border-bottom:1px solid var(--border-color-primary)}.ema-bar{height:10px;border-radius:4px;"
        "background:var(--color-accent)}.ema-problem{color:var(--error-text-color,#c0392b);margin-top:6px}"
        ".ema-note{opacity:.85;margin-top:6px}</style>"
        f"{warning}<table class='ema-table'><tr><th>Checkpoint</th><th>Saved at</th><th>Weight</th><th></th></tr>"
        f"{''.join(rows)}</table>{note}"
    )


def refresh(folder, stem, last_n, mode, sigma_rel, beta, beta2):
    run = _run_by_stem(folder, stem) if stem else None
    if run is None:
        return table_html(None, [], None)
    selected = _selection(run, last_n)
    try:
        weights = _weights(len(selected), mode, sigma_rel, beta, beta2)
    except (TypeError, ValueError) as exc:
        return table_html(run, selected, None, str(exc))
    return table_html(run, selected, weights)


def find(folder, mode, sigma_rel, beta, beta2):
    runs = _runs(folder)
    if not runs:
        message = "No training run with two or more checkpoints in this folder." if _clean(folder) else ""
        return (
            gr.update(choices=[], value=None),
            gr.update(value=None),
            table_html(None, [], None, message),
            "",
        )
    run = max(runs, key=lambda r: os.path.getmtime(r.checkpoints[-1].path))  # the newest run first
    choices = [(r.description, r.stem) for r in runs]
    count = len(run.checkpoints)
    return (
        gr.update(choices=choices, value=run.stem),
        gr.update(maximum=count, value=count),
        refresh(folder, run.stem, count, mode, sigma_rel, beta, beta2),
        E.suggest_output(run),
    )


def pick_run(folder, stem, mode, sigma_rel, beta, beta2):
    run = _run_by_stem(folder, stem)
    if run is None:
        return gr.update(), table_html(None, [], None), ""
    count = len(run.checkpoints)
    return gr.update(maximum=count, value=count), refresh(folder, stem, count, mode, sigma_rel, beta, beta2), E.suggest_output(run)


def create(folder, stem, last_n, mode, sigma_rel, beta, beta2, output, overwrite):
    run = _run_by_stem(folder, stem) if stem else None
    if run is None:
        return "⚠️ Find and pick a training run first."
    selected = _selection(run, last_n)
    try:
        weights = _weights(len(selected), mode, sigma_rel, beta, beta2)
    except (TypeError, ValueError) as exc:
        return f"⚠️ {html.escape(str(exc))}"
    output = _clean(output) or E.suggest_output(run)
    if not output.lower().endswith(".safetensors"):
        output += ".safetensors"
    jobs = E.plan_outputs(run, selected, output)
    sources = {path for files, _ in jobs for path in files}
    for _, target in jobs:
        if os.path.abspath(target) in {os.path.abspath(path) for path in sources}:
            return f"⚠️ {html.escape(target)} is one of the checkpoints; choose another output name."
        if os.path.exists(target) and not overwrite:
            return f"⚠️ {html.escape(target)} exists. Tick Overwrite or choose another name."
    info = {"mode": mode, "sigma_rel": float(sigma_rel or 0.2) if mode == E.POWER else None}
    if mode == E.FIXED:
        info.update({"beta": float(beta), "beta2": None if beta2 in (None, "") else float(beta2)})
    recipe = {"jobs": jobs, "weights": weights, "info": info}
    handle, recipe_path = tempfile.mkstemp(prefix="lora_ema_", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(recipe, stream)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "musubi_tuner_gui.lora_ema", recipe_path],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=3600,
        )
    finally:
        try:
            os.remove(recipe_path)
        except OSError:
            pass
    written, errors = [], []
    for line in (result.stdout or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") == "done":
            written.append(event["output"])
        elif event.get("event") == "error":
            errors.append(event.get("message", ""))
    if result.returncode != 0 or errors:
        tail = (result.stderr or "").strip().splitlines()
        detail = "; ".join(errors) or (tail[-1] if tail else "the worker failed")
        return f"⚠️ {html.escape(detail)}"
    lines = "".join(f"<li><code>{html.escape(path)}</code></li>" for path in written)
    return f"✅ Averaged {len(selected)} checkpoints into:<ul>{lines}</ul>"


def lora_ema_tab(headless: bool = False, config=None) -> None:
    gr.Markdown("# 📈 LoRA Post-Hoc EMA")
    gr.Markdown(
        "Average the checkpoints of **one training run** into one LoRA. The saves near the end of a training differ from "
        "save to save; their exponential moving average is often steadier than any single one. Save checkpoints during "
        "the training (Save Every N Epochs or Steps), then pick the run here. Runs on the CPU; no base model is needed."
    )
    with gr.Row():
        folder = gr.Textbox(label="Checkpoint Folder", placeholder="The run's output folder", scale=5)
        browse = gr.Button("📂", scale=0, min_width=60, visible=not headless)
        scan = gr.Button("🔍 Find Checkpoints", scale=1, variant="secondary")
    with gr.Row():
        run = gr.Dropdown(label="Training Run", choices=[], value=None, scale=3, allow_custom_value=False)
        last_n = gr.Number(
            label="Use the Last N Checkpoints",
            value=None,
            minimum=2,
            precision=0,
            scale=2,
            info="Average the part of the training that has almost converged; leave out the early saves.",
        )
    mode = gr.Radio(label="Average", choices=MODE_CHOICES, value=E.POWER)
    with gr.Row():
        sigma_rel = gr.Number(
            label="σ_rel (Power EMA)",
            value=0.2,
            minimum=0.01,
            maximum=0.28,
            step=0.01,
            info="0.2 is a starting point; 0.05-0.25 are worth trying. Larger = wider average (older saves weigh more).",
        )
        beta = gr.Number(label="Beta (Fixed)", value=0.9, minimum=0.0, maximum=0.999, step=0.01, info="Higher = older checkpoints weigh more.")
        beta2 = gr.Number(label="Beta at the Last File (Fixed, optional)", value=None, minimum=0.0, maximum=0.999, step=0.01, info="Blank = the same beta for every file.")
    table = gr.HTML(table_html(None, [], None))
    with gr.Row():
        output = gr.Textbox(label="Output LoRA", placeholder="<run>_ema.safetensors next to the checkpoints", scale=5)
        save_as = gr.Button("💾", scale=0, min_width=60, visible=not headless)
        overwrite = gr.Checkbox(label="Overwrite", value=False, scale=1)
    go = gr.Button("📈 Create EMA LoRA", variant="primary")
    status = gr.HTML("")

    settings = [mode, sigma_rel, beta, beta2]
    scan.click(find, inputs=[folder, *settings], outputs=[run, last_n, table, output])
    folder.submit(find, inputs=[folder, *settings], outputs=[run, last_n, table, output])
    run.input(pick_run, inputs=[folder, run, *settings], outputs=[last_n, table, output])
    for component in (last_n, *settings):
        component.input(refresh, inputs=[folder, run, last_n, *settings], outputs=[table], trigger_mode="always_last")
    go.click(create, inputs=[folder, run, last_n, *settings, output, overwrite], outputs=[status])

    if not headless:
        from .common_gui import get_folder_path, get_saveasfilename_path

        def browse_folder(current):
            return get_folder_path(_clean(current)) or current

        browse.click(browse_folder, inputs=[folder], outputs=[folder]).then(
            find, inputs=[folder, *settings], outputs=[run, last_n, table, output]
        )
        save_as.click(
            lambda current: get_saveasfilename_path(_clean(current), extensions="*.safetensors", extension_name="Safetensors files") or current,
            inputs=[output],
            outputs=[output],
        )
