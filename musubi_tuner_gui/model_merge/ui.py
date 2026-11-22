"""🧬 Model Merger tab: any number of base models and LoRAs, each with a percentage, for every trainable model.

The list is a ``gr.render`` over the item list. Typing into a row only updates the stored list (no re-render, so the
caret stays); adding, removing or moving a row bumps ``layout`` and re-renders. The merge itself runs in a worker
process (``python -m musubi_tuner_gui.model_merge.worker``) whose JSON lines drive the progress bar, so the app
never holds model tensors or CUDA memory, and Stop can end it at once.
"""

from __future__ import annotations

import html
import itertools
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

import gradio as gr

from ..custom_logging import setup_logging

log = setup_logging()

BASE = "base"
LORA = "lora"
KIND_LABELS = {BASE: "🧱 Base model", LORA: "🎯 LoRA"}
OUTPUT_CHOICES = [("🧱 Full model — bake everything into the base model", "model"), ("🎯 LoRA — combine the LoRAs into one file", "lora")]
DTYPE_CHOICES = [
    ("Auto — the base model's own precision (BF16 stays BF16, FP8 / INT8 re-quantized)", "auto"),
    ("BF16", "bf16"),
    ("FP16", "fp16"),
    ("FP32 (largest, exact)", "fp32"),
    ("FP8 e4m3fn (half the size of BF16, lower quality)", "fp8_e4m3fn"),
]
METHOD_CHOICES = [("Exact — stack the ranks (no quality loss)", "exact"), ("SVD — re-decompose to a chosen rank (smaller file; DoRA becomes a plain, lossy LoRA)", "svd")]
STATE_KEY = "model_merge"
_ids = itertools.count(1)
_RUN_LOCK = threading.Lock()
_RUNNING = {"process": None, "recipe": None, "output": None}


# ------------------------------------------------------------------------------------------------ helpers
def _root_dir() -> str:
    from ..common_gui import scriptdir

    return os.path.dirname(scriptdir)


def _model_choices() -> list:
    choices = [("🔎 Any model (recognized from the files)", "")]
    try:
        from ..unified.registry import CATEGORY_TITLES, ENTRIES

        for entry in ENTRIES:
            choices.append((f"{entry.icon} {entry.name}  ·  {CATEGORY_TITLES[entry.category].split(' ', 1)[1]}", entry.key))
    except Exception as error:  # the registry imports nothing heavy; never block the tab over it
        log.warning(f"Model Merger: model list unavailable ({error})")
    return choices


def _entry(model: str):
    try:
        from ..unified.registry import ENTRY_BY_KEY

        return ENTRY_BY_KEY.get(model)
    except Exception:
        return None


def _model_folder(model: str) -> str:
    entry = _entry(model)
    if entry is not None and entry.model_folder:
        folder = os.path.join(_root_dir(), entry.model_folder)
        if os.path.isdir(folder):
            return folder
    return ""


def _devices() -> list:
    choices = [("Auto — the GPU when there is one", "auto"), ("CPU (slow, no VRAM)", "cpu")]
    try:
        import torch

        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            choices.append((f"cuda:{index} — {props.name} ({props.total_memory / 1024 ** 3:.0f} GB)", f"cuda:{index}"))
    except Exception:
        pass
    return choices


def new_item(kind: str, path: str = "", weight: float | None = None) -> dict:
    return {"id": next(_ids), "kind": kind, "path": path, "weight": 100.0 if weight is None else float(weight), "enabled": True}


def _clean(path) -> str:
    from ..unified.values import clean_path

    return clean_path(path or "")


def _pick_files(initial: str, multiple: bool) -> list:
    from ..common_gui import get_dir_and_file, is_display_available, normalize_path

    if not is_display_available():
        return []
    from tkinter import Tk, filedialog

    initial_dir, _ = get_dir_and_file(initial or "")
    root = Tk()
    root.wm_attributes("-topmost", 1)
    root.withdraw()
    types = (("Model / LoRA files", "*.safetensors *.sft"), ("All files", "*.*"))
    try:
        if multiple:
            picked = filedialog.askopenfilenames(filetypes=types, initialdir=initial_dir or None)
        else:
            one = filedialog.askopenfilename(filetypes=types, initialdir=initial_dir or None)
            picked = [one] if one else []
    finally:
        root.destroy()
    return [normalize_path(path) for path in picked if path]


def _pick_folder(initial: str) -> str:
    from ..common_gui import get_folder_path

    return get_folder_path(initial or "")


def _pick_save(initial: str) -> str:
    from ..common_gui import get_saveasfilename_path

    return get_saveasfilename_path(initial or "", extensions="*.safetensors", extension_name="Safetensors files")


def _suggest_output(items: list, kind: str) -> str:
    sources = [item for item in items if item["enabled"] and item["path"] and (item["kind"] == BASE) == (kind == "model")]
    sources = sources or [item for item in items if item["enabled"] and item["path"]]
    if not sources:
        return ""
    first = _clean(sources[0]["path"])
    folder = os.path.dirname(first) or "."
    stem = os.path.splitext(os.path.basename(first.rstrip("\\/")))[0]
    stem = stem.split("-00001-of-")[0]
    candidate = os.path.join(folder, f"{stem}_merged.safetensors")
    counter = 2
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{stem}_merged_{counter}.safetensors")
        counter += 1
    return candidate


def _state_load() -> dict:
    try:
        from ..unified import presets as P

        data = P.load_ui_state().get(STATE_KEY)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _state_save(data: dict) -> None:
    try:
        from ..unified import presets as P

        P.update_ui_state(**{STATE_KEY: data})
    except Exception as error:
        log.warning(f"Model Merger: settings not remembered ({error})")


def _restore_items(raw) -> list:
    items = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and item.get("kind") in (BASE, LORA):
            try:
                weight = float(item.get("weight", 100.0))
            except (TypeError, ValueError):
                weight = 100.0
            restored = new_item(item["kind"], str(item.get("path") or ""), weight)
            restored["enabled"] = bool(item.get("enabled", True))
            items.append(restored)
    return items


def _default_items() -> list:
    return [new_item(BASE), new_item(LORA)]


# ------------------------------------------------------------------------------------------------ HTML
def _progress_html(fraction: float | None, text: str, kind: str = "run") -> str:
    if fraction is None:
        return f'<div class="mm-status mm-{kind}">{html.escape(text)}</div>' if text else ""
    percent = max(0.0, min(1.0, fraction)) * 100
    return (
        f'<div class="mm-status mm-{kind}"><div class="mm-bar"><div class="mm-fill" style="width:{percent:.1f}%"></div></div>'
        f'<div class="mm-bar-text">{html.escape(text)}</div></div>'
    )


def _tips_html(model: str) -> str:
    entry = _entry(model)
    tips = [
        "<b>Base models</b> are mixed by their percentages (normalized to 100 % unless you turn that off — then raw weights "
        "allow add-difference recipes such as A 100 % + B 100 % + C −100 %).",
        "<b>LoRAs</b> are applied after the mix, top to bottom, each at its strength (100 % = as trained; negative removes it). "
        "DoRA strengths behave as in ComfyUI / SwarmUI, so the merged model matches the LoRA used there at that strength.",
        "<b>LoRA output:</b> <i>Exact</i> stacks the ranks — the merged LoRA equals the LoRAs applied one after another. "
        "DoRA files need the base model they were trained on in the list: in LoRA mode it is only the reference, not merged.",
        "Everything streams one tensor at a time: merging a DoRA into the 26 GB Krea 2 model peaked at 2.5 GB of RAM (PyTorch included) "
        "and 4.5 GB of VRAM. Untouched tensors are copied byte for byte.",
        "Every base model must be the same architecture and size, every LoRA must match it; anything else is refused with the reason.",
    ]
    if entry is not None:
        key = entry.key
        if key == "wan22":
            tips.insert(0, "<b>Wan 2.2:</b> merge each expert on its own — the low-noise DiT with <code>&lt;name&gt;.safetensors</code>, "
                           "the high-noise DiT with <code>&lt;name&gt;_high_noise.safetensors</code>.")
        elif key == "flux1_dev":
            tips.insert(0, "<b>FLUX.1 (Kohya):</b> LoRAs trained with the text encoder also patch CLIP-L, which is not part of the FLUX.1 "
                           "file: those layers are left out of a merged model (keep the LoRA for them, or merge into a LoRA instead).")
        elif key in ("krea2_turbo", "qwen_image_21_turbo", "zimage_turbo"):
            tips.insert(0, "<b>Turbo:</b> a Turbo LoRA belongs on the Turbo model (the training adapter is not part of the LoRA).")
        elif key in ("ltx23", "ltx25", "ltx23_audio", "ltx25_audio"):
            tips.insert(0, "<b>LTX:</b> merge into the single-file LTX checkpoint (or the LTX 2.5 transformer file); the VAEs and text "
                           "projections in the file are copied unchanged. Use the trainer's own LoRA file or its <code>.comfy</code> copy.")
        elif key == "minimax_h3":
            tips.insert(0, "<b>MiniMax H3:</b> the shipped model is INT8 ConvRot: with Auto precision the merged weights are quantized "
                           "again exactly as the trainer's INT8 files; choose BF16 to keep them unrounded (larger file).")
        elif key == "ideogram4":
            tips.insert(0, "<b>Ideogram 4:</b> the model ships as scaled FP8: Auto writes scaled FP8 again, BF16 keeps the merged weights unrounded.")
    items = "".join(f"<li>{tip}</li>" for tip in tips)
    return f'<details class="ud-tips mm-tips" open><summary>💡 How merging works</summary><ul>{items}</ul></details>'


CSS = """
.mm-row { align-items: center !important; gap: 8px !important; }
.mm-row .mm-badge-col { flex: 0 0 150px !important; min-width: 150px !important; max-width: 150px !important; }
.mm-badge { font-weight: 700; white-space: nowrap; }
.mm-row .mm-weight { flex: 0 0 140px !important; min-width: 140px !important; }
.mm-row .mm-use { flex: 0 0 auto !important; min-width: 0 !important; }
.mm-status { padding: 8px 12px; border-radius: 12px; font-size: 15px; }
.mm-ok { background: color-mix(in srgb, #10b981 12%, transparent); border: 1px solid color-mix(in srgb, #10b981 35%, transparent); }
.mm-error { background: color-mix(in srgb, #ef4444 12%, transparent); border: 1px solid color-mix(in srgb, #ef4444 40%, transparent); }
.mm-run { background: color-mix(in srgb, #6366f1 10%, transparent); border: 1px solid color-mix(in srgb, #6366f1 30%, transparent); }
.mm-bar { height: 12px; border-radius: 6px; background: color-mix(in srgb, currentColor 12%, transparent); overflow: hidden; }
.mm-fill { height: 100%; background: linear-gradient(90deg, #6366f1, #10b981); transition: width .4s ease; }
.mm-bar-text { margin-top: 6px; }
"""


# ------------------------------------------------------------------------------------------------ the merge run
def _recipe(items: list, options: dict) -> dict:
    return {
        "items": [
            {"kind": item["kind"], "path": _clean(item["path"]), "weight": item["weight"], "enabled": bool(item["enabled"])}
            for item in items
            if str(item.get("path") or "").strip()
        ],
        "options": options,
    }


def _worker_command(recipe_path: str, check: bool) -> list:
    command = [sys.executable, "-m", "musubi_tuner_gui.model_merge.worker", "--recipe", recipe_path]
    if check:
        command.append("--check")
    return command


def _remove_quietly(path: str) -> None:
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def run_merge(items: list, options: dict, check: bool):
    """Generator of (status html, log text, output path or None) while the worker runs."""
    from ..common_gui import scriptdir, utf8_subprocess_options

    if not _RUN_LOCK.acquire(blocking=False):
        yield _progress_html(None, "⚠️ A merge is already running: stop it first or wait for it to finish.", "error"), None, None
        return
    recipe_path = None
    output_path = options.get("output_path")
    try:
        folder = os.path.join(_root_dir(), "logs", "model_merge")
        os.makedirs(folder, exist_ok=True)
        handle, recipe_path = tempfile.mkstemp(prefix="recipe_", suffix=".json", dir=folder)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(_recipe(items, options), stream, indent=1)
        _remove_quietly(recipe_path + ".stop")
        flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        process = subprocess.Popen(
            _worker_command(recipe_path, check),
            cwd=scriptdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            creationflags=flags,
            **utf8_subprocess_options(),
        )
        _RUNNING.update(process=process, recipe=recipe_path, output=output_path)
        lines: list = []
        status = _progress_html(None, "🔍 Checking the files…" if check else "⏳ Starting the merge…")
        last = 0.0
        final = None
        yield status, "", None
        for raw in process.stdout:
            raw = raw.rstrip("\r\n")
            event = None
            if raw.startswith("{"):
                try:
                    event = json.loads(raw)
                except ValueError:
                    event = None
            if event is None:
                if raw.strip():
                    lines.append(raw)
                    lines[:] = lines[-400:]
                continue
            kind = event.get("event")
            if kind == "plan":
                lines.append(event.get("report", ""))
                lines.append("")
                status = _progress_html(None, "✅ Check passed: the merge can run." if check else "⏳ Merging…", "ok" if check else "run")
            elif kind == "progress":
                total = event.get("total_bytes") or 1
                done = event.get("done_bytes") or 0
                elapsed = event.get("elapsed") or 0.0
                speed = done / elapsed / 1024 ** 2 if elapsed > 0 else 0.0
                remaining = (total - done) / (done / elapsed) if done and elapsed else None
                eta = f", about {remaining:.0f} s left" if remaining is not None else ""
                status = _progress_html(done / total, f"⏳ {done / 1024 ** 3:.2f} of {total / 1024 ** 3:.2f} GB written "
                                        f"({speed:.0f} MB/s{eta}) · {event.get('done_units')}/{event.get('total_units')} · {event.get('stage', '')}")
            elif kind == "done":
                if event.get("checked"):
                    final = status
                else:
                    seconds = event.get("seconds", 0.0)
                    notes = " ".join(event.get("notes") or [])
                    final = _progress_html(1.0, f"✅ Saved {event.get('output')} ({(event.get('bytes') or 0) / 1024 ** 3:.2f} GB) in "
                                                f"{seconds:.1f} s on {event.get('device')}. {notes}".strip(), "ok")
                    lines.append(f"✅ Saved: {event.get('output')}")
            elif kind == "stopped":
                final = _progress_html(None, "⏹ Stopped: nothing was saved.", "error")
                lines.append("⏹ Stopped.")
            elif kind == "error":
                final = _progress_html(None, "❌ " + str(event.get("message")), "error")
                lines.append("❌ " + str(event.get("message")))
                if event.get("trace"):
                    log.error(event["trace"])
            now = time.time()
            if final is None and now - last >= 0.4:
                last = now
                yield status, "\n".join(lines), None
        process.wait()
        if final is None:
            stopped = os.path.exists(recipe_path + ".stop")
            final = _progress_html(None, "⏹ Stopped: nothing was saved." if stopped else
                                   f"❌ The merge process ended unexpectedly (exit code {process.returncode}); the log shows why.", "error")
            _remove_quietly(str(output_path) + ".partial")
        yield final, "\n".join(lines), output_path if final and "mm-ok" in final and not check else None
    finally:
        _RUNNING.update(process=None, recipe=None, output=None)
        if recipe_path:
            _remove_quietly(recipe_path + ".stop")
            _remove_quietly(recipe_path)
        _RUN_LOCK.release()


def stop_merge() -> str:
    process = _RUNNING.get("process")
    recipe = _RUNNING.get("recipe")
    if process is None or process.poll() is not None:
        return _progress_html(None, "No merge is running.")
    try:
        with open(recipe + ".stop", "w", encoding="utf-8") as handle:
            handle.write("stop")
    except OSError:
        pass

    def enforce(proc, output):
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                import psutil

                parent = psutil.Process(proc.pid)
                for child in parent.children(recursive=True):
                    child.kill()
                parent.kill()
            except Exception:
                proc.kill()
        _remove_quietly(str(output) + ".partial")

    threading.Thread(target=enforce, args=(process, _RUNNING.get("output")), daemon=True).start()
    return _progress_html(None, "⏹ Stopping… (between two tensors; the partial file is removed)", "error")


# ------------------------------------------------------------------------------------------------ the tab
def model_merge_tab(headless: bool = False, config=None) -> None:
    remembered = _state_load()
    items0 = _restore_items(remembered.get("items")) or _default_items()
    options0 = remembered.get("options") if isinstance(remembered.get("options"), dict) else {}

    gr.HTML(f"<style>{CSS}</style>", padding=False)
    gr.Markdown("# 🧬 Model Merger")
    gr.Markdown(
        "Merge **any number of base models and LoRAs**, each with its own percentage, for every model this trainer supports: "
        "bake LoRAs into a base model, mix base models, or combine LoRAs into one LoRA. Same-architecture files only."
    )
    with gr.Row():
        model = gr.Dropdown(
            label="Model family",
            choices=_model_choices(),
            value=options0.get("model", ""),
            info="Opens the browse dialogs in that model's folder and shows its tips. The merge itself recognizes every layer from the files.",
            scale=3,
        )
        output_kind = gr.Radio(label="Output", choices=OUTPUT_CHOICES, value=options0.get("output_kind", "model"), scale=4)
    tips = gr.HTML(_tips_html(options0.get("model", "")))

    items_state = gr.State(items0)
    # The list re-renders when this hidden counter changes (add / remove / move / page load). A gr.State would not do:
    # its change event does not fire for queue=False updates, so the render never ran (Gradio 6.32).
    layout = gr.Number(0, visible=False, precision=0)

    gr.Markdown("### 📋 Models and LoRAs (top to bottom)")
    from gradio.context import get_blocks_context

    root_block = get_blocks_context().root_block

    @gr.render(inputs=[items_state], triggers=[layout.change, root_block.load])
    def render_items(items):
        if not items:
            gr.HTML('<div class="ud-banner ud-banner-warn">The list is empty: add a base model or a LoRA below.</div>')
        for position, item in enumerate(items):
            item_id = item["id"]
            is_base = item["kind"] == BASE
            with gr.Row(key=f"mm-row-{item_id}", elem_classes=["mm-row"]):
                gr.HTML(f'<div class="mm-badge">{position + 1}. {KIND_LABELS[item["kind"]]}</div>', key=f"mm-badge-{item_id}", padding=False,
                        elem_classes=["mm-badge-col"])
                path = gr.Textbox(
                    value=item["path"],
                    show_label=False,
                    placeholder="Path of the base model .safetensors (or a sharded model's index / folder)" if is_base
                    else "Path of the LoRA / DoRA / LoHa / LoKr .safetensors",
                    key=f"mm-path-{item_id}",
                    scale=8,
                    container=False,
                )
                browse = gr.Button("📂", key=f"mm-browse-{item_id}", min_width=46, scale=0, visible=not headless, elem_classes=["mbtn", "mbtn-blue"])
                weight = gr.Number(
                    value=item["weight"],
                    label="Mix %" if is_base else "Strength %",
                    key=f"mm-weight-{item_id}",
                    min_width=140,
                    scale=0,
                    step=5,
                    elem_classes=["mm-weight"],
                )
                up = gr.Button("⬆", key=f"mm-up-{item_id}", min_width=40, scale=0, interactive=position > 0)
                down = gr.Button("⬇", key=f"mm-down-{item_id}", min_width=40, scale=0, interactive=position < len(items) - 1)
                remove = gr.Button("✖", key=f"mm-rm-{item_id}", min_width=40, scale=0, elem_classes=["mbtn", "mbtn-red"])
                # after the buttons, so Gradio does not join it with the percentage into one form box
                enabled = gr.Checkbox(value=item["enabled"], label="Use", key=f"mm-on-{item_id}", min_width=70, scale=0,
                                      elem_classes=["mm-use"])

            def setter(field, item_id=item_id):
                def set_value(current, value):
                    for entry in current:
                        if entry["id"] == item_id:
                            if field == "weight":
                                try:
                                    value = float(value)
                                except (TypeError, ValueError):
                                    return current
                            entry[field] = value
                    return current

                return set_value

            path.change(setter("path"), inputs=[items_state, path], outputs=[items_state], queue=False, show_progress="hidden",
                        trigger_mode="always_last")
            weight.change(setter("weight"), inputs=[items_state, weight], outputs=[items_state], queue=False, show_progress="hidden",
                          trigger_mode="always_last")
            enabled.change(setter("enabled"), inputs=[items_state, enabled], outputs=[items_state], queue=False, show_progress="hidden")

            def browse_file(current_path, family, item_id=item_id):
                start = current_path or _model_folder(family)
                picked = _pick_files(start, multiple=False)
                return picked[0] if picked else current_path

            browse.click(browse_file, inputs=[path, model], outputs=[path], show_progress="hidden")

            def mover(step, item_id=item_id):
                def move(current, version):
                    index = next((i for i, entry in enumerate(current) if entry["id"] == item_id), None)
                    if index is None:
                        return current, version
                    if step == 0:
                        current = [entry for entry in current if entry["id"] != item_id]
                    else:
                        target = index + step
                        if 0 <= target < len(current):
                            current[index], current[target] = current[target], current[index]
                    return current, int(version or 0) + 1

                return move

            up.click(mover(-1), inputs=[items_state, layout], outputs=[items_state, layout], queue=False, show_progress="hidden")
            down.click(mover(1), inputs=[items_state, layout], outputs=[items_state, layout], queue=False, show_progress="hidden")
            remove.click(mover(0), inputs=[items_state, layout], outputs=[items_state, layout], queue=False, show_progress="hidden")

    with gr.Row():
        add_base = gr.Button("➕ Base model", elem_classes=["mbtn", "mbtn-indigo"])
        add_lora = gr.Button("➕ LoRA", elem_classes=["mbtn", "mbtn-violet"])
        add_files = gr.Button("📂 Add LoRA files…", elem_classes=["mbtn", "mbtn-purple"], visible=not headless)
        clear = gr.Button("🧹 Clear the list", elem_classes=["mbtn", "mbtn-stone"])
    with gr.Accordion("📁 Add every LoRA in a folder", open=False):
        with gr.Row():
            folder = gr.Textbox(label="Folder", placeholder="Folder with .safetensors LoRAs", scale=6)
            folder_browse = gr.Button("📂", min_width=46, scale=0, visible=not headless, elem_classes=["mbtn", "mbtn-blue"])
            folder_strength = gr.Number(label="Strength % for each", value=100, min_width=150, scale=1)
            folder_recursive = gr.Checkbox(label="Include sub-folders", value=False, scale=1)
            folder_add = gr.Button("➕ Add them", scale=1, elem_classes=["mbtn", "mbtn-violet"])

    gr.Markdown("### 💾 Output")
    with gr.Row():
        output_path = gr.Textbox(
            label="Output file",
            value=options0.get("output_path", ""),
            placeholder="Empty: <first model>_merged.safetensors next to it",
            scale=6,
        )
        output_browse = gr.Button("💾 Save as…", min_width=120, scale=0, visible=not headless, elem_classes=["mbtn", "mbtn-navy"])
        dtype = gr.Dropdown(label="Precision", choices=DTYPE_CHOICES, value=options0.get("dtype", "auto"), scale=3)
    with gr.Row():
        method = gr.Radio(label="LoRA output: method", choices=METHOD_CHOICES, value=options0.get("lora_method", "exact"), scale=4)
        rank = gr.Number(label="SVD rank", value=options0.get("svd_rank", 64), precision=0, min_width=120, scale=1)
        device = gr.Dropdown(label="Merge on", choices=_devices(), value=options0.get("device", "auto"), scale=2)
    with gr.Row():
        normalize = gr.Checkbox(label="Normalize base model percentages to 100 %", value=options0.get("normalize_bases", True))
        overwrite = gr.Checkbox(label="Overwrite the output file", value=options0.get("overwrite", False))
        keep_missing = gr.Checkbox(label="Keep tensors only the first base model has", value=options0.get("missing_keys") == "first")
        skip_unmatched = gr.Checkbox(label="Skip LoRA layers the base model lacks", value=options0.get("skip_unmatched", False))

    with gr.Row():
        check = gr.Button("🔍 Check", elem_classes=["mbtn", "mbtn-blue"])
        merge = gr.Button("🧬 Merge", variant="primary", elem_classes=["mbtn", "mbtn-emerald"])
        stop = gr.Button("⏹ Stop", elem_classes=["mbtn", "mbtn-red"])
    status = gr.HTML("")
    log_box = gr.Textbox(label="Merge log", lines=14, max_lines=40, interactive=False, autoscroll=True)

    # ------------------------------------------------------------ list buttons
    def add(kind):
        def handler(current, version):
            return current + [new_item(kind)], int(version or 0) + 1

        return handler

    add_base.click(add(BASE), inputs=[items_state, layout], outputs=[items_state, layout], queue=False, show_progress="hidden")
    add_lora.click(add(LORA), inputs=[items_state, layout], outputs=[items_state, layout], queue=False, show_progress="hidden")

    def add_picked(current, version, family):
        start = next((item["path"] for item in reversed(current) if item["kind"] == LORA and item["path"]), "") or _model_folder(family)
        picked = _pick_files(start, multiple=True)
        if not picked:
            return current, version
        # fill empty LoRA rows first
        for path in picked:
            empty = next((item for item in current if item["kind"] == LORA and not item["path"]), None)
            if empty is not None:
                empty["path"] = path
            else:
                current.append(new_item(LORA, path))
        return current, int(version or 0) + 1

    add_files.click(add_picked, inputs=[items_state, layout, model], outputs=[items_state, layout], show_progress="hidden")

    def clear_list(version):
        return [], int(version or 0) + 1

    clear.click(clear_list, inputs=[layout], outputs=[items_state, layout], queue=False, show_progress="hidden")

    folder_browse.click(lambda current: _pick_folder(current), inputs=[folder], outputs=[folder], show_progress="hidden")

    def add_folder(current, version, path, strength, recursive):
        path = _clean(path)
        if not path or not os.path.isdir(path):
            gr.Warning(f"Folder not found: {path or '(empty)'}")
            return current, version
        found = []
        for root, dirs, files in os.walk(path):
            found.extend(os.path.join(root, name) for name in sorted(files) if name.lower().endswith((".safetensors", ".sft"))
                         and not name.endswith(".partial"))
            if not recursive:
                break
        if not found:
            gr.Warning("No .safetensors files in that folder.")
            return current, version
        try:
            strength = float(strength)
        except (TypeError, ValueError):
            strength = 100.0
        current = [item for item in current if not (item["kind"] == LORA and not item["path"])]
        current.extend(new_item(LORA, file, strength) for file in found)
        gr.Info(f"Added {len(found)} LoRA files.")
        return current, int(version or 0) + 1

    folder_add.click(add_folder, inputs=[items_state, layout, folder, folder_strength, folder_recursive], outputs=[items_state, layout],
                     show_progress="hidden")

    def browse_output(current, items, kind):
        return _pick_save(current or _suggest_output(items, kind))

    output_browse.click(browse_output, inputs=[output_path, items_state, output_kind], outputs=[output_path], show_progress="hidden")
    model.change(_tips_html, inputs=[model], outputs=[tips], queue=False, show_progress="hidden")

    # ------------------------------------------------------------ run
    option_inputs = [model, output_kind, output_path, dtype, method, rank, device, normalize, overwrite, keep_missing, skip_unmatched]

    def options_of(family, kind, path, precision, lora_method, svd_rank, merge_device, norm, over, keep, skip):
        try:
            svd_rank = int(float(svd_rank))
        except (TypeError, ValueError):
            svd_rank = 64
        return {
            "model": family or "",
            "output_kind": kind or "model",
            "output_path": _clean(path),
            "dtype": precision or "auto",
            "lora_method": lora_method or "exact",
            "svd_rank": svd_rank,
            "device": merge_device or "auto",
            "normalize_bases": bool(norm),
            "overwrite": bool(over),
            "missing_keys": "first" if keep else "error",
            "skip_unmatched": bool(skip),
        }

    def start(check_only):
        def handler(items, *values):
            options = options_of(*values)
            if not options["output_path"]:
                options["output_path"] = _suggest_output(items, options["output_kind"])
            _state_save({"items": [{k: v for k, v in item.items() if k != "id"} for item in items], "options": options})
            shown_path = options["output_path"]
            for status_html, log_text, _ in run_merge(items, options, check_only):
                yield status_html, (log_text if log_text is not None else gr.skip()), shown_path

        return handler

    check.click(start(True), inputs=[items_state, *option_inputs], outputs=[status, log_box, output_path], show_progress="hidden",
                concurrency_limit=1, concurrency_id="model_merge")
    merge.click(start(False), inputs=[items_state, *option_inputs], outputs=[status, log_box, output_path], show_progress="hidden",
                concurrency_limit=1, concurrency_id="model_merge")
    stop.click(stop_merge, outputs=[status], queue=False, show_progress="hidden")

    # ------------------------------------------------------------ page load: the remembered list and settings
    def restore(version):
        data = _state_load()
        items = _restore_items(data.get("items")) or _default_items()
        opts = data.get("options") if isinstance(data.get("options"), dict) else {}
        family = opts.get("model", "")
        return (
            items,
            int(version or 0) + 1,
            family,
            opts.get("output_kind", "model"),
            opts.get("output_path", ""),
            opts.get("dtype", "auto"),
            opts.get("lora_method", "exact"),
            opts.get("svd_rank", 64),
            opts.get("device", "auto") if opts.get("device", "auto") in dict((v, k) for k, v in _devices()) else "auto",
            opts.get("normalize_bases", True),
            opts.get("overwrite", False),
            opts.get("missing_keys") == "first",
            opts.get("skip_unmatched", False),
            _tips_html(family),
        )

    root_block.load(
        restore,
        inputs=[layout],
        outputs=[items_state, layout, model, output_kind, output_path, dtype, method, rank, device, normalize, overwrite,
                 keep_missing, skip_unmatched, tips],
        queue=False,
        show_progress="hidden",
    )
