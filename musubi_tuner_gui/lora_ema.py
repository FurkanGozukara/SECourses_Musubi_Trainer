"""LoRA Post-Hoc EMA: one LoRA from several checkpoints of the same training run, as an exponential moving average.

The checkpoints near the end of a training differ from save to save; their average is often steadier than any single one
(the idea of musubi-tuner's / kohya-ss sd-scripts' ``lora_post_hoc_ema.py``). This module has no Gradio: it finds a run's
checkpoints in a folder, computes the weight of each checkpoint in the average, and merges tensor by tensor on the CPU.

Weights: with a fixed beta (optionally interpolated to beta2 over the files) the oldest file is the base and each newer
file enters with ``1 - beta``, as the scripts do. The power-function EMA of EDM2 (``sigma_rel``) runs ``beta_t =
(1 - 1/t) ** (gamma + 1)`` with the oldest selected checkpoint at t = 1, so every selected checkpoint counts (the scripts
start at t = 1 with the second file, which gives the oldest file a weight of 0).

Run as a worker: ``python -m musubi_tuner_gui.lora_ema <recipe.json>`` (JSON lines on stdout).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field

CHECKPOINT_RE = re.compile(
    r"^(?P<stem>.+?)(?:-(?P<epoch>\d{6})|-step(?P<step>\d{8}))?(?P<high>_high_noise)?(?P<comfy>\.comfy)?\.safetensors$",
    re.IGNORECASE,
)
HIGH_NOISE = "_high_noise"
COMFY = ".comfy"
SIBLINGS = (("", False), (HIGH_NOISE, False), ("", True), (HIGH_NOISE, True))
POWER = "power"
FIXED = "fixed"


@dataclass
class Checkpoint:
    path: str
    stem: str
    epoch: int | None = None
    step: int | None = None
    metadata_steps: int | None = None
    final: bool = False

    @property
    def order(self) -> tuple:
        if self.metadata_steps is not None:
            return (0, self.metadata_steps, 1 if self.final else 0)
        if self.step is not None:
            return (0, self.step, 0)
        if self.epoch is not None:
            return (1, self.epoch, 0)
        return (2, 0, 0)  # a final file without metadata: last

    @property
    def label(self) -> str:
        parts = []
        if self.epoch is not None:
            parts.append(f"epoch {self.epoch}")
        if self.step is not None:
            parts.append(f"step {self.step}")
        if self.metadata_steps is not None and self.step is None:
            parts.append(f"step {self.metadata_steps}")
        if self.final:
            parts.append("final")
        return ", ".join(parts) or "—"


@dataclass
class Run:
    stem: str
    checkpoints: list[Checkpoint] = field(default_factory=list)
    siblings: dict[tuple[str, bool], dict[str, str]] = field(default_factory=dict)  # (suffix, comfy) -> {main path: sibling path}

    @property
    def description(self) -> str:
        first, last = self.checkpoints[0], self.checkpoints[-1]
        extra = []
        if any(key[0] for key in self.siblings):
            extra.append("+ high-noise expert")
        if any(key[1] for key in self.siblings):
            extra.append("+ ComfyUI copies")
        tail = f" ({' '.join(extra)})" if extra else ""
        return f"{self.stem}: {len(self.checkpoints)} checkpoints, {first.label} … {last.label}{tail}"


def _metadata_steps(path: str) -> int | None:
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt") as handle:
            metadata = handle.metadata() or {}
        value = metadata.get("ss_steps")
        return int(value) if value not in (None, "") else None
    except Exception:
        return None


def find_runs(folder: str) -> list[Run]:
    """The training runs whose checkpoints are in ``folder`` (not recursive), each ordered oldest first.

    ``<name>-000010.safetensors`` (epoch), ``<name>-step00000500.safetensors`` (step) and ``<name>.safetensors`` (final)
    belong to run ``<name>``; ``..._high_noise`` (the Wan 2.2 high-noise expert) and ``....comfy.safetensors`` (the ComfyUI
    copy Qwen-Image 2.1 writes) are kept as siblings of their checkpoint. A final file that repeats the last numbered save
    (same step in its metadata) is left out. Our own ``*_ema*`` outputs are skipped."""
    if not folder or not os.path.isdir(folder):
        return []
    groups: dict[str, dict[tuple[str, bool], list[Checkpoint]]] = {}
    for name in sorted(os.listdir(folder)):
        match = CHECKPOINT_RE.match(name)
        path = os.path.join(folder, name)
        if not match or not os.path.isfile(path) or "_ema" in match["stem"].lower():
            continue
        checkpoint = Checkpoint(
            path=path,
            stem=match["stem"],
            epoch=int(match["epoch"]) if match["epoch"] else None,
            step=int(match["step"]) if match["step"] else None,
            final=not match["epoch"] and not match["step"],
        )
        key = (HIGH_NOISE if match["high"] else "", bool(match["comfy"]))
        groups.setdefault(match["stem"], {}).setdefault(key, []).append(checkpoint)
    runs = []
    for stem, by_kind in groups.items():
        main = by_kind.get(("", False), [])
        if len(main) < 2:
            continue
        for checkpoint in main:
            checkpoint.metadata_steps = _metadata_steps(checkpoint.path)
        main.sort(key=lambda c: c.order)
        numbered_steps = {c.metadata_steps for c in main if not c.final and c.metadata_steps is not None}
        main = [c for c in main if not (c.final and c.metadata_steps is not None and c.metadata_steps in numbered_steps)]
        if len(main) < 2:
            continue
        run = Run(stem=stem, checkpoints=main)
        for kind, items in by_kind.items():
            if kind == ("", False):
                continue
            by_position = {(c.epoch, c.step, c.final): c.path for c in items}
            mapping = {c.path: by_position.get((c.epoch, c.step, c.final)) for c in main}
            if all(mapping.values()):
                run.siblings[kind] = mapping
        runs.append(run)
    runs.sort(key=lambda r: r.stem.lower())
    return runs


def sigma_rel_to_gamma(sigma_rel: float) -> float:
    """EDM2 Algorithm 2 (https://arxiv.org/abs/2312.02696): the positive root of
    gamma^3 + 7 gamma^2 + (16 - 1/sigma_rel^2) gamma + (12 - 1/sigma_rel^2) = 0."""
    import numpy as np

    t = float(sigma_rel) ** -2
    roots = np.roots([1.0, 7.0, 16.0 - t, 12.0 - t])
    real = roots[np.isreal(roots) & (roots.real >= 0)].real
    if real.size == 0:
        raise ValueError(f"sigma_rel {sigma_rel} has no power-function EMA (use a value below about 0.28)")
    return float(real.max())


def ema_weights(count: int, mode: str = POWER, *, sigma_rel: float = 0.2, beta: float = 0.9, beta2: float | None = None) -> list[float]:
    """The weight of each of ``count`` checkpoints (oldest first) in the average; they sum to 1."""
    if count < 1:
        return []
    weights = [1.0]
    if mode == POWER:
        if not (0.0 < float(sigma_rel) < 0.3):
            raise ValueError("Sigma Rel must be between 0 and 0.3 (0.05-0.25 is the useful range)")
        gamma = sigma_rel_to_gamma(sigma_rel)
        for t in range(2, count + 1):
            b = (1.0 - 1.0 / t) ** (gamma + 1.0)
            weights = [w * b for w in weights] + [1.0 - b]
    elif mode == FIXED:
        end = beta if beta2 is None else beta2
        for i in range(count - 1):
            b = beta + (end - beta) * (i / (count - 2)) if count > 2 else beta
            if not (0.0 <= b < 1.0):
                raise ValueError("Beta must be at least 0 and below 1")
            weights = [w * b for w in weights] + [1.0 - b]
    else:
        raise ValueError(f"unknown EMA mode {mode!r}")
    total = sum(weights)
    return [w / total for w in weights]


def sibling_output(output: str, kind: tuple[str, bool]) -> str:
    """``X.safetensors`` -> ``X_high_noise.safetensors`` / ``X.comfy.safetensors`` / ``X_high_noise.comfy.safetensors``."""
    root, extension = os.path.splitext(output)
    suffix, comfy = kind
    return f"{root}{suffix}{COMFY if comfy else ''}{extension or '.safetensors'}"


def suggest_output(run: Run) -> str:
    folder = os.path.dirname(run.checkpoints[-1].path)
    candidate = os.path.join(folder, f"{run.stem}_ema.safetensors")
    counter = 2
    while os.path.exists(candidate):
        candidate = os.path.join(folder, f"{run.stem}_ema_{counter}.safetensors")
        counter += 1
    return candidate


def check_files(files: list[str]) -> None:
    """Every file has the same tensor names and shapes (checkpoints of one run)."""
    from safetensors import safe_open

    reference = None
    for path in files:
        with safe_open(path, framework="pt") as handle:
            shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in handle.keys()}
        if reference is None:
            reference, reference_path = shapes, path
            continue
        if shapes.keys() != reference.keys():
            missing = sorted(reference.keys() - shapes.keys())[:3]
            extra = sorted(shapes.keys() - reference.keys())[:3]
            raise ValueError(
                f"{os.path.basename(path)} has other tensors than {os.path.basename(reference_path)} "
                f"(missing {missing}, extra {extra}): only checkpoints of one training run can be averaged"
            )
        for key, shape in shapes.items():
            if reference[key] != shape:
                raise ValueError(f"{os.path.basename(path)}: {key} is {shape}, {os.path.basename(reference_path)} has {reference[key]}")


def merge(files: list[str], weights: list[float], output: str, info: dict | None = None) -> None:
    """Weighted average of ``files`` (same tensors) into ``output``, one tensor at a time in FP32, saved in each tensor's
    own dtype. ``.alpha`` and integer tensors must match across the files and are copied. The metadata is the newest
    file's, with new hashes and an ``ss_post_hoc_ema`` record."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if len(files) != len(weights) or len(files) < 2:
        raise ValueError("at least two checkpoints, one weight each")
    check_files(files)
    state = {}
    with contextlib.ExitStack() as stack:
        handles = [stack.enter_context(safe_open(path, framework="pt", device="cpu")) for path in files]
        metadata = dict(handles[-1].metadata() or {})
        for key in handles[0].keys():
            first = handles[0].get_tensor(key)
            if key.endswith(".alpha") or not first.is_floating_point():
                for handle, path in zip(handles[1:], files[1:]):
                    other = handle.get_tensor(key)
                    if not torch.allclose(first.float(), other.float()):
                        raise ValueError(f"{key} differs in {os.path.basename(path)}: only checkpoints of one training run can be averaged")
                state[key] = first
                continue
            total = first.float() * weights[0]
            for handle, weight in zip(handles[1:], weights[1:]):
                total += handle.get_tensor(key).float() * weight
            state[key] = total.to(first.dtype).contiguous()
    with contextlib.suppress(Exception):
        from musubi_tuner.utils.model_utils import precalculate_safetensors_hashes

        model_hash, legacy_hash = precalculate_safetensors_hashes(state, metadata)
        metadata["sshs_model_hash"] = model_hash
        metadata["sshs_legacy_hash"] = legacy_hash
    record = {"files": [os.path.basename(path) for path in files], "weights": [round(w, 6) for w in weights], **(info or {})}
    metadata["ss_post_hoc_ema"] = json.dumps(record)
    partial = output + ".partial"
    os.makedirs(os.path.dirname(os.path.abspath(output)) or ".", exist_ok=True)
    save_file(state, partial, metadata=metadata)
    os.replace(partial, output)


def plan_outputs(run: Run, selected: list[Checkpoint], output: str) -> list[tuple[list[str], str]]:
    """(files, output) for the main checkpoints and each sibling family (high-noise expert, ComfyUI copies)."""
    jobs = [([c.path for c in selected], output)]
    for kind, mapping in run.siblings.items():
        files = [mapping.get(c.path) for c in selected]
        if all(files):
            jobs.append((files, sibling_output(output, kind)))
    return jobs


def format_weight(weight: float) -> str:
    return f"{weight * 100:.1f}%" if weight >= 0.0005 else "0%" if weight == 0 else "<0.1%"


def is_finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def run_recipe(recipe: dict, emit=print) -> list[str]:
    weights = recipe["weights"]
    written = []
    for files, output in recipe["jobs"]:
        emit(json.dumps({"event": "start", "output": output, "files": len(files)}))
        merge(files, weights, output, info=recipe.get("info"))
        written.append(output)
        emit(json.dumps({"event": "done", "output": output}))
    return written


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m musubi_tuner_gui.lora_ema <recipe.json>", file=sys.stderr)
        return 2
    with open(argv[0], "r", encoding="utf-8") as handle:
        recipe = json.load(handle)
    try:
        run_recipe(recipe, emit=lambda line: print(line, flush=True))
    except Exception as exc:  # reported to the GUI as one JSON line
        print(json.dumps({"event": "error", "message": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

