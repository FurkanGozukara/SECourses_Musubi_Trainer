"""Plan and run a merge: any number of base models and LoRA-family files, each with a percentage.

Full-model output: for every tensor, the base models are mixed (``sum(w_i * B_i)``; the percentages are normalized to
100 % unless "raw" weights are asked for, which also allows add-difference recipes such as A + B - C) and every LoRA
that patches the tensor is applied on top, in list order, at its strength (ComfyUI semantics, see ``adapters``).
Tensors no LoRA touches and that come from one base at 100 % are copied byte for byte.

LoRA output: the LoRAs are combined into one file. ``exact`` stacks the ranks (a plain LoRA, or a DoRA when DoRA files
take part: then the base model they were trained on is needed as a reference and the result, applied to that base at
100 %, equals the LoRAs applied one after another). ``svd`` re-decomposes each layer's combined update to a chosen rank.

``plan()`` reads only headers and checks everything it can before any tensor is read; ``run()`` streams the result.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import torch

from . import quant
from .adapters import (
    AdapterFile,
    AdapterModule,
    apply_bias,
    apply_module,
    dora_full_strength,
    is_text_encoder_module,
    lora_factors,
    module_delta,
    noise_expert,
    _column_norm,
    _row_norm,
    DORA_EPS,
)
from .arch import rules_for, describe_architecture
from .keymap import Piece, Target, TargetIndex
from .safetensors_io import Checkpoint, CheckpointError, ST_FROM_DTYPE, StreamingWriter

BASE = "base"
LORA = "lora"
OUT_MODEL = "model"
OUT_LORA = "lora"
DISK_MARGIN = 512 * 1024 * 1024


class MergeError(ValueError):
    """The merge cannot run as asked; the message says why and what to change."""


class MergeStopped(RuntimeError):
    pass


@dataclass
class MergeItem:
    kind: str  # "base" or "lora"
    path: str
    weight: float = 100.0  # percent: a base model's share of the mix, a LoRA's strength
    enabled: bool = True


@dataclass
class MergeOptions:
    output_path: str
    output_kind: str = "auto"  # "model", "lora" or "auto" (a model when any base model takes part)
    dtype: str = "auto"  # auto (as stored) / bf16 / fp16 / fp32 / fp8_e4m3fn
    normalize_bases: bool = True  # base percentages scaled to sum to 100 %
    lora_method: str = "exact"  # LoRA output: exact (stack ranks) or svd (re-decompose to svd_rank)
    svd_rank: int = 64
    device: str = "auto"  # auto / cpu / cuda / cuda:N
    overwrite: bool = False
    model: str = ""  # registry key of the model family (architecture rules, messages); "" = detect
    missing_keys: str = "error"  # base models with other tensor lists: "error" or "first" (keep the first's)
    skip_unmatched: bool = False  # LoRA layers the base model does not have: refuse (default) or leave out
    check_finite: bool = True


@dataclass
class Patch:
    lora_index: int  # position among the LoRA items (application order)
    module: AdapterModule
    target: Target
    strength: float


@dataclass
class Unit:
    """Tensors processed together: one tensor, or the tensors a LoRA layer spans (fused / split layers)."""

    keys: list  # logical keys, in output order
    patches: list = field(default_factory=list)  # Patch, in application order
    passthrough: dict = field(default_factory=dict)  # key -> True: copied byte for byte from the first base model


@dataclass
class Plan:
    items: list
    options: MergeOptions
    output_kind: str
    bases: list = field(default_factory=list)  # (Checkpoint, layouts, weight)
    loras: list = field(default_factory=list)  # (AdapterFile, strength)
    units: list = field(default_factory=list)
    entries: list = field(default_factory=list)  # (physical key, st dtype, shape)
    lora_groups: list = field(default_factory=list)  # LoRA output: list of dicts
    metadata: dict = field(default_factory=dict)
    summary: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    output_bytes: int = 0
    read_bytes: int = 0
    architecture: str = ""

    def report(self) -> str:
        lines = list(self.summary)
        if self.warnings:
            lines.append("")
            lines.extend(f"⚠️ {warning}" for warning in self.warnings)
        return "\n".join(lines)

    def close(self) -> None:
        for checkpoint, _, _ in self.bases:
            checkpoint.close()
        for adapter, _ in self.loras:
            adapter.close()


def _gb(nbytes: float) -> str:
    return f"{nbytes / 1024 ** 3:.2f} GB"


def _pct(value: float) -> str:
    return f"{value:g} %"


def _same_path(a: str, b: str) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------ planning
def plan(items: list, options: MergeOptions) -> Plan:
    """Check the merge and work out every output tensor from file headers (no tensor data is read)."""
    active = [item for item in items if item.enabled and str(item.path or "").strip()]
    if not active:
        raise MergeError("Add at least one base model or LoRA.")
    for item in active:
        if item.kind not in (BASE, LORA):
            raise MergeError(f"Unknown item type {item.kind!r}.")
        try:
            item.weight = float(item.weight)
        except (TypeError, ValueError):
            raise MergeError(f"{os.path.basename(item.path)}: the percentage {item.weight!r} is not a number.") from None
        if not math.isfinite(item.weight):
            raise MergeError(f"{os.path.basename(item.path)}: the percentage must be a finite number.")
    skipped_zero = [item for item in active if item.weight == 0]
    active = [item for item in active if item.weight != 0]
    base_items = [item for item in active if item.kind == BASE]
    lora_items = [item for item in active if item.kind == LORA]

    output_kind = options.output_kind
    if output_kind == "auto":
        output_kind = OUT_MODEL if base_items else OUT_LORA
    if output_kind not in (OUT_MODEL, OUT_LORA):
        raise MergeError(f"Unknown output type {options.output_kind!r}.")
    if output_kind == OUT_MODEL and not base_items:
        raise MergeError("A merged model needs at least one base model (with a percentage other than 0).")
    if output_kind == OUT_LORA and not lora_items:
        raise MergeError("A merged LoRA needs at least one LoRA (with a strength other than 0).")
    if output_kind == OUT_MODEL and len(base_items) == 1 and not lora_items:
        if not (len(active) == 1 and options.dtype != "auto"):
            raise MergeError("One base model and no LoRA: there is nothing to merge (add a LoRA or another base model).")

    output_path = str(options.output_path or "").strip()
    if not output_path:
        raise MergeError("Choose an output file.")
    if not output_path.lower().endswith(".safetensors"):
        output_path += ".safetensors"
    options.output_path = output_path
    for item in active:
        if _same_path(item.path, output_path):
            raise MergeError(f"The output file is one of the inputs ({os.path.basename(output_path)}): choose another name.")
    if os.path.isdir(output_path):
        raise MergeError(f"The output path is a folder: {output_path}")
    if os.path.exists(output_path) and not options.overwrite:
        raise MergeError(f"{os.path.basename(output_path)} already exists: turn on Overwrite or choose another name.")

    result = Plan(items=list(items), options=options, output_kind=output_kind)
    try:
        for item in base_items:
            try:
                checkpoint = Checkpoint(item.path)
            except CheckpointError as error:
                raise MergeError(f"Base model {os.path.basename(item.path)}: {error}") from None
            try:
                layout_map, _markers = quant.layouts(checkpoint)
            except CheckpointError as error:
                raise MergeError(str(error)) from None
            result.bases.append((checkpoint, layout_map, item.weight))
        for item in lora_items:
            try:
                adapter = AdapterFile(item.path)
            except CheckpointError as error:
                raise MergeError(f"LoRA {os.path.basename(item.path)}: {error}") from None
            result.loras.append((adapter, item.weight / 100.0))
            if adapter.unknown_keys:
                raise MergeError(
                    f"{adapter.name} holds {len(adapter.unknown_keys)} tensors that are not LoRA layers "
                    f"(e.g. {', '.join(adapter.unknown_keys[:3])}): it is not a plain adapter (a control adapter or a model "
                    "part with new weights), so it cannot be merged safely."
                )
        if skipped_zero:
            result.warnings.append("Left out at 0 %: " + ", ".join(os.path.basename(item.path) for item in skipped_zero))
        _check_base_weights(result)
        _check_bases(result)
        if output_kind == OUT_MODEL:
            _plan_model(result)
        else:
            _plan_lora(result)
        _check_disk(result)
    except Exception:
        result.close()
        raise
    return result


def _check_base_weights(result: Plan) -> None:
    if not result.bases:
        return
    total = sum(weight for _, _, weight in result.bases)
    if result.options.normalize_bases:
        if abs(total) < 1e-9:
            raise MergeError("The base model percentages add up to 0 %: they cannot be normalized to 100 %.")
        result.bases = [(c, l, weight / total) for c, l, weight in result.bases]
    else:
        result.bases = [(c, l, weight / 100.0) for c, l, weight in result.bases]
        if abs(total - 100.0) > 1e-6 and result.output_kind == OUT_MODEL:
            result.warnings.append(
                f"The base model percentages add up to {_pct(round(total, 6))}, not 100 %: the weights are used as given "
                "(add-difference style). Turn on Normalize for a plain mix."
            )


def _check_bases(result: Plan) -> None:
    if not result.bases:
        return
    first, first_layouts, _ = result.bases[0]
    first_keys = set(first_layouts)
    for checkpoint, layout_map, _ in result.bases[1:]:
        keys = set(layout_map)
        missing = sorted(first_keys - keys)
        extra = sorted(keys - first_keys)
        common = len(first_keys & keys)
        if common < 0.5 * max(len(first_keys), len(keys)):
            raise MergeError(
                f"{checkpoint.name} and {first.name} are different models: only {common} of their {len(first_keys)} / {len(keys)} "
                "tensors have the same name. Only models of the same architecture can be merged."
            )
        if missing or extra:
            text = (
                f"{checkpoint.name} and {first.name} hold different tensors ({len(missing)} only in {first.name}, "
                f"{len(extra)} only in {checkpoint.name}; e.g. {', '.join((missing + extra)[:4])})."
            )
            if result.options.missing_keys != "first":
                raise MergeError(
                    text + " They are probably different models or variants. To merge anyway, turn on "
                    "'Keep tensors only the first base model has'."
                )
            result.warnings.append(text + " Tensors not in every base model are mixed from the base models that have them.")
        for key in first_keys & keys:
            a = quant.logical_info(first, first_layouts[key])
            b = quant.logical_info(checkpoint, layout_map[key])
            if a.shape != b.shape:
                raise MergeError(
                    f"{checkpoint.name} does not fit {first.name}: tensor {key} is {list(b.shape)} there and {list(a.shape)} here. "
                    "Only models of the same architecture and size can be merged."
                )
            if a.is_float != b.is_float:
                raise MergeError(f"Tensor {key} is a number type in one base model and not in the other.")
    for checkpoint, _, _ in result.bases:
        result.read_bytes += checkpoint.nbytes


def _index_for(result: Plan) -> TargetIndex:
    first, first_layouts, _ = result.bases[0]
    infos = {key: quant.logical_info(first, layout) for key, layout in first_layouts.items()}
    return TargetIndex(infos, rules_for(result.options.model, infos))


def _resolve_patches(result: Plan, index: TargetIndex, require_all: bool) -> list:
    """Every LoRA layer as a Patch on the base model, with shape checks; unmatched layers refused or reported."""
    patches = []
    for lora_index, (adapter, strength) in enumerate(result.loras):
        unmatched, text_encoder = [], []
        matched = 0
        for module in adapter.modules.values():
            target = index.resolve(module.name)
            if target is None:
                (text_encoder if is_text_encoder_module(module.name) else unmatched).append(module.source_name)
                continue
            _check_module_shape(adapter, module, index.virtual_shape(target))
            patches.append(Patch(lora_index, module, target, strength))
            matched += 1
        total = len(adapter.modules)
        result.summary.append(f"🎯 {adapter.name}: {matched} of {total} layers matched, strength {_pct(round(strength * 100, 6))}"
                              + (f", {_kind_label(adapter)}" if _kind_label(adapter) else ""))
        if text_encoder:
            result.warnings.append(
                f"{adapter.name}: {len(text_encoder)} text-encoder layers left out (this checkpoint holds no text encoder; "
                f"e.g. {text_encoder[0]})."
            )
        if unmatched:
            names = ", ".join(unmatched[:6]) + (" …" if len(unmatched) > 6 else "")
            if require_all and not result.options.skip_unmatched:
                if not matched:
                    raise MergeError(
                        f"{adapter.name} does not fit {result.bases[0][0].name}: none of its {total} layers exist in this model "
                        f"(e.g. {names}). Pick the base model this LoRA was trained for."
                    )
                raise MergeError(
                    f"{adapter.name}: {len(unmatched)} of {total} layers have no tensor in {result.bases[0][0].name} ({names}). "
                    "The LoRA is probably for another model or variant. To merge the matching layers only, turn on "
                    "'Skip LoRA layers the base model lacks'."
                )
            result.warnings.append(f"{adapter.name}: {len(unmatched)} layers the base model lacks were left out ({names}).")
    return patches


def _kind_label(adapter: AdapterFile) -> str:
    kinds = adapter.kinds()
    axes = adapter.dora_axes()
    labels = []
    if "lora" in kinds:
        labels.append("DoRA" if axes == {"input"} else "DoRA (output axis)" if axes == {"output"} else "LoRA + DoRA" if axes else "LoRA")
    for kind, label in (("loha", "LoHa"), ("lokr", "LoKr"), ("oft", "OFT"), ("diff", "full-weight patches")):
        if kind in kinds:
            labels.append(label)
    return ", ".join(labels)


def _check_module_shape(adapter: AdapterFile, module: AdapterModule, shape: tuple) -> None:
    infos = adapter.checkpoint.infos
    if module.kind == "lora":
        up = infos[module.keys["up"]].shape
        down = infos[module.keys["down"]].shape
        in_numel = math.prod(shape[1:]) if len(shape) > 1 else 1
        down_in = math.prod(down[1:]) if len(down) > 1 else 1
        if "mid" in module.keys:
            down_in = math.prod(down[1:2]) * math.prod(infos[module.keys["mid"]].shape[2:])
        if up[0] != shape[0] or down_in != in_numel:
            raise MergeError(
                f"{adapter.name}: layer {module.source_name} is for a {up[0]} x {down_in} weight, the base model's is "
                f"{shape[0]} x {in_numel}. The LoRA was trained on another model (or size) than this base model."
            )
    elif module.kind == "diff" and "diff" in module.keys:
        if math.prod(infos[module.keys["diff"]].shape) != math.prod(shape):
            raise MergeError(f"{adapter.name}: layer {module.source_name}'s patch does not fit the base model.")


def _units(keys_in_order: list, patches: list) -> list:
    """Group tensors that LoRA layers tie together (a layer spanning several tensors) into processing units."""
    parent = {key: key for key in keys_in_order}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    by_key: dict = {}
    for patch in patches:
        keys = list(patch.target.keys)
        for key in keys:
            by_key.setdefault(key, []).append(patch)
        for other in keys[1:]:
            a, b = find(keys[0]), find(other)
            if a != b:
                parent[b] = a
    groups: dict = {}
    for key in keys_in_order:
        groups.setdefault(find(key), []).append(key)
    units = []
    emitted = set()
    for key in keys_in_order:
        root = find(key)
        if root in emitted:
            continue
        emitted.add(root)
        unit_keys = groups[root]
        seen = set()
        unit_patches = []
        for unit_key in unit_keys:
            for patch in by_key.get(unit_key, []):
                if id(patch) not in seen:
                    seen.add(id(patch))
                    unit_patches.append(patch)
        unit_patches.sort(key=lambda p: p.lora_index)
        units.append(Unit(unit_keys, unit_patches))
    return units


def _output_dtype(options: MergeOptions) -> Optional[torch.dtype]:
    if options.dtype in ("", "auto", None):
        return None
    if options.dtype not in quant.OUTPUT_DTYPES:
        raise MergeError(f"Unknown output precision {options.dtype!r}.")
    return quant.OUTPUT_DTYPES[options.dtype]


def _plan_model(result: Plan) -> None:
    options = result.options
    first, first_layouts, _ = result.bases[0]
    result.architecture = describe_architecture(options.model, first)
    index = _index_for(result)
    patches = _resolve_patches(result, index, require_all=True)
    keys = list(first_layouts)
    if options.missing_keys == "first":
        pass  # keys of the first base model define the output
    result.units = _units(keys, patches)
    dtype = _output_dtype(options)
    single = len(result.bases) == 1 and abs(result.bases[0][2] - 1.0) < 1e-12
    entries = []
    quantized_kinds = set()
    for unit in result.units:
        unit.passthrough = {}
        touched = {piece.key for patch in unit.patches for piece in patch.target.pieces + patch.target.bias}
        for key in unit.keys:
            layout = first_layouts[key]
            info = first.infos[layout.weight_key]
            if layout.kind != "plain":
                quantized_kinds.add(layout.kind)
            keep_format = dtype is None or not info.is_float and layout.kind == "plain"
            if single and key not in touched and keep_format:
                unit.passthrough[key] = True
                entries.extend(quant.encoded_entries(first, layout))
            elif not quant.logical_info(first, layout).is_float:
                unit.passthrough[key] = True  # integer buffers: always from the first base model
                entries.extend(quant.encoded_entries(first, layout))
            elif dtype is None:
                unit.passthrough[key] = False
                entries.extend(quant.encoded_entries(first, layout))
            else:
                unit.passthrough[key] = False
                entries.append((key, ST_FROM_DTYPE[dtype], info.shape))
    result.entries = entries
    metadata = dict(first.metadata)
    metadata["secourses_merge"] = _recipe_json(result)
    for drop in ("modelspec.hash_sha256", "sshs_model_hash", "sshs_legacy_hash"):
        metadata.pop(drop, None)
    result.metadata = metadata
    result.output_bytes = sum(math.prod(shape) * _itemsize(dtype_name) for _, dtype_name, shape in entries)
    patched = sum(1 for unit in result.units if unit.patches)
    mixed = "mixed" if len(result.bases) > 1 else ("converted" if dtype is not None and not result.loras else "copied")
    result.summary.insert(0, f"🧬 Output: full model → {os.path.basename(options.output_path)}")
    if result.architecture:
        result.summary.insert(1, f"🏷️ Architecture: {result.architecture}")
    for checkpoint, _, weight in result.bases:
        result.summary.append(f"🧱 {checkpoint.name}: {_pct(round(weight * 100, 4))} of the mix ({_gb(checkpoint.nbytes)})")
    result.summary.append(
        f"📦 {len(keys)} tensors ({mixed}), {patched} patched by LoRA layers; output {_gb(result.output_bytes)}"
        + (f" in {options.dtype.upper()}" if dtype is not None else " in the base model's own precision")
    )
    if quantized_kinds and dtype is None:
        result.warnings.append(
            "The base model is quantized (" + ", ".join(sorted(quantized_kinds)) + "): merged tensors are quantized again in "
            "the same format. Choose BF16 as the output precision to keep the merged weights unrounded."
        )
    _warn_wan_experts(result)


def _warn_wan_experts(result: Plan) -> None:
    base_expert = {noise_expert(checkpoint.name) for checkpoint, _, _ in result.bases} - {None}
    if len(base_expert) > 1:
        result.warnings.append("High-noise and low-noise Wan 2.2 models are mixed: they are different experts.")
    if len(base_expert) == 1:
        expert = next(iter(base_expert))
        for adapter, _ in result.loras:
            lora_expert = noise_expert(adapter.name) or "low"
            if lora_expert != expert:
                result.warnings.append(
                    f"{adapter.name} looks like the {lora_expert}-noise LoRA, the base model like the {expert}-noise model. "
                    "Wan 2.2 trains <name>.safetensors for the low-noise and <name>_high_noise.safetensors for the high-noise model."
                )


def _itemsize(dtype_name: str) -> int:
    from .safetensors_io import ITEM_SIZE

    return ITEM_SIZE[dtype_name]


def _recipe_json(result: Plan) -> str:
    recipe = {
        "tool": "SECourses Musubi Trainer model merger",
        "output": result.output_kind,
        "normalize_bases": result.options.normalize_bases,
        "items": [
            {"type": item.kind, "file": os.path.basename(str(item.path)), "percent": item.weight}
            for item in result.items
            if item.enabled and str(item.path or "").strip() and float(item.weight or 0) != 0
        ],
    }
    if result.output_kind == OUT_LORA:
        recipe["method"] = result.options.lora_method
        if result.options.lora_method == "svd":
            recipe["rank"] = int(result.options.svd_rank)
    return json.dumps(recipe, ensure_ascii=False)


def _check_disk(result: Plan) -> None:
    folder = os.path.dirname(os.path.abspath(result.options.output_path)) or "."
    probe = folder
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return
    if os.path.exists(result.options.output_path):
        free += os.path.getsize(result.options.output_path) if result.options.overwrite else 0
    need = result.output_bytes + DISK_MARGIN
    if free < need:
        raise MergeError(
            f"Not enough free disk space for the output: {_gb(result.output_bytes)} needed, {_gb(free)} free on {probe}."
        )
    result.summary.append(f"💾 Free disk space: {_gb(free)}")


# ------------------------------------------------------------------------------------------------ LoRA output plan
def _plan_lora(result: Plan) -> None:
    options = result.options
    method = options.lora_method
    if method not in ("exact", "svd"):
        raise MergeError(f"Unknown LoRA merge method {method!r}.")
    rank = int(options.svd_rank or 0)
    if method == "svd" and rank < 1:
        raise MergeError("The SVD rank must be at least 1.")
    index = _index_for(result) if result.bases else None
    if result.bases:
        result.architecture = describe_architecture(options.model, result.bases[0][0])
    groups: dict = {}
    order = []
    for lora_index, (adapter, strength) in enumerate(result.loras):
        matched = unmatched = 0
        for module in adapter.modules.values():
            target = index.resolve(module.name) if index is not None else None
            if index is not None and target is None and not is_text_encoder_module(module.name):
                unmatched += 1
            # a target is its tensors AND rows: q / k / v of one fused tensor are three layers
            group_key = ("target", target) if target is not None else ("name", module.name)
            group = groups.get(group_key)
            if group is None:
                group = groups[group_key] = {"name": module.name, "target": target, "contributions": []}
                order.append(group_key)
            if target is not None:
                _check_module_shape(adapter, module, index.virtual_shape(target))
                matched += 1
            group["contributions"].append((lora_index, adapter, module, strength))
        label = _kind_label(adapter)
        result.summary.append(
            f"🎯 {adapter.name}: {len(adapter.modules)} layers, strength {_pct(round(strength * 100, 6))}" + (f", {label}" if label else "")
        )
        if index is not None and unmatched:
            result.warnings.append(f"{adapter.name}: {unmatched} layers are not in the reference base model.")
    result.lora_groups = []
    entries = []
    out_dtype = _output_dtype(options)
    if out_dtype is not None and out_dtype.itemsize == 1:
        raise MergeError("FP8 is not a LoRA precision: choose Auto, BF16, FP16 or FP32.")
    dora_without_base = []
    for group_key in order:
        group = groups[group_key]
        contributions = group["contributions"]
        mode = _group_mode(contributions, method)
        needs_weight = mode in ("dora", "svd_weight")
        if needs_weight and group["target"] is None:
            dora_without_base.append(contributions[0][2].source_name)
            continue
        shapes = _group_entries(group, mode, rank, index, out_dtype)
        group["mode"] = mode
        group["entries"] = shapes
        result.lora_groups.append(group)
        entries.extend(shapes)
    if dora_without_base:
        names = ", ".join(dora_without_base[:4])
        if not result.bases:
            raise MergeError(
                "DoRA (or LoHa / LoKr / OFT) layers cannot be combined without the base model they were trained on "
                f"(e.g. {names}). Add that base model to the list: in LoRA output mode it is only the reference, "
                "it is not merged into the result."
            )
        raise MergeError(f"These DoRA layers are not in the reference base model: {names}.")
    result.entries = entries
    first_adapter = result.loras[0][0]
    metadata = {k: v for k, v in first_adapter.metadata.items() if not k.startswith("sshs_") and k != "modelspec.hash_sha256"}
    modes = {group["mode"] for group in result.lora_groups}
    ranks = {_group_rank(group) for group in result.lora_groups if _group_rank(group)}
    if len(ranks) == 1:
        metadata["ss_network_dim"] = str(next(iter(ranks)))
        metadata["ss_network_alpha"] = str(next(iter(ranks)))
    else:
        metadata.pop("ss_network_dim", None)
        metadata.pop("ss_network_alpha", None)
    args = first_adapter.network_args()
    if "dora" in modes:
        args["use_dora"] = "True"
    else:
        args.pop("use_dora", None)
        args.pop("dora_axis", None)
    if args or "ss_network_args" in metadata:
        metadata["ss_network_args"] = json.dumps(args)
    metadata["secourses_merge"] = _recipe_json(result)
    result.metadata = metadata
    result.output_bytes = sum(math.prod(shape) * _itemsize(dtype_name) for _, dtype_name, shape in entries)
    counts = {mode: sum(1 for g in result.lora_groups if g["mode"] == mode) for mode in modes}
    labels = {"concat": "ranks stacked", "dora": "DoRA composed exactly", "sum_diff": "patches summed",
              "svd": "SVD", "svd_weight": "SVD of the patched weight"}
    result.summary.insert(0, f"🧬 Output: LoRA → {os.path.basename(options.output_path)}")
    if result.architecture:
        result.summary.insert(1, f"🏷️ Architecture: {result.architecture}")
    if result.bases:
        result.summary.append("🧱 Reference base model: " + " + ".join(c.name for c, _, _ in result.bases) + " (not merged)")
    result.summary.append(
        f"📦 {len(result.lora_groups)} layers: " + ", ".join(f"{counts[m]} {labels[m]}" for m in sorted(counts))
        + f"; output {_gb(result.output_bytes)}" + (f", rank {rank}" if method == "svd" else "")
    )
    if method == "svd" and "svd_weight" in modes:
        result.warnings.append(
            "SVD turns DoRA magnitudes into a plain low-rank update: they rescale every column of the weight, which a low rank "
            "cannot hold, so DoRA layers can lose much of their effect (tens of percent at small ranks). The Exact method keeps "
            "them exactly as one DoRA; the log shows the largest error after the merge."
        )
    if method == "exact" and len(ranks) > 0:
        result.summary.append(f"🔢 Rank per layer: {min(ranks)}" + (f" to {max(ranks)}" if len(ranks) > 1 else ""))


def _group_mode(contributions: list, method: str) -> str:
    kinds = {module.kind for _, _, module, _ in contributions}
    axes = {module.dora for _, _, module, _ in contributions} - {None}
    weight_dependent = bool(axes) or "oft" in kinds
    if method == "svd":
        return "svd_weight" if weight_dependent else "svd"
    if kinds == {"diff"}:
        return "sum_diff"
    if kinds == {"lora"} and not axes:
        return "concat"
    if kinds == {"lora"} and len(axes) == 1:
        return "dora"
    raise MergeError(
        "Exact merging stacks LoRA ranks; layer "
        f"{contributions[0][2].source_name} combines " + ", ".join(sorted(kinds | {f"DoRA-{a}" for a in axes}))
        + ". Choose the SVD method for LoHa / LoKr / OFT files or DoRA files of different axes."
    )


def _lora_rank(adapter: AdapterFile, module: AdapterModule) -> int:
    return int(adapter.checkpoint.infos[module.keys["down"]].shape[0])


def _group_rank(group: dict) -> int:
    for key, _, shape in group["entries"]:
        if key.endswith(".lora_down.weight"):
            return int(shape[0])
    return 0


def _group_entries(group: dict, mode: str, rank: int, index: Optional[TargetIndex], out_dtype) -> list:
    contributions = group["contributions"]
    name = group["name"]
    _, adapter, module, _ = contributions[0]
    infos = adapter.checkpoint.infos

    def dtype_of(key: str) -> str:
        if out_dtype is not None:
            return ST_FROM_DTYPE[out_dtype]
        stored = infos[key].dtype
        return stored if stored in ("BF16", "F16", "F32") else "F32"

    if mode == "sum_diff":
        entries = []
        for role in ("diff", "diff_b"):
            if role in module.keys:
                entries.append((f"{name}.{role}", dtype_of(module.keys[role]), infos[module.keys[role]].shape))
        return entries
    # the layer's weight shape: from the target, else from the first contribution's factors
    if group["target"] is not None:
        weight_shape = index.virtual_shape(group["target"])
    else:
        weight_shape = _weight_shape_from_lora(adapter, module)
    out_features = weight_shape[0]
    down_tail = _down_tail(contributions, weight_shape)
    in_flat = math.prod(down_tail)
    if mode in ("concat", "dora"):
        total = sum(_lora_rank(a, m) for _, a, m, _ in contributions)
        group_rank = total
    else:
        bound = min(out_features, in_flat)
        if mode == "svd" and {m.kind for _, _, m, _ in contributions} == {"lora"}:
            bound = min(bound, sum(_lora_rank(a, m) for _, a, m, _ in contributions))
        group_rank = max(1, min(rank, bound))
    dtype_name = dtype_of(module.keys.get("down") or next(iter(k for r, k in module.keys.items() if r != "oft_meta")))
    up_shape = (out_features, group_rank, *([1] * (len(down_tail) - 1))) if len(down_tail) > 1 else (out_features, group_rank)
    # alpha and DoRA magnitudes stay FP32 whatever the factors' precision (as the trainer saves them): a BF16
    # magnitude rounds every column of the patched weight by up to 0.4 %
    entries = [
        (f"{name}.alpha", "F32", ()),
        (f"{name}.lora_down.weight", dtype_name, (group_rank, *down_tail)),
        (f"{name}.lora_up.weight", dtype_name, up_shape),
    ]
    if mode == "dora":
        axis = next(iter({m.dora for _, _, m, _ in contributions} - {None}))
        if axis == "input":
            for _, adapter_i, module_i, _ in contributions:
                if module_i.dora == "input":
                    count = math.prod(adapter_i.checkpoint.infos[module_i.keys["dora_scale"]].shape)
                    if count != weight_shape[1]:
                        raise MergeError(
                            f"{adapter_i.name}: layer {module_i.source_name} holds an output-axis dora_scale; exact merging "
                            "composes input-axis DoRA only. Choose the SVD method."
                        )
            entries.append((f"{name}.dora_scale", "F32", (1, weight_shape[1], *([1] * (len(weight_shape) - 2)))))
        else:
            entries.append((f"{name}.lora_magnitude_vector.weight", "F32", (out_features,)))
    return sorted(entries)


def _weight_shape_from_lora(adapter: AdapterFile, module: AdapterModule) -> tuple:
    infos = adapter.checkpoint.infos
    if module.kind != "lora":
        raise MergeError(f"{adapter.name}: layer {module.source_name} needs the base model as a reference.")
    up = infos[module.keys["up"]].shape
    down = infos[module.keys["down"]].shape
    return (up[0], *down[1:])


def _down_tail(contributions: list, weight_shape: tuple) -> tuple:
    """The trailing shape of the combined down weight: the layer's input (and kernel) dims."""
    for _, adapter, module, _ in contributions:
        if module.kind == "lora" and "mid" not in module.keys:
            return tuple(adapter.checkpoint.infos[module.keys["down"]].shape[1:])
    return tuple(weight_shape[1:])


# ------------------------------------------------------------------------------------------------ running
@dataclass
class Progress:
    done_bytes: int = 0
    total_bytes: int = 0
    done_units: int = 0
    total_units: int = 0
    stage: str = ""
    started: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["elapsed"] = time.time() - self.started
        return data


def pick_device(choice: str) -> torch.device:
    text = (choice or "auto").strip().lower()
    if text == "cpu":
        return torch.device("cpu")
    if text.startswith("cuda") or text == "auto" or text == "gpu":
        if torch.cuda.is_available():
            if text.startswith("cuda:"):
                index = int(text.split(":", 1)[1])
                if index >= torch.cuda.device_count():
                    raise MergeError(f"There is no {text} (this PC has {torch.cuda.device_count()} CUDA GPU(s)).")
                return torch.device("cuda", index)
            return torch.device("cuda", torch.cuda.current_device())
        if text.startswith("cuda"):
            raise MergeError("No CUDA GPU is available: choose CPU (or Auto).")
    return torch.device("cpu")


def run(result: Plan, progress: Callable[[Progress], None] = None, stop: Optional[threading.Event] = None) -> dict:
    """Write the merge ``result`` describes. Returns a summary dict (output path, seconds, warnings)."""
    options = result.options
    device = pick_device(options.device)
    state = Progress(total_bytes=result.output_bytes, total_units=len(result.units) or len(result.lora_groups))
    started = time.time()
    notes = []

    def report(stage: str = ""):
        state.stage = stage
        if progress is not None:
            progress(state)

    def check_stop():
        if stop is not None and stop.is_set():
            raise MergeStopped("stopped")

    with torch.inference_mode(), StreamingWriter(options.output_path, result.entries, result.metadata) as writer:
        report("starting")
        if result.output_kind == OUT_MODEL:
            _run_model(result, writer, device, state, report, check_stop, notes)
        else:
            _run_lora(result, writer, device, state, report, check_stop, notes)
        writer.finish()
    result.close()
    report("done")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "output": options.output_path,
        "seconds": time.time() - started,
        "bytes": result.output_bytes,
        "device": str(device),
        "notes": notes,
    }


def _mix(result: Plan, key: str, device, fetched: Optional[dict] = None) -> torch.Tensor:
    """sum(w_i * base_i[key]) in float32 on ``device`` (bases without the tensor are left out, weights renormalized).
    ``fetched`` maps (base index, stored key) to tensors the reader thread already read."""
    parts = [(index, c, layouts[key], w) for index, (c, layouts, w) in enumerate(result.bases) if key in layouts]
    if len(parts) < len(result.bases) and result.options.normalize_bases:
        total = sum(w for _, _, _, w in parts)
        parts = [(i, c, l, w / total) for i, c, l, w in parts] if abs(total) > 1e-12 else parts
    value = None
    for index, checkpoint, layout, weight in parts:
        fetch = None
        if fetched is not None:
            fetch = lambda stored, i=index: fetched[(i, stored)]  # noqa: E731
        tensor = quant.decode(checkpoint, layout, device, fetch)
        if value is None:
            value = tensor.mul_(weight) if weight != 1.0 else tensor
        else:
            value.add_(tensor.to(value.device), alpha=weight)
    return value


def _encode_value(result: Plan, key: str, value: torch.Tensor) -> list:
    """[(stored key, CPU tensor)] of a merged logical tensor in the output precision."""
    first, first_layouts, _ = result.bases[0]
    layout = first_layouts[key]
    dtype = _output_dtype(result.options)
    if result.options.check_finite and value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise MergeError(f"Tensor {key} became NaN / Inf in the merge (a LoRA strength or a base weight is too large?).")
    if dtype is None:
        return quant.encode(first, layout, value)
    return [(key, quant.cast(value, dtype))]


class _Writer:
    """Writes in a background thread so reading, merging and writing overlap; at most ``limit`` bytes wait."""

    def __init__(self, writer: StreamingWriter, state: Progress, limit: int = 512 << 20):
        self.writer = writer
        self.state = state
        self.limit = limit
        self.pending = 0
        self.error = None
        self.cond = threading.Condition()
        self.queue = []
        self.closed = False
        self.thread = threading.Thread(target=self._loop, name="merge-write", daemon=True)
        self.thread.start()

    def put(self, key: str, payload, nbytes: int) -> None:
        with self.cond:
            while self.pending > 0 and self.pending + nbytes > self.limit and self.error is None:
                self.cond.wait()
            if self.error is not None:
                raise self.error
            self.queue.append((key, payload, nbytes))
            self.pending += nbytes
            self.cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self.cond:
                while not self.queue and not self.closed:
                    self.cond.wait()
                if not self.queue and self.closed:
                    return
                key, payload, nbytes = self.queue.pop(0)
            try:
                if isinstance(payload, torch.Tensor):
                    self.writer.write(key, payload)
                else:
                    self.writer.write_raw(key, payload)
            except BaseException as error:  # noqa: BLE001 - handed to the producer
                with self.cond:
                    self.error = error
                    self.queue.clear()
                    self.cond.notify_all()
                return
            with self.cond:
                self.pending -= nbytes
                self.state.done_bytes += nbytes
                self.cond.notify_all()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()
        self.thread.join()
        if self.error is not None:
            raise self.error


def _read_unit(result: Plan, unit: Unit) -> dict:
    """Everything a unit needs from disk (run in a reader thread): the raw bytes of copied tensors and the stored
    tensors of merged ones."""
    first, first_layouts, _ = result.bases[0]
    raw, fetched = {}, {}
    for key in unit.keys:
        if unit.passthrough.get(key):
            for stored in first_layouts[key].physical_keys:
                raw[stored] = first.raw(stored)
            continue
        for index, (checkpoint, layouts, _) in enumerate(result.bases):
            layout = layouts.get(key)
            if layout is None:
                continue
            for stored in (layout.weight_key, layout.scale_key):
                if stored:
                    fetched[(index, stored)] = checkpoint.get(stored)
    return {"raw": raw, "fetched": fetched}


def _run_model(result: Plan, writer, device, state, report, check_stop, notes) -> None:
    first, first_layouts, _ = result.bases[0]
    adapters = [adapter for adapter, _ in result.loras]
    units = result.units
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="merge-read")
    output = _Writer(writer, state)
    cpu_fallbacks = 0
    ahead = 2  # units read ahead: enough to keep the disk busy, few enough to keep RAM low
    futures = {}
    try:
        for position in range(min(ahead, len(units))):
            futures[position] = pool.submit(_read_unit, result, units[position])
        for position, unit in enumerate(units):
            check_stop()
            data = futures.pop(position).result()
            if position + ahead < len(units):
                futures[position + ahead] = pool.submit(_read_unit, result, units[position + ahead])
            report(unit.keys[0])
            values = {}
            if any(not unit.passthrough.get(key) for key in unit.keys):
                try:
                    values = _compute_unit(result, unit, adapters, device, data["fetched"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    cpu_fallbacks += 1
                    values = _compute_unit(result, unit, adapters, torch.device("cpu"), data["fetched"])
            for key in unit.keys:
                if unit.passthrough.get(key):
                    for stored in first_layouts[key].physical_keys:
                        payload = data["raw"][stored]
                        output.put(stored, payload, len(payload))
                else:
                    for stored, tensor in _encode_value(result, key, values[key]):
                        output.put(stored, tensor, tensor.numel() * tensor.element_size())
            del values, data
            state.done_units += 1
    finally:
        for future in futures.values():
            future.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
        output.close()
    if cpu_fallbacks:
        notes.append(f"{cpu_fallbacks} tensor group(s) did not fit the GPU and were merged on the CPU.")


def _compute_unit(result: Plan, unit: Unit, adapters: list, device, fetched: dict) -> dict:
    values = {key: _mix(result, key, device, fetched) for key in unit.keys if not unit.passthrough.get(key)}
    for patch in unit.patches:
        adapter = adapters[patch.lora_index]
        pieces = patch.target.pieces
        if not (patch.module.kind == "diff" and "diff" not in patch.module.keys):
            weight = _gather(values, pieces)
            patched = apply_module(adapter, patch.module, weight, patch.strength)
            _scatter(values, pieces, patched)
        if "diff_b" in patch.module.keys and patch.target.bias:
            bias = _gather(values, patch.target.bias)
            _scatter(values, patch.target.bias, apply_bias(adapter, patch.module, bias, patch.strength))
    return values


def _gather(values: dict, pieces: tuple) -> torch.Tensor:
    parts = []
    for piece in pieces:
        tensor = values[piece.key]
        parts.append(tensor[piece.rows[0]:piece.rows[1]] if piece.rows else tensor)
    return parts[0].clone() if len(parts) == 1 else torch.cat(parts, dim=0)


def _scatter(values: dict, pieces: tuple, patched: torch.Tensor) -> None:
    start = 0
    for piece in pieces:
        tensor = values[piece.key]
        count = (piece.rows[1] - piece.rows[0]) if piece.rows else tensor.shape[0]
        rows = piece.delta_rows or (start, start + count)
        chunk = patched[rows[0]:rows[1]]
        if piece.rows:
            tensor[piece.rows[0]:piece.rows[1]] = chunk
        else:
            values[piece.key] = chunk.reshape(tensor.shape).clone()
        start = rows[1]


# ------------------------------------------------------------------------------------------------ LoRA output run
def _run_lora(result: Plan, writer, device, state, report, check_stop, notes) -> None:
    out_dtype = _output_dtype(result.options)
    worst = 0.0
    for group in result.lora_groups:
        check_stop()
        report(group["name"])
        try:
            tensors, error = _compute_group(result, group, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tensors, error = _compute_group(result, group, torch.device("cpu"))
        worst = max(worst, error)
        for key, dtype_name, shape in group["entries"]:
            from .safetensors_io import DTYPE_FROM_ST

            tensor = tensors[key].to(torch.float32).reshape(shape)
            if result.options.check_finite and not bool(torch.isfinite(tensor).all()):
                raise MergeError(f"{key} became NaN / Inf in the merge.")
            tensor = tensor.to(DTYPE_FROM_ST[dtype_name]).cpu()
            writer.write(key, tensor)
            state.done_bytes += tensor.numel() * tensor.element_size()
        state.done_units += 1
    if out_dtype is None:
        pass
    if worst > 0:
        notes.append(f"Largest relative error of a re-decomposed or recomposed layer: {worst:.2e}.")


def _reference_weight(result: Plan, target: Target, device) -> torch.Tensor:
    values = {piece.key: _mix(result, piece.key, device) for piece in target.pieces}
    return _gather(values, target.pieces)


def _compute_group(result: Plan, group: dict, device) -> tuple:
    mode = group["mode"]
    name = group["name"]
    contributions = group["contributions"]
    entries = {key: shape for key, _, shape in group["entries"]}
    if mode == "sum_diff":
        out = {}
        for role in ("diff", "diff_b"):
            key = f"{name}.{role}"
            if key not in entries:
                continue
            total = None
            for _, adapter, module, strength in contributions:
                if role in module.keys:
                    value = adapter.tensor(module.keys[role]).to(device=device, dtype=torch.float32) * strength
                    total = value if total is None else total + value
            out[key] = total
        return out, 0.0
    if mode == "concat":
        ups, downs = [], []
        for _, adapter, module, strength in contributions:
            up, down, scale = lora_factors(adapter, module, device)
            ups.append(up * (scale * strength))
            downs.append(down)
        up = torch.cat(ups, dim=1)
        down = torch.cat(downs, dim=0)
        return _lora_tensors(name, up, down, entries), 0.0
    weight = _reference_weight(result, group["target"], device) if group["target"] is not None else None
    if mode == "dora":
        return _compose_dora(name, contributions, weight, entries)
    # svd / svd_weight
    shape = tuple(weight.shape) if weight is not None else _weight_shape_from_lora(contributions[0][1], contributions[0][2])
    rank = entries[f"{name}.lora_down.weight"][0]
    if mode == "svd":
        if all(module.kind == "lora" for _, _, module, _ in contributions):
            ups, downs = [], []
            for _, adapter, module, strength in contributions:
                up, down, scale = lora_factors(adapter, module, device)
                ups.append(up * (scale * strength))
                downs.append(down.flatten(start_dim=1))
            up, down, error = _factored_svd(torch.cat(ups, dim=1), torch.cat(downs, dim=0), rank)
        else:
            delta = torch.zeros(shape, device=device, dtype=torch.float32)
            for _, adapter, module, strength in contributions:
                delta += module_delta(adapter, module, shape, device) * strength
            up, down, error = _dense_svd(delta.reshape(shape[0], -1), rank)
    else:
        current = weight.clone()
        for _, adapter, module, strength in contributions:
            current = apply_module(adapter, module, current, strength)
        delta = (current - weight).reshape(shape[0], -1)
        up, down, error = _dense_svd(delta, rank)
    down = down.reshape(rank, *entries[f"{name}.lora_down.weight"][1:])
    return _lora_tensors(name, up, down, entries), error


def _lora_tensors(name: str, up: torch.Tensor, down: torch.Tensor, entries: dict) -> dict:
    rank = down.shape[0]
    return {
        f"{name}.alpha": torch.tensor(float(rank)),
        f"{name}.lora_down.weight": down.reshape(entries[f"{name}.lora_down.weight"]),
        f"{name}.lora_up.weight": up.reshape(entries[f"{name}.lora_up.weight"]),
    }


def _split_singular(u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, rank: int, total: float = None) -> tuple:
    """Balanced up / down factors of the top ``rank`` singular triplets and the relative Frobenius error of the cut
    (``total``: the squared norm of the whole update, when only the top singular values were computed)."""
    root = s[:rank].clamp_min(0).sqrt()
    up = u[:, :rank] * root
    down = root[:, None] * vh[:rank]
    if up.shape[1] < rank:  # fewer singular values than the planned rank: pad with zeros
        pad = rank - up.shape[1]
        up = torch.cat([up, up.new_zeros(up.shape[0], pad)], dim=1)
        down = torch.cat([down, down.new_zeros(pad, down.shape[1])], dim=0)
    total = float((s ** 2).sum()) if total is None else total
    kept = float((s[:rank] ** 2).sum())
    error = math.sqrt(max(total - kept, 0.0) / total) if total > 0 else 0.0
    return up, down, error


def _factored_svd(up: torch.Tensor, down: torch.Tensor, rank: int) -> tuple:
    """SVD of up @ down without forming it: QR of both factors, then the SVD of the small core (exact)."""
    q1, r1 = torch.linalg.qr(up)
    q2, r2 = torch.linalg.qr(down.t())
    u, s, vh = torch.linalg.svd(r1 @ r2.t(), full_matrices=False)
    up_out, down_out, error = _split_singular(q1 @ u, s, vh @ q2.t(), rank)
    return up_out, down_out, error


DENSE_SVD_LIMIT = 2048  # a full SVD above this smallest side is slow (DoRA SVD merges: Krea 2 40 min, LTX 2.3 28 min on a busy A6000)


def _dense_svd(delta: torch.Tensor, rank: int) -> tuple:
    total = float(delta.float().pow(2).sum())
    if min(delta.shape) <= DENSE_SVD_LIMIT or rank * 4 >= min(delta.shape):
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        return _split_singular(u, s, vh, rank, total)
    # large layers: randomized SVD (oversampled, power iterations); its top singular triplets are what is kept
    q = min(min(delta.shape), 2 * rank + 32)
    u, s, v = torch.svd_lowrank(delta, q=q, niter=6)
    return _split_singular(u, s, v.t(), rank, total)


def _compose_dora(name: str, contributions: list, weight: torch.Tensor, entries: dict) -> tuple:
    """Several LoRA / DoRA layers on one weight as ONE DoRA layer (exact, for the reference base model).

    Input axis: the weight after each step is (W + D) diag(g); a LoRA step adds factors with A scaled by 1/g, a DoRA
    step at strength t multiplies g by (1 - t) + t f (f its own magnitude ratio) and adds t B, A f / g'. The final
    magnitude is g (||W + D||_col + eps), so ComfyUI's weight_decompose of the result reproduces the composition.
    Output axis (PEFT magnitudes) is the same with row scales."""
    device = weight.device
    shape = tuple(weight.shape)
    out_features, in_features = shape[0], shape[1]
    kernel_dims = len(shape) - 2
    axis = next(iter({module.dora for _, _, module, _ in contributions} - {None}))
    g = torch.ones(in_features, device=device, dtype=torch.float32)
    h = torch.ones(out_features, device=device, dtype=torch.float32)
    current = weight.clone()
    ups, downs = [], []

    def col(vector):  # (in,) -> broadcast over an (r, in, k...) down weight
        return vector.view(1, -1, *([1] * kernel_dims))

    for _, adapter, module, strength in contributions:
        up, down, scale = lora_factors(adapter, module, device)  # up (out, r), down (r, in, k...)
        b = up * scale
        delta = torch.mm(b, down.flatten(start_dim=1)).reshape(shape)
        if module.dora is None:
            if axis == "input":
                ups.append(b * strength)
                downs.append(down / col(g))
            else:
                ups.append(b * strength / h[:, None])
                downs.append(down)
            current = current + delta * strength
            continue
        patched = dora_full_strength(adapter, module, current, delta)
        if axis == "input":
            combined = current + delta
            # the DoRA's own per-column factor dora_scale / (||current + delta||_col + eps)
            scale_vec = adapter.tensor(module.keys["dora_scale"]).to(device=device, dtype=torch.float32).reshape(-1)
            f = scale_vec / (_column_norm(combined).reshape(-1) + DORA_EPS)
            g_new = g * ((1.0 - strength) + strength * f)
            g_new = _floor_magnitude(name, g_new)
            ups.append(b * strength)
            downs.append(down * col(f / g_new))
            g = g_new
        else:
            combined = current + delta
            magnitude = adapter.tensor(module.keys["magnitude"]).to(device=device, dtype=torch.float32).reshape(-1)
            r = magnitude / _row_norm(combined).reshape(-1).clamp_min(1e-12)
            h_new = h * ((1.0 - strength) + strength * r)
            h_new = _floor_magnitude(name, h_new)
            ups.append(b * strength * (r / h_new)[:, None])
            downs.append(down)
            h = h_new
        current = current + (patched - current) * strength
    up = torch.cat(ups, dim=1)
    down = torch.cat(downs, dim=0)
    d = torch.mm(up, down.flatten(start_dim=1)).reshape(shape)
    combined = weight + d
    tensors = _lora_tensors(name, up, down, entries)
    if axis == "input":
        magnitude = g.view(1, -1, *([1] * kernel_dims)) * (_column_norm(combined) + DORA_EPS)
        tensors[f"{name}.dora_scale"] = magnitude.reshape(entries[f"{name}.dora_scale"])
        rebuilt = combined * (magnitude / (_column_norm(combined) + DORA_EPS))
    else:
        magnitude = h * _row_norm(combined).reshape(-1)
        tensors[f"{name}.lora_magnitude_vector.weight"] = magnitude
        rebuilt = combined * (magnitude / _row_norm(combined).reshape(-1).clamp_min(1e-12)).view(-1, *([1] * (len(shape) - 1)))
    error = float((rebuilt - current).norm() / current.norm().clamp_min(1e-30))
    if not math.isfinite(error) or error > DORA_COMPOSE_TOLERANCE:
        raise MergeError(
            f"Layer {name}: these LoRA / DoRA strengths cannot be combined into one exact DoRA (error {error:.1e}). "
            "Use strengths between 0 and 100 % for DoRA files, or the SVD method."
        )
    return tensors, error


DORA_COMPOSE_TOLERANCE = 1e-3


def _floor_magnitude(name: str, vector: torch.Tensor) -> torch.Tensor:
    """A magnitude that is exactly 0 for some columns (zero-padded layers such as FIBO 2.0's MLP, or a strength that
    cancels a DoRA) gets a tiny value instead, so later LoRAs can still add to those columns: the representation then
    differs from the composition by about 1e-7 of those columns' weights."""
    if not bool(torch.isfinite(vector).all()):
        raise MergeError(f"Layer {name}: a DoRA magnitude became NaN / Inf.")
    floor = max(float(vector.abs().max()) * 1e-7, 1e-30)
    small = vector.abs() < floor
    if bool(small.any()):
        vector = torch.where(small, torch.where(vector < 0, -floor, floor), vector)
    return vector
