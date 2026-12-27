"""Partial gradient checkpointing (``--gradient_checkpointing_skip_blocks``): one setting for every trainer.

With gradient checkpointing every transformer block recomputes its forward pass in the backward pass. The trainers'
``--gradient_checkpointing_skip_blocks N`` (musubi ``training/partial_checkpointing.py``; kohya sd-scripts #2485) leaves
the last N blocks the forward runs out of the recomputation: they keep their activations, which costs VRAM and saves
their recomputation. The gradients are the same as with full checkpointing. 0 (the default) checkpoints every block.

The trainers refuse it together with block swap (a block that skips checkpointing keeps its weights for the backward
pass) and LTX's blockwise checkpointing, ignore it without gradient checkpointing, and refuse a value above the model's
checkpointed block count. The GUI refuses the same before Start, Print Command and Save (``problems``), so a preset never
holds a combination that cannot run.

``BLOCK_COUNTS`` holds each model's checkpointed blocks in forward order (the model class's ``checkpointed_block_count``):
the bounds of the setting.
"""

from __future__ import annotations

import functools
import json
import os

KEY = "gradient_checkpointing_skip_blocks"
LABEL = "Skip Checkpointing on Last N Blocks"
# the model-card tip (unified hints.py, kohya_backend.KOHYA_HINTS); each model's range is in the field's help text
TIP = (
    "Skip Checkpointing on Last N Blocks (⚡ Memory & Speed) spends spare VRAM on speed: the last N blocks keep their "
    "activations instead of recomputing them, with the same gradients. It needs Gradient Checkpointing and cannot be "
    "combined with block swap."
)

# Checkpointed blocks, in forward order, of each trainer's model (the model's checkpointed_block_count). A trainer whose
# variants differ has a dict: variant -> count. Sources: the model code and the model agents' block count rows of
# 2026-11-26 (dont_upload/upstream_port_20261126/gc-*.md); several block lists count together (refiners, double +
# single stream), in forward order.
BLOCK_COUNTS: dict[str, int | dict[str, int]] = {
    "qwen_image": 60,  # qwen_image_model.py: 60 transformer blocks
    "qwen_image_21": 32,  # qwen_image_21_model.py: num_layers 32
    "flux": {"dev": 56, "klein-9b": 32, "klein-base-9b": 32, "klein-4b": 25, "klein-base-4b": 25},  # flux2_models.py: double + single
    "zimage": 34,  # zimage_model.py: 2 noise refiner + 2 context refiner + 30 layers
    "krea2": 28,  # krea2_mmdit.py: 28 single-stream blocks
    "ideogram4": 34,  # ideogram4_model.py: num_layers 34
    "ideogram46": 34,  # Ideogram 4.6 dev: the Ideogram 4 DiT (34 layers) with a reference-image input
    "ernie_image": 36,  # ernie_image_model.py: num_layers 36
    "mage_flow": 12,  # mage_flow/utils.py: depth 12
    "flux3_klein": 43,  # flux3_model.py: 5 early blocks each for image, image_cond and text, then 28 joint blocks (gc-image-a)
    "moss_image": 44,  # moss_model.py: text refiner 2 + 42 joint blocks (gc-image-a)
    "fibo2": 48,  # fibo2_model.py checkpointed_block_count: 2 noise refiner + 2 Perceiver + 44 layers
    "anima": {"2B": 28, "2.9B": 40},  # anima_model.py: num_blocks read from the checkpoint (28; Anima-2.9B 40)
    "hidream_o1": 36,  # 36 decoder layers
    "kandinsky6": {"lite": 36, "pro": 68},  # kandinsky6/dit.py (T2VA): video + audio text blocks, then the visual blocks (Lite 2 + 2 + 32, Pro 4 + 4 + 60; gc-video)
    "wan": {"1.3B": 30, "14B": 40},  # wan/modules/model.py: 30 (1.3B) / 40 (14B, A14B) blocks (gc-video)
    "ltx2": 48,  # ltx_2 transformer: 48 transformer blocks (gc-video)
    "minimax_h3": 50,  # minimax_h3/model.py: 50 DiT blocks; the token refiner is never checkpointed (gc-video)
    "minimax_h3_image": 50,  # the MiniMax H3 DiT without its audio stream
    "kohya:flux1_dev": 57,  # sd-scripts flux_models.Flux: 19 double + 38 single blocks (gc-kohya)
    "kohya:sdxl": 18,  # sd-scripts SdxlUNet2DConditionModel: input blocks 1-8, middle block, output blocks 0-8 (gc-kohya)
}
VARIANT_NAMES = {
    "flux": {"dev": "FLUX.2 dev", "klein-9b": "FLUX.2 Klein 9B", "klein-base-9b": "FLUX.2 Klein 9B", "klein-4b": "FLUX.2 Klein 4B", "klein-base-4b": "FLUX.2 Klein 4B"},
    "anima": {"2B": "Anima", "2.9B": "Anima 2.9B"},
    "wan": {"1.3B": "Wan 1.3B", "14B": "Wan 14B"},
    "kandinsky6": {"lite": "Kandinsky 6 Lite", "pro": "Kandinsky 6 Pro"},
}
MODEL_NAMES = {
    "qwen_image": "Qwen Image", "qwen_image_21": "Qwen-Image 2.1", "zimage": "Z-Image", "krea2": "Krea 2", "ideogram4": "Ideogram 4", "ideogram46": "Ideogram 4.6",
    "ernie_image": "ERNIE-Image", "mage_flow": "Mage-Flow", "flux3_klein": "FLUX.3 Klein", "moss_image": "MOSS-Image",
    "fibo2": "FIBO 2.0", "hidream_o1": "HiDream-O1", "kandinsky6": "Kandinsky 6", "ltx2": "LTX", "minimax_h3": "MiniMax H3", "minimax_h3_image": "MiniMax H3 Image",
    "kohya:flux1_dev": "FLUX.1", "kohya:sdxl": "SDXL",
}
TRUE_TEXT = frozenset({"1", "true", "yes", "on"})


@functools.lru_cache(maxsize=32)
def _header_block_count(path: str, _size: int, _mtime: float) -> int | None:
    try:
        with open(path, "rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 0 < length < 100_000_000:
                return None
            keys = json.loads(handle.read(length))
    except (OSError, ValueError):
        return None
    indices = set()
    for key in keys:
        parts = key.removeprefix("model.diffusion_model.").removeprefix("net.").split(".")
        if parts[0] == "blocks" and len(parts) > 1 and parts[1].isdigit():
            indices.add(int(parts[1]))
    return max(indices) + 1 if indices else None


def anima_checkpoint_blocks(dit) -> int | None:
    """The DiT block count in an Anima checkpoint's safetensors header (28; Anima-2.9B and its fine-tunes 40), as the
    trainer reads it (``anima_utils.checkpoint_num_blocks``); None when the file cannot be read."""
    path = str(dit or "").strip()
    try:
        stat = os.stat(path)
    except (OSError, ValueError):
        return None
    return _header_block_count(path, stat.st_size, stat.st_mtime)


def anima_block_count(values: dict | None) -> int | None:
    """Blocks of the Anima DiT the values train: the checkpoint's own count, else the Model Variant's, else what the
    released files' names tell; None: unknown."""
    values = values or {}
    dit = str(values.get("dit") or "").strip()
    found = anima_checkpoint_blocks(dit) if dit else None
    if found:
        return found
    counts = BLOCK_COUNTS["anima"]
    variant = str(values.get("model_variant") or "auto").strip().upper()
    if variant in counts:
        return counts[variant]
    name = os.path.basename(dit.replace("\\", "/")).lower()
    if "2.9b" in name:
        return counts["2.9B"]
    return counts["2B"] if name.startswith("anima-") else None


def _variant(backend: str, values: dict | None) -> str | None:
    """The variant key of ``BLOCK_COUNTS[backend]`` the values select, or None when they do not tell."""
    values = values or {}
    if backend == "flux":
        if str(values.get("model_family") or "").strip() == "FLUX.2":
            return "dev"
        version = str(values.get("model_version") or "").strip()
        return version if version in BLOCK_COUNTS["flux"] else None
    if backend == "wan":
        task = str(values.get("task") or "").strip()
        if not task:
            return None
        return "1.3B" if "1.3B" in task else "14B"
    if backend == "kandinsky6":  # as image_models_gui._k6_validate: Model Variant, or "lite" in the DiT path on auto
        variant = str(values.get("model_variant") or "auto").strip().lower()
        if variant in ("lite", "pro"):
            return variant
        dit = str(values.get("dit") or "").strip().lower()
        return ("lite" if "lite" in dit else "pro") if dit else None
    if backend == "anima":
        count = anima_block_count(values)
        return next((name for name, blocks in BLOCK_COUNTS["anima"].items() if blocks == count), None)
    return None


def block_count(backend: str, values: dict | None = None) -> int | None:
    """Checkpointed blocks of the model ``values`` select (the largest variant when they do not tell); None: unknown."""
    counts = BLOCK_COUNTS.get(backend)
    if counts is None:
        return None
    if isinstance(counts, int):
        return counts
    variant = _variant(backend, values)
    if variant is None and backend == "anima":  # a checkpoint grown to another size
        return anima_block_count(values) or max(counts.values())
    return counts[variant] if variant in counts else max(counts.values())


def max_block_count(backend: str) -> int | None:
    counts = BLOCK_COUNTS.get(backend)
    if counts is None:
        return None
    return counts if isinstance(counts, int) else max(counts.values())


VARIANT_KEYS = ("model_family", "model_version", "task", "model_variant")


def card_block_count(backend: str, entry) -> int | None:
    """The largest count a unified model card can select (``registry.ModelEntry``: its fixed and default values, and every
    variant choice it offers): FLUX.2 Klein 4B 25 of the FLUX.2 trainer's 56."""
    base = {**(getattr(entry, "default_overrides", None) or {}), **(getattr(entry, "fixed", None) or {})}
    counts = [block_count(backend, base)]
    for key in VARIANT_KEYS:
        for choice in (getattr(entry, "choice_overrides", None) or {}).get(key, ()):
            value = choice[1] if isinstance(choice, (tuple, list)) else choice
            counts.append(block_count(backend, {**base, key: value}))
    counts = [count for count in counts if count]
    return max(counts) if counts else None


def model_name(backend: str, values: dict | None = None) -> str:
    variant = _variant(backend, values)
    if variant is not None:
        return VARIANT_NAMES.get(backend, {}).get(variant, MODEL_NAMES.get(backend, backend))
    return MODEL_NAMES.get(backend, backend)


def range_text(backend: str) -> str:
    """"0-60", or each variant's range ("0-56 (FLUX.2 dev), 0-32 (Klein 9B), 0-25 (Klein 4B)")."""
    counts = BLOCK_COUNTS.get(backend)
    if counts is None:
        return ""
    if isinstance(counts, int):
        return f"0-{counts}"
    names = VARIANT_NAMES.get(backend, {})
    seen: dict[int, list[str]] = {}
    for variant, count in sorted(counts.items(), key=lambda item: -item[1]):
        name = names.get(variant, variant)
        if name not in seen.setdefault(count, []):
            seen[count].append(name)
    return ", ".join(f"0-{count} ({' / '.join(found)})" for count, found in seen.items())


def info_text(backend: str) -> str:
    """The field's help text (facts of the trainer code only)."""
    text = (
        "The last N blocks keep their activations instead of recomputing them in the backward pass: faster steps for "
        "more VRAM, the same gradients. 0 = every block checkpointed. Needs Gradient Checkpointing; not with block swap."
    )
    if backend == "ltx2":
        text += " LTX: keep Blocks to checkpoint at -1 and Checkpointing CPU offload off."
    blocks = range_text(backend)
    return f"{text} Range {blocks}." if blocks else text


def parse_skip(value, label: str = LABEL) -> int:
    """A whole number of blocks, 0 or more (blank is 0); raises ValueError otherwise."""
    if value is None or isinstance(value, bool):
        if isinstance(value, bool):
            raise ValueError(f"{label} must be a whole number of blocks (got {value!r}).")
        return 0
    if isinstance(value, str):
        text = value.strip().replace(",", "").replace("_", "")
        if not text:
            return 0
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{label} must be a whole number of blocks (got {value!r}).") from None
    else:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a whole number of blocks (got {value!r}).") from None
    if number != number or not number.is_integer():
        raise ValueError(f"{label} must be a whole number of blocks (got {value}).")
    if number < 0:
        raise ValueError(f"{label} must be 0 or more (got {value}).")
    return int(number)


def runtime_value(value) -> int:
    """The int the runtime TOML gets (the trainers read it unconverted, Guardrail 15); unusable input stays 0 here
    because Start already refused it."""
    try:
        return parse_skip(value)
    except ValueError:
        return 0


def _whole(value) -> int:
    try:
        return int(float(str(value).strip() or 0)) if value not in (None, "") and not isinstance(value, bool) else 0
    except (TypeError, ValueError):
        return 0


def _on(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in TRUE_TEXT
    return bool(value)


def problems(values: dict, backend: str, labels: dict | None = None) -> list[str]:
    """Plain-language reasons the trainer would refuse (or ignore) the setting with these values; empty: usable.

    ``labels`` maps keys to the labels shown on screen (``KEY``, ``blocks_to_swap``, ``gradient_checkpointing``,
    ``blockwise_checkpointing``)."""
    shown = {
        KEY: LABEL,
        "blocks_to_swap": "Blocks to Swap",
        "gradient_checkpointing": "Gradient Checkpointing",
        "blockwise_checkpointing": "Blockwise Checkpointing",
        "blocks_to_checkpoint": "Blocks to checkpoint",
        "gradient_checkpointing_cpu_offload": "Checkpointing CPU offload",
    }
    shown.update({key: value for key, value in (labels or {}).items() if value})
    label = shown[KEY]
    try:
        skip = parse_skip(values.get(KEY), label)
    except ValueError as exc:
        return [str(exc)]
    if skip == 0:
        return []
    found = []
    total = block_count(backend, values)
    if total is not None and skip > total:
        found.append(f"{label}: {model_name(backend, values)} checkpoints {total} blocks, so 0 to {total} (got {skip}).")
    swapped = _whole(values.get("blocks_to_swap"))
    if swapped > 0:
        found.append(
            f"{label} ({skip}) cannot be combined with {shown['blocks_to_swap']} ({swapped}): a block that skips checkpointing "
            "keeps its weights for the backward pass. Set one of them to 0."
        )
    if "gradient_checkpointing" in values and not _on(values.get("gradient_checkpointing")):
        found.append(f"{label} needs {shown['gradient_checkpointing']}: turn it on, or set {label} to 0.")
    if _on(values.get("blockwise_checkpointing")):
        found.append(f"{label} cannot be combined with {shown['blockwise_checkpointing']}: turn one of them off.")
    if backend == "ltx2":  # LTXModel.set_gradient_checkpointing_skip_blocks / ltx2_train_network refuse these
        frontier = values.get("blocks_to_checkpoint")
        if frontier not in (None, "") and _whole(frontier) != -1:
            found.append(
                f"{label} needs {shown['blocks_to_checkpoint']} at -1: LTX's own block range ({_whole(frontier)}) addresses the "
                "blocks from the other end."
            )
        if _on(values.get("gradient_checkpointing_cpu_offload")):
            found.append(
                f"{label} cannot be combined with {shown['gradient_checkpointing_cpu_offload']} on LTX (an LTX block with "
                "activation offload also moves its weights): turn one of them off."
            )
    return found


def validate(values: dict, backend: str) -> None:
    """For the classic train functions: raise ValueError listing every problem (the run does not start)."""
    found = problems(values, backend)
    if found:
        raise ValueError(" ".join(found))


def slider(backend: str, value=0, **kwargs):
    """The classic tabs' field: 0 to the model's checkpointed block count (the largest variant's)."""
    import gradio as gr

    maximum = max_block_count(backend) or 0
    try:
        current = parse_skip(value)
    except ValueError:
        current = 0
    return gr.Slider(
        label=LABEL,
        value=min(current, maximum) if maximum else current,
        minimum=0,
        maximum=maximum,
        step=1,
        info=info_text(backend),
        **kwargs,
    )
