"""Quantized checkpoint tensors: reading them as float32 and writing a merged weight back in the same format.

Handled: plain float8 weights, scaled float8 (``<stem>.scale_weight`` / ``<stem>.weight_scale``, per tensor, per row
or per block), and ComfyUI / musubi INT8 (``.comfy_quant`` spec, ConvRot rotation or tensorwise rows, scale per row).
Anything else that a ``.comfy_quant`` spec declares (NVFP4, MXFP8, INT4) is refused with a clear message.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Optional

import torch

from .safetensors_io import Checkpoint, CheckpointError, DTYPE_FROM_ST, ST_FROM_DTYPE, TensorInfo

SCALE_SUFFIXES = (".scale_weight", ".weight_scale")
AUX_SUFFIXES = (".scale_input", ".input_scale", ".comfy_quant", ".weight_scale_2")
MARKER_KEYS = ("scaled_fp8",)
FP8_MAX = {torch.float8_e4m3fn: 448.0, torch.float8_e5m2: 57344.0}


@dataclass(frozen=True)
class Layout:
    """How one logical tensor is stored in a checkpoint."""

    kind: str  # "plain", "fp8_scaled", "int8"
    weight_key: str
    scale_key: Optional[str] = None
    aux_keys: tuple = ()  # stored next to it, copied when the format is kept (comfy_quant, input scales)
    group_size: int = 0  # INT8 ConvRot rotation group (0: no rotation)

    @property
    def physical_keys(self) -> tuple:
        keys = [self.weight_key]
        if self.scale_key:
            keys.append(self.scale_key)
        keys.extend(self.aux_keys)
        return tuple(keys)


def _stem(key: str) -> Optional[str]:
    return key[: -len(".weight")] if key.endswith(".weight") else None


def _spec(checkpoint: Checkpoint, key: str) -> dict:
    tensor = checkpoint.get(key)
    try:
        spec = json.loads(bytes(tensor.reshape(-1).tolist()).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise CheckpointError(f"{checkpoint.name}: {key} is not a valid quantization spec ({error}).") from error
    if not isinstance(spec, dict):
        raise CheckpointError(f"{checkpoint.name}: {key} is not a valid quantization spec.")
    return spec


def layouts(checkpoint: Checkpoint) -> tuple[dict, list]:
    """(logical key -> Layout, physical keys that are pure markers to drop). The logical keys are the checkpoint's
    tensors minus scales and quantization side tensors."""
    infos = checkpoint.infos
    claimed: set = set()
    result: dict[str, Layout] = {}
    for key, info in infos.items():
        stem = _stem(key)
        if stem is None:
            continue
        scale_key = next((stem + suffix for suffix in SCALE_SUFFIXES if stem + suffix in infos), None)
        aux = tuple(stem + suffix for suffix in AUX_SUFFIXES if stem + suffix in infos)
        spec_key = stem + ".comfy_quant"
        if spec_key in infos:
            spec = _spec(checkpoint, spec_key)
            fmt = str(spec.get("format"))
            if fmt == "int8_tensorwise" and info.dtype == "I8":
                if scale_key is None:
                    raise CheckpointError(f"{checkpoint.name}: INT8 weight {key} has no scale.")
                group = int(spec.get("convrot_groupsize") or 0) if spec.get("convrot") else 0
                result[key] = Layout("int8", key, scale_key, aux, group)
            elif fmt in ("float8_e4m3fn", "float8_e5m2") or info.dtype in ("F8_E4M3", "F8_E5M2"):
                result[key] = Layout("fp8_scaled" if scale_key else "plain", key, scale_key, aux)
            else:
                raise CheckpointError(
                    f"{checkpoint.name} is quantized as {fmt} ({key}): merging reads BF16, FP16, FP32, FP8 and INT8 "
                    "checkpoints. Use the BF16 model file instead."
                )
        elif info.dtype in ("F8_E4M3", "F8_E5M2") and scale_key is not None:
            result[key] = Layout("fp8_scaled", key, scale_key, aux)
        elif info.dtype == "I8" and scale_key is not None:
            raise CheckpointError(
                f"{checkpoint.name}: INT8 weight {key} has no quantization spec (.comfy_quant), so its format is unknown. "
                "Use the BF16 model file instead."
            )
        else:
            continue
        claimed.update(result[key].physical_keys)
    markers = [key for key in MARKER_KEYS if key in infos]
    claimed.update(markers)
    for key in infos:
        if key in claimed:
            continue
        result[key] = Layout("plain", key)
    ordered = {key: result[key] for key in infos if key in result}
    return ordered, markers


def logical_info(checkpoint: Checkpoint, layout: Layout) -> TensorInfo:
    """Shape and storage dtype of a logical tensor (the dtype is the float dtype it decodes to)."""
    info = checkpoint.infos[layout.weight_key]
    if layout.kind == "plain":
        return info
    return TensorInfo(info.key, "BF16", info.shape, info.file)


def _expand_scale(scale: torch.Tensor, shape: tuple) -> torch.Tensor:
    """A per-tensor, per-row or per-block scale broadcast to a weight of ``shape``."""
    scale = scale.to(torch.float32)
    if scale.numel() == 1:
        return scale.reshape([1] * len(shape))
    rows = shape[0]
    if scale.numel() == rows:
        return scale.reshape(rows, *([1] * (len(shape) - 1)))
    if len(shape) == 2 and scale.dim() == 2 and scale.shape[0] == rows and shape[1] % scale.shape[1] == 0:
        block = shape[1] // scale.shape[1]
        return scale.repeat_interleave(block, dim=1)
    if len(shape) == 2 and scale.dim() == 2 and shape[0] % scale.shape[0] == 0 and shape[1] % scale.shape[1] == 0:
        return scale.repeat_interleave(shape[0] // scale.shape[0], dim=0).repeat_interleave(shape[1] // scale.shape[1], dim=1)
    raise CheckpointError(f"a quantization scale of {tuple(scale.shape)} does not fit a {tuple(shape)} weight")


def decode(checkpoint: Checkpoint, layout: Layout, device, fetch=None) -> torch.Tensor:
    """The logical tensor as a float32 tensor of its own on ``device`` (non-float tensors are returned as stored).
    ``fetch(key)`` supplies the stored tensors (already read ones), default: read them from the checkpoint."""
    get = fetch or checkpoint.get
    weight = get(layout.weight_key)
    if layout.kind == "plain":
        if not weight.is_floating_point():
            return weight
        return weight.to(device=device, dtype=torch.float32, copy=True)
    weight = weight.to(device=device)
    scale = get(layout.scale_key).to(device=device)
    if layout.kind == "fp8_scaled":
        return weight.to(torch.float32) * _expand_scale(scale, tuple(weight.shape))
    # int8: scale per row (or per tensor), ConvRot weights stored in the rotated basis
    values = weight.to(torch.float32) * _expand_scale(scale, tuple(weight.shape))
    if layout.group_size:
        values = _rotate(values, layout.group_size)
    return values


def _hadamard(size: int, device) -> torch.Tensor:
    from musubi_tuner.modules.convrot_int8_kernels import _build_hadamard

    return _build_hadamard(size, device=device, dtype=torch.float32)


def _rotate(weight: torch.Tensor, group: int) -> torch.Tensor:
    """W @ H_block^T, the ConvRot rotation (its own inverse: the regular Hadamard used is symmetric orthogonal)."""
    out_f, in_f = weight.shape
    h = _hadamard(group, weight.device)
    return torch.matmul(weight.reshape(out_f, in_f // group, group), h.T).reshape(out_f, in_f)


def encode(checkpoint: Checkpoint, layout: Layout, value: torch.Tensor) -> list:
    """[(physical key, CPU tensor), ...] storing ``value`` (float32) in the checkpoint's own format for this tensor."""
    infos = checkpoint.infos
    weight_info = infos[layout.weight_key]
    if layout.kind == "plain":
        dtype = DTYPE_FROM_ST[weight_info.dtype]
        return [(layout.weight_key, cast(value, dtype))]
    scale_info = infos[layout.scale_key]
    scale_dtype = DTYPE_FROM_ST[scale_info.dtype]
    aux = [(key, checkpoint.get(key)) for key in layout.aux_keys]
    if layout.kind == "fp8_scaled":
        dtype = DTYPE_FROM_ST[weight_info.dtype]
        old_scale = checkpoint.get(layout.scale_key)
        limit = FP8_MAX[dtype]
        if old_scale.numel() == 1:
            amax = value.abs().amax().clamp_min(1e-12)
            scale = (amax / limit).reshape(old_scale.shape)
        elif old_scale.numel() == value.shape[0]:
            amax = value.reshape(value.shape[0], -1).abs().amax(dim=1).clamp_min(1e-12)
            scale = (amax / limit).reshape(old_scale.shape)
        else:
            raise CheckpointError(
                f"{checkpoint.name}: {layout.weight_key} uses block scales; choose BF16 (or FP16 / FP32) as the output precision."
            )
        scale = scale.to(scale_dtype).to(torch.float32)
        quantized = (value / _expand_scale(scale, tuple(value.shape))).clamp(-limit, limit).to(dtype)
        return [(layout.weight_key, quantized.cpu()), (layout.scale_key, scale.to(scale_dtype).cpu()), *aux]
    # int8: the trainer's own quantizer (per-row absmax; ConvRot rotates first), so the file matches its INT8 files
    from musubi_tuner.modules.convrot_int8_kernels import quantize_int8_convrot_weight, quantize_int8_rowwise

    if layout.group_size:
        quantized, scale = quantize_int8_convrot_weight(value, layout.group_size)
    else:
        quantized, scale = quantize_int8_rowwise(value.reshape(value.shape[0], -1))
        quantized = quantized.reshape(value.shape)
    old_shape = tuple(scale_info.shape)
    if math.prod(old_shape) != scale.numel():
        raise CheckpointError(f"{checkpoint.name}: {layout.weight_key}'s scale is not per row; choose BF16 as the output precision.")
    return [(layout.weight_key, quantized.cpu()), (layout.scale_key, scale.reshape(old_shape).to(scale_dtype).cpu()), *aux]


def encoded_entries(checkpoint: Checkpoint, layout: Layout) -> list:
    """[(physical key, st dtype, shape)] that ``encode`` produces (same as stored)."""
    return [(key, checkpoint.infos[key].dtype, checkpoint.infos[key].shape) for key in layout.physical_keys]


def cast(value: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``value`` in ``dtype`` on the CPU; float8 saturates at its largest value (a plain cast would give NaN)."""
    if not value.is_floating_point() or value.dtype == dtype:
        return value.cpu() if value.dtype == dtype else value.to(dtype).cpu()
    if dtype in FP8_MAX:
        limit = FP8_MAX[dtype]
        value = value.clamp(-limit, limit)
    return value.to(dtype).cpu()


OUTPUT_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp8_e4m3fn": torch.float8_e4m3fn,
}


def st_name(dtype: torch.dtype) -> str:
    return ST_FROM_DTYPE[dtype]
