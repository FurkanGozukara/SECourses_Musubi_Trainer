"""Which checkpoint tensor (and which rows of it) a LoRA layer patches.

A trainer names a LoRA layer after the module path of its runtime model: ``lora_unet_`` + the path with dots turned
into underscores. For most models that path is the checkpoint key (after a prefix such as ``model.diffusion_model.``),
so the generic index below maps every ``*.weight`` key under every known prefix. Where the runtime model splits a
fused checkpoint weight (one ``qkv`` tensor, three ``q`` / ``k`` / ``v`` layers) or fuses split ones, an architecture
rule adds ``Piece`` targets: the layer's update is written into row ranges of one or several checkpoint tensors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from .adapters import canonical_module_name
from .safetensors_io import TensorInfo

# (checkpoint key prefix, LoRA name prefix): every *.weight key is indexed under each prefix it starts with
GENERIC_PREFIXES = (
    ("model.diffusion_model.", "lora_unet_"),
    ("diffusion_model.", "lora_unet_"),
    ("model.", "lora_unet_"),
    ("net.", "lora_unet_"),  # Anima-Base
    ("transformer.", "lora_unet_"),
    ("", "lora_unet_"),
    # single-file SD / SDXL checkpoints: the text encoders live in the same file
    ("conditioner.embedders.0.transformer.", "lora_te1_"),
    ("cond_stage_model.transformer.", "lora_te_"),
)


@dataclass(frozen=True)
class Piece:
    """Rows ``rows`` of checkpoint tensor ``key`` receive rows ``delta_rows`` of the layer's update."""

    key: str
    rows: Optional[tuple] = None  # (start, stop) in the checkpoint tensor's dim 0; None: all rows
    delta_rows: Optional[tuple] = None  # (start, stop) in the layer's (virtual) weight; None: all rows


@dataclass(frozen=True)
class Target:
    pieces: tuple  # Piece, ... in the order their rows stack in the layer's weight
    bias: tuple = ()  # Piece, ... for the layer's bias (diff_b patches)

    @property
    def keys(self) -> tuple:
        return tuple(piece.key for piece in self.pieces) + tuple(piece.key for piece in self.bias)


# An architecture rule looks at every checkpoint tensor and yields (LoRA name, Target) pairs the generic index
# cannot know (fused / split layers). ``infos`` gives every tensor's shape.
Rule = Callable[[str, TensorInfo, dict], Iterable[tuple]]


def _bias_piece(infos: dict, weight_key: str, rows=None) -> tuple:
    bias_key = weight_key[: -len("weight")] + "bias" if weight_key.endswith("weight") else None
    if bias_key and bias_key in infos:
        return (Piece(bias_key, rows),)
    return ()


class TargetIndex:
    """LoRA layer name -> Target, built from a checkpoint's tensor list (headers only)."""

    def __init__(self, infos: dict, rules: Iterable[Rule] = ()):
        self.infos = infos
        self.targets: dict[str, Target] = {}
        self.ambiguous: dict[str, set] = {}
        for key, info in infos.items():
            if not key.endswith(".weight") or len(info.shape) < 2:
                continue
            stem = key[: -len(".weight")]
            target = Target((Piece(key),), _bias_piece(infos, key))
            for prefix, lora_prefix in GENERIC_PREFIXES:
                if stem.startswith(prefix):
                    self._add(lora_prefix + stem[len(prefix):].replace(".", "_"), target)
        # rules only add names the checkpoint does not have as tensors of their own
        for rule in rules:
            for key, info in infos.items():
                for name, target in rule(key, info, infos) or ():
                    if name not in self.targets:
                        self.targets[name] = target

    def _add(self, name: str, target: Target, override: bool = False) -> None:
        existing = self.targets.get(name)
        if existing is None or override:
            self.targets[name] = target
            self.ambiguous.pop(name, None)
        elif existing != target:
            self.ambiguous.setdefault(name, {existing.pieces[0].key}).add(target.pieces[0].key)

    def resolve(self, name: str) -> Optional[Target]:
        if name in self.ambiguous:
            return None
        return self.targets.get(name)

    def virtual_shape(self, target: Target) -> tuple:
        """The shape of the layer's weight: the pieces' rows stacked."""
        rows = 0
        rest = None
        for piece in target.pieces:
            shape = self.infos[piece.key].shape
            rows += (piece.rows[1] - piece.rows[0]) if piece.rows else shape[0]
            rest = tuple(shape[1:]) if rest is None else rest
        return (rows, *rest)


# ------------------------------------------------------------------------------------------------ rules
def fused_rows_rule(fused_suffix: str, parts: tuple, name_parent: Callable[[str], str] = None, sizes: Callable = None) -> Rule:
    """A checkpoint tensor ``<parent><fused_suffix>`` (e.g. ``.attn.qkv.weight``) holds the rows of the runtime
    layers ``<parent><part>`` for each part, stacked in that order (equal thirds unless ``sizes`` says otherwise)."""

    def rule(key: str, info: TensorInfo, infos: dict):
        if not key.endswith(fused_suffix) or len(info.shape) < 2:
            return ()
        parent = key[: -len(fused_suffix)]
        total = info.shape[0]
        counts = sizes(key, info, infos) if sizes else None
        if counts is None:
            if total % len(parts):
                return ()
            counts = [total // len(parts)] * len(parts)
        if sum(counts) != total:
            return ()
        out = []
        start = 0
        for part, count in zip(parts, counts):
            rows = (start, start + count)
            target = Target((Piece(key, rows),), _bias_piece(infos, key, rows))
            module_path = (name_parent(parent) if name_parent else parent) + part
            for prefix, lora_prefix in GENERIC_PREFIXES:
                if module_path.startswith(prefix):
                    out.append((lora_prefix + module_path[len(prefix):].replace(".", "_"), target))
            start += count
        return out

    return rule


def split_rows_rule(part_suffixes: tuple, fused_name: str) -> Rule:
    """The runtime model fuses the checkpoint tensors ``<parent><part>`` (in order) into one layer
    ``<parent><fused_name>``: that layer's update is split over them by rows."""

    first = part_suffixes[0]

    def rule(key: str, info: TensorInfo, infos: dict):
        if not key.endswith(first):
            return ()
        parent = key[: -len(first)]
        keys = [parent + suffix for suffix in part_suffixes]
        if not all(k in infos and len(infos[k].shape) >= 2 for k in keys):
            return ()
        rest = {tuple(infos[k].shape[1:]) for k in keys}
        if len(rest) != 1:
            return ()
        pieces, bias = [], []
        start = 0
        for k in keys:
            count = infos[k].shape[0]
            pieces.append(Piece(k, None, (start, start + count)))
            bias.extend(Piece(b.key, None, (start, start + count)) for b in _bias_piece(infos, k))
            start += count
        if bias and len(bias) != len(keys):
            bias = []
        target = Target(tuple(pieces), tuple(bias))
        module_path = parent + fused_name
        out = []
        for prefix, lora_prefix in GENERIC_PREFIXES:
            if module_path.startswith(prefix):
                out.append((lora_prefix + module_path[len(prefix):].replace(".", "_"), target))
        return out

    return rule


def alias_rule(checkpoint_fragment: str, runtime_fragment: str) -> Rule:
    """The runtime model renames ``checkpoint_fragment`` in a checkpoint key to ``runtime_fragment`` (first
    occurrence), so the LoRA layer named after the runtime path patches that checkpoint tensor."""

    def rule(key: str, info: TensorInfo, infos: dict):
        if checkpoint_fragment not in key or not key.endswith(".weight") or len(info.shape) < 2:
            return ()
        runtime_path = key.replace(checkpoint_fragment, runtime_fragment, 1)[: -len(".weight")]
        target = Target((Piece(key),), _bias_piece(infos, key))
        out = []
        for prefix, lora_prefix in GENERIC_PREFIXES:
            if runtime_path.startswith(prefix):
                out.append((lora_prefix + runtime_path[len(prefix):].replace(".", "_"), target))
        return out

    return rule


LTX_SIGNATURES = ("model.diffusion_model.patchify_proj.weight", "patchify_proj.weight")


def ltx_rule(key: str, info: TensorInfo, infos: dict):
    """LTX 2.x: the trainer wraps the transformer (``LTX2Wrapper.model``), so its LoRA names are
    ``lora_unet_model_<path>``; the video text connector is ``wrapper.embeddings_connector`` (checkpoint
    ``video_embeddings_connector``). Bundles prefix the transformer with ``model.diffusion_model.``, the LTX 2.5
    transformer files may not."""
    if not key.endswith(".weight") or len(info.shape) < 2 or not any(signature in infos for signature in LTX_SIGNATURES):
        return ()
    stem = key[: -len(".weight")]
    prefixed = stem.startswith("model.diffusion_model.")
    rest = stem[len("model.diffusion_model."):] if prefixed else stem
    if not prefixed and "model.diffusion_model.patchify_proj.weight" in infos:
        return ()  # a bundle's VAE / vocoder / text projection tensors
    target = Target((Piece(key),), _bias_piece(infos, key))
    if rest.startswith("video_embeddings_connector."):
        return [("lora_unet_embeddings_connector_" + rest[len("video_embeddings_connector."):].replace(".", "_"), target)]
    if rest.startswith("audio_embeddings_connector."):
        return [("lora_unet_" + rest.replace(".", "_"), target)]
    return [("lora_unet_model_" + rest.replace(".", "_"), target)]


def sdxl_text_encoder_2_rule(key: str, info: TensorInfo, infos: dict):
    """SDXL's OpenCLIP bigG text encoder, stored as open_clip modules, under kohya's Hugging Face CLIP names."""
    match = re.match(r"^conditioner\.embedders\.1\.model\.transformer\.resblocks\.(\d+)\.(.+)$", key)
    if not match:
        return ()
    layer, rest = match.groups()
    base = f"lora_te2_text_model_encoder_layers_{layer}_"
    if rest == "attn.in_proj_weight" and len(info.shape) == 2 and info.shape[0] % 3 == 0:
        third = info.shape[0] // 3
        bias_key = key[: -len("in_proj_weight")] + "in_proj_bias"
        out = []
        for index, part in enumerate(("q_proj", "k_proj", "v_proj")):
            rows = (index * third, (index + 1) * third)
            bias = (Piece(bias_key, rows),) if bias_key in infos else ()
            out.append((base + "self_attn_" + part, Target((Piece(key, rows),), bias)))
        return out
    names = {"attn.out_proj.weight": "self_attn_out_proj", "mlp.c_fc.weight": "mlp_fc1", "mlp.c_proj.weight": "mlp_fc2"}
    if rest in names:
        return [(base + names[rest], Target((Piece(key),), _bias_piece(infos, key)))]
    return ()


def canonical(name: str) -> str:
    return canonical_module_name(name)
