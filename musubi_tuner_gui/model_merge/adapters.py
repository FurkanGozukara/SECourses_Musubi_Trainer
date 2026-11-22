"""LoRA-family files: parsing every common key layout into modules, and the weight math of each module.

Formats read: musubi / kohya (``lora_unet_<path>.lora_down.weight`` / ``lora_up`` / ``alpha``, text encoders
``lora_te1_`` ...), PEFT / diffusers / ComfyUI (``<prefix>.<path>.lora_A.weight`` / ``lora_B``), input-axis DoRA
(``dora_scale``, the trainer's default), output-axis DoRA (PEFT ``lora_magnitude_vector``), LoHa (``hada_*``), LoKr
(``lokr_*``), full-weight patches (``diff`` / ``diff_b``) and OFT (``oft_R``, applied with the trainer's own code).

Strength semantics are ComfyUI's (what SwarmUI and ComfyUI do with a LoRA at that strength): a LoRA adds
``strength * scale * up @ down``; a DoRA becomes ``W + strength * (W_dora - W)`` where ``W_dora`` is the DoRA applied at
full strength, so 100 % equals the trained adapter and the merged model equals ComfyUI's patched model.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import torch

from .safetensors_io import Checkpoint, CheckpointError

DORA_EPS = float(torch.finfo(torch.float32).eps)  # what ComfyUI adds to the column norm (it patches in fp32)

# suffix -> role. Longest suffixes first so ".lora_magnitude_vector.weight" wins over ".weight".
ROLE_SUFFIXES = [
    (".lora_magnitude_vector.weight", "magnitude"),
    (".lora_linear_layer.down.weight", "down"),
    (".lora_linear_layer.up.weight", "up"),
    (".lora_magnitude_vector", "magnitude"),
    (".lora_down.weight", "down"),
    (".lora_up.weight", "up"),
    (".lora_mid.weight", "mid"),
    (".lora.down.weight", "down"),
    (".lora.up.weight", "up"),
    (".lora_A.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_A.default.weight", "down"),
    (".lora_B.default.weight", "up"),
    (".oft_R.weight", "oft_R"),
    (".oft_R.scaled_oft", "oft_meta"),
    (".oft_block_size_metadata", "oft_meta"),
    (".oft_block_share_metadata", "oft_meta"),
    (".oft_coft_metadata", "oft_meta"),
    (".coft_eps_metadata", "oft_meta"),
    (".scaled_oft_metadata", "oft_meta"),
    (".initial_norm", "initial_norm"),
    (".dora_scale", "dora_scale"),
    (".hada_w1_a", "hada_w1_a"),
    (".hada_w1_b", "hada_w1_b"),
    (".hada_w2_a", "hada_w2_a"),
    (".hada_w2_b", "hada_w2_b"),
    (".hada_t1", "hada_t1"),
    (".hada_t2", "hada_t2"),
    (".lokr_w1_a", "lokr_w1_a"),
    (".lokr_w1_b", "lokr_w1_b"),
    (".lokr_w2_a", "lokr_w2_a"),
    (".lokr_w2_b", "lokr_w2_b"),
    (".lokr_w1", "lokr_w1"),
    (".lokr_w2", "lokr_w2"),
    (".lokr_t2", "lokr_t2"),
    (".diff_b", "diff_b"),
    (".diff", "diff"),
    (".alpha", "alpha"),
]
# module-name prefixes of other layouts -> the canonical kohya / musubi prefix
DOTTED_PREFIXES = [
    ("base_model.model.diffusion_model.", "lora_unet_"),
    ("base_model.model.transformer.", "lora_unet_"),
    ("base_model.model.", "lora_unet_"),
    ("model.diffusion_model.", "lora_unet_"),
    ("diffusion_model.", "lora_unet_"),
    ("transformer.", "lora_unet_"),
    ("unet.", "lora_unet_"),
    ("text_encoders.clip_l.transformer.", "lora_te1_"),
    ("text_encoders.clip_g.transformer.", "lora_te2_"),
    ("text_encoder.", "lora_te1_"),
    ("text_encoder_2.", "lora_te2_"),
]
UNDERSCORE_PREFIXES = ("lora_unet_", "lora_te1_", "lora_te2_", "lora_te3_", "lora_te_", "lora_prior_unet_")
TEXT_ENCODER_PREFIXES = ("lora_te1_", "lora_te2_", "lora_te3_", "lora_te_")
LYCORIS_PREFIX = "lycoris_"


def canonical_module_name(path: str) -> str:
    """The kohya-style name (``lora_unet_a_b_c``) of a module written in any common layout."""
    if path.startswith(UNDERSCORE_PREFIXES):
        return path
    if path.startswith(LYCORIS_PREFIX):
        return "lora_unet_" + path[len(LYCORIS_PREFIX):]
    for prefix, canonical in DOTTED_PREFIXES:
        if path.startswith(prefix):
            return canonical + path[len(prefix):].replace(".", "_")
    return "lora_unet_" + path.replace(".", "_")


def is_text_encoder_module(name: str) -> bool:
    return name.startswith(TEXT_ENCODER_PREFIXES)


@dataclass
class AdapterModule:
    """One adapted layer of one adapter file: which file keys hold which role."""

    name: str  # canonical name
    source_name: str  # the name as written in the file
    keys: dict = field(default_factory=dict)  # role -> file key ("oft_meta" -> list)

    @property
    def kind(self) -> str:
        roles = self.keys
        if "oft_R" in roles:
            return "oft"
        if "lokr_w1" in roles or "lokr_w1_a" in roles:
            return "lokr"
        if "hada_w1_a" in roles:
            return "loha"
        if "down" in roles or "up" in roles:
            return "lora"
        if "diff" in roles or "diff_b" in roles:
            return "diff"
        return "unknown"

    @property
    def dora(self) -> Optional[str]:
        """None, "input" (dora_scale, the trainer's default) or "output" (PEFT lora_magnitude_vector)."""
        if "magnitude" in self.keys:
            return "output"
        if "dora_scale" in self.keys and self.kind != "oft":
            return "input"
        return None


class AdapterFile:
    """A LoRA-family file, parsed into modules without reading the tensors (they are read on demand)."""

    def __init__(self, path: str):
        self.path = path
        self.checkpoint = Checkpoint(path)
        self.metadata = dict(self.checkpoint.metadata)
        modules: dict[str, AdapterModule] = {}
        self.unknown_keys: list[str] = []
        for key in self.checkpoint.keys():
            role = None
            module_path = None
            for suffix, candidate in ROLE_SUFFIXES:
                if key.endswith(suffix):
                    role, module_path = candidate, key[: -len(suffix)]
                    break
            if role is None:
                self.unknown_keys.append(key)
                continue
            name = canonical_module_name(module_path)
            module = modules.get(name)
            if module is None:
                module = modules[name] = AdapterModule(name, module_path)
            elif module.source_name != module_path:
                raise CheckpointError(
                    f"{self.name}: two layers ({module.source_name!r} and {module_path!r}) map to the same name {name!r}."
                )
            if role == "oft_meta":
                module.keys.setdefault("oft_meta", []).append(key)
            elif role in module.keys:
                raise CheckpointError(f"{self.name}: layer {module_path!r} has two {role} tensors.")
            else:
                module.keys[role] = key
        self.modules = {name: module for name, module in modules.items() if module.kind != "unknown" or "dora_scale" in module.keys}
        for name, module in list(self.modules.items()):
            if module.kind == "unknown":
                raise CheckpointError(f"{self.name}: layer {module.source_name!r} has a DoRA scale but no LoRA weights.")
            if module.kind == "lora" and ("down" not in module.keys or "up" not in module.keys):
                raise CheckpointError(f"{self.name}: layer {module.source_name!r} is missing its {'up' if 'up' not in module.keys else 'down'} weight.")
            if "mid" in module.keys:
                pass  # LoCon Tucker middle: supported in delta()
        if not self.modules:
            raise CheckpointError(
                f"{self.name} holds no LoRA layers (no lora_down / lora_up, lora_A / lora_B, LoHa or LoKr weights): "
                "is it a base model? Add it as a base model instead."
            )

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def kinds(self) -> set:
        return {module.kind for module in self.modules.values()}

    def dora_axes(self) -> set:
        return {module.dora for module in self.modules.values() if module.dora}

    def tensor(self, key: str) -> torch.Tensor:
        return self.checkpoint.get(key)

    def rank(self, module: AdapterModule) -> int:
        info = self.checkpoint.infos.get(module.keys.get("down") or module.keys.get("hada_w1_b") or "")
        return int(info.shape[0]) if info is not None and info.shape else 0

    def alpha(self, module: AdapterModule) -> Optional[float]:
        key = module.keys.get("alpha")
        if key is None:
            return None
        value = self.tensor(key)
        return float(value.float().reshape(-1)[0]) if value.numel() else None

    def network_args(self) -> dict:
        raw = self.metadata.get("ss_network_args")
        if not raw:
            return {}
        try:
            value = json.loads(raw)
            return value if isinstance(value, dict) else {}
        except ValueError:
            return {}

    def close(self) -> None:
        self.checkpoint.close()


# ------------------------------------------------------------------------------------------------ weight math
def _flat(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(tensor.shape[0], -1)


def lora_factors(adapter: AdapterFile, module: AdapterModule, device, dtype=torch.float32):
    """(up (out, r), down (r, in*kernel), scale, kernel shape of down) of a plain LoRA module, Tucker mid folded in."""
    down = adapter.tensor(module.keys["down"]).to(device=device, dtype=dtype)
    up = adapter.tensor(module.keys["up"]).to(device=device, dtype=dtype)
    rank = down.shape[0]
    if up.dim() < 2 or _flat(up).shape[1] != rank:
        raise CheckpointError(f"{adapter.name}: layer {module.source_name} has up {tuple(up.shape)} and down {tuple(down.shape)} (rank mismatch).")
    alpha = adapter.alpha(module)
    scale = 1.0 if alpha is None else alpha / rank
    if "mid" in module.keys:
        # LoCon Tucker: down (r, in, 1, 1), mid (r, r, kh, kw), up (out, r, 1, 1) -> an (r, in, kh, kw) down (ComfyUI)
        mid = adapter.tensor(module.keys["mid"]).to(device=device, dtype=dtype)
        final_shape = [down.shape[1], down.shape[0], mid.shape[2], mid.shape[3]]
        down = torch.mm(down.transpose(0, 1).flatten(start_dim=1), mid.transpose(0, 1).flatten(start_dim=1)).reshape(final_shape).transpose(0, 1)
    return _flat(up), down, scale


def module_delta(adapter: AdapterFile, module: AdapterModule, weight_shape: tuple, device) -> torch.Tensor:
    """The module's weight update at strength 1, scale included, as an fp32 tensor of ``weight_shape``
    (LoRA, LoHa, LoKr and diff patches; DoRA magnitudes are applied by ``apply_module``)."""
    kind = module.kind
    numel = 1
    for size in weight_shape:
        numel *= int(size)
    if kind == "lora":
        up, down, scale = lora_factors(adapter, module, device)
        delta = torch.mm(up, down.flatten(start_dim=1)) * scale
    elif kind == "loha":
        t = lambda role: adapter.tensor(module.keys[role]).to(device=device, dtype=torch.float32)  # noqa: E731
        w1a, w1b, w2a, w2b = t("hada_w1_a"), t("hada_w1_b"), t("hada_w2_a"), t("hada_w2_b")
        alpha = adapter.alpha(module)
        scale = 1.0 if alpha is None else alpha / w1b.shape[0]
        if "hada_t1" in module.keys:
            t1, t2 = t("hada_t1"), t("hada_t2")
            m1 = torch.einsum("i j k l, j r, i p -> p r k l", t1, w1b, w1a)
            m2 = torch.einsum("i j k l, j r, i p -> p r k l", t2, w2b, w2a)
        else:
            m1, m2 = torch.mm(w1a, w1b), torch.mm(w2a, w2b)
        delta = m1 * m2 * scale
    elif kind == "lokr":
        t = lambda role: adapter.tensor(module.keys[role]).to(device=device, dtype=torch.float32) if role in module.keys else None  # noqa: E731
        w1, w1a, w1b = t("lokr_w1"), t("lokr_w1_a"), t("lokr_w1_b")
        w2, w2a, w2b, t2 = t("lokr_w2"), t("lokr_w2_a"), t("lokr_w2_b"), t("lokr_t2")
        dim = None
        if w1 is None:
            dim = w1b.shape[0]
            w1 = torch.mm(w1a, w1b)
        if w2 is None:
            dim = w2b.shape[0]
            w2 = torch.mm(w2a, w2b) if t2 is None else torch.einsum("i j k l, j r, i p -> p r k l", t2, w2b, w2a)
        if w2.dim() == 4:
            w1 = w1.unsqueeze(2).unsqueeze(2)
        alpha = adapter.alpha(module)
        scale = alpha / dim if alpha is not None and dim is not None else 1.0
        delta = torch.kron(w1, w2) * scale
    elif kind == "diff":
        if "diff" not in module.keys:
            return torch.zeros(weight_shape, device=device, dtype=torch.float32)
        delta = adapter.tensor(module.keys["diff"]).to(device=device, dtype=torch.float32)
    else:
        raise CheckpointError(f"{adapter.name}: layer {module.source_name} ({kind}) cannot be turned into a weight update.")
    if delta.numel() != numel:
        raise CheckpointError(
            f"{adapter.name}: layer {module.source_name} makes a {tuple(delta.shape)} update for a {tuple(weight_shape)} weight."
        )
    return delta.reshape(weight_shape)


def _column_norm(weight: torch.Tensor) -> torch.Tensor:
    """||W||_col per input channel, shaped (1, in, 1, ...) (ComfyUI's input-axis norm)."""
    in_channels = weight.shape[1]
    norm = weight.transpose(0, 1).reshape(in_channels, -1).norm(dim=1, keepdim=True)
    return norm.reshape(in_channels, *([1] * (weight.dim() - 1))).transpose(0, 1)


def _row_norm(weight: torch.Tensor) -> torch.Tensor:
    return weight.reshape(weight.shape[0], -1).norm(dim=1).reshape(weight.shape[0], *([1] * (weight.dim() - 1)))


def dora_full_strength(adapter: AdapterFile, module: AdapterModule, weight: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """The weight with the DoRA module applied at full strength (fp32)."""
    combined = weight + delta
    if module.dora == "output":  # PEFT lora_magnitude_vector, as the trainer merges it
        magnitude = adapter.tensor(module.keys["magnitude"]).to(device=weight.device, dtype=torch.float32)
        norm = _row_norm(combined).clamp_min(1e-12)
        return combined * (magnitude.reshape(norm.shape) / norm)
    scale = adapter.tensor(module.keys["dora_scale"]).to(device=weight.device, dtype=torch.float32)
    if scale.shape[0] == combined.shape[0] and scale.numel() == combined.shape[0]:
        # an output-axis dora_scale: ComfyUI divides by the norm of the *unpatched* weight rows
        norm = _row_norm(weight) + DORA_EPS
    else:
        if scale.numel() != combined.shape[1]:
            raise CheckpointError(
                f"{adapter.name}: layer {module.source_name} has a dora_scale of {tuple(scale.shape)} for a {tuple(weight.shape)} weight."
            )
        norm = _column_norm(combined) + DORA_EPS
    return combined * (scale.reshape(norm.shape) / norm)


def apply_module(
    adapter: AdapterFile, module: AdapterModule, weight: torch.Tensor, strength: float
) -> torch.Tensor:
    """``weight`` (fp32, the target slice) with the module applied at ``strength`` (ComfyUI semantics)."""
    if module.kind == "oft":
        return _apply_oft(adapter, module, weight, strength)
    delta = module_delta(adapter, module, tuple(weight.shape), weight.device)
    if module.dora is None:
        return weight + delta * strength if strength != 1.0 else weight + delta
    patched = dora_full_strength(adapter, module, weight, delta)
    if strength == 1.0:
        return patched
    return weight + (patched - weight) * strength


def apply_bias(adapter: AdapterFile, module: AdapterModule, bias: torch.Tensor, strength: float) -> torch.Tensor:
    diff = adapter.tensor(module.keys["diff_b"]).to(device=bias.device, dtype=torch.float32).reshape(bias.shape)
    return bias + diff * strength


def _apply_oft(adapter: AdapterFile, module: AdapterModule, weight: torch.Tensor, strength: float) -> torch.Tensor:
    """OFT / DoRA-OFT through the trainer's own merge (musubi networks.lora.merge_weights_to_tensor)."""
    try:
        from musubi_tuner.networks.lora import merge_weights_to_tensor
    except Exception as error:  # pragma: no cover - only without the backend installed
        raise CheckpointError(f"OFT layers need the musubi-tuner backend: {error}") from error
    keys = {key for role, key in module.keys.items() if role != "oft_meta"}
    keys.update(module.keys.get("oft_meta", []))
    state = {key: adapter.tensor(key) for key in keys}
    # merge_weights_to_tensor reads "<lora_name>.<role>": rebuild those names from the file's own module name
    prefix = module.source_name
    return merge_weights_to_tensor(weight, prefix, state, set(state), strength, weight.device).to(torch.float32)


ADAPTER_EXTENSIONS = (".safetensors", ".sft")
_HIGH_NOISE_RE = re.compile(r"high[_\- ]?noise", re.I)
_LOW_NOISE_RE = re.compile(r"low[_\- ]?noise", re.I)


def noise_expert(name: str) -> Optional[str]:
    """"high" / "low" when a Wan 2.2 file name says which expert it is for."""
    if _HIGH_NOISE_RE.search(name):
        return "high"
    if _LOW_NOISE_RE.search(name):
        return "low"
    return None
