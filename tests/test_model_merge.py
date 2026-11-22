"""The model / LoRA merger (musubi_tuner_gui.model_merge) on small synthetic checkpoints, CPU only.

References are written independently here: ComfyUI's LoRA / DoRA / LoHa / LoKr patch math (comfy/weight_adapter) and
the trainer's own merge (musubi networks.lora.merge_weights_to_tensor) at strength 1."""

from __future__ import annotations

import json
import math
import os

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from musubi_tuner_gui.model_merge import engine
from musubi_tuner_gui.model_merge.engine import MergeError, MergeItem, MergeOptions
from musubi_tuner_gui.model_merge.safetensors_io import Checkpoint, StreamingWriter

EPS = float(torch.finfo(torch.float32).eps)


# ------------------------------------------------------------------------------------------------ fixtures
def _base(path, seed=0, dtype=torch.bfloat16, extra=None):
    g = torch.Generator().manual_seed(seed)
    sd = {
        "blocks.0.attn.qkv.weight": torch.randn(48, 16, generator=g),
        "blocks.0.attn.qkv.bias": torch.randn(48, generator=g),
        "blocks.0.mlp.fc1.weight": torch.randn(32, 16, generator=g),
        "blocks.0.mlp.fc2.weight": torch.randn(16, 32, generator=g),
        "blocks.0.conv.weight": torch.randn(8, 4, 3, 3, generator=g),
        "blocks.0.norm.weight": torch.randn(16, generator=g),
        "pos_ids": torch.arange(10, dtype=torch.int64),
    }
    sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in sd.items()}
    if extra:
        sd.update(extra)
    save_file(sd, str(path), metadata={"model_type": "toy", "config": json.dumps({"a": 1})})
    return {k: v.clone() for k, v in sd.items()}


def _lora(path, modules, rank=4, seed=1, dora=None, alpha=None, dtype=torch.float32, names=None):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for module, (out_f, in_shape) in modules.items():
        name = (names or {}).get(module, "lora_unet_" + module.replace(".", "_"))
        in_flat = math.prod(in_shape)
        down_shape = (rank, *in_shape)
        up_shape = (out_f, rank, *([1] * (len(in_shape) - 1)))
        sd[f"{name}.lora_down.weight"] = (torch.randn(down_shape, generator=g) * 0.3).to(dtype)
        sd[f"{name}.lora_up.weight"] = (torch.randn(up_shape, generator=g) * 0.3).to(dtype)
        sd[f"{name}.alpha"] = torch.tensor(float(alpha if alpha is not None else rank / 2))
        if dora == "input":
            sd[f"{name}.dora_scale"] = (torch.rand((1, in_shape[0], *([1] * (len(in_shape) - 1))), generator=g) + 0.5)
        elif dora == "output":
            sd[f"{name}.lora_magnitude_vector.weight"] = torch.rand(out_f, generator=g) + 0.5
    save_file(sd, str(path), metadata={"ss_network_module": "networks.lora", "ss_network_args": json.dumps({"use_dora": "True"} if dora else {})})
    return sd


def _comfy_lora(weight, sd, name, strength):
    """ComfyUI LoRAAdapter.calculate_weight + weight_decompose for one module (fp32)."""
    up = sd[f"{name}.lora_up.weight"].float()
    down = sd[f"{name}.lora_down.weight"].float()
    alpha = float(sd[f"{name}.alpha"]) / down.shape[0]
    diff = torch.mm(up.flatten(start_dim=1), down.flatten(start_dim=1)).reshape(weight.shape)
    if f"{name}.dora_scale" in sd:
        dora_scale = sd[f"{name}.dora_scale"].float()
        lora_diff = diff * alpha
        weight_calc = weight + lora_diff
        weight_norm = weight_calc.transpose(0, 1).reshape(weight_calc.shape[1], -1).norm(dim=1, keepdim=True)
        weight_norm = weight_norm.reshape(weight_calc.shape[1], *[1] * (weight_calc.dim() - 1)).transpose(0, 1) + EPS
        weight_calc = weight_calc * (dora_scale / weight_norm)
        if strength != 1.0:
            return weight + strength * (weight_calc - weight)
        return weight_calc
    if f"{name}.lora_magnitude_vector.weight" in sd:  # trainer formula (PEFT magnitudes), interpolated like ComfyUI
        magnitude = sd[f"{name}.lora_magnitude_vector.weight"].float()
        combined = weight + diff * alpha
        norm = combined.reshape(combined.shape[0], -1).norm(dim=1).clamp_min(1e-12)
        patched = combined * (magnitude / norm).reshape(-1, *[1] * (combined.dim() - 1))
        return weight + strength * (patched - weight)
    return weight + diff * (strength * alpha)


def _merge(tmp_path, items, **options):
    out = tmp_path / options.pop("name", "out.safetensors")
    result = engine.plan([MergeItem(*item) for item in items], MergeOptions(output_path=str(out), **options))
    summary = engine.run(result)
    assert summary["output"] == str(out)
    return load_file(str(out)), result


def _close(a, b, tol=1e-5):
    a, b = a.float(), b.float()
    return float((a - b).abs().max()) <= tol * max(1.0, float(b.abs().max()))


MODULES = {
    "blocks.0.mlp.fc1": (32, (16,)),
    "blocks.0.mlp.fc2": (16, (32,)),
    "blocks.0.attn.qkv": (48, (16,)),
}


# ------------------------------------------------------------------------------------------------ model output
@pytest.mark.parametrize("dora", [None, "input", "output"])
@pytest.mark.parametrize("strength", [100.0, 65.0, -40.0])
def test_base_plus_lora_matches_comfyui(tmp_path, dora, strength):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    lora = _lora(tmp_path / "a.safetensors", MODULES, dora=dora)
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), strength)])
    for module in MODULES:
        key = module + ".weight"
        expected = _comfy_lora(base[key].float(), lora, "lora_unet_" + module.replace(".", "_"), strength / 100)
        assert _close(merged[key], expected), key
    # untouched tensors are copied byte for byte, metadata kept
    assert torch.equal(merged["blocks.0.norm.weight"], base["blocks.0.norm.weight"])
    assert torch.equal(merged["pos_ids"], base["pos_ids"])
    with safe_open(str(tmp_path / "out.safetensors"), "pt") as handle:
        meta = handle.metadata()
    assert meta["model_type"] == "toy" and json.loads(meta["secourses_merge"])["items"][1]["percent"] == strength


def test_dora_at_full_strength_matches_the_trainer(tmp_path):
    from musubi_tuner.networks.lora import merge_weights_to_tensor

    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    lora = _lora(tmp_path / "a.safetensors", MODULES, dora="input")
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)])
    for module in MODULES:
        name = "lora_unet_" + module.replace(".", "_")
        expected = merge_weights_to_tensor(base[module + ".weight"].float(), name, lora, set(lora), 1.0, torch.device("cpu"))
        assert _close(merged[module + ".weight"], expected)


def test_several_loras_apply_in_order_and_bases_mix(tmp_path):
    a = _base(tmp_path / "a.safetensors", seed=0, dtype=torch.float32)
    b = _base(tmp_path / "b.safetensors", seed=5, dtype=torch.float32)
    l1 = _lora(tmp_path / "l1.safetensors", MODULES, seed=2, dora="input")
    l2 = _lora(tmp_path / "l2.safetensors", MODULES, seed=3)
    l3 = _lora(tmp_path / "l3.safetensors", {"blocks.0.mlp.fc1": MODULES["blocks.0.mlp.fc1"]}, seed=4, dora="input", rank=2)
    merged, result = _merge(
        tmp_path,
        [("base", str(tmp_path / "a.safetensors"), 30.0), ("lora", str(tmp_path / "l1.safetensors"), 80.0),
         ("base", str(tmp_path / "b.safetensors"), 90.0), ("lora", str(tmp_path / "l2.safetensors"), 50.0),
         ("lora", str(tmp_path / "l3.safetensors"), 120.0)],
    )
    for module in MODULES:
        key = module + ".weight"
        name = "lora_unet_" + module.replace(".", "_")
        weight = a[key].float() * 0.25 + b[key].float() * 0.75  # 30 / 90 normalized
        weight = _comfy_lora(weight, l1, name, 0.8)
        weight = _comfy_lora(weight, l2, name, 0.5)
        if name in {k.split(".")[0] for k in l3}:
            weight = _comfy_lora(weight, l3, name, 1.2)
        assert _close(merged[key], weight, 1e-5), key
    assert _close(merged["blocks.0.norm.weight"], a["blocks.0.norm.weight"] * 0.25 + b["blocks.0.norm.weight"] * 0.75)
    assert torch.equal(merged["pos_ids"], a["pos_ids"])  # integer buffers come from the first base model


def test_raw_weights_allow_add_difference(tmp_path):
    a = _base(tmp_path / "a.safetensors", seed=0, dtype=torch.float32)
    b = _base(tmp_path / "b.safetensors", seed=1, dtype=torch.float32)
    c = _base(tmp_path / "c.safetensors", seed=2, dtype=torch.float32)
    merged, result = _merge(
        tmp_path,
        [("base", str(tmp_path / "a.safetensors"), 100.0), ("base", str(tmp_path / "b.safetensors"), 100.0),
         ("base", str(tmp_path / "c.safetensors"), -60.0)],
        normalize_bases=False,
    )
    key = "blocks.0.mlp.fc1.weight"
    assert _close(merged[key], a[key] + b[key] - 0.6 * c[key])
    assert any("not 100 %" in warning for warning in result.warnings)


def test_output_precision_and_bf16_rounding(tmp_path):
    _base(tmp_path / "base.safetensors", dtype=torch.bfloat16)
    _lora(tmp_path / "a.safetensors", MODULES)
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)])
    assert merged["blocks.0.mlp.fc1.weight"].dtype == torch.bfloat16  # auto keeps the base's precision
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)],
                       dtype="fp32", name="fp32.safetensors")
    assert merged["blocks.0.mlp.fc1.weight"].dtype == torch.float32 and merged["pos_ids"].dtype == torch.int64
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)],
                       dtype="fp8_e4m3fn", name="fp8.safetensors")
    assert merged["blocks.0.mlp.fc1.weight"].dtype == torch.float8_e4m3fn
    assert torch.isfinite(merged["blocks.0.mlp.fc1.weight"].float()).all()


def test_conv_lora_and_fused_slices(tmp_path):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    modules = {"blocks.0.conv": (8, (4, 3, 3))}
    lora = _lora(tmp_path / "conv.safetensors", modules, dora="input", rank=3)
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "conv.safetensors"), 70.0)])
    expected = _comfy_lora(base["blocks.0.conv.weight"], lora, "lora_unet_blocks_0_conv", 0.7)
    assert _close(merged["blocks.0.conv.weight"], expected)


def test_moss_style_fused_qkv_takes_q_k_v_layers_as_row_slices(tmp_path):
    g = torch.Generator().manual_seed(0)
    sd = {"layers.0.proj.qkv.weight": torch.randn(24, 8, generator=g), "shared_block_modulation.weight": torch.randn(8, 8, generator=g)}
    save_file(sd, str(tmp_path / "moss.safetensors"))
    modules = {f"layers.0.proj.{part}": (8, (8,)) for part in "qkv"}
    lora = _lora(tmp_path / "moss_lora.safetensors", modules, dora="input")
    merged, result = _merge(tmp_path, [("base", str(tmp_path / "moss.safetensors"), 100.0), ("lora", str(tmp_path / "moss_lora.safetensors"), 90.0)])
    weight = sd["layers.0.proj.qkv.weight"]
    parts = []
    for index, part in enumerate("qkv"):
        rows = weight[index * 8:(index + 1) * 8]
        parts.append(_comfy_lora(rows, lora, f"lora_unet_layers_0_proj_{part}", 0.9))  # the DoRA norm is the slice's own
    assert _close(merged["layers.0.proj.qkv.weight"], torch.cat(parts))
    assert "MOSS-Image" in result.report()


def test_loha_and_lokr_match_comfyui(tmp_path):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    g = torch.Generator().manual_seed(9)
    loha = {
        "lora_unet_blocks_0_mlp_fc1.hada_w1_a": torch.randn(32, 4, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc1.hada_w1_b": torch.randn(4, 16, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc1.hada_w2_a": torch.randn(32, 4, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc1.hada_w2_b": torch.randn(4, 16, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc1.alpha": torch.tensor(2.0),
    }
    lokr = {
        "lora_unet_blocks_0_mlp_fc2.lokr_w1": torch.randn(4, 4, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc2.lokr_w2_a": torch.randn(4, 2, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc2.lokr_w2_b": torch.randn(2, 8, generator=g) * 0.2,
        "lora_unet_blocks_0_mlp_fc2.alpha": torch.tensor(1.0),
    }
    save_file({**loha, **lokr}, str(tmp_path / "lyco.safetensors"))
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "lyco.safetensors"), 50.0)])
    w1 = loha["lora_unet_blocks_0_mlp_fc1.hada_w1_a"] @ loha["lora_unet_blocks_0_mlp_fc1.hada_w1_b"]
    w2 = loha["lora_unet_blocks_0_mlp_fc1.hada_w2_a"] @ loha["lora_unet_blocks_0_mlp_fc1.hada_w2_b"]
    assert _close(merged["blocks.0.mlp.fc1.weight"], base["blocks.0.mlp.fc1.weight"] + 0.5 * (w1 * w2) * (2.0 / 4))
    kron = torch.kron(lokr["lora_unet_blocks_0_mlp_fc2.lokr_w1"], lokr["lora_unet_blocks_0_mlp_fc2.lokr_w2_a"] @ lokr["lora_unet_blocks_0_mlp_fc2.lokr_w2_b"])
    assert _close(merged["blocks.0.mlp.fc2.weight"], base["blocks.0.mlp.fc2.weight"] + 0.5 * kron * (1.0 / 2))


def test_peft_and_comfy_key_layouts_are_read(tmp_path):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    g = torch.Generator().manual_seed(3)
    down, up = torch.randn(4, 16, generator=g), torch.randn(32, 4, generator=g)
    save_file({"diffusion_model.blocks.0.mlp.fc1.lora_A.weight": down, "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": up},
              str(tmp_path / "peft.safetensors"))
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "peft.safetensors"), 100.0)])
    assert _close(merged["blocks.0.mlp.fc1.weight"], base["blocks.0.mlp.fc1.weight"] + up @ down)  # no alpha: scale 1


def test_prefixed_checkpoints_map_the_trainer_names(tmp_path):
    g = torch.Generator().manual_seed(0)
    sd = {"model.diffusion_model.blocks.0.mlp.fc1.weight": torch.randn(32, 16, generator=g), "vae.decoder.weight": torch.randn(4, 4, generator=g)}
    save_file(sd, str(tmp_path / "bundle.safetensors"))
    lora = _lora(tmp_path / "a.safetensors", {"blocks.0.mlp.fc1": (32, (16,))})
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "bundle.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)])
    expected = _comfy_lora(sd["model.diffusion_model.blocks.0.mlp.fc1.weight"], lora, "lora_unet_blocks_0_mlp_fc1", 1.0)
    assert _close(merged["model.diffusion_model.blocks.0.mlp.fc1.weight"], expected)
    assert torch.equal(merged["vae.decoder.weight"], sd["vae.decoder.weight"])


# ------------------------------------------------------------------------------------------------ LoRA output
def _apply_lora_file(weight_sd, lora_sd, strength=1.0):
    names = {key.split(".")[0] for key in lora_sd}
    out = {}
    for key, weight in weight_sd.items():
        name = "lora_unet_" + key[: -len(".weight")].replace(".", "_")
        out[key] = _comfy_lora(weight.float(), lora_sd, name, strength) if name in names else weight.float()
    return out


def test_exact_lora_merge_stacks_ranks(tmp_path):
    l1 = _lora(tmp_path / "l1.safetensors", MODULES, seed=1, rank=4)
    l2 = _lora(tmp_path / "l2.safetensors", {"blocks.0.mlp.fc1": MODULES["blocks.0.mlp.fc1"]}, seed=2, rank=8, alpha=8)
    merged, result = _merge(tmp_path, [("lora", str(tmp_path / "l1.safetensors"), 70.0), ("lora", str(tmp_path / "l2.safetensors"), -30.0)])
    assert merged["lora_unet_blocks_0_mlp_fc1.lora_down.weight"].shape == (12, 16)
    assert merged["lora_unet_blocks_0_mlp_fc2.lora_down.weight"].shape == (4, 32)
    weights = {m + ".weight": torch.randn(MODULES[m][0], *MODULES[m][1]) for m in MODULES}
    expected = _apply_lora_file(_apply_lora_file(weights, l1, 0.7), l2, -0.3)
    got = _apply_lora_file(weights, merged)
    for key in weights:
        assert _close(got[key], expected[key], 1e-5), key


def test_exact_dora_merge_needs_the_base_and_composes_exactly(tmp_path):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    l1 = _lora(tmp_path / "d1.safetensors", MODULES, seed=1, dora="input")
    l2 = _lora(tmp_path / "p.safetensors", MODULES, seed=2)
    l3 = _lora(tmp_path / "d2.safetensors", MODULES, seed=3, dora="input", rank=2)
    items = [("lora", str(tmp_path / "d1.safetensors"), 60.0), ("lora", str(tmp_path / "p.safetensors"), 40.0), ("lora", str(tmp_path / "d2.safetensors"), 100.0)]
    with pytest.raises(MergeError, match="base model"):
        _merge(tmp_path, items, output_kind="lora")
    merged, result = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0)] + items, output_kind="lora", name="dora.safetensors")
    assert "lora_unet_blocks_0_mlp_fc1.dora_scale" in merged
    weights = {m + ".weight": base[m + ".weight"].float() for m in MODULES}
    expected = _apply_lora_file(_apply_lora_file(_apply_lora_file(weights, l1, 0.6), l2, 0.4), l3, 1.0)
    got = _apply_lora_file(weights, merged)
    for key in weights:
        assert _close(got[key], expected[key], 2e-5), key


def test_output_axis_dora_composes_exactly(tmp_path):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    l1 = _lora(tmp_path / "o1.safetensors", MODULES, seed=1, dora="output")
    l2 = _lora(tmp_path / "o2.safetensors", MODULES, seed=2, dora="output")
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "o1.safetensors"), 50.0),
                                  ("lora", str(tmp_path / "o2.safetensors"), 80.0)], output_kind="lora")
    weights = {m + ".weight": base[m + ".weight"].float() for m in MODULES}
    expected = _apply_lora_file(_apply_lora_file(weights, l1, 0.5), l2, 0.8)
    got = _apply_lora_file(weights, merged)
    for key in weights:
        assert _close(got[key], expected[key], 2e-5), key


def test_svd_merge_is_exact_at_full_rank_and_truncates(tmp_path):
    l1 = _lora(tmp_path / "l1.safetensors", MODULES, seed=1, rank=4)
    l2 = _lora(tmp_path / "l2.safetensors", MODULES, seed=2, rank=4)
    weights = {m + ".weight": torch.zeros(MODULES[m][0], *MODULES[m][1]) for m in MODULES}
    expected = _apply_lora_file(_apply_lora_file(weights, l1, 1.0), l2, 0.5)
    merged, _ = _merge(tmp_path, [("lora", str(tmp_path / "l1.safetensors"), 100.0), ("lora", str(tmp_path / "l2.safetensors"), 50.0)],
                       lora_method="svd", svd_rank=8)
    got = _apply_lora_file(weights, merged)
    for key in weights:
        assert _close(got[key], expected[key], 1e-4), key
    merged, _ = _merge(tmp_path, [("lora", str(tmp_path / "l1.safetensors"), 100.0), ("lora", str(tmp_path / "l2.safetensors"), 50.0)],
                       lora_method="svd", svd_rank=3, name="r3.safetensors")
    assert merged["lora_unet_blocks_0_mlp_fc1.lora_down.weight"].shape == (3, 16)
    # the best rank-3 approximation: error equals the dropped singular values
    full = expected["blocks.0.mlp.fc1.weight"]
    s = torch.linalg.svdvals(full)
    got = _apply_lora_file(weights, merged)["blocks.0.mlp.fc1.weight"]
    assert abs(float((got - full).norm()) - float(s[3:].norm())) < 1e-3 * float(s.norm())


# ------------------------------------------------------------------------------------------------ quantized bases
def test_scaled_fp8_and_int8_convrot_bases(tmp_path):
    from musubi_tuner.modules.convrot_int8_kernels import quantize_int8_convrot_weight, dequantize_int8_convrot_weight

    g = torch.Generator().manual_seed(0)
    w = torch.randn(32, 256, generator=g)
    scale = (w.abs().amax() / 448).reshape(())
    fp8 = {"a.weight": (w / scale).to(torch.float8_e4m3fn), "a.weight_scale": scale.reshape(()), "b.weight": torch.randn(4, 4, generator=g).to(torch.bfloat16)}
    save_file(fp8, str(tmp_path / "fp8.safetensors"))
    q, s = quantize_int8_convrot_weight(w, 256)
    spec = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()), dtype=torch.uint8)
    int8 = {"a.weight": q, "a.weight_scale": s, "a.comfy_quant": spec}
    save_file(int8, str(tmp_path / "int8.safetensors"))
    lora = _lora(tmp_path / "a.safetensors", {"a": (32, (256,))}, rank=4)
    for file, dequant in (("fp8.safetensors", fp8["a.weight"].float() * scale), ("int8.safetensors", dequantize_int8_convrot_weight(q, s, 256))):
        expected = _comfy_lora(dequant, lora, "lora_unet_a", 1.0)
        merged, _ = _merge(tmp_path, [("base", str(tmp_path / file), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)], dtype="bf16", name="bf_" + file)
        assert set(merged) >= {"a.weight"} and "a.weight_scale" not in merged and "a.comfy_quant" not in merged
        assert _close(merged["a.weight"], expected, 1e-2)
        merged, _ = _merge(tmp_path, [("base", str(tmp_path / file), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)], name="same_" + file)
        assert merged["a.weight"].dtype == (torch.float8_e4m3fn if file.startswith("fp8") else torch.int8)
        with Checkpoint(str(tmp_path / ("same_" + file))) as checkpoint:
            from musubi_tuner_gui.model_merge import quant

            layouts, _ = quant.layouts(checkpoint)
            decoded = quant.decode(checkpoint, layouts["a.weight"], "cpu")
        rel = float((decoded - expected).norm() / expected.norm())
        assert rel < 0.03, rel


# ------------------------------------------------------------------------------------------------ refusals
def test_refusals_explain_the_problem(tmp_path):
    _base(tmp_path / "base.safetensors")
    g = torch.Generator().manual_seed(0)
    save_file({"other.weight": torch.randn(32, 16, generator=g)}, str(tmp_path / "other.safetensors"))
    _lora(tmp_path / "a.safetensors", MODULES)
    _lora(tmp_path / "wrong.safetensors", {"nothing.here": (8, (8,))})
    base = str(tmp_path / "base.safetensors")
    with pytest.raises(MergeError, match="none of its"):
        _merge(tmp_path, [("base", base, 100.0), ("lora", str(tmp_path / "wrong.safetensors"), 100.0)])
    with pytest.raises(MergeError, match="different models"):
        _merge(tmp_path, [("base", base, 50.0), ("base", str(tmp_path / "other.safetensors"), 50.0)])
    _base(tmp_path / "plus_one.safetensors", extra={"extra.flag": torch.zeros(0)})
    with pytest.raises(MergeError, match="different tensors"):
        _merge(tmp_path, [("base", base, 50.0), ("base", str(tmp_path / "plus_one.safetensors"), 50.0)])
    with pytest.raises(MergeError, match="one of the inputs"):
        engine.plan([MergeItem("base", base, 100.0), MergeItem("lora", str(tmp_path / "a.safetensors"), 100.0)], MergeOptions(output_path=base))
    with pytest.raises(MergeError, match="nothing to merge"):
        _merge(tmp_path, [("base", base, 100.0)])
    with pytest.raises(MergeError, match="add up to 0"):
        _merge(tmp_path, [("base", base, 50.0), ("base", base, -50.0)])
    small = {"blocks.0.mlp.fc1": (32, (8,))}
    _lora(tmp_path / "small.safetensors", small)
    with pytest.raises(MergeError, match="trained on another model"):
        _merge(tmp_path, [("base", base, 100.0), ("lora", str(tmp_path / "small.safetensors"), 100.0)])
    (tmp_path / "out.safetensors").write_bytes(b"x")
    with pytest.raises(MergeError, match="already exists"):
        _merge(tmp_path, [("base", base, 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)])
    (tmp_path / "trunc.safetensors").write_bytes((tmp_path / "a.safetensors").read_bytes()[:100])
    with pytest.raises(MergeError):
        _merge(tmp_path, [("base", base, 100.0), ("lora", str(tmp_path / "trunc.safetensors"), 100.0)], name="t.safetensors")


def test_stop_removes_the_partial_file(tmp_path):
    import threading

    _base(tmp_path / "base.safetensors")
    _lora(tmp_path / "a.safetensors", MODULES)
    out = tmp_path / "stopped.safetensors"
    result = engine.plan([MergeItem("base", str(tmp_path / "base.safetensors"), 100.0), MergeItem("lora", str(tmp_path / "a.safetensors"), 100.0)],
                         MergeOptions(output_path=str(out)))
    stop = threading.Event()
    stop.set()
    with pytest.raises(engine.MergeStopped):
        engine.run(result, stop=stop)
    result.close()
    assert not out.exists() and not os.path.exists(str(out) + ".partial")


def test_streaming_writer_matches_safetensors(tmp_path):
    tensors = {"a": torch.randn(3, 4).to(torch.bfloat16), "b": torch.tensor(1.5), "c": torch.zeros(0, 4), "d": torch.arange(5, dtype=torch.int32)}
    entries = [(k, {torch.bfloat16: "BF16", torch.float32: "F32", torch.int32: "I32"}[v.dtype], tuple(v.shape)) for k, v in tensors.items()]
    with StreamingWriter(str(tmp_path / "w.safetensors"), entries, {"x": "y"}) as writer:
        for key, value in tensors.items():
            writer.write(key, value)
        writer.finish()
    loaded = load_file(str(tmp_path / "w.safetensors"))
    for key, value in tensors.items():
        assert torch.equal(loaded[key], value)


def test_exact_dora_merge_with_zero_padded_columns(tmp_path):
    """FIBO 2.0 pads its MLP with zero columns whose DoRA magnitude is 0; a later LoRA still adds to them."""
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    weight = base["blocks.0.mlp.fc2.weight"].clone()
    weight[:, -4:] = 0
    base["blocks.0.mlp.fc2.weight"] = weight
    save_file(base, str(tmp_path / "padded.safetensors"))
    module = {"blocks.0.mlp.fc2": MODULES["blocks.0.mlp.fc2"]}
    dora = _lora(tmp_path / "d.safetensors", module, seed=1, dora="input")
    dora["lora_unet_blocks_0_mlp_fc2.dora_scale"][:, -4:] = 0
    save_file(dora, str(tmp_path / "d.safetensors"))
    plain = _lora(tmp_path / "p.safetensors", module, seed=2)
    items = [("base", str(tmp_path / "padded.safetensors"), 100.0), ("lora", str(tmp_path / "d.safetensors"), 100.0),
             ("lora", str(tmp_path / "p.safetensors"), 60.0)]
    merged, _ = _merge(tmp_path, items, output_kind="lora")
    weights = {"blocks.0.mlp.fc2.weight": weight}
    expected = _apply_lora_file(_apply_lora_file(weights, dora, 1.0), plain, 0.6)["blocks.0.mlp.fc2.weight"]
    got = _apply_lora_file(weights, merged)["blocks.0.mlp.fc2.weight"]
    assert torch.isfinite(got).all() and _close(got, expected, 1e-5)
    assert float(expected[:, -4:].abs().max()) > 0  # the plain LoRA did write into the padded columns


def test_text_encoder_layers_are_left_out_of_a_model_with_a_warning(tmp_path):
    base = _base(tmp_path / "base.safetensors", dtype=torch.float32)
    lora = _lora(tmp_path / "a.safetensors", {"blocks.0.mlp.fc1": MODULES["blocks.0.mlp.fc1"]})
    g = torch.Generator().manual_seed(4)
    lora.update({"lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight": torch.randn(4, 8, generator=g),
                 "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_up.weight": torch.randn(8, 4, generator=g)})
    save_file(lora, str(tmp_path / "a.safetensors"))
    merged, result = _merge(tmp_path, [("base", str(tmp_path / "base.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0)])
    assert any("text-encoder layers left out" in w for w in result.warnings)
    assert _close(merged["blocks.0.mlp.fc1.weight"], _comfy_lora(base["blocks.0.mlp.fc1.weight"], lora, "lora_unet_blocks_0_mlp_fc1", 1.0))


def test_lora_output_keeps_every_slice_of_a_fused_tensor(tmp_path):
    """q / k / v (or Qwen-Image 2.1's gate / up halves) on one fused checkpoint tensor stay three layers in a merged LoRA."""
    g = torch.Generator().manual_seed(0)
    sd = {"layers.0.proj.qkv.weight": torch.randn(24, 8, generator=g), "shared_block_modulation.weight": torch.randn(8, 8, generator=g)}
    save_file(sd, str(tmp_path / "moss.safetensors"))
    modules = {f"layers.0.proj.{part}": (8, (8,)) for part in "qkv"}
    first = _lora(tmp_path / "a.safetensors", modules, seed=1, dora="input")
    second = _lora(tmp_path / "b.safetensors", modules, seed=2)
    items = [("base", str(tmp_path / "moss.safetensors"), 100.0), ("lora", str(tmp_path / "a.safetensors"), 100.0), ("lora", str(tmp_path / "b.safetensors"), 50.0)]
    merged, _ = _merge(tmp_path, items, output_kind="lora")
    assert {k.split(".")[0] for k in merged} == {f"lora_unet_layers_0_proj_{p}" for p in "qkv"}
    for index, part in enumerate("qkv"):
        rows = sd["layers.0.proj.qkv.weight"][index * 8:(index + 1) * 8]
        name = f"lora_unet_layers_0_proj_{part}"
        expected = _comfy_lora(_comfy_lora(rows, first, name, 1.0), second, name, 0.5)
        assert _close(_comfy_lora(rows, merged, name, 1.0), expected, 2e-5), part


def test_z_image_renamed_layers_map_to_the_comfy_file(tmp_path):
    g = torch.Generator().manual_seed(0)
    sd = {"layers.0.attention.qkv.weight": torch.randn(24, 8, generator=g), "layers.0.attention.out.weight": torch.randn(8, 8, generator=g),
          "final_layer.linear.weight": torch.randn(4, 8, generator=g)}
    save_file(sd, str(tmp_path / "z.safetensors"))
    modules = {"layers.0.attention.to_q": (8, (8,)), "layers.0.attention.to_out.0": (8, (8,)), "all_final_layer.2-1.linear": (4, (8,))}
    names = {"all_final_layer.2-1.linear": "lora_unet_all_final_layer_2-1_linear"}
    lora = _lora(tmp_path / "z_lora.safetensors", modules, names=names)
    merged, _ = _merge(tmp_path, [("base", str(tmp_path / "z.safetensors"), 100.0), ("lora", str(tmp_path / "z_lora.safetensors"), 100.0)])
    assert _close(merged["layers.0.attention.out.weight"], _comfy_lora(sd["layers.0.attention.out.weight"], lora, "lora_unet_layers_0_attention_to_out_0", 1.0))
    assert _close(merged["final_layer.linear.weight"], _comfy_lora(sd["final_layer.linear.weight"], lora, "lora_unet_all_final_layer_2-1_linear", 1.0))
    q = _comfy_lora(sd["layers.0.attention.qkv.weight"][:8], lora, "lora_unet_layers_0_attention_to_q", 1.0)
    assert _close(merged["layers.0.attention.qkv.weight"][:8], q) and torch.equal(merged["layers.0.attention.qkv.weight"][8:], sd["layers.0.attention.qkv.weight"][8:])


def test_randomized_svd_of_large_layers_matches_the_exact_cut(monkeypatch):
    monkeypatch.setattr(engine, "DENSE_SVD_LIMIT", 128)
    g = torch.Generator().manual_seed(0)
    delta = torch.randn(600, 40, generator=g) @ torch.randn(40, 500, generator=g) + 0.05 * torch.randn(600, 500, generator=g)
    up, down, error = engine._dense_svd(delta, 16)
    exact = torch.linalg.svdvals(delta)
    best = float(exact[16:].norm() / exact.norm())
    assert up.shape == (600, 16) and down.shape == (16, 500)
    got = float((delta - up @ down).norm() / delta.norm())
    assert got <= best * 1.02 and abs(error - got) < 1e-3 * max(got, 1e-6) + 1e-4
