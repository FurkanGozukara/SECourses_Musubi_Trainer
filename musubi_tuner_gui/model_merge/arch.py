"""Architecture knowledge: the fused / split layers whose LoRA names are not checkpoint keys, and a readable name.

Every rule only adds names the checkpoint does not have as tensors of its own, and checks shapes, so all rules are
applied to every checkpoint (a wrongly picked model family in the UI cannot change a merge). Each rule was checked
against the trainer's own model loader on the real checkpoint (``dont_upload/merge_system`` harness).
"""

from __future__ import annotations

from .keymap import alias_rule, fused_rows_rule, ltx_rule, sdxl_text_encoder_2_rule

RULES = (
    # LTX 2.3 / 2.5: lora_unet_model_<path> (the trainer's LTX2Wrapper) and the renamed video text connector
    ltx_rule,
    # MOSS-Image: the released files fuse each block's q / k / v (layers.N.proj.qkv); the trainer splits them into
    # proj.q / proj.k / proj.v (moss_model.split_fused_qkv: chunk(3) in that order) and its LoRA names those layers
    fused_rows_rule(".proj.qkv.weight", (".proj.q", ".proj.k", ".proj.v")),
    # Qwen-Image 2.1 (ComfyUI file): img_mlp.gate_up is split into gate_layer (first half) and proj (second half)
    # (qwen_image_21_model.canonical_weight_hook: chunk(2) in that order)
    fused_rows_rule(".img_mlp.gate_up.weight", (".img_mlp.gate_layer", ".img_mlp.proj")),
    # Z-Image (ComfyUI file): attention.qkv -> to_q / to_k / to_v (chunk(3)), attention.out -> attention.to_out.0,
    # and the renames of zimage_model.load_zimage_model's replace_keys table
    fused_rows_rule(".attention.qkv.weight", (".attention.to_q", ".attention.to_k", ".attention.to_v")),
    alias_rule(".attention.out.", ".attention.to_out.0."),
    alias_rule("final_layer.linear", "all_final_layer.2-1.linear"),
    alias_rule("final_layer.adaLN_modulation", "all_final_layer.2-1.adaLN_modulation"),
    alias_rule("x_embedder.", "all_x_embedder.2-1."),
    # SDXL single-file checkpoints: kohya names the OpenCLIP bigG text encoder's layers as Hugging Face CLIP layers
    sdxl_text_encoder_2_rule,
)

# (tensor that identifies the family, readable name), most specific first
SIGNATURES = (
    ("model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight", "LTX 2.x (audio + video bundle)"),
    ("model.diffusion_model.patchify_proj.weight", "LTX 2.x"),
    ("patchify_proj.weight", "LTX 2.x transformer"),
    ("shared_block_modulation.weight", "MOSS-Image"),
    ("blocks.0.attn.qkv_proj.weight", "MiniMax H3"),
    ("double_blocks.0.img_attn.qkv.weight", "FLUX"),
    ("blocks.0.self_attn.q.weight", "Wan"),
    ("model.diffusion_model.blocks.0.self_attn.q.weight", "Wan"),
    ("conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight", "SDXL"),
    ("model.diffusion_model.input_blocks.0.0.weight", "Stable Diffusion (UNet)"),
)


def rules_for(model: str, infos: dict) -> tuple:
    return RULES


def describe_architecture(model: str, checkpoint) -> str:
    """A readable family name: the registry entry picked in the UI, else one recognized from the tensor names."""
    name = ""
    if model:
        try:
            from ..unified.registry import ENTRY_BY_KEY

            entry = ENTRY_BY_KEY.get(model)
            if entry is not None:
                name = entry.name
        except Exception:
            name = ""
    if not name:
        for key, label in SIGNATURES:
            if key in checkpoint.infos:
                name = label
                break
    return name
