"""Base models offered by the unified UI, grouped by category (Image / Video / Audio).

A ``ModelEntry`` is what the user picks as "base model". Several entries can share one trainer
backend: FLUX.2 Dev / Klein 9B / Klein 4B all use the FLUX trainer and differ only in the values
the entry fixes (``fixed``) and the preset folders it lists. ``locked_keys`` are settings the entry
fixes and therefore hides (the model card already made that choice).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .param_spec import FULL, LORA

IMAGE = "image"
VIDEO = "video"
AUDIO = "audio"
CATEGORIES = (IMAGE, VIDEO, AUDIO)
CATEGORY_TITLES = {IMAGE: "🖼️ Image Models", VIDEO: "🎬 Video Models", AUDIO: "🔊 Audio Models"}

MODE_LABELS = {LORA: "🎯 LoRA", FULL: "🧬 Fine-Tuning"}
MODE_DESCRIPTIONS = {
    LORA: "Small adapter file, fast to train, low VRAM. Best for characters, styles and products.",
    FULL: "Trains every weight of the base model (DreamBooth). Highest quality, needs more VRAM and disk.",
}


@dataclass(frozen=True)
class ModelEntry:
    key: str
    category: str
    name: str
    icon: str
    tagline: str
    backend: str  # legacy backend name, or "kohya:<model>"
    modes: tuple = (LORA, FULL)
    preset_folders: tuple = ()
    preset_subfolders: tuple = ()  # only list presets inside these sub-folders of the preset folders
    preset_preference: tuple = ()  # path fragments the GPU auto-pick prefers, in order
    fixed: dict = field(default_factory=dict)  # values the entry forces
    locked_keys: frozenset = frozenset()  # fixed keys hidden from the form
    choice_overrides: dict = field(default_factory=dict)  # key -> allowed choices for this entry
    default_overrides: dict = field(default_factory=dict)  # entry defaults on top of the backend's
    badges: tuple = ()
    model_folder: str = ""  # Training_Models_* folder under the install root (download target)
    download_bundles: tuple = ()  # (label, Download_Train_Models.py --model key) pairs

    @property
    def is_kohya(self) -> bool:
        return self.backend.startswith("kohya:")

    @property
    def kohya_model(self) -> str:
        return self.backend.split(":", 1)[1] if self.is_kohya else ""

    @property
    def card_label(self) -> str:
        return f"{self.icon} {self.name}"


ENTRIES: tuple[ModelEntry, ...] = (
    # ------------------------------------------------------------------ image models
    ModelEntry(
        "krea2",
        IMAGE,
        "Krea 2",
        "🎨",
        "Photoreal and artistic text-to-image. Optional Turbo DiT for fast preview samples.",
        "krea2",
        preset_folders=("Krea_2_Training_Configs",),
        fixed={"use_control_images": False},
        # LoRA always trains a bfloat16 DiT; fine-tuning derives it from Full BF16
        locked_keys=frozenset({"dit_dtype", "use_control_images", "training_adapter_path"}),
        badges=("Recommended",),
        model_folder="Training_Models_Krea_2",
        download_bundles=(("Krea 2 models", "krea2"),),
    ),
    ModelEntry(
        "krea2_turbo",
        IMAGE,
        "Krea 2 Turbo",
        "⚡",
        "LoRA on the 8-step Krea 2 Turbo with ostris' training adapter (ai-toolkit's recipe); samples at 8 steps, CFG 1.",
        "krea2",
        modes=(LORA,),
        preset_folders=("Krea_2_Turbo_Training_Configs",),
        fixed={"dit_variant": "turbo", "use_control_images": False},
        locked_keys=frozenset({"dit_dtype", "dit_variant", "use_control_images", "turbo_dit", "turbo_dit_cache"}),
        default_overrides={"sample_steps": 8, "sample_cfg_scale": 1.0},
        badges=("New",),
        model_folder="Training_Models_Krea_2",
        download_bundles=(("Krea 2 Turbo models", "krea2_turbo"),),
    ),
    ModelEntry(
        "krea2_edit",
        IMAGE,
        "Krea 2 Edit",
        "🖍️",
        "Krea 2 image editing with reference images (LoRA on Raw), fed the way ComfyUI's Krea 2 edit workflow does; runs on Turbo too.",
        "krea2",
        modes=(LORA,),
        preset_folders=("Krea_2_Edit_Training_Configs",),
        fixed={"use_control_images": True, "dit_variant": "raw"},
        locked_keys=frozenset({"dit_dtype", "use_control_images", "dit_variant", "training_adapter_path"}),
        badges=("New",),
        model_folder="Training_Models_Krea_2",
        download_bundles=(("Krea 2 models", "krea2"),),
    ),
    ModelEntry(
        "flux2_dev",
        IMAGE,
        "FLUX.2 Dev",
        "🌀",
        "Black Forest Labs FLUX.2 dev with the Mistral 3 text encoder. Top prompt adherence.",
        "flux",
        preset_folders=("FLUX_2_Training_Configs",),
        # FP8 for the text encoder is Klein-only: the classic tab forces it off for FLUX.2 dev
        fixed={"model_family": "FLUX.2", "model_version": "dev", "fp8_text_encoder": False, "caching_teo_fp8_text_encoder": False},
        locked_keys=frozenset({"model_family", "model_version", "fp8_text_encoder", "caching_teo_fp8_text_encoder"}),
        default_overrides={"sample_steps": 50, "sample_guidance_scale": 4.0},
        model_folder="Training_Models_FLUX_2_and_Klein",
        download_bundles=(("FLUX.2 Dev models", "flux2_dev"),),
    ),
    ModelEntry(
        "flux2_klein_9b",
        IMAGE,
        "FLUX.2 Klein 9B",
        "⚡",
        "Compact FLUX.2 Klein 9B (Qwen3 text encoder). Base or distilled 4-step variant.",
        "flux",
        preset_folders=("FLUX_Klein_9B_Training_Configs",),
        fixed={"model_family": "FLUX Klein"},
        locked_keys=frozenset({"model_family"}),
        choice_overrides={"model_version": (("klein-base-9b", "klein-base-9b"), ("klein-9b (distilled)", "klein-9b"))},
        default_overrides={"model_version": "klein-base-9b", "sample_steps": 50, "sample_guidance_scale": 4.0},
        model_folder="Training_Models_FLUX_2_and_Klein",
        download_bundles=(("FLUX.2 Klein 9B models", "flux_klein_9b"),),
    ),
    ModelEntry(
        "flux2_klein_4b",
        IMAGE,
        "FLUX.2 Klein 4B",
        "⚡",
        "Smallest FLUX.2 Klein (4B). Fast training on 8-12 GB GPUs.",
        "flux",
        preset_folders=("FLUX_Klein_4B_Training_Configs",),
        fixed={"model_family": "FLUX Klein"},
        locked_keys=frozenset({"model_family"}),
        choice_overrides={"model_version": (("klein-base-4b", "klein-base-4b"), ("klein-4b (distilled)", "klein-4b"))},
        default_overrides={"model_version": "klein-base-4b", "sample_steps": 50, "sample_guidance_scale": 4.0},
        model_folder="Training_Models_FLUX_2_and_Klein",
        download_bundles=(("FLUX.2 Klein 4B models", "flux_klein_4b"),),
    ),
    ModelEntry(
        "flux3_klein",
        IMAGE,
        "FLUX.3 Klein",
        "💫",
        "Black Forest Labs FLUX.3 Klein (5.4B) text-to-image with the Qwen3-VL 4B text encoder (LoRA).",
        "flux3_klein",
        modes=(LORA,),
        preset_folders=("FLUX_3_Klein_Training_Configs",),
        fixed={"use_control_images": False},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_FLUX_3_Klein",
        download_bundles=(("FLUX.3 Klein models", "flux3_klein"),),
    ),
    ModelEntry(
        "flux3_klein_edit",
        IMAGE,
        "FLUX.3 Klein Edit",
        "✏️",
        "FLUX.3 Klein image editing with reference images (LoRA); presets measured with one reference per image.",
        "flux3_klein",
        modes=(LORA,),
        preset_folders=("FLUX_3_Klein_Edit_Training_Configs",),
        fixed={"use_control_images": True},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_FLUX_3_Klein",
        download_bundles=(("FLUX.3 Klein models", "flux3_klein"),),
    ),
    ModelEntry(
        "moss_image",
        IMAGE,
        "MOSS-Image",
        "🌌",
        "OpenMOSS MOSS-Image (5B) with the Qwen3.5-9B text encoder; train on Base, use on Base or SFT (LoRA or full fine-tuning).",
        "moss_image",
        preset_folders=("MOSS_Image_Training_Configs",),
        # control images here are a colour / depth control adapter's maps; edit references train in MOSS-Image Edit
        fixed={"moss_edit": False},
        locked_keys=frozenset({"moss_edit", "moss_edit_kv_cache"}),
        badges=("New",),
        model_folder="Training_Models_MOSS_Image",
        download_bundles=(
            ("MOSS-Image Base models", "moss_image"),
            ("MOSS-Image SFT model", "moss_image_sft"),
            ("MOSS-Image BF16 text encoder", "moss_image_te_bf16"),
        ),
    ),
    ModelEntry(
        "moss_image_edit",
        IMAGE,
        "MOSS-Image Edit",
        "🪞",
        "MOSS-Image editing LoRAs with reference images, trained on MOSS-Image Base (ComfyUI: Text Encode MOSS-Image Edit).",
        "moss_image",
        modes=(LORA,),
        preset_folders=("MOSS_Image_Edit_Training_Configs",),
        fixed={"moss_edit": True, "use_control_images": True},
        locked_keys=frozenset({"moss_edit", "use_control_images", "control_maps_generate", "control_maps_depth_model",
                               "control_lr_ratio", "control_dropout", "control_caption_dropout"}),
        badges=("New",),
        model_folder="Training_Models_MOSS_Image",
        download_bundles=(
            ("MOSS-Image Base models", "moss_image"),
            ("MOSS-Image BF16 text encoder", "moss_image_te_bf16"),
        ),
    ),
    ModelEntry(
        "fibo2",
        IMAGE,
        "FIBO 2.0",
        "🧵",
        "Bria FIBO 2.0 (8.1B) text-to-image with the Qwen3-VL 4B text encoder, LoRA or fine-tuning on the Dev model.",
        "fibo2",
        preset_folders=("FIBO_2.0_Training_Configs",),
        fixed={"use_control_images": False},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_FIBO_2",
        download_bundles=(("FIBO 2.0 models", "fibo2"),),
    ),
    ModelEntry(
        "fibo2_edit",
        IMAGE,
        "FIBO 2.0 Edit",
        "🪡",
        "FIBO 2.0 image editing with reference images, LoRA on the Dev model as ai-toolkit trains it; loads on Edit-Turbo too.",
        "fibo2",
        modes=(LORA,),
        preset_folders=("FIBO_2.0_Edit_Training_Configs",),
        fixed={"use_control_images": True},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_FIBO_2",
        download_bundles=(("FIBO 2.0 models", "fibo2"),),
    ),
    ModelEntry(
        "minimax_h3_image",
        IMAGE,
        "MiniMax H3 Image",
        "🏔️",
        "MiniMax H3 Image: 6-step text-to-image made for large images, Qwen3-VL 32B text encoder; LoRA or fine-tuning.",
        "minimax_h3_image",
        preset_folders=("MiniMax_H3_Image_Training_Configs",),
        fixed={"use_control_images": False},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_MiniMax_H3_Image",
        download_bundles=(
            ("MiniMax H3 Image models", "minimax_h3_image"),
            ("MiniMax H3 Image BF16 DiT (fine-tuning)", "minimax_h3_image_bf16"),
            ("MiniMax H3 INT8 text encoder (optional)", "minimax_h3_int8_te"),
        ),
    ),
    ModelEntry(
        "minimax_h3_image_edit",
        IMAGE,
        "MiniMax H3 Image Edit",
        "🖌️",
        "MiniMax H3 Image editing LoRAs with reference images, each reference at its own size and shape.",
        "minimax_h3_image",
        modes=(LORA,),
        preset_folders=("MiniMax_H3_Image_Edit_Training_Configs",),
        fixed={"use_control_images": True},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_MiniMax_H3_Image",
        download_bundles=(
            ("MiniMax H3 Image models", "minimax_h3_image"),
            ("MiniMax H3 Image BF16 DiT (optional)", "minimax_h3_image_bf16"),
            ("MiniMax H3 INT8 text encoder (optional)", "minimax_h3_int8_te"),
        ),
    ),
    ModelEntry(
        "anima",
        IMAGE,
        "Anima",
        "🌸",
        "CircleStone Labs Anima (2B) for anime and illustration with the Qwen3-0.6B text encoder; LoRA or full fine-tuning on Anima-Base.",
        "anima",
        preset_folders=("Anima_Training_Configs",),
        fixed={"model_variant": "auto"},  # the file decides: a preset made here with a 2.9B file keeps it
        locked_keys=frozenset({"model_variant"}),
        badges=("New",),
        model_folder="Training_Models_Anima",
        download_bundles=(("Anima models", "anima"), ("Anima INT8 ConvRot DiT (optional)", "anima_int8")),
    ),
    ModelEntry(
        "anima_29b",
        IMAGE,
        "Anima 2.9B",
        "🌺",
        "Anima grown from 28 to 40 blocks by Gazingstars123 and trained on newer anime art; LoRA or full fine-tuning.",
        "anima",
        preset_folders=("Anima_2.9B_Training_Configs",),
        fixed={"model_variant": "2.9B"},
        locked_keys=frozenset({"model_variant"}),
        badges=("New",),
        model_folder="Training_Models_Anima",
        download_bundles=(("Anima 2.9B models", "anima_29b"), ("Anima 2.9B INT8 ConvRot DiT (optional)", "anima_29b_int8")),
    ),
    ModelEntry(
        "qwen_image",
        IMAGE,
        "Qwen Image",
        "🐉",
        "Qwen-Image (incl. 2512) and Qwen-Image-Edit 2509 / 2511 with control images.",
        "qwen_image",
        preset_folders=("Qwen_Training_Configs",),
        model_folder="Training_Models_Qwen",
        download_bundles=(("Qwen-Image", "qwen_image"), ("Qwen-Image 2512", "qwen_image_2512"), ("Qwen-Image-Edit Plus 2509", "qwen_image_edit_plus"), ("Qwen-Image-Edit 2511", "qwen_image_edit_2511")),
    ),
    ModelEntry(
        "qwen_image_21",
        IMAGE,
        "Qwen-Image 2.1",
        "✨",
        "Qwen-Image 2.1 with the Qwen3-VL 8B text encoder and RGBA VAE; editing via reference images.",
        "qwen_image_21",
        preset_folders=("Qwen_Image_2.1_Training_Configs",),
        fixed={"dit_variant": "base"},
        locked_keys=frozenset({"dit_variant", "training_adapter_path"}),
        badges=("New",),
        model_folder="Training_Models_Qwen_Image_2_1",
        download_bundles=(("Qwen-Image 2.1 models", "qwen_image_21"),),
    ),
    ModelEntry(
        "qwen_image_21_turbo",
        IMAGE,
        "Qwen-Image 2.1 Turbo",
        "⚡",
        "LoRA on the 8-step Qwen-Image 2.1 Turbo with ostris' training adapter (ai-toolkit's recipe); editing via reference images.",
        "qwen_image_21",
        modes=(LORA,),
        preset_folders=("Qwen_Image_2.1_Turbo_Training_Configs",),
        fixed={"dit_variant": "turbo"},
        locked_keys=frozenset({"dit_variant"}),
        default_overrides={"sample_steps": 8, "sample_cfg_scale": 1.0},
        badges=("New",),
        model_folder="Training_Models_Qwen_Image_2_1",
        download_bundles=(("Qwen-Image 2.1 Turbo models", "qwen_image_21_turbo"),),
    ),
    ModelEntry(
        "zimage_base",
        IMAGE,
        "Z-Image Base",
        "🧿",
        "Z-Image Base: quality-first 6B model, best for LoRAs that also work on Turbo.",
        "zimage",
        preset_folders=("Z_Image_Base_Training_Configs",),
        fixed={"zimage_variant": "base"},
        locked_keys=frozenset({"zimage_variant"}),
        default_overrides={"sample_cfg_scale": 4.0, "sample_steps": 25},
        model_folder="Training_Models_Z_Image",
        download_bundles=(("Z-Image Base models", "z_image_base"),),
    ),
    ModelEntry(
        "zimage_turbo",
        IMAGE,
        "Z-Image Turbo",
        "🚀",
        "Z-Image Turbo (distilled, 8-step) with the training adapter.",
        "zimage",
        preset_folders=("Z_Image_Turbo_Training_Configs",),
        fixed={"zimage_variant": "turbo"},
        locked_keys=frozenset({"zimage_variant"}),
        default_overrides={"sample_cfg_scale": 1.0, "sample_steps": 20},
        model_folder="Training_Models_Z_Image",
        download_bundles=(("Z-Image Turbo models", "z_image_turbo"),),
    ),
    ModelEntry(
        "ideogram4",
        IMAGE,
        "Ideogram 4",
        "🔤",
        "Ideogram 4 for typography, posters and design work.",
        "ideogram4",
        preset_folders=("Ideogram_4_Training_Configs",),
        model_folder="Training_Models_Ideogram_4",
        download_bundles=(("Ideogram 4 models", "ideogram4"),),
    ),
    ModelEntry(
        "ideogram46",
        IMAGE,
        "Ideogram 4.6",
        "🔠",
        "Ideogram 4.6 dev: sharper typography and design, 12-step samples without CFG.",
        "ideogram46",
        preset_folders=("Ideogram_4_6_Training_Configs",),
        fixed={"use_control_images": False},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_Ideogram_4_6",
        download_bundles=(("Ideogram 4.6 models", "ideogram46"),),
    ),
    ModelEntry(
        "ideogram46_edit",
        IMAGE,
        "Ideogram 4.6 Edit",
        "🖋️",
        "Ideogram 4.6 image editing with reference images (LoRA), fed the way Ideogram's 4.6 edit pipeline does.",
        "ideogram46",
        modes=(LORA,),
        preset_folders=("Ideogram_4_6_Edit_Training_Configs",),
        fixed={"use_control_images": True},
        locked_keys=frozenset({"use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_Ideogram_4_6",
        download_bundles=(("Ideogram 4.6 models", "ideogram46"),),
    ),
    ModelEntry(
        "hidream_o1",
        IMAGE,
        "HiDream-O1",
        "🌙",
        "HiDream-O1 pixel-space model (full or dev), text-to-image or image-to-image.",
        "hidream_o1",
        preset_folders=("HiDream_O1_Training_Configs",),
        badges=("New",),
        model_folder="Training_Models_HiDream_O1",
        download_bundles=(("HiDream-O1 Full", "hidream_o1"), ("HiDream-O1 Dev", "hidream_o1_dev")),
    ),
    ModelEntry(
        "ernie_image",
        IMAGE,
        "ERNIE-Image",
        "🧠",
        "Baidu ERNIE-Image text-to-image (LoRA).",
        "ernie_image",
        modes=(LORA,),
        preset_folders=("ERNIE_Image_Training_Configs",),
        badges=("New",),
        model_folder="Training_Models_ERNIE_Image",
        download_bundles=(("ERNIE-Image models", "ernie_image"),),
    ),
    ModelEntry(
        "mage_flow",
        IMAGE,
        "Mage-Flow",
        "🪄",
        "Microsoft Mage-Flow text-to-image (LoRA).",
        "mage_flow",
        modes=(LORA,),
        preset_folders=("Mage_Flow_Training_Configs",),
        fixed={"is_edit": False},
        locked_keys=frozenset({"is_edit"}),
        badges=("New",),
        model_folder="Training_Models_Mage_Flow",
        download_bundles=(("Mage-Flow models", "mage_flow"),),
    ),
    ModelEntry(
        "mage_flow_edit",
        IMAGE,
        "Mage-Flow Edit",
        "🖌️",
        "Mage-Flow image editing with reference (control) images (LoRA).",
        "mage_flow",
        modes=(LORA,),
        preset_folders=("Mage_Flow_Edit_Training_Configs",),
        fixed={"is_edit": True, "use_control_images": True},
        locked_keys=frozenset({"is_edit", "use_control_images"}),
        badges=("New",),
        model_folder="Training_Models_Mage_Flow",
        download_bundles=(("Mage-Flow Edit models", "mage_flow_edit"),),
    ),
    ModelEntry(
        "flux1_dev",
        IMAGE,
        "FLUX.1 Dev",
        "🔥",
        "FLUX.1 dev with the proven Kohya DreamBooth / LoRA recipes (kohya sd-scripts).",
        "kohya:flux1_dev",
        preset_folders=("FLUX_1_Dev_Training_Configs",),
        badges=("Kohya",),
        model_folder="Training_Models_FLUX_1",
        download_bundles=(("FLUX.1 Dev models", "flux1_dev"),),
    ),
    ModelEntry(
        "sdxl",
        IMAGE,
        "SDXL",
        "🏛️",
        "Stable Diffusion XL fine-tuning and LoRA (kohya sd-scripts), e.g. RealVisXL.",
        "kohya:sdxl",
        preset_folders=("SDXL_Training_Configs",),
        badges=("Kohya",),
        model_folder="Training_Models_SDXL",
        download_bundles=(("SDXL RealVis v5 model", "sdxl_realvis"),),
    ),
    # ------------------------------------------------------------------ video models
    ModelEntry(
        "wan22",
        VIDEO,
        "Wan 2.2",
        "🌊",
        "Wan 2.2 A14B dual-model (high + low noise): text-to-video, image-to-video and image LoRAs.",
        "wan",
        modes=(LORA,),
        preset_folders=("Wan22_Training_Configs",),
        preset_preference=("Text_To_Video",),
        choice_overrides={
            "task": (
                ("t2v-A14B · Text-to-Video (Wan 2.2 dual model)", "t2v-A14B"),
                ("i2v-A14B · Image-to-Video (Wan 2.2 dual model)", "i2v-A14B"),
            )
        },
        default_overrides={"task": "t2v-A14B"},
        model_folder="Training_Models_Wan",
        download_bundles=(("Wan 2.2 text-to-video models", "wan22_t2v"), ("Wan 2.2 image-to-video models", "wan22_i2v")),
    ),
    ModelEntry(
        "wan21",
        VIDEO,
        "Wan 2.1",
        "🌊",
        "Wan 2.1 14B / 1.3B: text-to-video, image-to-video, first-last-frame and Fun-Control.",
        "wan",
        modes=(LORA,),
        preset_folders=("Wan_21_Training_Configs",),
        choice_overrides={
            "task": (
                ("t2v-14B · Text-to-Video 14B", "t2v-14B"),
                ("t2v-1.3B · Text-to-Video 1.3B (faster)", "t2v-1.3B"),
                ("i2v-14B · Image-to-Video 14B", "i2v-14B"),
                ("t2i-14B · Text-to-Image 14B", "t2i-14B"),
                ("flf2v-14B · First-Last-Frame-to-Video 14B", "flf2v-14B"),
                ("t2v-1.3B-FC · Fun-Control 1.3B", "t2v-1.3B-FC"),
                ("t2v-14B-FC · Fun-Control 14B", "t2v-14B-FC"),
                ("i2v-14B-FC · Image-to-Video Fun-Control 14B", "i2v-14B-FC"),
            )
        },
        default_overrides={"task": "t2v-14B"},
        model_folder="Training_Models_Wan",
        download_bundles=(
            ("Wan 2.1 text-to-video models", "wan21_t2v"),
            ("Wan 2.1 text-to-video 1.3B models", "wan21_t2v_1_3b"),
            ("Wan 2.1 image-to-video 480p models", "wan21_i2v_480p"),
            ("Wan 2.1 image-to-video 720p models", "wan21_i2v_720p"),
            ("Wan 2.1 first-last-frame models", "wan21_flf2v"),
            ("Wan 2.1 Fun-Control 1.3B models", "wan21_fun_control_1_3b"),
            ("Wan 2.1 Fun-Control 14B models", "wan21_fun_control_14b"),
        ),
    ),
    ModelEntry(
        "ltx25",
        VIDEO,
        "LTX 2.5",
        "🎬",
        "Lightricks LTX 2.5 (22B) video or joint audio + video, DoRA / LoRA and full fine-tuning.",
        "ltx2",
        preset_folders=("LTX_2.5_Training_Configs",),
        # the Gemma 3 fields belong to LTX 2.3 (their download folder would otherwise pre-fill them here)
        fixed={"ltx_version": "2.5", "gemma_safetensors": "", "gemma_root": ""},
        locked_keys=frozenset({"ltx_version", "gemma_safetensors", "gemma_root"}),
        choice_overrides={"ltx2_mode": (("Video only", "video"), ("Audio + Video", "av"))},
        # an LTX 2.3 checkpoint picked here stops at start-up instead of training as 2.5 (the trainer's own 2.5 default);
        # the Gemma 4 text encoder cached on the GPU as a whole peaked at 30.8 GiB, streamed layer by layer at 5.2 GiB (Linux)
        default_overrides={"ltx2_mode": "video", "ltx_version_check_mode": "error", "caching_teo_low_vram": True},
        badges=("New", "🔊 Audio"),
        model_folder="Training_Models_LTX_2_5",
        download_bundles=(("LTX 2.5 models", "ltx25"), ("LTX 2.5 Pre-Trained transformer", "ltx25_pt")),
    ),
    ModelEntry(
        "ltx23",
        VIDEO,
        "LTX 2.3",
        "🎬",
        "Lightricks LTX 2.3 (22B) video or joint audio + video, LoRA and full fine-tuning.",
        "ltx2",
        preset_folders=("LTX_2.3_Training_Configs",),
        locked_keys=frozenset({"ltx2_text_encoder_checkpoint", "ltx2_video_vae", "ltx2_audio_vae", "ltx25_variant"}),
        choice_overrides={"ltx2_mode": (("Video only", "video"), ("Audio + Video", "av")), "ltx_version": (("2.3", "2.3"), ("2.0", "2.0"))},
        default_overrides={"ltx2_mode": "video"},
        badges=("🔊 Audio",),
        model_folder="Training_Models_LTX_2",
        download_bundles=(("LTX 2.3 models", "ltx2"), ("LTX 2.3 Gemma full text encoder", "ltx2_gemma_full")),
    ),
    ModelEntry(
        "minimax_h3",
        VIDEO,
        "MiniMax H3",
        "🎞️",
        "MiniMax H3 video + audio from clips, images only or both (T2VA, first/last-frame and reference modes), DoRA / LoRA and full fine-tuning.",
        "minimax_h3",
        preset_folders=("MiniMax_H3_Training_Configs",),
        badges=("🔊 Audio",),
        model_folder="Training_Models_MiniMax_H3",
        download_bundles=(("MiniMax H3 models", "minimax_h3"), ("MiniMax H3 BF16 transformer + training adapter", "minimax_h3_bf16"), ("MiniMax H3 INT8 text encoder", "minimax_h3_int8_te"),
                          ("MiniMax H3 Ref2VA", "minimax_h3_ref2va"), ("MiniMax H3 Ref2VA BF16 + training adapter", "minimax_h3_ref2va_bf16"),
                          ("FastH3 Omni (Ref2VA in 8 steps) + training adapter", "minimax_h3_fasth3_omni")),
    ),
    ModelEntry(
        "kandinsky6",
        VIDEO,
        "Kandinsky 6",
        "🎥",
        "Kandinsky 6 video + audio (text or text+image to audio-video), LoRA or full fine-tuning.",
        "kandinsky6",
        preset_folders=("Kandinsky_6_Training_Configs",),
        # speech to video is its own model: the Kandinsky S2V card
        locked_keys=frozenset({"text_encoder_omni", "caching_teo_low_vram"}),
        choice_overrides={"task": (("t2av", "t2av"), ("ti2av", "ti2av"), ("r2av", "r2av"))},
        badges=("New", "🔊 Audio"),
        model_folder="Training_Models_Kandinsky_6",
        download_bundles=(("Kandinsky 6 Lite models", "kandinsky6_lite"),),
    ),
    ModelEntry(
        "kandinsky_s2v",
        VIDEO,
        "Kandinsky S2V",
        "🗣️",
        "Kandinsky S2V 1.0: a talking video from a reference image, speech and a prompt (LoRA).",
        "kandinsky6",
        modes=(LORA,),
        preset_folders=("Kandinsky_S2V_Training_Configs",),
        fixed={"task": "s2v", "fp8_base": False, "fp8_scaled": False, "compile": False},
        locked_keys=frozenset({
            "task", "fp8_base", "fp8_scaled", "compile", "audio_vae", "vocoder", "text_encoder_qwen", "max_reference_slots", "independent_time",
            "audio_loss_weight", "video_only", "ref_drop_prob", "ref_guidance_scale", "audio_vae_scaling_factor", "max_length",
            "caching_teo_quantized_qwen", "ref_pad_value", "caching_latent_max_references",
        }),
        default_overrides={
            "scheduler_scale": 10.0, "num_frames": 125, "dataset_resolution_width": 768, "dataset_resolution_height": 512,
            "sample_width": 768, "sample_height": 512, "sample_num_frames": 125, "sample_steps": 49, "sample_cfg_scale": 3.0,
        },
        badges=("New", "🔊 Audio"),
        model_folder="Training_Models_Kandinsky_6",
        download_bundles=(("Kandinsky S2V Lite models", "kandinsky_s2v_lite"), ("Kandinsky S2V Pro transformer", "kandinsky_s2v_pro")),
    ),
    # ------------------------------------------------------------------ audio models
    ModelEntry(
        "ltx25_audio",
        AUDIO,
        "LTX 2.5 Audio",
        "🎵",
        "Audio-only DoRA / LoRA or fine-tune on the LTX 2.5 audio branch (speech, music, sound effects).",
        "ltx2",
        preset_folders=("LTX_2.5_Audio_Training_Configs",),
        fixed={"ltx2_mode": "audio", "ltx_version": "2.5", "gemma_safetensors": "", "gemma_root": ""},
        locked_keys=frozenset({"ltx2_mode", "ltx_version", "gemma_safetensors", "gemma_root"}),
        default_overrides={"lora_target_preset": "audio", "sample_audio_only": True, "ltx_version_check_mode": "error",
                           "caching_teo_low_vram": True},
        badges=("New",),
        model_folder="Training_Models_LTX_2_5",
        download_bundles=(("LTX 2.5 models", "ltx25"), ("LTX 2.5 Pre-Trained transformer", "ltx25_pt")),
    ),
    ModelEntry(
        "ltx23_audio",
        AUDIO,
        "LTX 2.3 Audio",
        "🎵",
        "Audio-only LoRA / fine-tune on the LTX 2.3 audio branch (speech, music, sound effects).",
        "ltx2",
        preset_folders=("LTX_2.3_Audio_Training_Configs",),
        fixed={"ltx2_mode": "audio"},
        locked_keys=frozenset({"ltx2_mode", "ltx2_text_encoder_checkpoint", "ltx2_video_vae", "ltx2_audio_vae", "ltx25_variant"}),
        choice_overrides={"ltx_version": (("2.3", "2.3"), ("2.0", "2.0"))},
        default_overrides={"lora_target_preset": "audio", "sample_audio_only": True},
        model_folder="Training_Models_LTX_2",
        download_bundles=(("LTX 2.3 models", "ltx2"),),
    ),
)

ENTRY_BY_KEY: dict[str, ModelEntry] = {entry.key: entry for entry in ENTRIES}
DEFAULT_ENTRY = {IMAGE: "krea2", VIDEO: "wan22", AUDIO: "ltx23_audio"}


def entries_for(category: str) -> list[ModelEntry]:
    return [entry for entry in ENTRIES if entry.category == category]


def get_entry(key: str) -> ModelEntry:
    return ENTRY_BY_KEY[key]


def backends_for(category: str) -> list[str]:
    return list(dict.fromkeys(entry.backend for entry in entries_for(category)))
