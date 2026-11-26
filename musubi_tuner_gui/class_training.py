import gradio as gr

from .class_gui_config import GUIConfig


LEGACY_SDPA_INFO = (
    "Leave off (recommended) to let SDPA use PyTorch's fused kernel or a verified external FlashAttention backend "
    "when the native kernel is unavailable. Enable to force the older, usually slower PyTorch SDPA path. This only "
    "applies when Use SDPA is enabled. Automatic mode falls back to PyTorch SDPA if FlashAttention cannot import, is "
    "unsupported by the GPU, or fails a CUDA forward/backward training probe."
)


def create_legacy_sdpa_checkbox(config: GUIConfig, *, visible: bool = True) -> gr.Checkbox:
    return gr.Checkbox(
        label="Use Legacy PyTorch SDPA",
        info=LEGACY_SDPA_INFO,
        value=bool(config.get("use_legacy_sdpa", False)),
        visible=visible,
    )


class TrainingSettings:
    def __init__(
        self,
        headless: bool,
        config: GUIConfig,
        supported_attention: set[str] | None = None,
        checkpoint_skip_backend: str | None = None,
    ) -> None:
        self.config = config
        self.headless = headless
        self.supported_attention = supported_attention
        # trainer name for the partial gradient checkpointing field (checkpoint_skip.BLOCK_COUNTS); None: no field
        self.checkpoint_skip_backend = checkpoint_skip_backend
        self.gradient_checkpointing_skip_blocks = None

        # Initialize the UI components
        self.initialize_ui_components()

    def initialize_ui_components(self) -> None:
        with gr.Row():
            self.sdpa = gr.Checkbox(
                label="Use SDPA for CrossAttention",
                value=self.config.get("sdpa", False),
                visible=self.supported_attention is None or "sdpa" in self.supported_attention,
                info="Use PyTorch SDPA attention (torch>=2.0).",
            )

            self.flash_attn = gr.Checkbox(
                label="FlashAttention",
                info="Use FlashAttention for CrossAttention",
                value=self.config.get("flash_attn", False),
                visible=self.supported_attention is None or "flash_attn" in self.supported_attention,
            )

            self.sage_attn = gr.Checkbox(
                label="SageAttention",
                info="Use SageAttention for CrossAttention",
                value=self.config.get("sage_attn", False),
                visible=self.supported_attention is None or "sage_attn" in self.supported_attention,
            )

            self.xformers = gr.Checkbox(
                label="xformers",
                info="Use xformers for CrossAttention",
                value=self.config.get("xformers", False),
                visible=self.supported_attention is None or "xformers" in self.supported_attention,
            )

            self.split_attn = gr.Checkbox(
                label="Split Attention",
                info="Use Split Attention for CrossAttention",
                value=self.config.get("split_attn", False),
            )

            self.use_legacy_sdpa = create_legacy_sdpa_checkbox(
                self.config,
                visible=self.supported_attention is None or "sdpa" in self.supported_attention,
            )

        with gr.Row():
            self.max_train_steps = gr.Number(
                label="Max Training Steps",
                info="Maximum number of training steps",
                value=self.config.get("max_train_steps", 1600),
                interactive=True,
                
            )

            self.max_train_epochs = gr.Number(
                label="Max Training Epochs",
                info="Optional. Overrides max_train_steps when set.",
                value=self.config.get("max_train_epochs", None),
            )

            self.max_data_loader_n_workers = gr.Number(
                label="Max DataLoader Workers",
                info='Lower values reduce RAM usage and speed up epoch start',
                value=self.config.get("max_data_loader_n_workers", 8),
                interactive=True,
            )

            self.persistent_data_loader_workers = gr.Checkbox(
                label="Persistent DataLoader Workers",
                info='Keep DataLoader workers alive between epochs',
                value=self.config.get("persistent_data_loader_workers", False),
            )

        with gr.Row():
            self.seed = gr.Number(
                label="Random Seed for Training",
                info="Optional: set a fixed seed for reproducibility",
                value=self.config.get("seed", None),
            )

            self.gradient_checkpointing = gr.Checkbox(
                label="Enable Gradient Checkpointing",
                info="Enable gradient checkpointing for memory savings",
                value=self.config.get("gradient_checkpointing", False),
            )

            self.gradient_checkpointing_cpu_offload = gr.Checkbox(
                label="Gradient Checkpointing CPU Offload",
                info="Offload activations to CPU when using gradient checkpointing. Reduces VRAM at the cost of speed",
                value=self.config.get("gradient_checkpointing_cpu_offload", False),
            )

            if self.checkpoint_skip_backend:
                from .checkpoint_skip import KEY, slider

                self.gradient_checkpointing_skip_blocks = slider(self.checkpoint_skip_backend, self.config.get(KEY, 0))

            self.gradient_accumulation_steps = gr.Number(
                label="Gradient Accumulation Steps",
                info="Number of steps to accumulate gradients before backward pass",
                value=self.config.get("gradient_accumulation_steps", 1),
                interactive=True,
            )

        
        # Add full precision training options
        with gr.Row():
            self.full_bf16 = gr.Checkbox(
                label="Full BF16 Training",
                info="[EXPERIMENTAL] Stores gradients in BF16 instead of FP32. Saves ~30% VRAM but may cause training instability. Requires mixed_precision='bf16'. Monitor loss carefully.",
                value=self.config.get("full_bf16", False),
            )

            
            self.full_fp16 = gr.Checkbox(
                label="Full FP16 Training", 
                info="[EXPERIMENTAL] Stores gradients in FP16 instead of FP32. Saves ~30% VRAM but has a higher risk of gradient underflow. Requires mixed_precision='fp16' and careful learning-rate tuning.",
                value=self.config.get("full_fp16", False),
            )

        with gr.Row():
            self.logging_dir = gr.Textbox(
                label="Logging Directory",
                placeholder="Directory for TensorBoard logs",
                value=self.config.get("logging_dir", ""),
                info="Required when log_with is tensorboard or all.",
            )

            self.log_with = gr.Dropdown(
                label="Logging Tool",
                info="Select the logging tool to use. (none) = no logging",
                choices=[("(none)", ""), ("tensorboard", "tensorboard"), ("wandb", "wandb"), ("all", "all")],
                allow_custom_value=True,
                value=self.config.get("log_with", ""),
                interactive=True,
            )

        with gr.Row():
            self.log_prefix = gr.Textbox(
                label="Log Directory Prefix",
                placeholder="Prefix for each log directory",
                value=self.config.get("log_prefix", ""),
                info="Optional. Prefix for generated log directories.",
            )

            self.log_tracker_name = gr.Textbox(
                label="Log Tracker Name",
                placeholder="Name of the tracker used for logging",
                value=self.config.get("log_tracker_name", ""),
                info="Optional. Custom tracker name shown in logs.",
            )

        with gr.Row():
            self.wandb_run_name = gr.Textbox(
                label="WandB Run Name",
                placeholder="Name of the specific WandB session",
                value=self.config.get("wandb_run_name", ""),
                info="Optional. Run name shown in WandB.",
            )

            self.wandb_api_key = gr.Textbox(
                label="WandB API Key",
                placeholder="Optional: Specify WandB API key to log in before training",
                value=self.config.get("wandb_api_key", ""),
                info="Optional. If set, logs in before training.",
            )

        with gr.Row():
            self.log_tracker_config = gr.Textbox(
                label="Log Tracker Config",
                placeholder="Path to the tracker config file for logging",
                value=self.config.get("log_tracker_config", ""),
                info="Optional. Path to a tracker config file.",
            )

            self.log_config = gr.Checkbox(
                label="Log Training Configuration",
                info="Log the training configuration to the logging directory",
                value=self.config.get("log_config", False),
            )

        with gr.Row():
            self.ddp_timeout = gr.Number(
                label="DDP Timeout (minutes)",
                info="Set DDP timeout in minutes (None for default)",
                value=self.config.get("ddp_timeout", None),
            )

            self.ddp_gradient_as_bucket_view = gr.Checkbox(
                label="Enable Gradient as Bucket View for DDP",
                value=self.config.get("ddp_gradient_as_bucket_view", False),
                info="DDP optimization: use gradient_as_bucket_view.",
            )

            self.ddp_static_graph = gr.Checkbox(
                label="Enable Static Graph for DDP",
                value=self.config.get("ddp_static_graph", False),
                info="DDP optimization for static graphs.",
            )
