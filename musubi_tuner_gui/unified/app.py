"""The unified SECourses Musubi Trainer UI: Image / Video / Audio Models, Tools, Version History."""

from __future__ import annotations

import html
import time

import gradio as gr

from ..custom_logging import setup_logging
from . import presets as P
from .backends import install_quiet_toasts
from .registry import AUDIO, CATEGORY_TITLES, IMAGE, VIDEO
from .runner import install_runner
from .workspace import Workspace

log = setup_logging()

APP_VERSION = "V41.5 · Live Block Swap"


def _hero() -> str:
    gpu = P.detected_gpu()
    gpu_chip = f"🎮 {html.escape(gpu[0])} · {gpu[1]:g} GB" if gpu else "🎮 No NVIDIA GPU detected"
    return f"""
    <div class="app-hero ud-hero">
        <div class="app-hero-left">
            <div class="app-hero-badge">{APP_VERSION}</div>
            <div>
                <h1>SECourses <span class="grad">Musubi Trainer</span></h1>
                <p>One trainer for image, video and audio models — pick a base model, choose LoRA or Fine-Tuning,
                and start from a GPU preset measured for your card.</p>
            </div>
        </div>
        <div class="ud-hero-right">
            <span class="ud-chip">{gpu_chip}</span>
            <a class="app-hero-link" href="https://www.patreon.com/posts/137551634" target="_blank" rel="noopener">⭐ Patreon Guide &amp; Support</a>
        </div>
    </div>
    """


def _tools_tab(headless: bool, config_manager) -> None:
    from ..image_captioning_gui import image_captioning_tab
    from ..image_preprocessing_gui import image_preprocessing_tab
    from ..lora_convert_gui import lora_convert_tab
    from ..lora_ema_gui import lora_ema_tab
    from ..lora_extractor_gui import lora_extractor_tab
    from ..model_merge.ui import model_merge_tab
    from ..model_quantizer_gui import model_quantizer_tab

    with gr.Tabs(elem_classes=["model-tabs", "tools-tabs"]):
        with gr.Tab("🏷️ Image Captioning"):
            image_captioning_tab(headless=headless, config=config_manager.get_config_for_tab("image_captioning"))
        with gr.Tab("🖼️ Image Preprocessing"):
            image_preprocessing_tab(headless=headless, config=config_manager.get_config_for_tab("image_preprocessing"))
        with gr.Tab("🧮 Model Quantizer") as quantizer_tab:
            quantizer_timer = model_quantizer_tab(headless=headless, config=config_manager.get_config_for_tab("model_quantizer"))
        # the queue timer only runs during a conversion; one tick on opening shows a conversion still running after a
        # page reload (idle ticks stop it again)
        quantizer_tab.select(lambda: gr.Timer(active=True), outputs=[quantizer_timer], queue=False, show_progress="hidden")
        with gr.Tab("✂️ LoRA Extractor"):
            lora_extractor_tab(headless=headless, config=None)
        with gr.Tab("🧬 Model Merger"):
            model_merge_tab(headless=headless)
        with gr.Tab("📈 LoRA Post-Hoc EMA"):
            lora_ema_tab(headless=headless)
        with gr.Tab("🔁 LoRA Converter"):
            lora_convert_tab(headless=headless, config=None)


def quiet_hidden_progress(demo: gr.Blocks, sink) -> None:
    """Events that show no progress report it to ``sink`` instead of to all their outputs.

    Gradio sends a loading status to every component that was ever a progress target, on every event of the whole
    page, and searches the component tree for each one. The Model Merger's page-load event alone put 14 components
    on that list, and one Expand all in Version History 59: every later click on the page paid for them.
    """
    for fn in demo.fns.values():
        if fn.show_progress == "hidden" and not fn.show_progress_on:
            fn.show_progress_on = [sink]


def build_app(headless: bool = False, config_manager=None) -> gr.Blocks:
    install_quiet_toasts()
    install_runner()
    if config_manager is None:
        from ..class_tab_config_manager import TabConfigManager

        config_manager = TabConfigManager(config_file_path="./qwen_image_defaults.toml")

    started = time.time()
    demo = gr.Blocks(title="SECourses Musubi Trainer")
    workspaces: dict[str, Workspace] = {}
    with demo:
        # the first component of the page: Gradio searches it on every event (see quiet_hidden_progress)
        progress_sink = gr.HTML("", elem_classes=["ws-sink"])
        gr.HTML(_hero())
        with gr.Tabs(elem_id="main_tabs", elem_classes=["main-tabs"], selected=P.load_ui_state().get("last_category") or IMAGE) as main_tabs:
            tabs = {}
            for category in (IMAGE, VIDEO, AUDIO):
                with gr.Tab(CATEGORY_TITLES[category], id=category, elem_classes=["group-tab"]) as tab:
                    workspace = Workspace(category, headless=headless, progress_sink=progress_sink)
                    if workspace.entries:
                        workspace.build()
                        workspaces[category] = workspace
                    else:  # every trainer of this category failed to load (a broken install): the other tabs still work
                        gr.HTML(_unavailable_card(category))
                tabs[category] = tab
            with gr.Tab("🧰 Tools", id="tools", elem_classes=["group-tab"]) as tools_tab:
                _tools_tab(headless, config_manager)
            with gr.Tab("📜 Version History", id="version_history", elem_classes=["group-tab"]) as history_tab:
                from ..changelog_gui import version_history_tab

                gr.HTML(WHATS_NEW_HTML)
                version_history_tab(headless=headless, config=None)

        # ------------------------------------------------------------ remember the open tab
        all_tabs = [*tabs.items(), ("tools", tools_tab), ("version_history", history_tab)]

        def remember_tab(tab_id: str):
            def remember(trigger):
                if trigger != "load":  # Gradio itself selects the first tab when a page opens
                    P.update_ui_state(last_category=tab_id)

            return remember

        for tab_id, tab in all_tabs:
            tab.select(
                remember_tab(tab_id),
                inputs=[progress_sink],
                js=USER_ACTION_JS,
                queue=False,
                show_progress="hidden",
                show_progress_on=[progress_sink],
            )

        def restore_tab():
            """A reload opens the tab used last (``selected`` above is fixed when the app starts)."""
            remembered = P.load_ui_state().get("last_category")
            return gr.Tabs(selected=remembered if remembered in dict(all_tabs) else IMAGE)

        demo.load(restore_tab, outputs=[main_tabs], queue=False, show_progress="hidden", show_progress_on=[progress_sink])

        # ------------------------------------------------------------ page load: re-apply the remembered selection
        def restorer(workspace: Workspace):
            def restore(request: gr.Request = None):
                return workspace.restore(request)

            return restore

        for workspace in workspaces.values():
            demo.load(
                restorer(workspace),
                outputs=workspace.apply_outputs,
                show_progress="hidden",
                show_progress_on=[workspace.progress_sink],
            )
        # No unload hook: Gradio can report an unload for a page that is still open (a reconnect after
        # sleep), and a forgotten session mirror would then skip updates that browser still needs. Each
        # workspace keeps at most MAX_SESSIONS mirrors and drops the least recently used.
    quiet_hidden_progress(demo, progress_sink)
    log.info(f"Unified UI built in {time.time() - started:.1f} s ({sum(len(ws.fields) for ws in workspaces.values())} shared settings)")
    return demo


# Selecting a tab with a click or a key press carries the browser's user activation; the select Gradio
# fires on its own when a page opens does not (it must not overwrite the remembered tab).
USER_ACTION_JS = "(v) => (navigator.userActivation && !navigator.userActivation.isActive) ? 'load' : 'user'"


def _unavailable_card(category: str) -> str:
    title = html.escape(CATEGORY_TITLES[category])
    return (
        f'<div class="ud-banner ud-banner-warn">⚠️ The trainers of {title} could not be loaded — the console log shows why. '
        "Running the installer / update again usually repairs a broken install. The other tabs work normally.</div>"
    )


WHATS_NEW_HTML = """
<div class="ud-whatsnew">
  <h3>✨ V41 — MiniMax H3 Image &amp; Edit, Anima 2.9B, Kandinsky S2V, Automagic5 &amp; W6A8</h3>
  <ul>
    <li><b>🔁 New in V41.1: change Blocks to Swap while a training is paused</b> — press ⏸️ Pause, type another number beside ▶️ Resume, and the LoRA training continues with it: more blocks when VRAM runs high, fewer when there is room.</li>
    <li><b>⏸️ New in V41.3: full fine-tuning can pause, resume and change Blocks to Swap too</b> — every button of the Run control panel now works for every model the app can fine-tune.</li>
    <li><b>🔁 New in V41.4</b> — a resumed fine-tuning of Qwen Image, Qwen-Image 2.1, Z-Image and HiDream-O1 continues at its step instead of starting over, and Pause checks the free RAM first.</li>
    <li><b>📝 New in V41.5</b> — a sample prompt the model cannot use is reported when you press Start, not after the caching.</li>
    <li><b>⚡ New in V41.2</b> — SDXL trains with Compile (DoRA 1.8x faster steps), LTX LoRA combines H2D-only block swap with activation CPU offload (our 8 GB LTX 2.3 preset trains twice as fast with it), and Qwen Image trains with 59 swapped blocks.</li>
    <li><b>🎨 New models &amp; presets (510 total in 37 folders)</b> — <b>MiniMax H3 Image</b> &amp; <b>Edit</b>, <b>Anima 2.9B</b>, <b>Kandinsky S2V</b> speech-to-video, and <b>MiniMax H3</b> photo &amp; full fine-tuning presets (55 downloader bundles).</li>
    <li><b>⚡ Automagic5 &amp; Model Quantizer</b> — new <b>Automagic5</b> adaptive optimizer (LoRA &amp; full fine-tuning), plus <b>W6A8</b> &amp; experimental <b>W4A4</b> quantization across 43 model profiles and 17 quality presets.</li>
    <li><b>🛡️ Reliability fixes</b> — safer <code>.partial</code> checkpoint saves, exact single-GPU LoRA resume, Wan 2.2 ConvRot INT8 support, and LTX reload &amp; Kandinsky 6 cut-cache fixes.</li>
  </ul>
</div>
"""
