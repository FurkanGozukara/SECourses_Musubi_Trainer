import ast
import io
import sys
from pathlib import Path

import musubi_tuner_gui.model_quantizer_gui as model_quantizer_gui
import pytest

from musubi_tuner_gui.common_gui import utf8_subprocess_options
from musubi_tuner_gui.model_quantizer_gui import (
    MODEL_PRESET_NONE,
    MODEL_PRESET_OTHER_CHOICES,
    MODEL_PRESET_PRIMARY_CHOICES,
    FLUX_KLEIN_INT4_POLICY_PATH,
    FLUX_KLEIN_INT8_POLICY_PATH,
    PRESET_FLUX_KLEIN_INT4_HQ,
    PRESET_FLUX_KLEIN_INT8_HQ,
    PRESET_INT8_CONVROT_HQ,
    PRESET_W4A4,
    PRESET_W6A8,
    QUALITY_PRESET_CHOICES,
    QUANT_FORMAT_CHOICES,
    QUANT_FORMAT_INT8,
    QUANT_FORMAT_W4A4,
    QUANT_FORMAT_W6A8,
    WORKFLOW_QUANTIZE,
    ModelQuantizer,
    _combined_preset_settings,
    _model_preset_filters,
    _model_preset_label,
    _model_preset_value,
)


LTX_2_3_LABEL = "LTX 2.3 (INT8 ConvRot Learned HQ)"
LTX_2_5_LABEL = "LTX 2.5"


def _flag_value(command, flag):
    return command[command.index(flag) + 1]


def test_ltx_2_3_hq_is_a_distinct_primary_model_preset():
    assert _model_preset_label("ltx2_3") == LTX_2_3_LABEL
    assert _model_preset_value(LTX_2_3_LABEL) == "ltx2_3"
    assert LTX_2_3_LABEL in MODEL_PRESET_PRIMARY_CHOICES

    # Preserve the legacy combined preset and its stored label.
    assert _model_preset_value("LTX (2 / 2.3)") == "ltxv2"
    assert _model_preset_value(MODEL_PRESET_NONE) == MODEL_PRESET_NONE


@pytest.mark.parametrize(
    "preset,precision,policy_path",
    [
        (PRESET_FLUX_KLEIN_INT8_HQ, "int8", FLUX_KLEIN_INT8_POLICY_PATH),
        (PRESET_FLUX_KLEIN_INT4_HQ, "int4", FLUX_KLEIN_INT4_POLICY_PATH),
    ],
)
def test_flux_klein_measured_presets_use_the_dedicated_compiler(preset, precision, policy_path):
    effective, params = _combined_preset_settings("flux_klein", preset)
    params.update(
        {
            "workflow": WORKFLOW_QUANTIZE,
            "model_preset": "flux_klein",
            "model_filters": {"flux_klein": True},
        }
    )
    quantizer = ModelQuantizer(headless=True, config=None)
    output = quantizer._default_output_name("FLUX-2-Klein-Base-9b.safetensors", params)
    command = quantizer._build_command("FLUX-2-Klein-Base-9b.safetensors", output, params)

    assert effective == preset
    assert output.endswith(f"-comfy-{precision}-convrot-hq-measured.safetensors")
    assert "--flux-klein-convrot-hq" in command
    assert _flag_value(command, "--flux-klein-precision") == precision
    assert _flag_value(command, "--flux-klein-policy") == policy_path
    assert _flag_value(command, "--flux-klein-scale-search") == "absmax"
    assert _flag_value(command, "--flux-klein-w4-activation") == "int8"
    assert _flag_value(command, "--flux-klein-int4-layout") == "w4a8"
    assert _flag_value(command, "--flux-klein-int4-group-size") == "16"
    assert "--int8" not in command
    assert "--convrot" not in command


def test_ltx_2_5_is_a_primary_model_preset_with_an_intelligent_layer_filter():
    assert _model_preset_label("ltx2_5") == LTX_2_5_LABEL
    assert _model_preset_value(LTX_2_5_LABEL) == "ltx2_5"
    assert LTX_2_5_LABEL in MODEL_PRESET_PRIMARY_CHOICES
    assert LTX_2_5_LABEL not in MODEL_PRESET_OTHER_CHOICES
    assert _model_preset_filters("ltx2_5") == {"ltx2_5"}

    effective_preset, settings = _combined_preset_settings(
        "ltx2_5",
        None,
        use_model_default_preset=True,
    )

    assert effective_preset == PRESET_INT8_CONVROT_HQ
    assert settings["workflow"] == WORKFLOW_QUANTIZE


def test_upstream_qwen_vlm_is_exposed_as_one_canonical_primary_preset():
    label = "Qwen VLM (Qwen3.5 and newer)"

    assert label in MODEL_PRESET_PRIMARY_CHOICES
    assert label not in MODEL_PRESET_OTHER_CHOICES
    assert "qwen_vlm" not in MODEL_PRESET_OTHER_CHOICES
    assert "Qwen3.5 Text/Multimodal" not in MODEL_PRESET_OTHER_CHOICES
    assert _model_preset_value("qwen35") == "qwen_vlm"
    assert _model_preset_value("Qwen3.5 Text/Multimodal") == "qwen_vlm"
    assert _model_preset_filters("qwen35") == {"qwen_vlm", "generic_text"}
    assert _model_preset_filters(label) == {"qwen_vlm", "generic_text"}

    command = ModelQuantizer(headless=True, config=None)._build_command(
        "qwen-vlm.safetensors",
        "qwen-vlm-int8.safetensors",
        {
            "workflow": WORKFLOW_QUANTIZE,
            "model_preset": "qwen_vlm",
            "model_filters": {
                name: True for name in _model_preset_filters(label)
            },
            "quant_format": QUANT_FORMAT_INT8,
        },
    )
    assert "--qwen_vlm" in command
    assert "--generic_text" in command
    assert "--qwen35" not in command


def test_ltx_2_3_hq_resolves_the_learned_fixed_convrot_recipe():
    effective_preset, settings = _combined_preset_settings(
        "ltx2_3",
        None,
        use_model_default_preset=True,
    )

    assert effective_preset == PRESET_INT8_CONVROT_HQ
    assert settings["quant_format"] == QUANT_FORMAT_INT8
    assert settings["comfy_quant"] is True
    assert settings["scaling_mode"] == "row"
    assert settings["block_size"] == 128
    assert settings["convrot"] is True
    assert settings["convrot_group_size"] == 256
    assert settings["dynamic_convrot"] is False
    assert settings["simple"] is False
    assert settings["calib_samples"] == 2048
    assert settings["optimizer"] == "prodigy"
    assert settings["num_iter"] == 2000
    assert settings["lr"] == 1.0
    assert settings["lr_schedule"] == "adaptive"
    assert settings["lr_factor"] == 0.965
    assert settings["lr_cooldown"] == 1
    assert settings["top_p"] == 0.2
    assert settings["min_k"] == 128
    assert settings["max_k"] == 1280
    assert settings["scale_optimization"] == "fixed"
    assert settings["scale_refinement_rounds"] == 1
    assert settings["full_matrix"] is False
    assert settings["full_precision_matrix_mult"] is False
    assert settings["low_memory"] is True
    assert settings["save_quant_metadata"] is True
    assert _model_preset_filters("ltx2_3") == {"ltx2_3"}


def test_ltx_2_3_hq_command_uses_native_convrot_and_ignores_layer_config():
    _, params = _combined_preset_settings(
        "ltx2_3",
        None,
        use_model_default_preset=True,
    )
    params.update(
        {
            "workflow": WORKFLOW_QUANTIZE,
            "model_preset": "ltx2_3",
            "model_filters": {"ltx2_3": True},
            "layer_config_path": "stale-layer-config.json",
            "layer_config_fullmatch": True,
        }
    )

    command = ModelQuantizer(headless=True, config=None)._build_command(
        "ltx-2.3-22b-distilled-1.1.safetensors",
        "ltx-2.3-22b-distilled-1.1-int8-convrot-hq.safetensors",
        params,
    )

    assert "--comfy_quant" in command
    assert "--int8" in command
    assert "--convrot" in command
    assert _flag_value(command, "--convrot-group-size") == "256"
    assert _flag_value(command, "--scaling_mode") == "row"
    assert _flag_value(command, "--block_size") == "128"
    assert _flag_value(command, "--calib_samples") == "2048"
    assert _flag_value(command, "--optimizer") == "prodigy"
    assert _flag_value(command, "--num_iter") == "2000"
    assert _flag_value(command, "--scale-refinement") == "1"
    assert _flag_value(command, "--scale-optimization") == "fixed"
    assert "--ltx2_3" in command
    assert "--simple" not in command
    assert "--dynamic-convrot" not in command
    assert "--layer-config" not in command
    assert "--fullmatch" not in command


def test_ltx_2_5_model_preset_uses_the_specialized_video_tuned_converter():
    quantizer = ModelQuantizer(headless=True, config=None)
    input_path = "ltx-2.5-22b-dev-transformer-bf16.safetensors"
    params = {
        "workflow": WORKFLOW_QUANTIZE,
        "model_preset": "ltx2_5",
        "model_filters": {"ltx2_5": True},
        "verbose": "NORMAL",
    }

    output_path = quantizer._default_output_name(input_path, params)
    command = quantizer._build_command(input_path, output_path, params)

    assert output_path.endswith(
        "ltx-2.5-22b-dev-transformer-comfy-int8-convrot-hq-22gb-video.safetensors"
    )
    assert "--ltx25-convrot-hq" in command
    assert _flag_value(command, "--ltx25-variant") == "auto"
    assert _flag_value(command, "--ltx25-recipe") == "video"
    assert "--int8" not in command
    assert "--convrot" not in command


def test_ltx_2_5_filter_can_be_disabled_for_manual_quantizer_settings():
    params = {
        "workflow": WORKFLOW_QUANTIZE,
        "model_preset": "ltx2_5",
        "model_filters": {"ltx2_5": False},
        "quant_format": QUANT_FORMAT_INT8,
        "comfy_quant": True,
        "scaling_mode": "row",
        "convrot": True,
        "convrot_group_size": 256,
    }

    command = ModelQuantizer(headless=True, config=None)._build_command(
        "ltx-2.5-22b-dev-transformer-bf16.safetensors",
        "manual-int8.safetensors",
        params,
    )

    assert "--ltx25-convrot-hq" not in command
    assert "--int8" in command
    assert "--convrot" in command


def test_manual_no_model_preset_keeps_custom_layer_config_without_model_filter():
    command = ModelQuantizer(headless=True, config=None)._build_command(
        "model.safetensors",
        "model-int8.safetensors",
        {
            "workflow": WORKFLOW_QUANTIZE,
            "model_preset": MODEL_PRESET_NONE,
            "model_filters": {},
            "quant_format": QUANT_FORMAT_INT8,
            "layer_config_path": "custom-layer-config.json",
            "layer_config_fullmatch": True,
        },
    )

    assert "--int8" in command
    assert _flag_value(command, "--layer-config") == "custom-layer-config.json"
    assert "--fullmatch" in command
    assert "--ltx2_3" not in command


def test_output_dtype_policy_is_forwarded_to_upstream_converter():
    command = ModelQuantizer(headless=True, config=None)._build_command(
        "model.safetensors",
        "model-int8.safetensors",
        {
            "workflow": WORKFLOW_QUANTIZE,
            "model_preset": MODEL_PRESET_NONE,
            "model_filters": {},
            "quant_format": QUANT_FORMAT_INT8,
            "output_dtype": "float16",
            "preserve_layers": r"(?:embed|final).*weight$",
        },
    )

    assert _flag_value(command, "--output-dtype") == "float16"
    assert _flag_value(command, "--preserve-layers") == r"(?:embed|final).*weight$"


def test_utf8_subprocess_options_override_host_locale_without_mutating_input():
    original_env = {
        "PYTHONIOENCODING": "cp1252",
        "PYTHONUTF8": "0",
        "KEEP_ME": "yes",
    }

    options = utf8_subprocess_options(original_env)

    assert original_env["PYTHONIOENCODING"] == "cp1252"
    assert options["text"] is True
    assert options["encoding"] == "utf-8"
    assert options["errors"] == "replace"
    assert options["env"]["PYTHONIOENCODING"] == "utf-8:backslashreplace"
    assert options["env"]["PYTHONUTF8"] == "1"
    assert options["env"]["KEEP_ME"] == "yes"


def test_progress_output_survives_non_utf8_console(monkeypatch):
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", errors="strict")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stream)
        ModelQuantizer._write_stdout(f"progress {chr(0x258F)}")

    assert buffer.getvalue() == b"progress \\u258f"


def test_all_gui_text_subprocesses_declare_a_non_throwing_decoder():
    gui_root = Path(model_quantizer_gui.__file__).parent
    missing_policy = []

    for source_path in gui_root.glob("*.py"):
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if not isinstance(node.func.value, ast.Name) or node.func.value.id != "subprocess":
                continue

            keyword_values = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
            if node.func.attr == "Popen":
                stdout = keyword_values.get("stdout")
                captures_stdout = (
                    isinstance(stdout, ast.Attribute)
                    and isinstance(stdout.value, ast.Name)
                    and stdout.value.id == "subprocess"
                    and stdout.attr == "PIPE"
                )
                if not captures_stdout:
                    continue
                uses_shared_policy = any(
                    keyword.arg is None
                    and isinstance(keyword.value, ast.Call)
                    and isinstance(keyword.value.func, ast.Name)
                    and keyword.value.func.id == "utf8_subprocess_options"
                    for keyword in node.keywords
                )
                if not uses_shared_policy:
                    missing_policy.append(f"{source_path.name}:{node.lineno}")
            elif node.func.attr == "run":
                text_mode = isinstance(keyword_values.get("text"), ast.Constant) and keyword_values["text"].value is True
                captures_output = (
                    isinstance(keyword_values.get("capture_output"), ast.Constant)
                    and keyword_values["capture_output"].value is True
                )
                if text_mode and captures_output and "errors" not in keyword_values:
                    missing_policy.append(f"{source_path.name}:{node.lineno}")

    assert missing_policy == []


@pytest.mark.parametrize(
    "config",
    [None, object()],
    ids=["manual-no-config", "config-driven"],
)
def test_run_command_decodes_utf8_and_invalid_bytes_from_real_subprocess(monkeypatch, config):
    monkeypatch.setattr(model_quantizer_gui, "save_executed_script", lambda **_kwargs: None)
    command = [
        sys.executable,
        "-c",
        "import sys; sys.stdout.buffer.write(b'Optimizing (AdaRound-prodigy-adaptive): 1%|\\xe2\\x96\\x8f| 16/2000\\nNative byte: \\xff\\n')",
    ]

    output, return_code = ModelQuantizer(headless=True, config=config)._run_command(
        command,
        "single_process",
        "UTF-8 subprocess regression",
    )

    assert return_code == 0
    assert output.splitlines() == [
        f"Optimizing (AdaRound-prodigy-adaptive): 1%|{chr(0x258F)}| 16/2000",
        f"Native byte: {chr(0xFFFD)}",
    ]


def _converter_args(command):
    """Parse a GUI command with the converter's own parser: an unknown flag or a bad choice exits."""
    from convert_to_quant.cli.main import get_parser

    parser = get_parser()
    known = {option for action in parser._actions for option in action.option_strings}
    flags = [part for part in command if part.startswith("--")]
    assert [flag for flag in flags if flag not in known] == []
    return parser.parse_args(command[command.index("-i"):])


def _params(model_preset, preset, **extra):
    _, params = _combined_preset_settings(model_preset, preset)
    params.update(
        workflow=WORKFLOW_QUANTIZE,
        model_preset=model_preset,
        model_filters={name: True for name in _model_preset_filters(model_preset)},
        chunk_budget=model_quantizer_gui.DEFAULT_CHUNK_BUDGET,
    )
    params.update(extra)
    return params


@pytest.fixture
def no_krea2_config_file(monkeypatch):
    monkeypatch.setattr(model_quantizer_gui, "_write_krea2_layer_config_for_params", lambda _params: "krea2.json")


def test_every_model_and_quality_preset_builds_a_command_the_converter_accepts(no_krea2_config_file):
    quantizer = ModelQuantizer(headless=True, config=None)
    for model in [MODEL_PRESET_NONE, *model_quantizer_gui.MODEL_FILTERS]:
        for preset in QUALITY_PRESET_CHOICES:
            params = _params(model, preset, oom_cpu_fallback=True, oom_fallback_simple=True)
            assert quantizer._validate_quantization_params({**params, "optimizer": "adamw"}) is None, (model, preset)
            args = _converter_args(quantizer._build_command("in.safetensors", "out.safetensors", params))
            if model not in (MODEL_PRESET_NONE, "ltx2_5") and not params.get("flux_klein_precision"):
                assert all(getattr(args, name) for name in _model_preset_filters(model)), (model, preset)


def test_every_checkbox_and_expert_flag_exists_in_the_converter():
    params = _params(MODEL_PRESET_NONE, PRESET_INT8_CONVROT_HQ)
    params.update(
        skip_inefficient_layers=True, full_precision_matrix_mult=True, include_input_scale=True, dynamic_convrot=True,
        custom_layers="a", exclude_layers="b", custom_type="int8", custom_block_size=128, custom_scaling_mode="row",
        custom_simple=True, custom_heur=True, custom_full_precision_mm=True, custom_convrot=True,
        custom_convrot_group_size=64, fallback_type="fp8", fallback_block_size=64, fallback_simple=True, full_matrix=True,
        no_normalize_scales=True, output_dtype="float16", preserve_layers="c", input_scales_path="s.json",
        layer_config_path="l.json", layer_config_fullmatch=True, verbose_pinned=True, oom_cpu_fallback=True,
    )
    args = _converter_args(ModelQuantizer(headless=True, config=None)._build_command("in.safetensors", "o.safetensors", params))
    assert args.chunk_budget == model_quantizer_gui.DEFAULT_CHUNK_BUDGET
    assert args.oom_cpu_fallback and not args.oom_fallback_simple


@pytest.mark.parametrize("workflow", sorted(v for k, v in vars(model_quantizer_gui).items() if k.startswith("WORKFLOW_")))
def test_every_workflow_builds_known_flags(workflow):
    params = _params(
        MODEL_PRESET_NONE, PRESET_W6A8, workflow=workflow, hp_filter="a", full_precision_mm=True, include_input_scale=True,
        scaled_fp8_marker=0, actcal_samples=8, actcal_percentile=99.0, actcal_lora="l", actcal_seed=1, actcal_device="cpu",
        remove_keys="a", add_keys="'b': true", quant_filter="c", tensor_scales_path="t",
    )
    _converter_args(ModelQuantizer(headless=True, config=None)._build_command("in.safetensors", "out.safetensors", params))


def test_default_chunk_budget_is_the_converters():
    from convert_to_quant.converters.base_converter import DEFAULT_CHUNK_ELEM_BUDGET

    assert model_quantizer_gui.DEFAULT_CHUNK_BUDGET == DEFAULT_CHUNK_ELEM_BUDGET


@pytest.mark.parametrize("model", ["krea2", "flux2", "ltx2_3", "minimaxh3"])
@pytest.mark.parametrize(
    "preset,quant_format,flag,name",
    [(PRESET_W6A8, QUANT_FORMAT_W6A8, "--w6a8", "w6a8"), (PRESET_W4A4, QUANT_FORMAT_W4A4, "--int4", "w4a4")],
)
def test_w6a8_and_w4a4_presets_never_carry_int8_convrot_settings(model, preset, quant_format, flag, name):
    params = _params(model, preset, convrot=True, dynamic_convrot=True, convrot_group_size=64)
    quantizer = ModelQuantizer(headless=True, config=None)
    command = quantizer._build_command("model.safetensors", "out.safetensors", params)

    assert params["quant_format"] == quant_format
    assert flag in command
    for absent in ("--int8", "--convrot", "--dynamic-convrot", "--convrot-group-size", "--block_size", "--layer-config"):
        assert absent not in command
    assert quantizer._default_output_name("model.safetensors", params) == f"model_simple_{name}mixed_convrot.safetensors"


@pytest.mark.parametrize("custom_type", ["w6a8", "int4"])
def test_custom_w6a8_and_w4a4_layers_leave_the_rotation_to_the_converter(custom_type):
    params = _params(
        MODEL_PRESET_NONE, PRESET_INT8_CONVROT_HQ, optimizer="adamw", custom_layers="blocks", custom_type=custom_type,
        custom_convrot=True, custom_convrot_group_size=5,
    )
    quantizer = ModelQuantizer(headless=True, config=None)
    assert quantizer._validate_quantization_params(params) is None
    command = quantizer._build_command("model.safetensors", "out.safetensors", params)
    assert _flag_value(command, "--custom-type") == custom_type
    assert "--custom-convrot" not in command and "--custom-convrot-group-size" not in command


def test_negative_chunk_budget_is_refused_before_the_run():
    message = ModelQuantizer(headless=True, config=None)._validate_quantization_params(
        _params(MODEL_PRESET_NONE, PRESET_W6A8, chunk_budget=-1)
    )
    assert "Chunk Budget" in message


def test_fallback_filter_list_names_every_filter_of_the_converter(monkeypatch):
    from convert_to_quant.constants import MODEL_FILTERS

    for module in ("convert_to_quant.constants", "convert_to_quant.convert_to_quant.constants"):
        monkeypatch.setitem(sys.modules, module, None)
    fallback = model_quantizer_gui._load_model_filters()
    assert set(MODEL_FILTERS) - set(fallback) == set()
    assert {name for name in MODEL_FILTERS if name not in model_quantizer_gui.MODEL_PRESET_DISPLAY_NAMES} <= {"qwen35"}


def _build_tab(monkeypatch, config=None):
    """Build the tab and return its open handler with the setting names and components it fills."""
    import gradio as gr

    from musubi_tuner_gui.class_gui_config import GUIConfig

    with gr.Blocks() as blocks:
        model_quantizer_gui.model_quantizer_tab(headless=True, config=config or GUIConfig())
    handlers = [fn for fn in blocks.fns.values() if getattr(fn.fn, "__name__", "") == "_open_configuration"]
    assert handlers
    return handlers[0]


def test_tab_builds_and_loads_presets_saved_before_the_new_settings(monkeypatch, tmp_path):
    handler = _build_tab(monkeypatch)
    names = handler.fn.__closure__[handler.fn.__code__.co_freevars.index("settings_names")].cell_contents
    components = handler.fn.__closure__[handler.fn.__code__.co_freevars.index("settings_components")].cell_contents
    assert len(names) == len(components) == len(set(names))
    labels = {name: component.label for name, component in zip(names, components)}
    assert labels["chunk_budget"].startswith("VRAM Chunk Budget")
    assert labels["oom_cpu_fallback"].startswith("CPU Fallback When")
    assert labels["oom_fallback_simple"].startswith("CPU Fallback: Simple")

    old_preset = tmp_path / "old.toml"
    old_preset.write_text(
        'workflow = "Quantize (FP8/INT8/NVFP4/MXFP8)"\nquant_format = "INT8"\nscaling_mode = "row"\nblock_size = 128\n'
        'preset = "INT8 ConvRot (Balanced / Native / Recommended)"\nnum_iter = 777\n',
        encoding="utf-8",
    )
    current = [getattr(component, "value", None) for component in components]
    result = handler.fn("open", False, str(old_preset), True, False, *current)
    loaded = dict(zip(names, result[2:]))
    assert len(result) == len(names) + 2
    assert loaded["workflow"] == WORKFLOW_QUANTIZE
    assert loaded["quant_format"] == QUANT_FORMAT_INT8
    assert loaded["num_iter"] == 777
    assert loaded["chunk_budget"] == model_quantizer_gui.DEFAULT_CHUNK_BUDGET
    assert loaded["oom_cpu_fallback"] is False


def test_shipped_defaults_file_holds_the_new_settings():
    import toml

    path = Path(model_quantizer_gui.__file__).parent.parent / "model_quantizer_defaults.toml"
    values = toml.load(path)["model_quantizer"]
    assert values["chunk_budget"] == model_quantizer_gui.DEFAULT_CHUNK_BUDGET
    assert values["oom_cpu_fallback"] is False and values["oom_fallback_simple"] is False
    assert values["quant_format"] in QUANT_FORMAT_CHOICES
    assert values["preset"] in QUALITY_PRESET_CHOICES
