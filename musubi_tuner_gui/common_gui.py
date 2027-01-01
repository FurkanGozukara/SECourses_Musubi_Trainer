try:
    from tkinter import filedialog, Tk
except ImportError:
    pass
# from easygui import msgbox, ynbox
from typing import Optional
from .custom_logging import setup_logging

import os
import re
import gradio as gr
import sys
import shlex
import json
import math
import shutil
import subprocess
import tempfile
import toml
from pathlib import Path

# Set up logging
log = setup_logging()

folder_symbol = "\U0001f4c2"  # 📂
refresh_symbol = "\U0001f504"  # 🔄
save_style_symbol = "\U0001f4be"  # 💾
document_symbol = "\U0001F4C4"  # 📄

scriptdir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))

SUBPROCESS_TEXT_ENCODING = "utf-8"
SUBPROCESS_TEXT_ERRORS = "replace"
SUBPROCESS_PYTHONIOENCODING = "utf-8:backslashreplace"

if os.name == "nt":
    scriptdir = scriptdir.replace("\\", "/")


PORTABLE_MODEL_PATH_KEYS = frozenset(
    {
        "base_weights",
        "clip",
        "clip_vision",
        "dit",
        "dit_high_noise",
        "gemma_safetensors",
        "ltx2_checkpoint",
        "ltx2_text_encoder_checkpoint",
        "ltx2_video_vae",
        "ltx2_audio_vae",
        "network_weights",
        "t5",
        "text_encoder",
        "training_adapter_path",
        "turbo_dit",
        "unconditional_dit",
        "vae",
        "video_vae",
        "audio_vae",
        # Kandinsky 6 snapshot folders
        "vocoder",
        "text_encoder_qwen",
        "text_encoder_clip",
        "text_encoder_omni",
    }
)


def _training_model_directories() -> list[Path]:
    """Return explicitly configured and distribution-local model folders."""
    candidates: list[Path] = []
    configured_root = os.environ.get("MUSUBI_TRAINING_MODELS_DIR", "").strip()
    if configured_root:
        candidates.append(Path(os.path.expandvars(os.path.expanduser(configured_root))))
    else:
        install_root = Path(scriptdir).resolve()
        candidates.extend((install_root, install_root.parent))

    model_directories: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            expanded = (
                [candidate]
                if candidate.name.startswith("Training_Models")
                else list(candidate.glob("Training_Models*"))
            )
        except OSError:
            continue
        for directory in expanded:
            try:
                resolved = directory.resolve()
            except OSError:
                resolved = directory
            identity = os.path.normcase(str(resolved))
            if identity not in seen and resolved.is_dir():
                seen.add(identity)
                model_directories.append(resolved)
    return model_directories


def resolve_portable_model_path(value):
    """Relocate a missing preset model path by its unique local filename.

    Shipped presets are often created on a different Windows/Linux machine.
    Existing paths are never changed, and an ambiguous filename is never
    guessed. The resolved value is returned to the GUI, so the backend cannot
    silently use a path different from the one displayed to the user.
    """
    if not isinstance(value, str):
        return value

    original = value
    expanded = os.path.expandvars(os.path.expanduser(value.strip().strip('"\'')))
    if not expanded:
        return original
    try:
        if Path(expanded).exists():
            return original
    except (OSError, ValueError):
        pass

    parts = [part for part in expanded.replace("\\", "/").split("/") if part]
    filename = parts[-1] if parts else ""
    if not filename:
        return original

    matches: list[Path] = []
    # A relative path ("Training_Models_Qwen/x.safetensors", "../Training_Models_Qwen/x.safetensors") is
    # relative to the install folder or the app folder, wherever the app was started from.
    if not os.path.isabs(expanded) and not re.match(r"^[A-Za-z]:", expanded) and not expanded.startswith(("/", "\\")):
        install_root = Path(scriptdir).resolve()
        for base in (install_root.parent, install_root):
            candidate = Path(os.path.normpath(os.path.join(str(base), *parts)))
            try:
                if candidate.exists():
                    matches.append(candidate)
                    break
            except (OSError, ValueError):
                continue

    directories = _training_model_directories()
    # A path inside a Training_Models* folder of any machine (Windows, Linux, another drive): the part below
    # that folder, inside the same-named folder here.
    if not matches:
        anchor = next((index for index in range(len(parts) - 2, -1, -1) if parts[index].casefold().startswith("training_models")), None)
        if anchor is not None:
            for directory in directories:
                if directory.name.casefold() != parts[anchor].casefold():
                    continue
                candidate = directory.joinpath(*parts[anchor + 1:])
                try:
                    if candidate.exists():
                        matches.append(candidate)
                except (OSError, ValueError):
                    continue
    # Snapshot folders (e.g. Kandinsky 6 Diffusers) repeat generic names such as "vae" or
    # "diffusion_pytorch_model.safetensors", so first try the longest tail of the original path.
    for tail_length in (3, 2) if not matches else ():
        if len(parts) < tail_length:
            continue
        tail = Path(*parts[-tail_length:])
        for directory in directories:
            candidate = directory / tail
            try:
                if candidate.exists():
                    matches.append(candidate)
            except OSError:
                continue
        if matches:
            break

    filename_folded = filename.casefold()
    if not matches:
        for directory in directories:
            try:
                matches.extend(
                    path
                    for path in directory.rglob("*")
                    if path.is_file() and path.name.casefold() == filename_folded
                )
            except OSError:
                continue

    unique_matches = {
        os.path.normcase(str(path.resolve())): path.resolve() for path in matches
    }
    if len(unique_matches) != 1:
        if len(unique_matches) > 1:
            log.warning("Cannot relocate ambiguous model filename '%s'.", filename)
        return original

    relocated = str(next(iter(unique_matches.values()))).replace("\\", "/")
    log.info("Relocated missing preset model path '%s' to '%s'.", original, relocated)
    return relocated


def resolve_portable_model_value(key: str, value):
    """Apply portable model relocation to scalar or list-valued model fields."""
    if key not in PORTABLE_MODEL_PATH_KEYS:
        return value
    if isinstance(value, list):
        return [resolve_portable_model_path(item) for item in value]
    return resolve_portable_model_path(value)

# Make the backend's src-layout package importable when the GUI is launched
# directly instead of through an editable installation.
musubi_tuner_dir = os.path.join(scriptdir, "musubi-tuner")
musubi_src_dir = os.path.join(musubi_tuner_dir, "src")
sys.path.insert(0, musubi_src_dir)
sys.path.insert(0, musubi_tuner_dir)

from musubi_tuner.torch_compile_toolchain import ensure_compile_environment  # noqa: E402

# define a list of substrings to search for v2 base models
V2_BASE_MODELS = [
    "stabilityai/stable-diffusion-2-1-base/blob/main/v2-1_512-ema-pruned",
    "stabilityai/stable-diffusion-2-1-base",
    "stabilityai/stable-diffusion-2-base",
]

# define a list of substrings to search for v_parameterization models
V_PARAMETERIZATION_MODELS = [
    "stabilityai/stable-diffusion-2-1/blob/main/v2-1_768-ema-pruned",
    "stabilityai/stable-diffusion-2-1",
    "stabilityai/stable-diffusion-2",
]

# define a list of substrings to v1.x models
V1_MODELS = [
    "CompVis/stable-diffusion-v1-4",
    "runwayml/stable-diffusion-v1-5",
]

# define a list of substrings to search for SDXL base models
SDXL_MODELS = [
    "stabilityai/stable-diffusion-xl-base-1.0",
    "stabilityai/stable-diffusion-xl-refiner-1.0",
]

# define a list of substrings to search for
ALL_PRESET_MODELS = V2_BASE_MODELS + V_PARAMETERIZATION_MODELS + V1_MODELS + SDXL_MODELS

ENV_EXCLUSION = ["COLAB_GPU", "RUNPOD_POD_ID"]


def _looks_like_local_resume_path(value: str) -> bool:
    if not isinstance(value, str):
        return False

    value = os.path.expandvars(os.path.expanduser(value.strip()))
    if not value:
        return False

    # Hugging Face repo specs use forward slashes. Any backslash is a strong
    # local-path signal, especially on Windows.
    if "\\" in value:
        return True

    # Handle absolute and explicitly relative local paths across platforms.
    return bool(
        re.match(r"^[A-Za-z]:[\\/]", value)
        or os.path.isabs(value)
        or value.startswith(("./", ".\\", "../", "..\\", "/", "\\\\"))
        or value.startswith(("~/", "~\\"))
        or os.path.exists(value)
    )


def strip_path_text(value) -> str:
    """'  "C:\\data\\set"  ' -> 'C:\\data\\set': Explorer's "Copy as path" wraps paths in quotes."""
    text = str(value if value is not None else "").strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


# keys whose values are paths in every tab (besides *_dir / *_path / *_folder / *_file keys)
_PATH_KEYS = {
    "dit", "dit_high_noise", "vae", "text_encoder", "text_encoder1", "text_encoder2", "t5", "clip",
    "network_weights", "dataset_config", "sample_prompts", "resume", "log_tracker_config",
    "ltx2_checkpoint", "gemma_root", "gemma_safetensors", "video_vae", "audio_vae", "vocoder",
    "text_encoder_qwen", "text_encoder_clip", "h3_guidance_loss_uncond_cache", "image_encoder",
    "ltx2_text_encoder_checkpoint", "ltx2_video_vae", "ltx2_audio_vae",
}


def is_path_parameter(name: str) -> bool:
    return name in _PATH_KEYS or name.endswith(("_dir", "_path", "_folder", "_file"))


def strip_path_parameters(parameters):
    """Clean surrounding quotes/whitespace from every path-like string parameter (list of (name, value))."""
    return [
        (name, strip_path_text(value) if isinstance(value, str) and is_path_parameter(name) else value)
        for name, value in parameters
    ]


def split_path_list(value) -> list[str]:
    """Paths typed into one textbox: one per line, ';'-separated, or space-separated with quotes around paths
    that contain spaces. A single existing path is kept whole even when it contains spaces."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [text for text in (strip_path_text(item) for item in value) if text]
    paths: list[str] = []
    segments = re.split(r"[\r\n;]+", str(value))
    for segment in segments:
        whole = strip_path_text(segment)
        if not whole:
            continue
        # one path per line / per ';' entry; space-separated lists only when no such separator was used
        if len(segments) > 1 or os.path.exists(whole) or not any(ch.isspace() for ch in whole):
            paths.append(whole)
            continue
        try:
            parts = shlex.split(segment, posix=False)
        except ValueError:
            parts = segment.split()
        paths.extend(text for text in (strip_path_text(part) for part in parts) if text)
    return paths


def split_float_list(value) -> list[float]:
    """1, 1.0, "1.0", "1 0.5", "1;0.5", "1,0.5", [1, "0.5"] -> list of floats (unparsable items are dropped).

    A lone comma between digits is a decimal comma ("0,5" -> [0.5]), as typed with European number settings.
    """
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        tokens = [str(item) for item in value]
    else:
        tokens = [token for token in re.split(r"[\s;]+", str(value).strip()) if token]
    numbers: list[float] = []
    for token in tokens:
        parts = [token.replace(",", ".")] if re.fullmatch(r"[+-]?\d+,\d+", token.strip()) else token.split(",")
        for part in parts:
            try:
                numbers.append(float(part))
            except (TypeError, ValueError):
                continue
    return numbers


def text_for_list(key: str, value) -> str:
    """A TOML list shown in one textbox, in the form the runtime parsers read back: base weight paths joined with
    "; " (split_path_list keeps each entry whole, spaces included), multipliers and argument lists with spaces."""
    if key == "base_weights":
        return "; ".join(strip_path_text(item) for item in value)
    if key == "base_weights_multiplier":
        return " ".join(f"{float(item):g}" if isinstance(item, (int, float)) else str(item) for item in value)
    return " ".join(str(item) for item in value)


def number_keeping_fraction(value, default=0):
    """A float setting (network_alpha) for the runtime TOML: whole numbers as int (32.0 -> 32), fractions kept."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return int(number) if number.is_integer() else number


def steps_or_ratio(value, default=0):
    """lr_warmup_steps / lr_decay_steps: the backend reads a TOML float as a fraction of the total steps and an
    int as a step count, so 100.0 is written as 100 and only a value below 1 stays a fraction (0.1 = 10%)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if 0 < number < 1 else int(round(number))


def _normalize_resume_parameters(parameters):
    """
    Normalize GUI resume fields to match musubi-tuner's backend contract.

    The backend expects:
    - local resume: `resume=<local path>`, `resume_from_huggingface=False`
    - HF resume: `resume=<repo/path spec>`, `resume_from_huggingface=True`

    The GUI historically used a textbox named `resume_from_huggingface`, so this
    helper accepts those legacy textbox values and converts them into the shape
    the trainer actually expects.
    """
    if not parameters:
        return parameters

    normalized_parameters = list(parameters)
    param_dict = dict(normalized_parameters)
    if "resume" not in param_dict and "resume_from_huggingface" not in param_dict:
        return normalized_parameters

    resume_value = param_dict.get("resume")
    hf_resume_value = param_dict.get("resume_from_huggingface")

    normalized_resume = resume_value
    normalized_hf_resume = hf_resume_value

    if isinstance(normalized_resume, str):
        normalized_resume = normalized_resume.strip() or None

    if isinstance(hf_resume_value, str):
        stripped = hf_resume_value.strip()
        lowered = stripped.lower()

        if lowered in {"", "false", "0", "none", "null"}:
            normalized_hf_resume = False
        elif lowered == "true":
            normalized_hf_resume = True
        elif _looks_like_local_resume_path(stripped):
            if not normalized_resume:
                normalized_resume = stripped
            normalized_hf_resume = False
            log.info("Normalizing local resume path from resume_from_huggingface into resume.")
        else:
            if normalized_resume and normalized_resume != stripped:
                log.warning(
                    "Both resume and resume_from_huggingface are set. "
                    "Preferring the Hugging Face resume target from resume_from_huggingface."
                )
            normalized_resume = stripped
            normalized_hf_resume = True
            log.info("Normalizing legacy Hugging Face resume textbox into resume + resume_from_huggingface.")
    elif hf_resume_value is None:
        normalized_hf_resume = False
    elif isinstance(hf_resume_value, bool):
        normalized_hf_resume = hf_resume_value
    elif not hf_resume_value:
        normalized_hf_resume = False

    updated_parameters = []
    saw_resume = False
    saw_hf_resume = False

    for name, value in normalized_parameters:
        if name == "resume":
            value = normalized_resume
            saw_resume = True
        elif name == "resume_from_huggingface":
            value = normalized_hf_resume
            saw_hf_resume = True
        updated_parameters.append((name, value))

    if not saw_resume and normalized_resume is not None:
        updated_parameters.append(("resume", normalized_resume))
    if not saw_hf_resume:
        updated_parameters.append(("resume_from_huggingface", normalized_hf_resume))

    return updated_parameters

def is_display_available() -> bool:
    """
    Check if a display is available for Tkinter dialogs.
    Returns False on Linux/Unix systems without DISPLAY variable set,
    or if we're running in an excluded environment.
    Returns True on Windows, or on systems with a display available.
    """
    # Check excluded environments first
    if any(var in os.environ for var in ENV_EXCLUSION):
        return False
    
    # Skip on macOS (specific behavior adjustment)
    if sys.platform == "darwin":
        return False
    
    # On Linux/Unix, check if DISPLAY is set (required for X11)
    if sys.platform.startswith("linux") or sys.platform == "posix":
        if "DISPLAY" not in os.environ and "WAYLAND_DISPLAY" not in os.environ:
            return False
    
    return True

_VS_ENV_CACHE = None
_VS_ENV_CACHE_FAILED = False

_ENV_VS_INSTALL_CANDIDATES = [
    ("MUSUBI_VS_INSTALLDIR", 0),
    ("VSINSTALLDIR", 0),
    ("VS170COMNTOOLS", 2),
    ("VS160COMNTOOLS", 2),
    ("VS150COMNTOOLS", 2),
    ("VS140COMNTOOLS", 2),
    ("VS120COMNTOOLS", 2),
    ("VCINSTALLDIR", 1),
    ("VCToolsInstallDir", 3),
]

_ENV_VS_DEV_CMD_CANDIDATES = [
    "MUSUBI_VS_DEV_CMD",
    "VS_DEV_CMD",
]


def _normalize_windows_path(value):
    """
    Deprecated: Use normalize_path() instead.
    Legacy function for backward compatibility.
    """
    if not value:
        return ""
    # Use the more robust normalize_path function
    result = normalize_path(value)
    return result if result else ""


def normalize_path(path: str) -> str:
    """
    Robustly normalize path for cross-platform compatibility.
    Handles quoted paths (single/double), spaces, environment variables, etc.

    Args:
        path (str): The path to normalize (may contain quotes, spaces, etc.)

    Returns:
        str: Normalized absolute path that works on both Windows and Linux

    Examples:
        >>> normalize_path('"F:\\Models\\my lora.safetensors"')
        'F:/Models/my lora.safetensors'

        >>> normalize_path("'C:\\path with spaces\\file.txt'")
        'C:/path with spaces/file.txt'
    """
    if not path:
        return path

    # Strip whitespace
    path = path.strip()
    if not path:
        return path

    # Remove quotes (both single and double) from beginning and end
    while path and path[0] in ('"', "'"):
        path = path[1:]
    while path and path[-1] in ('"', "'"):
        path = path[:-1]

    path = path.strip()
    if not path:
        return path

    # Expand environment variables (Windows: %VAR%, Linux: $VAR)
    path = os.path.expandvars(path)

    # Expand user home directory (~)
    path = os.path.expanduser(path)

    try:
        # Convert to Path object for cross-platform handling
        normalized = Path(path).resolve()

        # Convert back to string with forward slashes for consistency
        # This works on both Windows and Linux
        return str(normalized).replace("\\", "/")
    except (OSError, RuntimeError):
        # If Path.resolve() fails, fall back to basic normalization
        return os.path.abspath(os.path.normpath(path)).replace("\\", "/")


def validate_path_for_toml(path: str) -> str:
    """
    Validate and format a path for TOML configuration files.
    Ensures proper escaping for paths with spaces and special characters.
    
    Args:
        path (str): The path to validate and format
        
    Returns:
        str: Path properly formatted for TOML (no additional quoting needed)
    """
    if not path:
        return path
    
    # Normalize the path first
    normalized_path = normalize_path(path)
    
    # TOML library handles the quoting automatically when dumping,
    # we just need to ensure the path uses forward slashes
    return normalized_path


def is_path_safe(path: str) -> bool:
    """
    Check if a path is safe to use (exists and is accessible).
    
    Args:
        path (str): The path to check
        
    Returns:
        bool: True if path is safe, False otherwise
    """
    if not path:
        return False
    
    try:
        path_obj = Path(path)
        return path_obj.exists()
    except (OSError, ValueError):
        return False


def get_executable_path(executable_name: str = None) -> str:
    """
    Retrieve and sanitize the path to an executable in the system's PATH.

    Args:
    executable_name (str): The name of the executable to find.

    Returns:
    str: The full, sanitized path to the executable if found, otherwise an empty string.
    """
    if executable_name:
        executable_path = shutil.which(executable_name)
        if executable_path:
            # Replace backslashes with forward slashes on Windows
            # if os.name == "nt":
            #     executable_path = executable_path.replace("\\", "/")
            return executable_path
        else:
            return ""  # Return empty string if the executable is not found
    else:
        return ""  # Return empty string if no executable name is provided


def calculate_max_train_steps(
    total_steps: int,
    train_batch_size: int,
    gradient_accumulation_steps: int,
    epoch: int,
    reg_factor: int,
):
    return int(
        math.ceil(
            float(total_steps)
            / int(train_batch_size)
            / int(gradient_accumulation_steps)
            * int(epoch)
            * int(reg_factor)
        )
    )


# def check_if_model_exist(
#     output_name: str, output_dir: str, save_model_as: str, headless: bool = False
# ) -> bool:
#     """
#     Checks if a model with the same name already exists and prompts the user to overwrite it if it does.

#     Parameters:
#     output_name (str): The name of the output model.
#     output_dir (str): The directory where the model is saved.
#     save_model_as (str): The format to save the model as.
#     headless (bool, optional): If True, skips the verification and returns False. Defaults to False.

#     Returns:
#     bool: True if the model already exists and the user chooses not to overwrite it, otherwise False.
#     """
#     if headless:
#         log.info(
#             "Headless mode, skipping verification if model already exist... if model already exist it will be overwritten..."
#         )
#         return False

#     if save_model_as in ["diffusers", "diffusers_safetendors"]:
#         ckpt_folder = os.path.join(output_dir, output_name)
#         if os.path.isdir(ckpt_folder):
#             msg = f"A diffuser model with the same name {ckpt_folder} already exists. Do you want to overwrite it?"
#             if not ynbox(msg, "Overwrite Existing Model?"):
#                 log.info("Aborting training due to existing model with same name...")
#                 return True
#     elif save_model_as in ["ckpt", "safetensors"]:
#         ckpt_file = os.path.join(output_dir, output_name + "." + save_model_as)
#         if os.path.isfile(ckpt_file):
#             msg = f"A model with the same file name {ckpt_file} already exists. Do you want to overwrite it?"
#             if not ynbox(msg, "Overwrite Existing Model?"):
#                 log.info("Aborting training due to existing model with same name...")
#                 return True
#     else:
#         log.info(
#             'Can\'t verify if existing model exist when save model is set as "same as source model", continuing to train model...'
#         )
#         return False

#     return False


# def output_message(msg: str = "", title: str = "", headless: bool = False) -> None:
#     """
#     Outputs a message to the user, either in a message box or in the log.

#     Parameters:
#     msg (str, optional): The message to be displayed. Defaults to an empty string.
#     title (str, optional): The title of the message box. Defaults to an empty string.
#     headless (bool, optional): If True, the message is logged instead of displayed in a message box. Defaults to False.

#     Returns:
#     None
#     """
#     if headless:
#         log.info(msg)
#     else:
#         msgbox(msg=msg, title=title)


def create_refresh_button(refresh_component, refresh_method, refreshed_args, elem_id):
    """
    Creates a refresh button that can be used to update UI components.

    Parameters:
    refresh_component (list or object): The UI component(s) to be refreshed.
    refresh_method (callable): The method to be called when the button is clicked.
    refreshed_args (dict or callable): The arguments to be passed to the refresh method.
    elem_id (str): The ID of the button element.

    Returns:
    gr.Button: The configured refresh button.
    """
    # Converts refresh_component into a list for uniform processing. If it's already a list, keep it the same.
    refresh_components = (
        refresh_component
        if isinstance(refresh_component, list)
        else [refresh_component]
    )

    # Initialize label to None. This will store the label of the first component with a non-None label, if any.
    label = None
    # Iterate over each component to find the first non-None label and assign it to 'label'.
    for comp in refresh_components:
        label = getattr(comp, "label", None)
        if label is not None:
            break

    # Define the refresh function that will be triggered upon clicking the refresh button.
    def refresh():
        # Invoke the refresh_method, which is intended to perform the refresh operation.
        refresh_method()
        # Determine the arguments for the refresh: call refreshed_args if it's callable, otherwise use it directly.
        args = refreshed_args() if callable(refreshed_args) else refreshed_args

        # For each key-value pair in args, update the corresponding properties of each component.
        for k, v in args.items():
            for comp in refresh_components:
                setattr(comp, k, v)

        # Use gr.update to refresh the UI components. If multiple components are present, update each; else, update only the first.
        return (
            [gr.Dropdown(**(args or {})) for _ in refresh_components]
            if len(refresh_components) > 1
            else gr.Dropdown(**(args or {}))
        )

    # Create a refresh button with the specified label (via refresh_symbol), ID, and classes.
    # 'refresh_symbol' should be defined outside this function or passed as an argument, representing the button's label or icon.
    refresh_button = gr.Button(
        value=refresh_symbol, elem_id=elem_id, elem_classes=["tool"]
    )
    # Configure the button to invoke the refresh function.
    refresh_button.click(fn=refresh, inputs=[], outputs=refresh_components)
    # Return the configured refresh button to be used in the UI.
    return refresh_button


def list_dirs(path):
    if path is None or path == "None" or path == "":
        return

    if not os.path.exists(path):
        path = os.path.dirname(path)
        if not os.path.exists(path):
            return

    if not os.path.isdir(path):
        path = os.path.dirname(path)

    def natural_sort_key(s, regex=re.compile("([0-9]+)")):
        return [
            int(text) if text.isdigit() else text.lower() for text in regex.split(s)
        ]

    subdirs = [
        (item, os.path.join(path, item))
        for item in os.listdir(path)
        if os.path.isdir(os.path.join(path, item))
    ]
    subdirs = [
        filename
        for item, filename in subdirs
        if item[0] != "." and item not in ["__pycache__"]
    ]
    subdirs = sorted(subdirs, key=natural_sort_key)
    if os.path.dirname(path) != "":
        dirs = [os.path.dirname(path), path] + subdirs
    else:
        dirs = [path] + subdirs

    if os.sep == "\\":
        dirs = [d.replace("\\", "/") for d in dirs]
    for d in dirs:
        yield d


def list_files(path, exts=None, all=False):
    if path is None or path == "None" or path == "":
        return

    if not os.path.exists(path):
        path = os.path.dirname(path)
        if not os.path.exists(path):
            return

    if not os.path.isdir(path):
        path = os.path.dirname(path)

    files = [
        (item, os.path.join(path, item))
        for item in os.listdir(path)
        if all or os.path.isfile(os.path.join(path, item))
    ]
    files = [
        filename
        for item, filename in files
        if item[0] != "." and item not in ["__pycache__"]
    ]
    exts = set(exts) if exts is not None else None

    def natural_sort_key(s, regex=re.compile("([0-9]+)")):
        return [
            int(text) if text.isdigit() else text.lower() for text in regex.split(s)
        ]

    files = sorted(files, key=natural_sort_key)
    if os.path.dirname(path) != "":
        files = [os.path.dirname(path), path] + files
    else:
        files = [path] + files

    if os.sep == "\\":
        files = [d.replace("\\", "/") for d in files]

    for filename in files:
        if exts is not None:
            if os.path.isdir(filename):
                yield filename
            _, ext = os.path.splitext(filename)
            if ext.lower() not in exts:
                continue
            yield filename
        else:
            yield filename


# def update_my_data(my_data):
#     # Update the optimizer based on the use_8bit_adam flag
#     use_8bit_adam = my_data.get("use_8bit_adam", False)
#     my_data.setdefault("optimizer", "AdamW8bit" if use_8bit_adam else "AdamW")

#     # Update model_list to custom if empty or pretrained_model_name_or_path is not a preset model
#     model_list = my_data.get("model_list", [])
#     pretrained_model_name_or_path = my_data.get("pretrained_model_name_or_path", "")
#     if not model_list or pretrained_model_name_or_path not in ALL_PRESET_MODELS:
#         my_data["model_list"] = "custom"

#     # Convert values to int if they are strings
#     for key in [
#         "clip_skip",
#         "epoch",
#         "gradient_accumulation_steps",
#         "keep_tokens",
#         "lr_warmup",
#         "max_data_loader_n_workers",
#         "max_train_epochs",
#         "save_every_n_epochs",
#         "seed",
#     ]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 my_data[key] = int(value)
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 my_data[key] = int(0)

#     # Convert values to int if they are strings
#     for key in ["lr_scheduler_num_cycles"]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 my_data[key] = int(value)
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 my_data[key] = int(1)

#     for key in [
#         "max_train_steps",
#         "caption_dropout_every_n_epochs"
#     ]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 my_data[key] = int(value)
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 my_data[key] = int(0)

#     # Convert values to int if they are strings
#     for key in ["max_token_length"]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 my_data[key] = int(value)
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 my_data[key] = int(75)

#     # Convert values to float if they are strings, correctly handling float representations
#     for key in [
#         "adaptive_noise_scale",
#         "noise_offset",
#         "learning_rate",
#         "text_encoder_lr",
#         "unet_lr",
#     ]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 my_data[key] = float(value)
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 my_data[key] = float(0.0)

#     # Convert values to float if they are strings, correctly handling float representations
#     for key in ["lr_scheduler_power"]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 my_data[key] = float(value)
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 my_data[key] = float(1.0)

#     # Update LoRA_type if it is set to LoCon
#     if my_data.get("LoRA_type", "Standard") == "LoCon":
#         my_data["LoRA_type"] = "LyCORIS/LoCon"

#     # Update model save choices due to changes for LoRA and TI training
#     if "save_model_as" in my_data:
#         if (
#             my_data.get("LoRA_type") or my_data.get("num_vectors_per_token")
#         ) and my_data.get("save_model_as") not in ["safetensors", "ckpt"]:
#             message = "Updating save_model_as to safetensors because the current value in the config file is no longer applicable to {}"
#             if my_data.get("LoRA_type"):
#                 log.info(message.format("LoRA"))
#             if my_data.get("num_vectors_per_token"):
#                 log.info(message.format("TI"))
#             my_data["save_model_as"] = "safetensors"

#     # Update xformers if it is set to True and is a boolean
#     xformers_value = my_data.get("xformers", None)
#     if isinstance(xformers_value, bool):
#         if xformers_value:
#             my_data["xformers"] = "xformers"
#         else:
#             my_data["xformers"] = "none"

#     # Convert use_wandb to log_with="wandb" if it is set to True
#     for key in ["use_wandb"]:
#         value = my_data.get(key)
#         if value is not None:
#             try:
#                 if value == "True":
#                     my_data["log_with"] = "wandb"
#             except ValueError:
#                 # Handle the case where the string is not a valid float
#                 pass

#         my_data.pop(key, None)

#     # Replace the lora_network_weights key with network_weights keeping the original value
#     for key in ["lora_network_weights"]:
#         value = my_data.get(key)  # Get original value
#         if value is not None:  # Check if the key exists in the dictionary
#             my_data["network_weights"] = value
#             my_data.pop(key, None)

#     return my_data


def get_dir_and_file(file_path):
    dir_path, file_name = os.path.split(file_path)
    return (dir_path, file_name)


def get_file_path(
    file_path="", default_extension=".json", extension_name="Config files"
):
    """
    Opens a file dialog to select a file, allowing the user to navigate and choose a file with a specific extension.
    If no file is selected, returns the initially provided file path or an empty string if not provided.
    This function is conditioned to skip the file dialog on macOS or if specific environment variables are present,
    indicating a possible automated environment where a dialog cannot be displayed.

    Parameters:
    - file_path (str): The initial file path or an empty string by default. Used as the fallback if no file is selected.
    - default_extension (str): The default file extension (e.g., ".json") for the file dialog.
    - extension_name (str): The display name for the type of files being selected (e.g., "Config files").

    Returns:
    - str: The path of the file selected by the user, or the initial `file_path` if no selection is made.

    Raises:
    - TypeError: If `file_path`, `default_extension`, or `extension_name` are not strings.

    Note:
    - The function checks the `ENV_EXCLUSION` list against environment variables to determine if the file dialog should be skipped, aiming to prevent its appearance during automated operations.
    - The dialog will also be skipped on macOS (`sys.platform != "darwin"`) as a specific behavior adjustment.
    """
    # Validate parameter types
    if not isinstance(file_path, str):
        raise TypeError("file_path must be a string")
    if not isinstance(default_extension, str):
        raise TypeError("default_extension must be a string")
    if not isinstance(extension_name, str):
        raise TypeError("extension_name must be a string")

    # Environment and platform check to decide on showing the file dialog
    if is_display_available():
        current_file_path = file_path  # Backup in case no file is selected

        initial_dir, initial_file = get_dir_and_file(
            file_path
        )  # Decompose file path for dialog setup

        # Initialize a hidden Tkinter window for the file dialog
        root = Tk()
        root.wm_attributes("-topmost", 1)  # Ensure the dialog is topmost
        root.withdraw()  # Hide the root window to show only the dialog

        # Open the file dialog and capture the selected file path
        file_path = filedialog.askopenfilename(
            filetypes=((extension_name, f"*{default_extension}"), ("All files", "*.*")),
            defaultextension=default_extension,
            initialfile=initial_file,
            initialdir=initial_dir,
        )

        root.destroy()  # Cleanup by destroying the Tkinter root window

        # Normalize and fallback to the initial path if no selection is made
        if file_path:
            file_path = normalize_path(file_path)
        else:
            file_path = current_file_path

    # Return the selected or fallback file path
    return file_path


def get_file_path_or_save_as(
    file_path="", default_extension=".toml", extension_name="TOML files"
):
    """
    Opens a file dialog that allows both selecting existing files and navigating to folders
    to create new files. Uses asksaveasfilename which allows typing new filenames while
    still being able to select existing files.
    
    Parameters:
    - file_path (str): The initial file path or empty string by default
    - default_extension (str): The default file extension (e.g., ".toml")
    - extension_name (str): The display name for the type of files
    
    Returns:
    - str: The path of the file selected/created by the user, or the initial file_path if no selection
    """
    # Validate parameter types
    if not isinstance(file_path, str):
        raise TypeError("file_path must be a string")
    if not isinstance(default_extension, str):
        raise TypeError("default_extension must be a string")
    if not isinstance(extension_name, str):
        raise TypeError("extension_name must be a string")

    # Environment and platform check to decide on showing the file dialog
    if is_display_available():
        current_file_path = file_path  # Backup in case no file is selected

        initial_dir, initial_file = get_dir_and_file(file_path)

        # Initialize a hidden Tkinter window for the file dialog
        root = Tk()
        root.wm_attributes("-topmost", 1)
        root.withdraw()

        # Use asksaveasfilename which allows both selecting existing files and typing new names
        file_path = filedialog.asksaveasfilename(
            filetypes=((extension_name, f"*{default_extension}"), ("All files", "*.*")),
            defaultextension=default_extension,
            initialfile=initial_file if initial_file else f"config{default_extension}",
            initialdir=initial_dir,
            title="Select existing file or type new filename",
            confirmoverwrite=False  # Don't show overwrite dialog for existing files
        )

        root.destroy()

        # Normalize, fallback and ensure correct extension
        if file_path:
            file_path = normalize_path(file_path)
            # Ensure the file has the correct extension
            if not file_path.endswith(default_extension):
                file_path = file_path + default_extension
        else:
            file_path = current_file_path

    return file_path


def get_any_file_path(file_path: str = "") -> str:
    """
    Opens a file dialog to select any file, allowing the user to navigate and choose a file.
    If no file is selected, returns the initially provided file path or an empty string if not provided.
    This function is conditioned to skip the file dialog on macOS or if specific environment variables are present,
    indicating a possible automated environment where a dialog cannot be displayed.

    Parameters:
    - file_path (str): The initial file path or an empty string by default. Used as the fallback if no file is selected.

    Returns:
    - str: The path of the file selected by the user, or the initial `file_path` if no selection is made.

    Raises:
    - TypeError: If `file_path` is not a string.
    - EnvironmentError: If there's an issue accessing environment variables.
    - RuntimeError: If there's an issue initializing the file dialog.

    Note:
    - The function checks the `ENV_EXCLUSION` list against environment variables to determine if the file dialog should be skipped, aiming to prevent its appearance during automated operations.
    - The dialog will also be skipped on macOS (`sys.platform != "darwin"`) as a specific behavior adjustment.
    """
    # Validate parameter type
    if not isinstance(file_path, str):
        raise TypeError("file_path must be a string")

    try:
        # Check for environment variable conditions
        if is_display_available():
            current_file_path: str = file_path

            initial_dir, initial_file = get_dir_and_file(file_path)

            # Initialize a hidden Tkinter window for the file dialog
            root = Tk()
            root.wm_attributes("-topmost", 1)
            root.withdraw()

            try:
                # Open the file dialog and capture the selected file path
                file_path = filedialog.askopenfilename(
                    initialdir=initial_dir,
                    initialfile=initial_file,
                )
            except Exception as e:
                raise RuntimeError(f"Failed to open file dialog: {e}")
            finally:
                root.destroy()

            # Normalize and fallback to the initial path if no selection is made
            if file_path:
                file_path = normalize_path(file_path)
            else:
                file_path = current_file_path
    except KeyError as e:
        raise EnvironmentError(f"Failed to access environment variables: {e}")

    # Return the selected or fallback file path
    return file_path


def get_model_file_path(file_path: str = "", model_extensions: list = None) -> str:
    """
    Opens a file dialog to select model files with specific extensions.

    Parameters:
    - file_path (str): The initial file path or empty string by default
    - model_extensions (list): List of file extensions to filter (e.g., ['.safetensors', '.pth'])

    Returns:
    - str: The path of the model file selected by the user
    """
    if model_extensions is None:
        model_extensions = ['.safetensors', '.pth', '.pt', '.ckpt']

    # Create filetypes tuple for tkinter dialog
    filetypes = []
    for ext in model_extensions:
        ext_name = f"{ext.upper()[1:]} files"
        filetypes.append((ext_name, f"*{ext}"))

    # Add "All supported model files" option
    all_patterns = " ".join([f"*{ext}" for ext in model_extensions])
    filetypes.insert(0, ("All supported model files", all_patterns))

    # Add "All files" as fallback
    filetypes.append(("All files", "*.*"))

    # Validate parameter types
    if not isinstance(file_path, str):
        raise TypeError("file_path must be a string")
    if not isinstance(model_extensions, list):
        raise TypeError("model_extensions must be a list")

    # Environment and platform check
    if is_display_available():
        current_file_path = file_path

        initial_dir, initial_file = get_dir_and_file(file_path)

        # Initialize Tkinter window
        root = Tk()
        root.wm_attributes("-topmost", 1)
        root.withdraw()

        # Open file dialog with model-specific filetypes
        file_path = filedialog.askopenfilename(
            filetypes=tuple(filetypes),
            initialfile=initial_file,
            initialdir=initial_dir,
        )

        root.destroy()

        # Normalize path
        if file_path:
            file_path = normalize_path(file_path)
        else:
            file_path = current_file_path

    return file_path


def get_dit_model_path(file_path: str = "") -> str:
    """Get DiT model file path (.safetensors, .pth, .pt, .ckpt)"""
    return get_model_file_path(file_path, ['.safetensors', '.pth', '.pt', '.ckpt'])


def get_vae_model_path(file_path: str = "") -> str:
    """Get VAE model file path (.pth, .safetensors)"""
    return get_model_file_path(file_path, ['.pth', '.safetensors'])


def get_text_encoder_path(file_path: str = "") -> str:
    """Get text encoder model file path (.safetensors, .pth)"""
    return get_model_file_path(file_path, ['.safetensors', '.pth'])


def get_clip_vision_path(file_path: str = "") -> str:
    """Get CLIP vision model file path (.safetensors, .pth)"""
    return get_model_file_path(file_path, ['.safetensors', '.pth'])


def get_folder_path(folder_path: str = "") -> str:
    """
    Opens a folder dialog to select a folder, allowing the user to navigate and choose a folder.
    If no folder is selected, returns the initially provided folder path or an empty string if not provided.
    This function is conditioned to skip the folder dialog on macOS or if specific environment variables are present,
    indicating a possible automated environment where a dialog cannot be displayed.

    Parameters:
    - folder_path (str): The initial folder path or an empty string by default. Used as the fallback if no folder is selected.

    Returns:
    - str: The path of the folder selected by the user, or the initial `folder_path` if no selection is made.

    Raises:
    - TypeError: If `folder_path` is not a string.
    - EnvironmentError: If there's an issue accessing environment variables.
    - RuntimeError: If there's an issue initializing the folder dialog.

    Note:
    - The function checks the `ENV_EXCLUSION` list against environment variables to determine if the folder dialog should be skipped, aiming to prevent its appearance during automated operations.
    - The dialog will also be skipped on macOS (`sys.platform != "darwin"`) as a specific behavior adjustment.
    """
    # Validate parameter type
    if not isinstance(folder_path, str):
        raise TypeError("folder_path must be a string")

    try:
        # Check for environment variable conditions
        if not is_display_available():
            return folder_path or ""

        root = Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        # Normalize the initial directory path for cross-platform compatibility
        initial_dir = normalize_path(folder_path) if folder_path else "."
        selected_folder = filedialog.askdirectory(initialdir=initial_dir)
        root.destroy()
        # Normalize the selected folder path before returning
        if selected_folder:
            return normalize_path(selected_folder)
        return folder_path
    except Exception as e:
        raise RuntimeError(f"Error initializing folder dialog: {e}") from e


def get_saveasfile_path(
    file_path: str = "",
    defaultextension: str = ".json",
    extension_name: str = "Config files",
) -> str:
    # Check if the current environment is not macOS and if the environment variables do not match the exclusion list
    if is_display_available():
        # Store the initial file path to use as a fallback in case no file is selected
        current_file_path = file_path

        # Logging the current file path for debugging purposes; helps in tracking the flow of file selection
        # log.info(f'current file path: {current_file_path}')

        # Split the file path into directory and file name for setting the file dialog start location and filename
        initial_dir, initial_file = get_dir_and_file(file_path)

        # Initialize a hidden Tkinter window to act as the parent for the file dialog, ensuring it appears on top
        root = Tk()
        root.wm_attributes("-topmost", 1)
        root.withdraw()
        save_file_path = filedialog.asksaveasfile(
            filetypes=(
                (f"{extension_name}", f"{defaultextension}"),
                ("All files", "*"),
            ),
            defaultextension=defaultextension,
            initialdir=initial_dir,
            initialfile=initial_file,
        )
        # Close the Tkinter root window to clean up the UI
        root.destroy()

        # Logging the save file path for auditing purposes; useful in confirming the user's file choice
        # log.info(save_file_path)

        # Default to the current file path if no file is selected, ensuring there's always a valid file path
        if save_file_path == None:
            file_path = current_file_path
        else:
            # Log the selected file name for transparency and tracking user actions
            # log.info(save_file_path.name)

            # Update the file path with the user-selected file name, facilitating the save operation
            file_path = normalize_path(save_file_path.name)

        # Log the final file path for verification, ensuring the intended file is being used
        # log.info(file_path)

    # Return the final file path, either the user-selected file or the fallback path
    return file_path


def get_saveasfilename_path(
    file_path: str = "",
    extensions: str = "*",
    extension_name: str = "Config files",
) -> str:
    """
    Opens a file dialog to select a file name for saving, allowing the user to specify a file name and location.
    If no file is selected, returns the initially provided file path or an empty string if not provided.
    This function is conditioned to skip the file dialog on macOS or if specific environment variables are present,
    indicating a possible automated environment where a dialog cannot be displayed.

    Parameters:
    - file_path (str): The initial file path or an empty string by default. Used as the fallback if no file is selected.
    - extensions (str): The file extensions to filter the file dialog by. Defaults to "*" for all files.
    - extension_name (str): The name to display for the file extensions in the file dialog. Defaults to "Config files".

    Returns:
    - str: The path of the file selected by the user, or the initial `file_path` if no selection is made.

    Raises:
    - TypeError: If `file_path` is not a string.
    - EnvironmentError: If there's an issue accessing environment variables.
    - RuntimeError: If there's an issue initializing the file dialog.

    Note:
    - The function checks the `ENV_EXCLUSION` list against environment variables to determine if the file dialog should be skipped, aiming to prevent its appearance during automated operations.
    - The dialog will also be skipped on macOS (`sys.platform == "darwin"`) as a specific behavior adjustment.
    """
    # Check if the current environment is not macOS and if the environment variables do not match the exclusion list
    if is_display_available():
        # Store the initial file path to use as a fallback in case no file is selected
        current_file_path: str = file_path
        # log.info(f'current file path: {current_file_path}')

        # Split the file path into directory and file name for setting the file dialog start location and filename
        initial_dir, initial_file = get_dir_and_file(file_path)

        # Initialize a hidden Tkinter window to act as the parent for the file dialog, ensuring it appears on top
        root = Tk()
        root.wm_attributes("-topmost", 1)
        root.withdraw()
        # Open the file dialog and capture the selected file path
        save_file_path = filedialog.asksaveasfilename(
            filetypes=(
                (f"{extension_name}", f"{extensions}"),
                ("All files", "*"),
            ),
            defaultextension=extensions,
            initialdir=initial_dir,
            initialfile=initial_file,
        )
        # Close the Tkinter root window to clean up the UI
        root.destroy()

        # Default to the current file path if no file is selected, ensuring there's always a valid file path
        if save_file_path == "":
            file_path = current_file_path
        else:
            # Logging the save file path for auditing purposes; useful in confirming the user's file choice
            # log.info(save_file_path)
            # Update the file path with the user-selected file name, facilitating the save operation
            file_path = normalize_path(save_file_path)

    # Return the final file path, either the user-selected file or the fallback path
    return file_path


def add_pre_postfix(
    folder: str = "",
    prefix: str = "",
    postfix: str = "",
    caption_file_ext: str = ".caption",
    recursive: bool = False,
) -> None:
    """
    Add prefix and/or postfix to the content of caption files within a folder.
    If no caption files are found, create one with the requested prefix and/or postfix.

    Args:
        folder (str): Path to the folder containing caption files.
        prefix (str, optional): Prefix to add to the content of the caption files.
        postfix (str, optional): Postfix to add to the content of the caption files.
        caption_file_ext (str, optional): Extension of the caption files.
        recursive (bool, optional): Whether to search for caption files recursively.
    """
    # If neither prefix nor postfix is provided, return early
    if prefix == "" and postfix == "":
        return

    # Define the image file extensions to filter
    image_extensions = (".jpg", ".jpeg", ".png", ".webp")

    # If recursive is true, list all image files in the folder and its subfolders
    if recursive:
        image_files = []
        for root, dirs, files in os.walk(folder):
            for file in files:
                if file.lower().endswith(image_extensions):
                    image_files.append(os.path.join(root, file))
    else:
        # List all image files in the folder
        image_files = [
            f for f in os.listdir(folder) if f.lower().endswith(image_extensions)
        ]

    # Iterate over the list of image files
    for image_file in image_files:
        # Construct the caption file name by appending the caption file extension to the image file name
        caption_file_name = f"{os.path.splitext(image_file)[0]}{caption_file_ext}"
        # Construct the full path to the caption file
        caption_file_path = os.path.join(folder, caption_file_name)

        # Check if the caption file does not exist
        if not os.path.exists(caption_file_path):
            # Create a new caption file with the specified prefix and/or postfix
            try:
                with open(caption_file_path, "w", encoding="utf-8") as f:
                    # Determine the separator based on whether both prefix and postfix are provided
                    separator = " " if prefix and postfix else ""
                    f.write(f"{prefix}{separator}{postfix}")
            except Exception as e:
                log.error(f"Error writing to file {caption_file_path}: {e}")
        else:
            # Open the existing caption file for reading and writing
            try:
                with open(caption_file_path, "r+", encoding="utf-8") as f:
                    # Read the content of the caption file, stripping any trailing whitespace
                    content = f.read().rstrip()
                    # Move the file pointer to the beginning of the file
                    f.seek(0, 0)

                    # Determine the separator based on whether only prefix is provided
                    prefix_separator = " " if prefix else ""
                    # Determine the separator based on whether only postfix is provided
                    postfix_separator = " " if postfix else ""
                    # Write the updated content to the caption file, adding prefix and/or postfix
                    f.write(
                        f"{prefix}{prefix_separator}{content}{postfix_separator}{postfix}"
                    )
            except Exception as e:
                log.error(f"Error writing to file {caption_file_path}: {e}")


def has_ext_files(folder_path: str, file_extension: str) -> bool:
    """
    Determines whether any files within a specified folder have a given file extension.

    This function iterates through each file in the specified folder and checks if
    its extension matches the provided file_extension argument. The search is case-sensitive
    and expects file_extension to include the dot ('.') if applicable (e.g., '.txt').

    Args:
        folder_path (str): The absolute or relative path to the folder to search within.
        file_extension (str): The file extension to search for, including the dot ('.') if applicable.

    Returns:
        bool: True if at least one file with the specified extension is found, False otherwise.
    """
    # Iterate directly over files in the specified folder path
    for file in os.listdir(folder_path):
        # Return True at the first occurrence of a file with the specified extension
        if file.endswith(file_extension):
            return True

    # If no file with the specified extension is found, return False
    return False


# def find_replace(
#     folder_path: str = "",
#     caption_file_ext: str = ".caption",
#     search_text: str = "",
#     replace_text: str = "",
# ) -> None:
#     """
#     Efficiently finds and replaces specified text across all caption files in a given folder.

#     This function iterates through each caption file matching the specified extension within the given folder path, replacing all occurrences of the search text with the replacement text. It ensures that the operation only proceeds if the search text is provided and there are caption files to process.

#     Args:
#         folder_path (str, optional): The directory path where caption files are located. Defaults to an empty string, which implies the current directory.
#         caption_file_ext (str, optional): The file extension for caption files. Defaults to ".caption".
#         search_text (str, optional): The text to search for within the caption files. Defaults to an empty string.
#         replace_text (str, optional): The text to use as a replacement. Defaults to an empty string.
#     """
#     # Log the start of the caption find/replace operation
#     log.info("Running caption find/replace")

#     # Validate the presence of caption files and the search text
#     if not search_text or not has_ext_files(folder_path, caption_file_ext):
#         # Display a message box indicating no files were found
#         msgbox(
#             f"No files with extension {caption_file_ext} were found in {folder_path}..."
#         )
#         log.warning(
#             "No files with extension {caption_file_ext} were found in {folder_path}..."
#         )
#         # Exit the function early
#         return

#     # Check if the caption file extension is one of the supported extensions
#     if caption_file_ext not in [".caption", ".txt", ".txt2", ".cap"]:
#         log.error(
#             f"Unsupported file extension {caption_file_ext} for caption files. Please use .caption, .txt, .txt2, or .cap."
#         )
#         # Exit the function early
#         return

#     # Check if the folder path exists
#     if not os.path.exists(folder_path):
#         log.error(f"The provided path '{folder_path}' is not a valid folder.")
#         return

#     # List all caption files in the folder
#     try:
#         caption_files = [
#             f for f in os.listdir(folder_path) if f.endswith(caption_file_ext)
#         ]
#     except Exception as e:
#         log.error(f"Error accessing folder {folder_path}: {e}")
#         return

#     # Iterate over the list of caption files
#     for caption_file in caption_files:
#         # Construct the full path for each caption file
#         file_path = os.path.join(folder_path, caption_file)
#         # Read and replace text
#         try:
#             with open(file_path, "r", errors="ignore", encoding="utf-8") as f:
#                 content = f.read().replace(search_text, replace_text)

#             # Write the updated content back to the file
#             with open(file_path, "w", encoding="utf-8") as f:
#                 f.write(content)
#         except Exception as e:
#             log.error(f"Error processing file {file_path}: {e}")


# def color_aug_changed(color_aug):
#     """
#     Handles the change in color augmentation checkbox.

#     This function is called when the color augmentation checkbox is toggled.
#     If color augmentation is enabled, it disables the cache latent checkbox
#     and returns a new checkbox with the value set to False and interactive set to False.
#     If color augmentation is disabled, it returns a new checkbox with interactive set to True.

#     Args:
#         color_aug (bool): The new state of the color augmentation checkbox.

#     Returns:
#         gr.Checkbox: A new checkbox with the appropriate settings based on the color augmentation state.
#     """
#     # If color augmentation is enabled, disable cache latent and return a new checkbox
#     if color_aug:
#         msgbox(
#             'Disabling "Cache latent" because "Color augmentation" has been selected...'
#         )
#         return gr.Checkbox(value=False, interactive=False)
#     # If color augmentation is disabled, return a new checkbox with interactive set to True
#     else:
#         return gr.Checkbox(interactive=True)


# def set_pretrained_model_name_or_path_input(
#     pretrained_model_name_or_path, refresh_method=None
# ):
#     """
#     Sets the pretrained model name or path input based on the model type.

#     This function checks the type of the pretrained model and sets the appropriate
#     parameters for the model. It also handles the case where the model list is
#     set to 'custom' and a refresh method is provided.

#     Args:
#         pretrained_model_name_or_path (str): The name or path of the pretrained model.
#         refresh_method (callable, optional): A function to refresh the model list.

#     Returns:
#         tuple: A tuple containing the Dropdown widget, v2 checkbox, v_parameterization checkbox,
#                and sdxl checkbox.
#     """
#     # Check if the given pretrained_model_name_or_path is in the list of SDXL models
#     if pretrained_model_name_or_path in SDXL_MODELS:
#         log.info("SDXL model selected. Setting sdxl parameters")
#         v2 = gr.Checkbox(value=False, visible=False)
#         v_parameterization = gr.Checkbox(value=False, visible=False)
#         sdxl = gr.Checkbox(value=True, visible=False)
#         sd3 = gr.Checkbox(value=False, visible=False)
#         flux1 = gr.Checkbox(value=False, visible=False)
#         return (
#             gr.Dropdown(),
#             v2,
#             v_parameterization,
#             sdxl,
#             sd3,
#             flux1,
#         )

#     # Check if the given pretrained_model_name_or_path is in the list of V2 base models
#     if pretrained_model_name_or_path in V2_BASE_MODELS:
#         log.info("SD v2 base model selected. Setting --v2 parameter")
#         v2 = gr.Checkbox(value=True, visible=False)
#         v_parameterization = gr.Checkbox(value=False, visible=False)
#         sdxl = gr.Checkbox(value=False, visible=False)
#         sd3 = gr.Checkbox(value=False, visible=False)
#         flux1 = gr.Checkbox(value=False, visible=False)
#         return (
#             gr.Dropdown(),
#             v2,
#             v_parameterization,
#             sdxl,
#             sd3,
#             flux1,
#         )

#     # Check if the given pretrained_model_name_or_path is in the list of V parameterization models
#     if pretrained_model_name_or_path in V_PARAMETERIZATION_MODELS:
#         log.info(
#             "SD v2 model selected. Setting --v2 and --v_parameterization parameters"
#         )
#         v2 = gr.Checkbox(value=True, visible=False)
#         v_parameterization = gr.Checkbox(value=True, visible=False)
#         sdxl = gr.Checkbox(value=False, visible=False)
#         sd3 = gr.Checkbox(value=False, visible=False)
#         flux1 = gr.Checkbox(value=False, visible=False)
#         return (
#             gr.Dropdown(),
#             v2,
#             v_parameterization,
#             sdxl,
#             sd3,
#             flux1,
#         )

#     # Check if the given pretrained_model_name_or_path is in the list of V1 models
#     if pretrained_model_name_or_path in V1_MODELS:
#         log.info(f"{pretrained_model_name_or_path} model selected.")
#         v2 = gr.Checkbox(value=False, visible=False)
#         v_parameterization = gr.Checkbox(value=False, visible=False)
#         sdxl = gr.Checkbox(value=False, visible=False)
#         sd3 = gr.Checkbox(value=False, visible=False)
#         flux1 = gr.Checkbox(value=False, visible=False)
#         return (
#             gr.Dropdown(),
#             v2,
#             v_parameterization,
#             sdxl,
#             sd3,
#             flux1,
#         )

#     # Check if the model_list is set to 'custom'
#     v2 = gr.Checkbox(visible=True)
#     v_parameterization = gr.Checkbox(visible=True)
#     sdxl = gr.Checkbox(visible=True)
#     sd3 = gr.Checkbox(visible=True)
#     flux1 = gr.Checkbox(visible=True)

#     # Auto-detect model type if safetensors file path is given
#     if pretrained_model_name_or_path.lower().endswith(".safetensors"):
#         detect = SDModelType(pretrained_model_name_or_path)
#         v2 = gr.Checkbox(value=detect.Is_SD2(), visible=True)
#         sdxl = gr.Checkbox(value=detect.Is_SDXL(), visible=True)
#         sd3 = gr.Checkbox(value=detect.Is_SD3(), visible=True)
#         flux1 = gr.Checkbox(value=detect.Is_FLUX1(), visible=True)
#         #TODO: v_parameterization

#     # If a refresh method is provided, use it to update the choices for the Dropdown widget
#     if refresh_method is not None:
#         args = dict(
#             choices=refresh_method(pretrained_model_name_or_path),
#         )
#     else:
#         args = {}
#     return (
#         gr.Dropdown(**args),
#         v2,
#         v_parameterization,
#         sdxl,
#         sd3,
#         flux1,
#     )


###
### Gradio common GUI section
###


def get_int_or_default(kwargs, key, default_value=0):
    """
    Retrieves an integer value from the provided kwargs dictionary based on the given key. If the key is not found,
    or the value cannot be converted to an integer, a default value is returned.

    Args:
        kwargs (dict): A dictionary of keyword arguments.
        key (str): The key to retrieve from the kwargs dictionary.
        default_value (int, optional): The default value to return if the key is not found or the value is not an integer.

    Returns:
        int: The integer value if found and valid, otherwise the default value.
    """
    # Try to retrieve the value for the specified key from the kwargs.
    # Use the provided default_value if the key does not exist.
    value = kwargs.get(key, default_value)
    try:
        # Try to convert the value to a integer. This should works for int,
        # and strings that represent a valid floating-point number.
        return int(value)
    except (ValueError, TypeError):
        # If the conversion fails (for example, the value is a string that cannot
        # be converted to an integer), log the issue and return the provided default_value.
        log.info(
            f"{key} is not an int or cannot be converted to int, setting value to {default_value}"
        )
        return default_value


def get_float_or_default(kwargs, key, default_value=0.0):
    """
    Retrieves a float value from the provided kwargs dictionary based on the given key. If the key is not found,
    or the value cannot be converted to a float, a default value is returned.

    This function attempts to convert the value to a float, which works for integers, floats, and strings that
    represent valid floating-point numbers. If the conversion fails, the issue is logged, and the provided
    default_value is returned.

    Args:
        kwargs (dict): A dictionary of keyword arguments.
        key (str): The key to retrieve from the kwargs dictionary.
        default_value (float, optional): The default value to return if the key is not found or the value is not a float.

    Returns:
        float: The float value if found and valid, otherwise the default value.
    """
    # Try to retrieve the value for the specified key from the kwargs.
    # Use the provided default_value if the key does not exist.
    value = kwargs.get(key, default_value)

    try:
        # Try to convert the value to a float. This should works for int, float,
        # and strings that represent a valid floating-point number.
        return float(value)
    except ValueError:
        # If the conversion fails (for example, the value is a string that cannot
        # be converted to a float), log the issue and return the provided default_value.
        log.info(
            f"{key} is not an int, float or a valid string for conversion, setting value to {default_value}"
        )
        return default_value


def get_str_or_default(kwargs, key, default_value=""):
    """
    Retrieves a string value from the provided kwargs dictionary based on the given key. If the key is not found,
    or the value is not a string, a default value is returned.

    Args:
        kwargs (dict): A dictionary of keyword arguments.
        key (str): The key to retrieve from the kwargs dictionary.
        default_value (str, optional): The default value to return if the key is not found or the value is not a string.

    Returns:
        str: The string value if found and valid, otherwise the default value.
    """
    # Try to retrieve the value for the specified key from the kwargs.
    # Use the provided default_value if the key does not exist.
    value = kwargs.get(key, default_value)

    # Check if the retrieved value is already a string.
    if isinstance(value, str):
        return value
    else:
        # If the value is not a string (e.g., int, float, or any other type),
        # convert it to a string and return the converted value.
        return str(value)


def run_cmd_advanced_training(run_cmd: list = [], **kwargs):
    """
    This function, run_cmd_advanced_training, dynamically constructs a command line string for advanced training
    configurations based on provided keyword arguments (kwargs). Each argument represents a different training parameter
    or flag that can be used to customize the training process. The function checks for the presence and validity of
    arguments, appending them to the command line string with appropriate formatting.

    Purpose
        The primary purpose of this function is to enable flexible and customizable training configurations for machine
        learning models. It allows users to specify a wide range of parameters and flags that control various aspects of
        the training process, such as learning rates, batch sizes, augmentation options, precision settings, and many more.

    Args:
        kwargs (dict): A variable number of keyword arguments that represent different training parameters or flags.
                       Each argument has a specific expected data type and format, which the function checks before
                       appending to the command line string.

    Returns:
        str: A command line string constructed based on the provided keyword arguments. This string includes the base
             command and additional parameters and flags tailored to the user's specifications for the training process
    """
    if "additional_parameters" in kwargs and kwargs["additional_parameters"] != "":
        additional_parameters = kwargs["additional_parameters"].replace('"', "")
        for arg in additional_parameters.split():
            run_cmd.append(shlex.quote(arg))

    if "max_data_loader_n_workers" in kwargs:
        max_data_loader_n_workers = kwargs.get("max_data_loader_n_workers")
        if max_data_loader_n_workers != "":
            run_cmd.append("--max_data_loader_n_workers")
            run_cmd.append(str(max_data_loader_n_workers))

    return run_cmd


def verify_image_folder_pattern(folder_path: str) -> bool:
    """
    Verify the image folder pattern in the given folder path.

    Args:
        folder_path (str): The path to the folder containing image folders.

    Returns:
        bool: True if the image folder pattern is valid, False otherwise.
    """
    # Initialize the return value to True
    return_value = True

    # Log the start of the verification process
    log.info(f"Verifying image folder pattern of {folder_path}...")

    # Check if the folder exists
    if not os.path.isdir(folder_path):
        # Log an error message if the folder does not exist
        log.error(
            f"...the provided path '{folder_path}' is not a valid folder. "
            "Please follow the folder structure documentation found at docs/image_folder_structure.md ..."
        )
        # Return False to indicate that the folder pattern is not valid
        return False

    # Create a regular expression pattern to match the required sub-folder names
    # The pattern should start with one or more digits (\d+) followed by an underscore (_)
    # After the underscore, it should match one or more word characters (\w+), which can be letters, numbers, or underscores
    # Example of a valid pattern matching name: 123_example_folder
    pattern = r"^\d+_\w+"

    # Get the list of sub-folders in the directory
    subfolders = [
        os.path.join(folder_path, subfolder)
        for subfolder in os.listdir(folder_path)
        if os.path.isdir(os.path.join(folder_path, subfolder))
    ]

    # Check the pattern of each sub-folder
    matching_subfolders = [
        subfolder
        for subfolder in subfolders
        if re.match(pattern, os.path.basename(subfolder))
    ]

    # Print non-matching sub-folders
    non_matching_subfolders = set(subfolders) - set(matching_subfolders)
    if non_matching_subfolders:
        # Log an error message if any sub-folders do not match the pattern
        log.error(
            f"...the following folders do not match the required pattern <number>_<text>: {', '.join(non_matching_subfolders)}"
        )
        # Log an error message suggesting to follow the folder structure documentation
        log.error(
            "...please follow the folder structure documentation found at docs/image_folder_structure.md ..."
        )
        # Return False to indicate that the folder pattern is not valid
        return False

    # Check if no sub-folders exist
    if not matching_subfolders:
        # Log an error message if no image folders are found
        log.error(
            f"...no image folders found in {folder_path}. "
            "Please follow the folder structure documentation found at docs/image_folder_structure.md ..."
        )
        # Return False to indicate that the folder pattern is not valid
        return False

    # Log the successful verification
    log.info(f"...valid")
    # Return True to indicate that the folder pattern is valid
    return return_value

_OPTIONAL_EMPTY_STRING_PARAMETERS = {"vae_dtype"}


def _is_empty_optional_parameter(name: str, value) -> bool:
    return (
        name in _OPTIONAL_EMPTY_STRING_PARAMETERS
        and isinstance(value, str)
        and not value.strip()
    )


def SaveConfigFile(
    parameters,
    file_path: str,
    exclusion: list = ["file_path", "save_as", "headless", "print_only"],
) -> None:
    """
    Saves the configuration parameters to a TOML file, excluding specified keys.

    This function iterates over a dictionary of parameters, filters out keys listed
    in the `exclusion` list, and saves the remaining parameters to a TOML file
    specified by `file_path`.

    Args:
        parameters (dict): Dictionary containing the configuration parameters.
        file_path (str): Path to the file where the filtered parameters should be saved.
        exclusion (list): List of keys to exclude from saving. Defaults to ["file_path", "save_as", "headless", "print_only"].
    """
    parameters = _normalize_resume_parameters(parameters)

    variables = {}
    for name, value in sorted(parameters, key=lambda x: x[0]):
        if name not in exclusion and value is not None and not _is_empty_optional_parameter(name, value):
            # Convert string representations of lists back to actual lists for specific parameters
            if name in ["network_args", "optimizer_args", "lr_scheduler_args"]:
                if isinstance(value, str):
                    if name == "optimizer_args":
                        log.debug(f"[SaveConfigFile] Processing {name}: '{value}' (type: {type(value).__name__})")
                    
                    if value == "[]" or value == "":
                        value = []
                    elif value.startswith("[") and value.endswith("]"):
                        # It's a JSON-like list string, try to parse it
                        try:
                            import json
                            value = json.loads(value)
                        except:
                            # If JSON parsing fails, try to evaluate as Python literal
                            try:
                                import ast
                                value = ast.literal_eval(value)
                                # Ensure it's a list
                                if not isinstance(value, list):
                                    value = [value]
                            except:
                                # If both fail, treat as space-separated arguments
                                value = value.strip("[]").split() if value.strip("[]") else []
                    else:
                        # Space-separated arguments like "conv_dim=4 conv_alpha=1"
                        # First remove commas (common user error when entering args)
                        # Then split by whitespace and clean each argument
                        if value.strip():
                            # Remove commas from the string first
                            value_cleaned = value.replace(',', ' ')
                            # Split by whitespace and clean each arg (remove quotes, extra spaces)
                            value = [arg.strip().strip("'\"") for arg in value_cleaned.split() if arg.strip()]
                            if name == "optimizer_args":
                                log.info(f"[SaveConfigFile] Cleaned {name}: {value}")
                        else:
                            value = []
                elif isinstance(value, list):
                    if name == "optimizer_args":
                        log.debug(f"[SaveConfigFile] {name} is already a list: {value}")
                    
                    # Clean commas from list items (in case they were split before comma removal)
                    cleaned_list = []
                    for item in value:
                        if isinstance(item, str):
                            # Strip spaces, then commas, then spaces again
                            cleaned_item = item.strip().strip(',').strip()
                            if cleaned_item:
                                cleaned_list.append(cleaned_item)
                        else:
                            cleaned_list.append(item)
                    value = cleaned_list
                    
                    if name == "optimizer_args" and cleaned_list != value:
                        log.info(f"[SaveConfigFile] Cleaned commas from {name} list: {cleaned_list}")
            
            # Ensure numeric fields are properly typed
            # Define numeric fields that should be converted from strings to numbers
            numeric_fields = [
                'learning_rate', 'max_grad_norm', 'guidance_scale', 'logit_mean', 'logit_std',
                'mode_scale', 'sigmoid_scale', 'lr_scheduler_power', 'lr_scheduler_timescale',
                'lr_scheduler_min_lr_ratio', 'network_alpha', 'base_weights_multiplier',
                'vae_chunk_size', 'blocks_to_swap', 'min_timestep', 'max_timestep', 'discrete_flow_shift', 'flow_shift',
                'scale_weight_norms', 'dataset_resolution_width', 'dataset_resolution_height',
                'dataset_batch_size', 'max_train_steps', 'max_train_epochs', 'seed',
                'gradient_accumulation_steps', 'sample_every_n_steps', 'sample_every_n_epochs',
                'save_every_n_steps', 'save_every_n_epochs', 'save_last_n_epochs',
                'save_last_n_steps', 'save_last_n_epochs_state', 'save_last_n_steps_state',
                'network_dim', 'lr_warmup_steps', 'lr_decay_steps', 'lr_scheduler_num_cycles',
                'ddp_timeout', 'max_data_loader_n_workers',
                'num_processes', 'num_machines', 'num_cpu_threads_per_process', 'main_process_port',
                'caching_latent_batch_size', 'caching_latent_num_workers', 'caching_latent_console_width',
                'caching_latent_console_num_images', 'caching_teo_batch_size', 'caching_teo_num_workers',
                'sample_width', 'sample_height', 'sample_steps', 'sample_guidance_scale', 'sample_seed',
                'timestep_boundary', 'num_frames', 'vae_spatial_tile_sample_min_size',
                # WAN/Qwen specific numeric fields
                'dit_in_channels', 'num_layers', 'network_dropout', 'sample_num_frames', 'num_timestep_buckets',
                'sample_discrete_flow_shift', 'sample_cfg_scale', 'dataset_qwen_image_edit_control_resolution_width',
                'dataset_qwen_image_edit_control_resolution_height',
                # Torch compile
                'compile_cache_size_limit',
                # LTX-2 numeric fields
                'width', 'height', 'split_attn_chunk_size', 'block_swap_ring_size',
                'blocks_to_checkpoint', 'ltx2_first_frame_conditioning_p',
                'dataset_num_frames', 'dataset_frame_stride', 'dataset_frame_sample',
                'dataset_max_frames', 'dataset_source_fps', 'dataset_target_fps',
                'caching_latent_vae_spatial_tile_size', 'caching_latent_vae_spatial_tile_overlap',
                'caching_latent_vae_temporal_tile_size', 'caching_latent_vae_temporal_tile_overlap',
                'caching_latent_vae_chunk_size',
                'sample_vae_tile_size', 'sample_vae_tile_overlap',
                'sample_vae_temporal_tile_size', 'sample_vae_temporal_tile_overlap'
            ]

            if name in numeric_fields and value is not None:
                if isinstance(value, str):
                    # Try to convert string to appropriate numeric type
                    try:
                        # First try to convert to float (handles integers, decimals, and scientific notation)
                        value = float(value)
                        # If the float is a whole number, convert to int for cleaner TOML
                        if value.is_integer():
                            value = int(value)
                        log.debug(f"Converted {name} from string to {type(value).__name__}: {value}")
                    except (ValueError, TypeError):
                        log.warning(f"Could not convert {name} value '{value}' to numeric type, keeping as string")
                elif isinstance(value, list) and len(value) == 1:
                    # Handle single-element lists that should be scalars
                    value = value[0]
                    log.debug(f"Converted {name} from single-element list to scalar: {value}")

            variables[name] = value

    folder_path = os.path.dirname(file_path)
    if folder_path and not os.path.exists(folder_path):
        os.makedirs(folder_path)
        log.info(f"Creating folder {folder_path} for the configuration file...")

    with open(file_path, "w", encoding="utf-8") as file:
        toml.dump(variables, file)


def save_training_preview_config(
    parameters,
    preview_name: str,
    exclusion: list,
    mandatory_keys: list | None = None,
) -> str:
    """Write a non-executing run config so Print Command previews the real payload."""
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", preview_name or "training")
    preview_dir = os.path.join(tempfile.gettempdir(), "musubi_gui_training_previews")
    os.makedirs(preview_dir, exist_ok=True)
    file_path = os.path.join(preview_dir, f"{safe_name}_preview.toml")
    SaveConfigFileToRun(
        parameters=parameters,
        file_path=file_path,
        exclusion=exclusion,
        mandatory_keys=mandatory_keys,
    )
    return file_path
        
def manage_additional_parameters(additional_params: str, args_to_add: list = None, args_to_remove: list = None) -> str:
    """
    Manage additional parameters by adding or removing specific arguments without losing user-written values.
    
    Args:
        additional_params: The current additional_parameters string
        args_to_add: List of argument strings to add (e.g., ['--disable_numpy_memmap', '--metadata_arch "qwen-image-edit-plus"'])
        args_to_remove: List of argument strings to remove (e.g., ['--disable_numpy_memmap'])
    
    Returns:
        Modified additional_parameters string with requested args added/removed
    """
    if args_to_add is None:
        args_to_add = []
    if args_to_remove is None:
        args_to_remove = []
    
    if not additional_params and not args_to_add:
        return ""
    
    # Parse existing parameters into a list of tokens
    # Split by spaces, but preserve quoted strings
    try:
        if additional_params.strip():
            existing_args = shlex.split(additional_params)
        else:
            existing_args = []
    except Exception:
        # Fallback: simple split if shlex fails
        existing_args = additional_params.split() if additional_params.strip() else []
    
    # Remove arguments that should be removed
    args_to_remove_normalized = []
    for arg in args_to_remove:
        # Normalize: remove leading dashes, handle both --arg and arg forms
        # Also handle quoted args like '--metadata_arch "qwen-image-edit-plus"'
        normalized = arg.lstrip('-').split()[0]  # Get first word before any quotes
        args_to_remove_normalized.append(normalized)
    
    # Build list of args to keep (excluding ones to remove)
    filtered_args = []
    i = 0
    while i < len(existing_args):
        arg = existing_args[i]
        # Check if this arg should be removed
        should_remove = False
        normalized_arg = arg.lstrip('-')
        
        for remove_arg in args_to_remove_normalized:
            if normalized_arg == remove_arg:
                should_remove = True
                # If it's a flag with a value (like --metadata_arch "value"), skip the value too
                if i + 1 < len(existing_args) and not existing_args[i + 1].startswith('-'):
                    i += 1  # Skip the value
                break
        
        if not should_remove:
            filtered_args.append(arg)
        i += 1
    
    # Add new arguments (avoid duplicates)
    args_to_add_normalized = []
    for arg in args_to_add:
        # Normalize for duplicate checking
        normalized = arg.lstrip('-').split()[0]  # Get first word (e.g., 'disable_numpy_memmap' from '--disable_numpy_memmap')
        args_to_add_normalized.append(normalized)
    
    # Check which args to add are not already present
    existing_normalized = [arg.lstrip('-').split()[0] for arg in filtered_args]
    for arg in args_to_add:
        normalized = arg.lstrip('-').split()[0]
        if normalized not in existing_normalized:
            # Parse the arg to add (handle quoted strings properly)
            try:
                parsed = shlex.split(arg)
                filtered_args.extend(parsed)
            except Exception:
                # Fallback: simple append
                filtered_args.append(arg)
    
    # Return as space-separated string
    return ' '.join(filtered_args) if filtered_args else ""


def _normalize_logging_fields_for_run_config(variables: dict) -> None:
    """
    Clean logging-related values before saving a runtime TOML.

    Empty strings from the GUI must not be written for `logging_dir` or `log_with`
    because the training backend treats any non-None logging_dir as active and will
    append a timestamp to it. An empty string therefore becomes a root-level
    `/<timestamp>` path on Linux or `F:\\<timestamp>` on Windows.
    """

    def _normalize_optional_text(value):
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    def _to_forward_slashes(value: str) -> str:
        return value.replace("\\", "/") if isinstance(value, str) else value

    def _is_rootish_logging_dir(value: str) -> bool:
        normalized = _normalize_optional_text(value)
        if not normalized:
            return False

        normalized = os.path.expandvars(os.path.expanduser(normalized)).replace("\\", "/")
        return normalized in {"/", "//"} or re.fullmatch(r"[A-Za-z]:/*", normalized) is not None

    debug_mode_to_log_with = {
        "Enable Logging (TensorBoard)": "tensorboard",
        "Enable Logging (WandB)": "wandb",
        "Enable Logging (All)": "all",
    }

    log_with = _normalize_optional_text(variables.get("log_with"))
    debug_mode = variables.get("debug_mode")

    if not log_with and isinstance(debug_mode, str):
        log_with = debug_mode_to_log_with.get(debug_mode.strip())

    if not log_with:
        additional_parameters = variables.get("additional_parameters")
        if isinstance(additional_parameters, str) and additional_parameters.strip():
            try:
                tokens = shlex.split(additional_parameters, posix=False)
            except Exception:
                tokens = additional_parameters.split()

            for idx, token in enumerate(tokens):
                if token.startswith("--log_with="):
                    candidate = token.split("=", 1)[1].strip()
                elif token == "--log_with" and idx + 1 < len(tokens):
                    candidate = str(tokens[idx + 1]).strip()
                else:
                    continue

                if candidate in ["tensorboard", "wandb", "all"]:
                    log_with = candidate
                    break

    output_dir = _normalize_optional_text(variables.get("output_dir")) or ""
    logging_dir = _normalize_optional_text(variables.get("logging_dir"))
    if logging_dir and _is_rootish_logging_dir(logging_dir):
        logging_dir = None

    if log_with in ["tensorboard", "wandb", "all"]:
        if not logging_dir:
            base_dir = output_dir if output_dir else "."
            logging_dir = os.path.join(base_dir, "logs")
        elif not os.path.isabs(logging_dir) and output_dir:
            logging_dir = os.path.join(output_dir, logging_dir)

    if log_with:
        variables["log_with"] = log_with
    else:
        variables.pop("log_with", None)

    if logging_dir:
        variables["logging_dir"] = _to_forward_slashes(logging_dir)
    else:
        variables.pop("logging_dir", None)


def _with_sample_text_encoder_device(parameters):
    """A preset that caches text encoder outputs on the CPU does so because the text encoder does not fit the GPU:
    training then encodes its sample prompts on the CPU too (``sample_text_encoder_device``; the trainers load the text
    encoder on the GPU for them otherwise, before the DiT)."""
    values = dict(parameters)
    if str(values.get("caching_teo_device") or "").strip().lower() != "cpu" or not str(values.get("sample_prompts") or "").strip():
        return parameters
    return [(k, v) for k, v in parameters if k != "sample_text_encoder_device"] + [("sample_text_encoder_device", "cpu")]


def SaveConfigFileToRun(
    parameters,
    file_path: str,
    exclusion: list = ["file_path", "save_as", "headless", "print_only"],
    mandatory_keys: list | None = None,
) -> None:
    """
    Saves the configuration parameters to a TOML file, excluding specified keys.

    This function iterates over a dictionary of parameters, filters out keys listed
    in the `exclusion` list, and saves the remaining parameters to a TOML file
    specified by `file_path`.

    Args:
        parameters (dict): Dictionary containing the configuration parameters.
        file_path (str): Path to the file where the filtered parameters should be saved.
        exclusion (list): List of keys to exclude from saving. Defaults to ["file_path", "save_as", "headless", "print_only"].
    """
    parameters = _normalize_resume_parameters(parameters)
    parameters = _with_sample_text_encoder_device(parameters)

    # File path parameters that should be excluded if empty
    FILE_PATH_PARAMETERS = [
        # Model and weight paths
        "network_weights", "base_weights", "dit", "vae", "text_encoder",
        "weights", "pretrained_model_name_or_path", "state_dict",
        "checkpoint", "ckpt", "safetensors", "model_path",
        # LTX-2 model paths (LTX-2.5 split pack: text encoder, video VAE, audio VAE)
        "ltx2_checkpoint", "gemma_root", "gemma_safetensors", "ltx2_text_encoder_checkpoint", "ltx2_video_vae", "ltx2_audio_vae",
        # MiniMax H3 model paths
        "video_vae", "audio_vae", "h3_guidance_loss_uncond_cache",
        # Kandinsky 6 snapshot folders
        "vocoder", "text_encoder_qwen", "text_encoder_clip", "text_encoder_omni",
        
        # Text encoder paths
        "text_encoder1", "text_encoder2", 
        "caching_teo_text_encoder", "caching_teo_text_encoder1", "caching_teo_text_encoder2",
        
        # Resume and state paths  
        "resume", "resume_from_huggingface",
        
        # Sample and prompt paths
        "sample_prompts", "prompt_file", "from_file",
        
        # Config and tracker paths
        "log_tracker_config", "dataset_config",
        
        # Output paths for specific file formats (only when used as input)
        "jsonl_output_file", "image_jsonl_file", "video_jsonl_file",
        
        # Latent paths
        "latent_path",
        
        # Generated paths that should not be saved when empty
        "generated_toml_path",
    ]
    
    variables = {}
    has_base_weights = False
    for name, value in sorted(strip_path_parameters(parameters), key=lambda x: x[0]):
        if name in exclusion:
            continue
        # nargs="*" options must reach argparse as lists: read_config_from_file passes TOML values through
        # unconverted, so a single string made the backend iterate over its characters
        # ("base_weights" sorts before "base_weights_multiplier")
        if name == "base_weights":
            value = split_path_list(value) or None
            has_base_weights = bool(value)
        elif name == "base_weights_multiplier":
            value = (split_float_list(value) or None) if has_base_weights else None
        # Optional string-valued parameters must be omitted when blank so argparse
        # can apply the model-specific default instead of receiving an invalid value.
        if _is_empty_optional_parameter(name, value):
            continue
        # Skip empty string for log_with parameter (causes accelerate error)
        if name == "log_with" and value == "":
            continue
        
        # Skip empty strings for file path parameters (prevents FileNotFoundError)
        if isinstance(value, str) and value == "":
            # Check if this is a known file path parameter
            if name in FILE_PATH_PARAMETERS:
                continue
            # Check if parameter name suggests it's a file path
            if any(keyword in name.lower() for keyword in ["path", "file", "weights", "model", "checkpoint", "ckpt"]):
                # But allow some specific parameters that can be empty
                if name not in ["output_dir", "output_name", "comment", "metadata_author", 
                               "metadata_description", "metadata_license", "metadata_tags", 
                               "metadata_title", "extra_accelerate_launch_args",
                               "additional_parameters", "wandb_api_key", "tracker_name",
                               "tracker_run_name", "log_tracker_name", "log_tracker_config"]:
                    continue
        
        # Skip metadata_reso and metadata_arch when empty to prevent parsing errors
        # The training script will use architecture-appropriate defaults when these are not present
        if name in ["metadata_reso", "metadata_arch"] and isinstance(value, str) and value == "":
            continue
        
        # Skip HuggingFace parameters if they are empty strings (prevent upload attempts)
        if name in ["huggingface_repo_id", "huggingface_token", "huggingface_path_in_repo", 
                   "huggingface_repo_type", "huggingface_repo_visibility"]:
            if isinstance(value, str) and value == "":
                continue
        
        # Convert string representations of lists back to actual lists for specific parameters
        if name in ["network_args", "optimizer_args", "lr_scheduler_args"]:
            if isinstance(value, str):
                if value == "[]" or value == "":
                    value = []
                elif value.startswith("[") and value.endswith("]"):
                    # It's a JSON-like list string, try to parse it
                    try:
                        import json
                        value = json.loads(value)
                    except:
                        # If JSON parsing fails, try to evaluate as Python literal
                        try:
                            import ast
                            value = ast.literal_eval(value)
                            # Ensure it's a list
                            if not isinstance(value, list):
                                value = [value]
                        except:
                            # If both fail, treat as space-separated arguments
                            value = value.strip("[]").split() if value.strip("[]") else []
                else:
                    # Space-separated arguments like "conv_dim=4 conv_alpha=1"
                    # Clean up each argument to remove any quotes or extra formatting
                    value = [arg.strip().strip("'\"") for arg in value.split()] if value.strip() else []
        
        # Convert 0 to None for parameters that musubi tuner expects as None when disabled
        # This prevents ZeroDivisionError in modulo operations in the training backend
        # Verified against actual backend code in musubi-tuner/src/musubi_tuner/hv_train_network.py
        zero_to_none_params = [
            # These 4 cause ZeroDivisionError when used in modulo operations:
            "sample_every_n_steps",  # Line 365: steps % value
            "sample_every_n_epochs",  # Line 367: epoch % value  
            "save_every_n_steps",    # Line 2250: step % value
            "save_every_n_epochs",   # Line 2299: (epoch+1) % value
            # Checkpoint cleanup parameters: 0 = keep all (None), N = keep only last N
            "save_last_n_epochs", "save_last_n_steps",
            "save_last_n_epochs_state", "save_last_n_steps_state",
            # Memory/model optimization parameters:
            "blocks_to_swap", "min_timestep", "num_timestep_buckets",
            "vae_chunk_size", "vae_spatial_tile_sample_min_size",
            "network_dim", "num_layers",  # 0 means auto-detection = None
            "max_train_epochs",  # 0 means use max_train_steps instead = None
            "timestep_boundary",  # 0.0 means auto-detect = None
            "compile_cache_size_limit"  # 0 means use PyTorch default
        ]
        if name in zero_to_none_params and value == 0:
            value = None
        # partial gradient checkpointing: an int under its dest, 0 included (a Gradio number can arrive as 4.0)
        if name == "gradient_checkpointing_skip_blocks":
            from .checkpoint_skip import runtime_value

            value = runtime_value(value)
        
        # Skip compile_dynamic when it's "auto" (the default value)
        if name == "compile_dynamic" and value == "auto":
            continue
        
        # Convert empty strings to None for parameters that musubi tuner expects as None
        empty_to_none_params = [
            "base_weights", "dit", "vae", "network_weights",
            "log_tracker_config", "metadata_title", "wandb_api_key",
            "dit_high_noise", "t5", "clip", "text_encoder"
        ]
        if name in empty_to_none_params and isinstance(value, str) and value == "":
            value = None

        # Skip false values for store_true parameters - they should not be saved to config
        # argparse will correctly default them to False when absent from config
        store_true_params = [
            # Common parameters
            "sdpa", "use_legacy_sdpa", "flash_attn", "sage_attn", "xformers", "flash3", "split_attn",
            "persistent_data_loader_workers", "gradient_checkpointing", "gradient_checkpointing_cpu_offload",
            "ddp_gradient_as_bucket_view", "ddp_static_graph", "sample_at_first",
            "img_in_txt_in_offloading", "preserve_distribution_shape", "no_metadata",
            "save_state", "save_state_on_train_end", "save_state_to_huggingface",
            "resume_from_huggingface", "async_upload", "fused_backward_pass",
            # Wan/Qwen specific parameters
            "fp8_llm", "vae_tiling", "fp8_vl", "fp8_base", "fp8_scaled", "fp8_t5", "fp8_text_encoder",
            "convrot_int8",  # Krea 2 ConvRot INT8 base quantization - store_true, omit when False
            "edit", "edit_plus", "full_bf16", "full_fp16", "offload_inactive_dit", "vae_cache_cpu",
            "force_v2_1_time_embedding", "one_frame",
            # Multi-GPU parameter - should not be passed when False
            "multi_gpu",
            # Model loading parameters
            "disable_numpy_memmap",  # Store-true parameter - don't save when False
            "use_pinned_memory_for_block_swap",  # Store-true parameter - don't save when False
            "block_swap_h2d_only",  # Store-true parameter - don't save when False
            "use_unconditional_dit_for_lora_sampling", "turbo_dit_cache",
            "validate_caption_structure", "warn_on_caption_issues", "log_loss_stats",
            # Torch compile parameters - store_true flags
            "compile", "compile_fullgraph", "compile_resident_blocks_only",
            # Mage-Flow / HiDream-O1 / Kandinsky 6 store_true flags - omit from run TOML when False
            "is_edit", "skip_t2i_visual_dummy", "quantized_qwen",
            # MiniMax H3 store_true flags - omit from run TOML when False
            "prune_adaln", "video_only", "h3_teacher_matching",
            "h3_allow_experimental_sample_duration", "nvfp4_scaled_mm", "disable_mmap",
            # LTX-2 store_true flags - omit from run TOML when False
            "gemma_load_in_8bit", "gemma_load_in_4bit", "cpu_staged_checkpoint_loading",
            "fp8_w8a8", "nf4_base", "int8_convrot_dynamic", "int8_convrot_base",
            "int8_convrot_no_mse_clip", "int8_fused_quant", "blockwise_checkpointing",
            "ltx2_low_ram_load", "separate_audio_buckets", "train_connectors",
            "no_convert_to_comfy", "no_save_original_lora", "dim_from_weights",
            "sample_with_offloading", "sample_tiled_vae", "sample_merge_audio",
            "sample_disable_audio", "sample_audio_only",
            # Additional Wan parameters that should not be passed when False
            "fp8_llm"  # This was already in the list but ensuring it's complete
        ]
        if name in store_true_params and value is False:
            continue
        
        variables[name] = value

    # Ensure mandatory keys exist (skip if exclusion removes them)
    if mandatory_keys:
        mandatory_set = set(mandatory_keys)
        present_keys = set(variables.keys())
        missing = mandatory_set - present_keys
        for key in missing:
            value = next((value for name, value in parameters if name == key), None)
            if key == "dataset_config" and not value:
                raise ValueError("dataset_config missing for training run; please retry saving configuration.")
            if key in ["dit", "vae", "text_encoder"] and (not value or value == ""):
                raise ValueError(f"{key} model path is required for training but is missing or empty. Please set it in the Model Settings section.")
            variables[key] = value

    folder_path = os.path.dirname(file_path)
    if folder_path and not os.path.exists(folder_path):
        os.makedirs(folder_path)
        log.info(f"Creating folder {folder_path} for the configuration file...")

    _normalize_logging_fields_for_run_config(variables)

    with open(file_path, "w", encoding="utf-8") as file:
        toml.dump(variables, file)


def save_to_file(content):
    """
    Appends the given content to a file named 'print_command.txt' within a 'logs' directory.

    This function checks for the existence of a 'logs' directory and creates it if
    it doesn't exist. Then, it appends the provided content along with a newline character
    to the 'print_command.txt' file within this directory.

    Args:
        content (str): The content to be saved to the file.
    """
    logs_directory = "logs"
    file_path = os.path.join(logs_directory, "print_command.txt")

    # Ensure the 'logs' directory exists
    if not os.path.exists(logs_directory):
        os.makedirs(logs_directory)

    # Append content to the specified file
    try:
        with open(file_path, "a", encoding="utf-8") as file:
            file.write(content + "\n")
    except IOError as e:
        print(f"Error: Could not write to file - {e}")
    except OSError as e:
        print(f"Error: Could not create 'logs' directory - {e}")


def check_duplicate_filenames(
    folder_path: str,
    image_extension: list = [".gif", ".png", ".jpg", ".jpeg", ".webp"],
) -> None:
    """
    Checks for duplicate image filenames in a given folder path.

    This function walks through the directory structure of the given folder path,
    and logs a warning if it finds files with the same name but different image extensions.
    This can lead to issues during training if not handled properly.

    Args:
        folder_path (str): The path to the folder containing image files.
        image_extension (list, optional): List of image file extensions to consider.
            Defaults to [".gif", ".png", ".jpg", ".jpeg", ".webp"].
    """
    # Initialize a flag to track if duplicates are found
    duplicate = False

    # Log the start of the duplicate check
    log.info(
        f"Checking for duplicate image filenames in training data directory {folder_path}..."
    )

    # Walk through the directory structure
    for root, dirs, files in os.walk(folder_path):
        # Initialize a dictionary to store filenames and their paths
        filenames = {}

        # Process each file in the current directory
        for file in files:
            # Split the filename and extension
            filename, extension = os.path.splitext(file)

            # Check if the extension is in the list of image extensions
            if extension.lower() in image_extension:
                # Construct the full path to the file
                full_path = os.path.join(root, file)

                # Check if the filename is already in the dictionary
                if filename in filenames:
                    # If it is, compare the existing path with the current path
                    existing_path = filenames[filename]
                    if existing_path != full_path:
                        # Log a warning if the paths are different
                        log.warning(
                            f"...same filename '{filename}' with different image extension found. This will cause training issues. Rename one of the file."
                        )
                        log.warning(f"  Existing file: {existing_path}")
                        log.warning(f"  Current file: {full_path}")

                        # Set the duplicate flag to True
                        duplicate = True
                else:
                    # If not, add the filename and path to the dictionary
                    filenames[filename] = full_path

    # If no duplicates were found, log a message indicating validation
    if not duplicate:
        log.info("...valid")


def validate_file_path(file_path: str) -> bool:
    if file_path == "":
        return True
    msg = f"Validating {file_path} existence..."
    if not os.path.isfile(file_path):
        log.error(f"{msg} FAILED: does not exist")
        return False
    log.info(f"{msg} SUCCESS")
    return True


def validate_folder_path(
    folder_path: str,
    can_be_written_to: bool = False,
    create_if_not_exists: bool = False,
) -> bool:
    if folder_path == "":
        return True
    msg = f"Validating {folder_path} existence{' and writability' if can_be_written_to else ''}..."
    if not os.path.isdir(folder_path):
        if create_if_not_exists:
            os.makedirs(folder_path)
            log.info(f"{msg} SUCCESS")
            return True
        else:
            log.error(f"{msg} FAILED: does not exist")
            return False
    if can_be_written_to and not os.access(folder_path, os.W_OK):
        log.error(f"{msg} FAILED: is not writable.")
        return False
    log.info(f"{msg} SUCCESS")
    return True


def validate_toml_file(file_path: str) -> bool:
    if file_path == "":
        return True
    msg = f"Validating toml {file_path} existence and validity..."
    if not os.path.isfile(file_path):
        log.error(f"{msg} FAILED: does not exist")
        return False

    try:
        toml.load(file_path)
    except:
        log.error(f"{msg} FAILED: is not a valid toml file.")
        return False
    log.info(f"{msg} SUCCESS")
    return True


# def validate_model_path(pretrained_model_name_or_path: str) -> bool:
#     """
#     Validates the pretrained model name or path against Hugging Face models or local paths.

#     Args:
#         pretrained_model_name_or_path (str): The pretrained model name or path to validate.

#     Returns:
#         bool: True if the path is a valid Hugging Face model or exists locally; False otherwise.
#     """
#     from .class_source_model import default_models

#     msg = f"Validating {pretrained_model_name_or_path} existence..."

#     # Check if it matches the Hugging Face model pattern
#     if re.match(r"^[\w-]+\/[\w-]+$", pretrained_model_name_or_path):
#         log.info(f"{msg} SKIPPING: huggingface.co model")
#     elif pretrained_model_name_or_path in default_models:
#         log.info(f"{msg} SUCCESS")
#     else:
#         # If not one of the default models, check if it's a valid local path
#         if not validate_file_path(
#             pretrained_model_name_or_path
#         ) and not validate_folder_path(pretrained_model_name_or_path):
#             log.info(f"{msg} FAILURE: not a valid file or folder")
#             return False
#     return True


def is_file_writable(file_path: str) -> bool:
    """
    Checks if a file is writable.

    Args:
        file_path (str): The path to the file to be checked.

    Returns:
        bool: True if the file is writable, False otherwise.
    """
    # If the file does not exist, it is considered writable
    if not os.path.exists(file_path):
        return True

    try:
        # Attempt to open the file in append mode to check if it can be written to
        with open(file_path, "a", encoding="utf-8"):
            pass
        # If the file can be opened, it is considered writable
        return True
    except IOError as e:
        # If an IOError occurs, the file cannot be written to
        log.info(f"Error: {e}. File '{file_path}' is not writable.")
        return False


def print_command_and_toml(run_cmd, tmpfilename=""):
    log.warning(
        "Here is the trainer command as a reference. It will not be executed:\n"
    )
    # Reconstruct the safe command string for display
    command_to_run = " ".join(run_cmd)

    print(command_to_run)
    print("")

    if tmpfilename != "":
        log.info(f"Showing toml config file: {tmpfilename}")
        print("")
        with open(tmpfilename, "r", encoding="utf-8") as toml_file:
            log.info(toml_file.read())
        log.info(f"end of toml config file: {tmpfilename}")

        save_to_file(command_to_run)


def validate_args_setting(input_string):
    # Regex pattern to handle multiple conditions:
    # - Empty string is valid
    # - Single or multiple key/value pairs with exactly one space between pairs
    # - No spaces around '=' and no spaces within keys or values
    pattern = r"^(\S+=\S+)( \S+=\S+)*$|^$"
    if re.match(pattern, input_string):
        return True
    else:
        log.info(f"'{input_string}' is not a valid settings string.")
        log.info(
            "A valid settings string must consist of one or more key/value pairs formatted as key=value, with no spaces around the equals sign or within the value. Multiple pairs should be separated by a space."
        )
        return False


def run_gui_training_action(action, *, display_name: str, print_only: bool, is_running=None):
    """Run a GUI training/preview callback with a clear, non-misleading result."""
    try:
        result = action()
    except gr.Error:
        raise
    except Exception as exc:
        log.exception("Failed to start %s training", display_name)
        raise gr.Error(
            f"{type(exc).__name__}: {exc}",
            title=f"{display_name} training could not start",
            duration=None,
            print_exception=False,
        ) from exc

    if print_only:
        gr.Info("Training command preview generated. Check the console/log for the full command.")
    elif is_running is None or is_running():
        gr.Info("Training started. Please check the console for progress.")
    return result


class TrainingCancelled(RuntimeError):
    """Raised when the user stops a managed caching or training subprocess."""


def cancelled_training_updates(headless: bool):
    """Return the standard GUI state for a workflow cancelled before training starts."""
    return (
        gr.update(visible=True),
        gr.update(visible=headless),
        gr.update(interactive=True),
        gr.update(value="Training stopped by user"),
        gr.update(),
    )


def validate_block_swap_options(param_dict: dict, *, lora_training: bool = True) -> None:
    """Fail early for combinations the backend H2D offloader cannot run safely."""
    raw_ring_size = param_dict.get("block_swap_ring_size", 2)
    if raw_ring_size in (None, ""):
        raw_ring_size = 2
    try:
        ring_size = int(raw_ring_size)
    except (TypeError, ValueError) as exc:
        raise ValueError("block_swap_ring_size must be an integer of at least 1.") from exc

    if ring_size < 1:
        raise ValueError("block_swap_ring_size must be at least 1.")

    if not bool(param_dict.get("block_swap_h2d_only", False)):
        return

    try:
        blocks_to_swap = int(param_dict.get("blocks_to_swap", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError("blocks_to_swap must be a positive integer when H2D-only block swap is enabled.") from exc

    if not lora_training:
        raise ValueError("H2D-only block swap is supported only for frozen-base LoRA training.")
    if blocks_to_swap < 1:
        raise ValueError("H2D-only block swap requires blocks_to_swap to be greater than 0.")
    if not bool(param_dict.get("gradient_checkpointing", False)):
        raise ValueError("H2D-only block swap requires gradient checkpointing during training.")
    # the backend rejects activation CPU offload at start-up (it moves streamed blocks to the CPU and corrupts the
    # H2D ring); LTX-2's Sample With Offloading works, since its sampler rebuilds the ring after each of its moves
    if bool(param_dict.get("gradient_checkpointing_cpu_offload", False)):
        raise ValueError("H2D-only block swap cannot be combined with activation CPU offload (Gradient Checkpointing CPU Offload): disable one of them.")


_DISABLED_COMPILE_BACKENDS = {"", "0", "false", "no", "none", "off"}
_NATIVE_CODEGEN_BACKENDS = {"inductor"}


def is_torch_compile_requested(parameters) -> bool:
    """Return whether direct torch.compile or Accelerate Dynamo is enabled."""
    if parameters is None:
        return False
    values = dict(parameters) if not isinstance(parameters, dict) else parameters
    compile_value = values.get("compile", False)
    if isinstance(compile_value, str):
        direct_compile = compile_value.strip().casefold() not in _DISABLED_COMPILE_BACKENDS
    else:
        direct_compile = bool(compile_value)
    dynamo_backend = str(values.get("dynamo_backend") or "no").strip().casefold()
    return direct_compile or dynamo_backend not in _DISABLED_COMPILE_BACKENDS


def requires_native_compile_toolchain(parameters) -> bool:
    """Return whether the selected compile backend emits native host code."""
    if parameters is None:
        return False
    values = dict(parameters) if not isinstance(parameters, dict) else parameters
    compile_value = values.get("compile", False)
    if isinstance(compile_value, str):
        direct_compile = compile_value.strip().casefold() not in _DISABLED_COMPILE_BACKENDS
    else:
        direct_compile = bool(compile_value)
    compile_backend = str(values.get("compile_backend") or "inductor").strip().casefold()
    dynamo_backend = str(values.get("dynamo_backend") or "no").strip().casefold()
    return (direct_compile and compile_backend in _NATIVE_CODEGEN_BACKENDS) or (
        dynamo_backend in _NATIVE_CODEGEN_BACKENDS
    )


def _compile_env_flag(env: dict, name: str, default: bool) -> bool:
    value = env.get(name)
    if value is None:
        return default
    return str(value).strip().casefold() not in _DISABLED_COMPILE_BACKENDS


CACHING_ERROR_HINTS = (
    (
        ("bn.running_mean", "bn.running_var"),
        "The VAE file is missing the training statistics the trainer needs (bn.*). This usually means a "
        "ComfyUI/SwarmUI-packaged VAE was selected instead of the trainer's VAE. For FLUX.2 / FLUX Klein use "
        "FLUX_2_Klein_Train_VAE.safetensors, and for Z-Image use Z_Image_Train_VAE.safetensors, both from the "
        "model downloader.",
    ),
    (
        ("Missing key(s) in state_dict", "Unexpected key(s) in state_dict"),
        "The model file does not match the architecture the trainer expected. Re-check that the DiT / VAE / "
        "Text Encoder boxes point at files for this model family and version.",
    ),
    (
        ("No training items found", "no images found", "num train items / 学習画像、動画数: 0"),
        "The dataset produced zero items. Check the dataset folder path, the caption extension, and that the "
        "latent/Text Encoder caches were built for this same model version.",
    ),
    (
        ("CUDA out of memory", "torch.OutOfMemoryError"),
        "The GPU ran out of memory during caching. Lower the caching batch size, or lower the resolution / "
        "control resolution.",
    ),
)


def explain_subprocess_failure(output_tail: str) -> Optional[str]:
    """Map a known failure signature in captured output to an actionable hint, or None."""
    if not output_tail:
        return None
    for needles, hint in CACHING_ERROR_HINTS:
        if any(n in output_tail for n in needles):
            return hint
    return None


def run_subprocess_with_captured_errors(cmd, env, *, label: str, tail_lines: int = 40, executor=None):
    """Run `cmd`, streaming its output live while retaining the tail for error reporting.

    subprocess.run(..., check=True) raises CalledProcessError carrying only a return code, so the
    child's actual traceback is lost to whoever reads the GUI error. Here the child's output is
    echoed as it arrives (tqdm progress bars keep working) and the last `tail_lines` lines are kept,
    so a failure can report what actually went wrong.

    Raises RuntimeError with the captured tail on non-zero exit.
    """
    from collections import deque

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **utf8_subprocess_options(env),
    )
    if executor is not None:
        executor.process = proc
        executor._cancel_requested = False

    # newline="" keeps line terminators untranslated, so tqdm's "\r" progress updates are echoed
    # as in-place redraws instead of scrolling one line per update.
    try:
        proc.stdout.reconfigure(newline="")
    except (AttributeError, ValueError):  # not a TextIOWrapper on some platforms
        pass

    tail = deque(maxlen=tail_lines)
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            stripped = line.rstrip("\r\n")
            if stripped.strip():
                tail.append(stripped)
    finally:
        proc.stdout.close()
        returncode = proc.wait()

    if executor is not None and executor._cancel_requested:
        executor._cancel_requested = False
        raise TrainingCancelled(f"{label} stopped by user")

    if returncode != 0:
        output_tail = "\n".join(tail)
        hint = explain_subprocess_failure(output_tail)
        log.error(f"{label} failed with return code {returncode}")
        if output_tail:
            log.error(f"--- last output from {label} ---\n{output_tail}")
        if hint:
            log.error(f"Likely cause: {hint}")

        message = f"{label} failed with return code {returncode}."
        if hint:
            message += f"\n\nLikely cause: {hint}"
        if output_tail:
            message += f"\n\nLast output:\n{output_tail}"
        raise RuntimeError(message)

    return returncode


def setup_environment(
    allow_distributed: Optional[bool] = None,
    *,
    compile_requested: bool = False,
):
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        rf"{scriptdir}{os.pathsep}{musubi_src_dir}{os.pathsep}{scriptdir}/sd-scripts{os.pathsep}{env.get('PYTHONPATH', '')}"
    )
    env["TF_ENABLE_ONEDNN_OPTS"] = "0"
    env["PYTHONIOENCODING"] = SUBPROCESS_PYTHONIOENCODING
    env["PYTHONUTF8"] = "1"
    # torch 2.13 puts cuDNN attention first for SDPA on compute capability 9.x / 10.x (H100, H200, B200) with
    # cuDNN > 9.15, and cuDNN SDPA can return NaN gradients from finite inputs (cudnn-frontend #1072 / #160;
    # SimpleTuner disabled it on 2026-10-26). Deprioritized, SDPA takes flash / memory-efficient attention there too.
    env.setdefault("TORCH_CUDNN_SDPA_DEPRIORITIZED", "1")

    if allow_distributed is False:
        env = _sanitize_distributed_env(env)

    if os.name == "nt":
        env["XFORMERS_FORCE_DISABLE_TRITON"] = "1"
        # torch's allocator for the CPU (mimalloc, on Windows) keeps freed memory until a later allocation clears it: after
        # the first step with pinned block swap the unpinned copy of every swapped block stayed in RAM
        env.setdefault("MIMALLOC_PURGE_DELAY", "0")

    if compile_requested:
        status = ensure_compile_environment(
            env,
            project_root=scriptdir,
            cache_dir=os.path.join(scriptdir, ".cache", "torch_compile"),
            require_cuda_toolkit=_compile_env_flag(
                env, "MUSUBI_TORCH_COMPILE_REQUIRE_CUDA", False
            ),
            require_ninja=_compile_env_flag(
                env, "MUSUBI_TORCH_COMPILE_REQUIRE_NINJA", False
            ),
            require_openmp=_compile_env_flag(
                env, "MUSUBI_TORCH_COMPILE_REQUIRE_OPENMP", True
            ),
        )
        env["MUSUBI_TORCH_COMPILE_REQUESTED"] = "1"
        env["MUSUBI_TORCH_COMPILE_READY"] = "1" if status.ok else "0"
        env["MUSUBI_TORCH_COMPILE_DETAIL"] = status.detail
        if status.ok:
            log.info(f"torch.compile toolchain ready: {status.detail}")
        else:
            message = f"torch.compile toolchain unavailable: {status.detail}"
            env["MUSUBI_TORCH_COMPILE_ACTIVE"] = "0"
            if _compile_env_flag(env, "MUSUBI_TORCH_COMPILE_FALLBACK", True):
                log.warning(f"{message}. Training will continue without torch.compile.")
            else:
                log.error(message)
                raise RuntimeError(message)

    return env


def utf8_subprocess_options(env=None):
    """Return a matched UTF-8 child environment and non-throwing text decoder."""
    process_env = setup_environment() if env is None else dict(env)
    process_env["PYTHONIOENCODING"] = SUBPROCESS_PYTHONIOENCODING
    process_env["PYTHONUTF8"] = "1"
    return {
        "text": True,
        "encoding": SUBPROCESS_TEXT_ENCODING,
        "errors": SUBPROCESS_TEXT_ERRORS,
        "env": process_env,
    }


def _sanitize_distributed_env(env: dict) -> dict:
    distributed_keys = [
        "LOCAL_RANK",
        "RANK",
        "WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "NODE_RANK",
        "PMI_SIZE",
        "PMI_RANK",
        "PMI_LOCAL_RANK",
        "OMPI_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "OMPI_COMM_WORLD_LOCAL_SIZE",
        "MV2_COMM_WORLD_SIZE",
        "MV2_COMM_WORLD_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "SLURM_NTASKS",
        "SLURM_PROCID",
        "SLURM_LOCALID",
    ]
    for key in distributed_keys:
        env.pop(key, None)
    return env


def _ensure_visual_studio_compiler_env(env):
    """Backward-compatible wrapper around the shared compile toolchain."""
    if os.name != "nt":
        return env
    status = ensure_compile_environment(env, require_openmp=True)
    if not status.ok:
        log.warning(f"Visual Studio compiler environment is unavailable: {status.detail}")
    return env


def _get_visual_studio_env_delta(base_env):
    global _VS_ENV_CACHE, _VS_ENV_CACHE_FAILED

    if _VS_ENV_CACHE is not None:
        return _VS_ENV_CACHE

    if _VS_ENV_CACHE_FAILED:
        return None

    delta = _bootstrap_visual_studio_env(base_env)
    if delta:
        _VS_ENV_CACHE = delta
        return delta

    _VS_ENV_CACHE_FAILED = True
    return None


def _bootstrap_visual_studio_env(base_env):
    try:
        installation_path, source = _get_vs_installation_from_env(base_env) or (None, None)

        if installation_path:
            log.info(f"Using Visual Studio installation from env var {source}: {installation_path}")
        else:
            vswhere_path = _resolve_vswhere_executable()
            if vswhere_path:
                installation_path = _query_latest_vs_installation(vswhere_path)
                try:
                    if installation_path and os.path.isdir(installation_path):
                        source = "vswhere"
                        log.info(f"Using Visual Studio installation discovered via vswhere: {installation_path}")
                    else:
                        installation_path = None
                except (OSError, PermissionError):
                    installation_path = None
            else:
                log.debug("vswhere.exe not found; attempting filesystem heuristic search for Visual Studio.")

        dev_batch = None
        if installation_path:
            dev_batch = _locate_vs_dev_batch(installation_path, env=base_env)

        if not dev_batch:
            for candidate in _search_default_vs_installations():
                dev_batch = _locate_vs_dev_batch(candidate, env=base_env)
                if dev_batch:
                    installation_path = candidate
                    source = "filesystem"
                    log.info(f"Using Visual Studio installation discovered via filesystem scan: {installation_path}")
                    break

        if not dev_batch:
            if installation_path:
                log.warning(f"Could not locate VsDevCmd/vcvars scripts under {installation_path}.")
            else:
                log.warning(
                    "No Visual Studio installation paths detected via environment variables, vswhere, or filesystem scan."
                )
            return None

        extra_args = []
        batch_name = os.path.basename(dev_batch).lower()
        if batch_name == "vsdevcmd.bat":
            extra_args = ["-arch=amd64", "-host_arch=amd64"]
        elif batch_name == "vcvarsall.bat":
            extra_args = ["amd64"]

        log.info(f"Initializing Visual Studio developer environment using {dev_batch}...")
        try:
            vs_env = _capture_env_from_batch(dev_batch, extra_args, base_env=base_env)
        except Exception as exc:
            log.warning(f"Failed to execute {dev_batch}: {exc}")
            return None

        if not vs_env:
            return None

        delta = {key: value for key, value in vs_env.items() if base_env.get(key) != value}
        return delta

    except Exception as exc:
        log.warning(f"Unexpected error during Visual Studio environment bootstrap: {exc}")
        return None


def _get_vs_installation_from_env(env):
    if os.name != "nt":
        return None

    for var_name, levels_up in _ENV_VS_INSTALL_CANDIDATES:
        try:
            raw = env.get(var_name)
            if not raw:
                continue

            candidate = _normalize_windows_path(raw)
            if not candidate:
                continue

            for _ in range(levels_up):
                candidate = os.path.dirname(candidate)

            if os.path.isdir(candidate):
                return candidate, var_name
        except (OSError, PermissionError, ValueError) as exc:
            log.debug(f"Error checking VS installation from {var_name}: {exc}")
            continue

    return None


def _resolve_vswhere_executable():
    try:
        path_candidate = shutil.which("vswhere.exe") or shutil.which("vswhere")
        if path_candidate and os.path.isfile(path_candidate):
            return path_candidate
    except (OSError, PermissionError):
        pass

    search_roots = [
        os.environ.get("ProgramFiles(x86)"),
        os.environ.get("ProgramFiles"),
        r"C:\Program Files (x86)",
    ]

    for root in filter(None, search_roots):
        try:
            candidate = os.path.join(root, "Microsoft Visual Studio", "Installer", "vswhere.exe")
            if os.path.isfile(candidate):
                return candidate
        except (OSError, PermissionError):
            continue

    return None


def _query_latest_vs_installation(vswhere_path):
    try:
        completed = subprocess.run(
            [
                vswhere_path,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            encoding=SUBPROCESS_TEXT_ENCODING,
            errors=SUBPROCESS_TEXT_ERRORS,
            check=True,
            timeout=30,  # Prevent hanging if vswhere is slow
        )
    except subprocess.TimeoutExpired:
        log.warning("vswhere.exe timed out while locating Visual Studio; falling back to filesystem search.")
        return None
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as exc:
        log.warning(f"vswhere.exe failed to locate Visual Studio: {exc}")
        return None
    except Exception as exc:
        log.warning(f"Unexpected error running vswhere.exe: {exc}; falling back to filesystem search.")
        return None

    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def _locate_vs_dev_batch(installation_path, env=None):
    env = env or os.environ

    for var_name in _ENV_VS_DEV_CMD_CANDIDATES:
        try:
            raw = env.get(var_name)
            if not raw:
                continue
            candidate = _normalize_windows_path(raw)
            if candidate and os.path.isfile(candidate):
                log.info(f"Using Visual Studio developer script from env var {var_name}: {candidate}")
                return candidate
        except (OSError, PermissionError, ValueError):
            continue

    candidates = [
        os.path.join(installation_path, "Common7", "Tools", "VsDevCmd.bat"),
        os.path.join(installation_path, "VC", "Auxiliary", "Build", "vcvars64.bat"),
        os.path.join(installation_path, "VC", "Auxiliary", "Build", "vcvarsall.bat"),
    ]

    for candidate in candidates:
        try:
            if os.path.isfile(candidate):
                return candidate
        except (OSError, PermissionError):
            continue

    return None


def _search_default_vs_installations():
    search_roots = [
        os.environ.get("ProgramFiles(x86)"),
        os.environ.get("ProgramFiles"),
        r"C:\Program Files (x86)",
        r"C:\Program Files",
    ]

    seen = set()
    candidates = []

    for root in filter(None, search_roots):
        try:
            base = os.path.join(root, "Microsoft Visual Studio")
            if not os.path.isdir(base):
                continue

            for version_dir in sorted(os.listdir(base), reverse=True):
                try:
                    version_path = os.path.join(base, version_dir)
                    if not os.path.isdir(version_path):
                        continue
                    for edition_dir in sorted(os.listdir(version_path), reverse=True):
                        try:
                            install_path = os.path.join(version_path, edition_dir)
                            if os.path.isdir(install_path) and install_path not in seen:
                                seen.add(install_path)
                                candidates.append(install_path)
                        except (OSError, PermissionError):
                            # Skip directories we can't access
                            continue
                except (OSError, PermissionError):
                    # Skip version directories we can't access
                    continue
        except (OSError, PermissionError) as exc:
            log.debug(f"Could not search VS installations in {root}: {exc}")
            continue

    return candidates


def _has_openmp_header(env):
    try:
        include_var = env.get("INCLUDE", "")
        if not include_var:
            return False

        for path in include_var.split(os.pathsep):
            try:
                candidate = path.strip()
                if not candidate:
                    continue
                header_path = os.path.join(candidate, "omp.h")
                if os.path.isfile(header_path):
                    log.debug(f"Detected omp.h at {header_path}")
                    return True
            except (OSError, PermissionError):
                continue
    except Exception:
        pass

    return False


def _capture_env_from_batch(batch_file, extra_args=None, base_env=None):
    extra_args = extra_args or []

    command_line = f'call "{batch_file}"'
    if extra_args:
        command_line = f'{command_line} {" ".join(extra_args)}'

    script_lines = [
        "@echo off",
        command_line.rstrip(),
        "if %errorlevel% neq 0 exit /b %errorlevel%",
        "set",
    ]

    script_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".bat", delete=False, encoding="utf-8") as script:
            script_path = script.name
            script.write("\r\n".join(script_lines))
            script.write("\r\n")
    except (OSError, IOError) as exc:
        raise RuntimeError(f"Failed to create temporary batch script: {exc}")

    try:
        completed = subprocess.run(
            ["cmd.exe", "/s", "/c", script_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            env=base_env,
            timeout=120,  # Prevent hanging if VsDevCmd.bat is slow or stuck
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{os.path.basename(batch_file)} timed out after 120 seconds")
    except (OSError, IOError) as exc:
        raise RuntimeError(f"Failed to execute {os.path.basename(batch_file)}: {exc}")
    finally:
        if script_path:
            try:
                os.remove(script_path)
            except OSError:
                pass

    if completed.returncode != 0:
        raise RuntimeError(f"{os.path.basename(batch_file)} exited with code {completed.returncode}")

    env_block = {}
    for line in completed.stdout.splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        env_block[key] = value

    return env_block


def save_executed_script(
    script_content: str,
    config_name: str = None,
    script_type: str = "training",
    output_dir: str = None
) -> str:
    """
    Save an executed script to the cli_executed_commands folder.
    
    Args:
        script_content: The content of the script to save
        config_name: The name of the config (e.g., output_name). If None, uses datetime
        script_type: Type prefix for the script (e.g., "wan", "qwen", "lora")
        output_dir: Optional custom output directory. If None, uses scriptdir/cli_executed_commands
    
    Returns:
        str: The path to the saved script file
    """
    import platform
    from datetime import datetime
    import re
    
    # Determine script extension based on platform
    # Use .txt suffix so users can double-click to view content instead of execute
    if platform.system() == "Windows":
        script_ext = ".bat.txt"
    else:
        script_ext = ".sh.txt"
    
    # Create the output folder
    if output_dir:
        save_folder = os.path.join(output_dir, "cli_executed_commands")
    else:
        save_folder = os.path.join(scriptdir, "cli_executed_commands")
    
    os.makedirs(save_folder, exist_ok=True)
    
    # Generate the filename
    if config_name and config_name.strip():
        # Clean the config name to be filesystem-safe
        safe_name = re.sub(r'[<>:"/\\|?*]', '_', config_name.strip())
        base_name = f"{script_type}_{safe_name}"
        
        # Find the next available number
        counter = 1
        while True:
            filename = f"{base_name}_{counter:02d}{script_ext}"
            filepath = os.path.join(save_folder, filename)
            if not os.path.exists(filepath):
                break
            counter += 1
    else:
        # Use datetime stamp
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        filename = f"{script_type}_{timestamp}{script_ext}"
        filepath = os.path.join(save_folder, filename)
    
    # Write the script
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        log.info(f"Saved executed script to: {filepath}")
        return filepath
    except Exception as e:
        log.warning(f"Failed to save executed script: {e}")
        return None


def generate_script_content(run_cmd: list, script_type: str = "training") -> str:
    """
    Generate script content from a command list.
    
    Args:
        run_cmd: The command list to convert to script
        script_type: Description of what the script does
    
    Returns:
        str: The script content for the current platform
    """
    import platform

    def _quote_windows_batch_arg(arg: object) -> str:
        value = str(arg)
        if value == "":
            return '""'
        cmd_metachars = set(" \t&()[]{}^=;!'+,`~|<>")
        if not any(ch in cmd_metachars for ch in value):
            return value
        return '"' + value.replace('"', r'\"') + '"'
    
    if platform.system() == "Windows":
        # Windows batch file
        cmd_str = ' '.join(_quote_windows_batch_arg(arg) for arg in run_cmd)
        script_content = f"""@echo off
echo Starting {script_type}...
{cmd_str}
if %errorlevel% neq 0 (
    echo {script_type} failed with error code %errorlevel%
    exit /b %errorlevel%
)
echo {script_type} completed successfully.
"""
    else:
        # Unix shell script
        cmd_str = shlex.join([str(arg) for arg in run_cmd])
        script_content = f"""#!/bin/bash
echo "Starting {script_type}..."
{cmd_str}
if [ $? -ne 0 ]; then
    echo "{script_type} failed with error code $?"
    exit $?
fi
echo "{script_type} completed successfully."
"""
    
    return script_content
