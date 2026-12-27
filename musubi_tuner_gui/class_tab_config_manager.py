import os
from copy import deepcopy

from .custom_logging import setup_logging
from .class_gui_config import GUIConfig

log = setup_logging()

# Single source of truth: tab name -> defaults TOML next to gui.py (None = no defaults file;
# the tab fills its own architecture defaults). Add new tabs here only.
TAB_DEFAULT_FILES = {
    "qwen_image": "qwen_image_defaults.toml",
    "wan": "wan_defaults.toml",
    "flux": "flux_defaults.toml",
    "zimage": "zimage_defaults.toml",
    "ideogram4": "ideogram4_defaults.toml",
    "ideogram46": "ideogram46_defaults.toml",
    "krea2": "krea2_defaults.toml",
    "ltx2": "ltx2_defaults.toml",
    "minimax_h3": "minimax_h3_defaults.toml",
    "qwen_image_21": None,
    "ernie_image": None,
    "mage_flow": None,
    "flux3_klein": None,
    "moss_image": None,
    "fibo2": None,
    "minimax_h3_image": None,
    "anima": None,
    "hidream_o1": None,
    "kandinsky6": None,
    "musubi_tuner": "musubi_tuner_defaults.toml",
    "image_captioning": "image_captioning_defaults.toml",
    "model_quantizer": "model_quantizer_defaults.toml",
    "image_preprocessing": None,
}
DEFAULT_CONFIG_FILENAMES = tuple(name for name in TAB_DEFAULT_FILES.values() if name)


class TabConfigManager:
    """Manages configuration loading based on active tabs with automatic defaults"""

    def __init__(self, config_file_path: str = "./config.toml"):
        self.config_file_path = config_file_path
        self.current_tab = None
        self.user_loaded_config = False
        self.configs = self._empty_configs()

        if os.path.exists(config_file_path):
            self.base_config = GUIConfig(config_file_path)
            self.user_loaded_config = self.base_config.is_config_loaded()
        else:
            self.base_config = GUIConfig()
            self.user_loaded_config = False

    @staticmethod
    def _empty_configs() -> dict:
        return {name: None for name in TAB_DEFAULT_FILES}

    def get_config_for_tab(self, tab_name: str) -> GUIConfig:
        """Get configuration for specific tab, loading defaults if needed"""
        if tab_name not in self.configs:
            log.error(f"Unknown tab: {tab_name}")
            return self.base_config

        if tab_name == "image_captioning":
            if self.user_loaded_config and "image_captioning" in self.base_config.config:
                return self._get_isolated_user_config(tab_name)
            if self.configs[tab_name] is None:
                self.configs[tab_name] = self._load_tab_defaults(tab_name)
            return self.configs[tab_name]

        # A custom --config applies to every tab (isolated copies); the shipped *_defaults.toml
        # startup files mean "use each tab's own defaults".
        if self.user_loaded_config and not self.config_file_path.endswith(DEFAULT_CONFIG_FILENAMES):
            return self._get_isolated_user_config(tab_name)

        if self.configs[tab_name] is None:
            self.configs[tab_name] = self._load_tab_defaults(tab_name)
        return self.configs[tab_name]

    def _get_isolated_user_config(self, tab_name: str) -> GUIConfig:
        if self.configs[tab_name] is None:
            config = GUIConfig()
            config.config = deepcopy(self.base_config.config)
            self.configs[tab_name] = config
        return self.configs[tab_name]

    def _load_tab_defaults(self, tab_name: str) -> GUIConfig:
        """Load default configuration for specific tab"""
        if tab_name not in TAB_DEFAULT_FILES:
            log.warning(f"No default config file defined for tab: {tab_name}")
            return GUIConfig()
        default_file = TAB_DEFAULT_FILES[tab_name]
        if default_file is None:
            return GUIConfig()

        default_path = os.path.join(os.path.dirname(__file__), "..", default_file)
        try:
            if os.path.exists(default_path):
                log.info(f"Loading {tab_name} defaults from {default_file}")
                return GUIConfig(default_path)
            log.warning(f"Default config file not found: {default_path}")
        except Exception as e:
            log.error(f"Error loading {tab_name} defaults: {e}")
        return GUIConfig()

    def set_user_config(self, config_file_path: str):
        """Set user-loaded configuration (overrides all defaults)"""
        try:
            self.base_config = GUIConfig(config_file_path)
            self.user_loaded_config = True
            self.configs = self._empty_configs()
            log.info(f"User configuration loaded from {config_file_path}")
        except Exception as e:
            log.error(f"Error loading user config: {e}")

    def reset_to_defaults(self):
        """Reset to use default configurations for each tab"""
        self.user_loaded_config = False
        self.configs = self._empty_configs()
        self.base_config = GUIConfig()
        log.info("Reset to using default configurations for each tab")

    def is_using_defaults(self) -> bool:
        """Check if currently using default configurations"""
        return not self.user_loaded_config
