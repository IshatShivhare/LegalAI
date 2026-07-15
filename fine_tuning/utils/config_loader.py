"""
Config loader for model YAML files.

Uses the same sys.path / project_root import pattern established
in the existing codebase.
"""

import os
import sys
from pathlib import Path

import yaml


def load_model_config(model_key: str) -> dict:
    """
    Load fine_tuning/configs/models/{model_key}.yaml.

    Path is resolved relative to this file's location so it works
    regardless of the working directory the script is launched from.

    Args:
        model_key: Name of the model (e.g., "llama", "qwen", "mistral").

    Returns:
        Dict of the parsed YAML config.

    Raises:
        FileNotFoundError: If the config file does not exist, with a message
            listing available configs.
    """
    # Resolve path relative to this file: utils/ -> fine_tuning/ -> configs/models/
    configs_dir = Path(__file__).resolve().parent.parent / "configs" / "models"
    config_path = configs_dir / f"{model_key}.yaml"

    if not config_path.exists():
        available = [f.stem for f in configs_dir.glob("*.yaml")] if configs_dir.exists() else []
        available_str = ", ".join(sorted(available)) if available else "(none found)"
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"Available model configs: {available_str}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config
