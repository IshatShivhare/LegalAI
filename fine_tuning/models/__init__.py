"""
Model handler registry with dynamic import.

Adding a new model requires only:
  1. A new YAML file under configs/models/
  2. A new handler class under models/
  3. An entry in MODEL_REGISTRY below
"""

import importlib

from fine_tuning.models.base import BaseModelHandler


MODEL_REGISTRY = {
    "llama": "fine_tuning.models.llama.LlamaHandler",
    "mistral": "fine_tuning.models.mistral.MistralHandler",
    "qwen": "fine_tuning.models.qwen.QwenHandler",
}


def get_handler(model_key: str, config: dict) -> BaseModelHandler:
    """
    Dynamically import and instantiate the correct handler class.

    Args:
        model_key: One of the keys in MODEL_REGISTRY (e.g., "llama").
        config: Dict loaded from the corresponding YAML config file.

    Returns:
        An instantiated model handler.

    Raises:
        ValueError: If model_key is not in MODEL_REGISTRY.
    """
    if model_key not in MODEL_REGISTRY:
        valid_keys = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise ValueError(
            f"Unknown model key '{model_key}'. Valid options: {valid_keys}"
        )

    class_path = MODEL_REGISTRY[model_key]
    module_path, class_name = class_path.rsplit(".", 1)

    module = importlib.import_module(module_path)
    handler_class = getattr(module, class_name)

    return handler_class(config)
