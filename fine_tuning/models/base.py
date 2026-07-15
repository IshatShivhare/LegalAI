"""
Abstract base class for model handlers.

Each model (Llama, Qwen, Mistral, etc.) implements this interface
so that train_model.py and infer_model.py remain model-agnostic.
"""

from abc import ABC, abstractmethod
from peft import LoraConfig, TaskType


class BaseModelHandler(ABC):
    """Base class for all model handlers."""

    def __init__(self, config: dict):
        self.config = config
        self.model_name = config["model_name"]
        self.hub_model_id = config["hub_model_id"]
        self.max_context_length = config["max_context_length"]
        self.use_fast_tokenizer = config.get("use_fast_tokenizer", False)
        self.lora_config = config.get("lora", {})
        self.generation_config = config.get("generation", {})

    @abstractmethod
    def get_tokenizer(self, auth_token=None, mode="train"):
        """
        Load and configure the tokenizer.

        Args:
            auth_token: HuggingFace authentication token.
            mode: "train" or "infer" — controls pad token handling.
        """
        ...

    @abstractmethod
    def get_model(self, auth_token=None, mode="train"):
        """
        Load the base model.

        Args:
            auth_token: HuggingFace authentication token.
            mode: "train" or "infer" — controls dtype selection.
        """
        ...

    def get_lora_config(self) -> LoraConfig:
        """Build LoRA config from YAML values."""
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_config["r"],
            lora_alpha=self.lora_config["lora_alpha"],
            lora_dropout=self.lora_config["lora_dropout"],
            target_modules=self.lora_config["target_modules"],
        )

    def apply_chat_template(self, tokenizer, messages, add_generation_prompt=False) -> str:
        """
        Default implementation using tokenizer.apply_chat_template.
        Subclasses override only if model requires non-standard handling.
        """
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    @abstractmethod
    def generate_answer(self, model, tokenizer, messages, gen_config: dict) -> str:
        """
        Generate an answer given messages. Model-specific response extraction
        lives here (e.g., string-split for Llama, token-index for Qwen).

        Args:
            model: The loaded (PeftModel-wrapped) model.
            tokenizer: The loaded tokenizer.
            messages: List[Dict] of chat messages.
            gen_config: Dict with max_new_tokens, temperature, top_p.

        Returns:
            The extracted response string.
        """
        ...
