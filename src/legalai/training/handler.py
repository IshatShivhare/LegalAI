"""Model configuration and a generic handler for chat-tuned causal LMs.

Every model is described by one YAML file in ``configs/models``; any Hugging Face causal LM
with a chat template works without code changes. A model that needs special treatment can
set ``handler: package.module.ClassName`` to a subclass of :class:`ChatModelHandler`.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = ("model_name", "lora")
_DTYPES = ("bfloat16", "float16", "float32")


def available_models(configs_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(configs_dir).glob("*.yaml"))


def load_model_config(name: str, configs_dir: Path) -> dict[str, Any]:
    """Load ``configs/models/<name>.yaml`` (or an explicit path to a YAML file)."""
    path = Path(name)
    if path.suffix not in (".yaml", ".yml") or not path.is_file():
        path = Path(configs_dir) / f"{name}.yaml"
    if not path.is_file():
        options = ", ".join(available_models(configs_dir)) or "none found"
        raise FileNotFoundError(f"No model config '{name}' in {configs_dir} (available: {options})")
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise ValueError(f"{path} is missing required keys: {missing}")
    if config.get("dtype", "bfloat16") not in _DTYPES:
        raise ValueError(f"{path}: dtype must be one of {_DTYPES}")
    config.setdefault("key", path.stem)
    return config


class ChatModelHandler:
    """Loads tokenizer, base model and LoRA config, and generates answers from chat messages."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.model_name = config["model_name"]

    def load_tokenizer(self, token: str | None = None):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, use_fast=self.config.get("use_fast_tokenizer", True), token=token
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def load_model(self, token: str | None = None, for_training: bool = False):
        import torch
        from transformers import AutoModelForCausalLM

        dtype = getattr(torch, self.config.get("dtype", "bfloat16"))
        if not for_training and not torch.cuda.is_available():
            dtype = torch.float32  # half precision is slow or unsupported on CPU
        kwargs: dict[str, Any] = {"dtype": dtype, "device_map": "auto", "token": token}
        if self.config.get("load_in_4bit"):
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        return AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def lora_config(self):
        from peft import LoraConfig, TaskType

        lora = self.config["lora"]
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora["r"]),
            lora_alpha=int(lora["lora_alpha"]),
            lora_dropout=float(lora.get("lora_dropout", 0.0)),
            target_modules=list(lora["target_modules"]),
        )

    def render(self, tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )

    def generate(self, model, tokenizer, messages: list[dict[str, str]]) -> str:
        """Generate a reply and decode only the new tokens (no string splitting on role names)."""
        import torch

        prompt = self.render(tokenizer, messages, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = self.config.get("generation") or {}
        kwargs: dict[str, Any] = {
            "max_new_tokens": int(gen.get("max_new_tokens", 1024)),
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": bool(gen.get("do_sample", False)),
        }
        if kwargs["do_sample"]:
            kwargs.update(
                temperature=float(gen.get("temperature", 0.3)), top_p=float(gen.get("top_p", 0.9))
            )
        with torch.no_grad():
            output = model.generate(**inputs, **kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def get_handler(config: dict[str, Any]) -> ChatModelHandler:
    class_path = config.get("handler")
    if not class_path:
        return ChatModelHandler(config)
    module_name, _, class_name = str(class_path).rpartition(".")
    handler_cls = getattr(importlib.import_module(module_name), class_name)
    if not issubclass(handler_cls, ChatModelHandler):
        raise TypeError(f"{class_path} must subclass ChatModelHandler")
    return handler_cls(config)
