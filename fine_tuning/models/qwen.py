"""
Qwen 2.5 model handler.

Uses torch_dtype= (not dtype=) and token-index slicing for response extraction.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from fine_tuning.models.base import BaseModelHandler


class QwenHandler(BaseModelHandler):
    """Handler for Qwen/Qwen2.5-7B-Instruct."""

    def get_tokenizer(self, auth_token=None, mode="train"):
        """
        Load tokenizer with use_fast=False.
        Pad token: unconditional in training, guarded in inference.
        """
        kwargs = {"use_fast": self.use_fast_tokenizer}
        if auth_token is not None:
            kwargs["token"] = auth_token

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)

        if mode == "train":
            tokenizer.pad_token = tokenizer.eos_token
        else:
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def get_model(self, auth_token=None, mode="train"):
        """
        Load base model using torch_dtype= (Qwen convention).
        """
        if mode == "train":
            model_dtype = torch.bfloat16
        else:
            model_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        kwargs = {
            "torch_dtype": model_dtype,
            "device_map": "auto",
        }
        if auth_token is not None:
            kwargs["token"] = auth_token

        return AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def generate_answer(self, model, tokenizer, messages, gen_config: dict) -> str:
        """
        Generate answer using token-index slicing approach.

        Slices output_ids[0][input_length:] and decodes — avoids string splitting.
        """
        # Apply chat template with generation prompt
        prompt = self.apply_chat_template(tokenizer, messages, add_generation_prompt=True)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_length = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=gen_config.get("max_new_tokens", 1024),
                temperature=gen_config.get("temperature", 0.3),
                top_p=gen_config.get("top_p", 0.9),
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Extract only the newly generated tokens
        generated_ids = output_ids[0][input_length:]
        response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        return response
