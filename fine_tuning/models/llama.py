"""
Llama 3.1 model handler.

This is the reference implementation — it must replicate the exact behavior
of the original scripts/train_model.py and scripts/infer_model.py for Llama.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from fine_tuning.models.base import BaseModelHandler


class LlamaHandler(BaseModelHandler):
    """Handler for meta-llama/Llama-3.1-8B-Instruct."""

    def get_tokenizer(self, auth_token=None, mode="train"):
        """
        Load tokenizer with use_fast=False.

        Pad token handling:
          - Training: unconditional assignment (matching original train_model.py line 23)
          - Inference: guarded assignment (matching original infer_model.py lines 159-160)
        """
        kwargs = {"use_fast": self.use_fast_tokenizer}
        if auth_token is not None:
            kwargs["token"] = auth_token

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)

        if mode == "train":
            # Original training script: unconditional assignment
            tokenizer.pad_token = tokenizer.eos_token
        else:
            # Original inference script: guarded assignment
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def get_model(self, auth_token=None, mode="train"):
        """
        Load base model.

        dtype handling (uses `dtype=`, NOT `torch_dtype=`):
          - Training: always bfloat16 (matching original train_model.py line 27)
          - Inference: bfloat16 if CUDA available, else float32
            (matching original infer_model.py line 164)
        """
        if mode == "train":
            model_dtype = torch.bfloat16
        else:
            model_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        kwargs = {
            "dtype": model_dtype,
            "device_map": "auto",
        }
        if auth_token is not None:
            kwargs["token"] = auth_token

        return AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def generate_answer(self, model, tokenizer, messages, gen_config: dict) -> str:
        """
        Generate answer using Llama 3.1 chat template.

        Response extraction uses the string-split approach:
          full_text.split("assistant")[-1].strip()
        with fallback to full_text[len(prompt):].strip()
        (matching original infer_model.py lines 99-106)
        """
        # Apply chat template with generation prompt
        prompt = self.apply_chat_template(tokenizer, messages, add_generation_prompt=True)

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=gen_config.get("max_new_tokens", 1024),
                temperature=gen_config.get("temperature", 0.3),
                top_p=gen_config.get("top_p", 0.9),
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode and extract only the generated response
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Extract the assistant's response (everything after the last "assistant" role marker)
        if "assistant" in full_text:
            response = full_text.split("assistant")[-1].strip()
        else:
            response = full_text[len(prompt):].strip()

        return response
