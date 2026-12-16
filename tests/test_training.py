import pytest

from legalai.training.handler import (
    ChatModelHandler,
    available_models,
    get_handler,
    load_model_config,
)
from legalai.training.infer import run_name
from legalai.training.prompts import (
    NO_CONTEXT,
    build_infer_messages,
    build_train_messages,
    context_entries,
    system_prompt,
)
from legalai.training.tokenization import (
    IGNORE_INDEX,
    build_supervised_example,
    has_trainable_tokens,
)
from tests.conftest import REPO_ROOT

MODELS_DIR = REPO_ROOT / "configs" / "models"

# The exact system prompt the released adapters were trained with.
V1_SYSTEM_PROMPT = (
    "You are an expert legal assistant specializing in Indian law. Use the provided context to answer "
    "questions accurately and cite relevant sections when applicable."
)


class TestPrompts:
    def test_default_prompt_matches_released_adapters(self):
        assert system_prompt() == V1_SYSTEM_PROMPT

    def test_train_messages_with_reasoning(self):
        example = {
            "question": "Q?",
            "answer": "A.",
            "thinking_process": "Step 1: x",
            "context": [{"section_id": "7", "act": "Arb Act", "text": "t"}],
        }
        system, user, assistant = build_train_messages(example)
        assert "step-by-step" in system["content"]
        assert user["content"] == "Context:\nSection 7 of Arb Act: t\n\nQuestion: Q?"
        assert (
            assistant["content"]
            == "Let me analyze this step by step:\n\nStep 1: x\n\nConclusion: A."
        )

    def test_infer_messages_without_context(self):
        messages = build_infer_messages("Q?", [])
        assert [m["role"] for m in messages] == ["system", "user"]
        assert NO_CONTEXT in messages[1]["content"]

    def test_context_entries_truncate_like_training_data(self):
        entries = context_entries(
            [{"section_id": 1, "act": "A", "text": "x" * 600, "score": 0.3}], 500
        )
        assert entries == [{"section_id": "1", "act": "A", "text": "x" * 500 + "..."}]


class FakeTokenizer:
    """Character-level tokenizer with a toy chat template (prompt is a prefix of the full text)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}</s>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        return {"input_ids": ([1] if add_special_tokens else []) + ids}


class TestTokenization:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]

    def test_completion_only_masks_prompt(self):
        example = build_supervised_example(FakeTokenizer(), self.messages, max_length=1000)
        prompt_len = len("<system>sys</s><user>question</s><assistant>")
        labels = example["labels"]
        assert labels[:prompt_len] == [IGNORE_INDEX] * prompt_len
        trained = "".join(chr(t) for t in labels[prompt_len:])
        assert trained == "answer</s>"  # answer and end-of-turn are supervised
        assert example["input_ids"][0] == ord("<")  # no extra BOS
        assert len(example["attention_mask"]) == len(example["input_ids"])

    def test_full_sequence_loss(self):
        example = build_supervised_example(
            FakeTokenizer(), self.messages, 1000, completion_only=False
        )
        assert example["labels"] == example["input_ids"]

    def test_truncation_that_drops_answer_is_detectable(self):
        example = build_supervised_example(FakeTokenizer(), self.messages, max_length=10)
        assert len(example["input_ids"]) == 10
        assert not has_trainable_tokens(example)


class TestModelConfigs:
    @pytest.mark.parametrize("key", ["llama", "qwen", "mistral"])
    def test_repo_configs_are_valid(self, key):
        config = load_model_config(key, MODELS_DIR)
        assert config["key"] == key
        assert config["lora"]["r"] > 0 and config["lora"]["target_modules"]
        forbidden = {
            "output_dir",
            "save_safetensors",
            "tokenizer",
        }  # removed/unsupported in transformers 5
        assert forbidden.isdisjoint(config["training"])

    def test_available_and_unknown(self):
        assert {"llama", "qwen", "mistral"} <= set(available_models(MODELS_DIR))
        with pytest.raises(FileNotFoundError, match="available"):
            load_model_config("gpt-17", MODELS_DIR)

    def test_handler_resolution(self):
        config = load_model_config("llama", MODELS_DIR)
        assert type(get_handler(config)) is ChatModelHandler
        with pytest.raises(TypeError):
            get_handler({**config, "handler": "collections.OrderedDict"})

    def test_run_names(self):
        assert run_name("llama", True, True) == "llama"
        assert run_name("qwen", False, False) == "qwen-base-norag"
