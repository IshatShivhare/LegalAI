"""Tokenisation of chat examples for supervised fine-tuning (framework-free, unit-tested)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

IGNORE_INDEX = -100  # label value ignored by the cross-entropy loss


def common_prefix_length(a: Sequence[int], b: Sequence[int]) -> int:
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


def build_supervised_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_length: int,
    completion_only: bool = True,
    render: Callable[[list[dict[str, str]], bool], str] | None = None,
) -> dict[str, list[int]]:
    """Token ids, attention mask and labels for one conversation whose last turn is the answer.

    With ``completion_only`` the prompt (system + user turns and the assistant header) is
    masked out of the loss, so the model is trained only on producing the answer, including
    its end-of-turn token. The chat template already inserts special tokens such as BOS, so
    the tokenizer is called with ``add_special_tokens=False`` to avoid doubling them.
    """
    if render is None:

        def render(msgs: list[dict[str, str]], add_generation_prompt: bool) -> str:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=add_generation_prompt
            )

    full_ids = tokenizer(render(messages, False), add_special_tokens=False)["input_ids"][
        :max_length
    ]
    if completion_only:
        prompt_ids = tokenizer(render(messages[:-1], True), add_special_tokens=False)["input_ids"]
        # The rendered prompt should be a prefix of the full conversation; comparing tokens
        # guards against templates or merges that break that assumption at the boundary.
        prompt_len = common_prefix_length(prompt_ids, full_ids)
        labels = [IGNORE_INDEX] * prompt_len + list(full_ids[prompt_len:])
    else:
        labels = list(full_ids)
    return {"input_ids": list(full_ids), "attention_mask": [1] * len(full_ids), "labels": labels}


def has_trainable_tokens(example: dict[str, list[int]]) -> bool:
    """False when truncation removed the whole answer (such rows would yield a NaN loss)."""
    return any(label != IGNORE_INDEX for label in example["labels"])
