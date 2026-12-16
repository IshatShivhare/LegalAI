"""Chat prompt construction shared by SFT conversion, training and inference.

Training and inference must see identical prompts, so everything lives here. The default
system prompts are exactly the ones the released adapters were trained with.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

NO_CONTEXT = "[No specific context available]"


def system_prompt(domain: str = "Indian law", reasoning: bool = False) -> str:
    if reasoning:
        return (
            f"You are an expert legal assistant specializing in {domain}. "
            "For complex cases, provide detailed step-by-step reasoning before "
            "your conclusion. Use the provided context to support your analysis."
        )
    return (
        f"You are an expert legal assistant specializing in {domain}. "
        "Use the provided context to answer questions accurately and cite "
        "relevant sections when applicable."
    )


def truncate(text: str, max_chars: int | None) -> str:
    """Cut ``text`` to ``max_chars`` and mark the cut with '...' (as in the SFT data)."""
    text = str(text or "")
    if max_chars and len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def context_entries(
    hits: Sequence[dict[str, Any]] | None, max_chars: int | None
) -> list[dict[str, str]]:
    """Compact, serialisable context records (the ``context`` field of the SFT data)."""
    return [
        {
            "section_id": str(hit.get("section_id", "N/A")),
            "act": str(hit.get("act", "N/A")),
            "text": truncate(hit.get("text", ""), max_chars),
        }
        for hit in hits or []
    ]


def format_context(sections: Sequence[dict[str, Any]] | None) -> str:
    if not sections:
        return NO_CONTEXT
    return "\n\n".join(
        f"Section {s.get('section_id', 'N/A')} of {s.get('act', 'N/A')}: {s.get('text', '')}"
        for s in sections
    )


def user_message(question: str, sections: Sequence[dict[str, Any]] | None) -> str:
    return f"Context:\n{format_context(sections)}\n\nQuestion: {question}"


def build_train_messages(
    example: dict[str, Any], domain: str = "Indian law"
) -> list[dict[str, str]]:
    """System + user + assistant turns for one SFT record."""
    thinking = example.get("thinking_process")
    reasoning = bool(thinking)
    if reasoning:
        answer = (
            f"Let me analyze this step by step:\n\n{thinking}\n\nConclusion: {example['answer']}"
        )
    else:
        answer = example["answer"]
    return [
        {"role": "system", "content": system_prompt(domain, reasoning)},
        {"role": "user", "content": user_message(example["question"], example.get("context"))},
        {"role": "assistant", "content": answer},
    ]


def build_infer_messages(
    question: str, sections: Sequence[dict[str, Any]] | None, domain: str = "Indian law"
) -> list[dict[str, str]]:
    """System + user turns; ``sections`` should already be truncated like the training context."""
    return [
        {"role": "system", "content": system_prompt(domain)},
        {"role": "user", "content": user_message(question, sections)},
    ]
