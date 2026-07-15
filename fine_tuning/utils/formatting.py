"""
Shared prompt formatting utilities.

Single source of truth for format_context and build_messages —
these functions are NOT duplicated in model handlers or scripts.
"""

from typing import List, Dict, Optional, Union


def format_context(context_sections):
    """
    Format context sections into readable text.

    Copied exactly from the original scripts (both train and infer
    have identical implementations).
    """
    if not context_sections or len(context_sections) == 0:
        return "[No specific context available]"

    formatted_parts = []
    for section in context_sections:
        section_id = section.get('section_id', 'N/A')
        act = section.get('act', 'N/A')
        text = section.get('text', '')
        formatted_parts.append(f"Section {section_id} of {act}: {text}")

    return "\n\n".join(formatted_parts)


def build_messages(
    example_or_question: Union[dict, str],
    context_sections: Optional[List[Dict]] = None,
    mode: str = "train",
) -> List[Dict]:
    """
    Build chat messages for training or inference.

    Args:
        example_or_question:
            - mode="train": A dataset dict with keys: question, answer, context,
              thinking_process.
            - mode="infer": A plain question string.
        context_sections:
            - mode="train": Ignored (context comes from example dict).
            - mode="infer": List of context section dicts.
        mode: "train" or "infer".

    Returns:
        List[Dict] of message dicts with "role" and "content" keys.
    """
    if mode == "train":
        return _build_train_messages(example_or_question)
    else:
        return _build_infer_messages(example_or_question, context_sections)


def _build_train_messages(example: dict) -> List[Dict]:
    """
    Build training messages — exactly matching build_llama_prompt(example)
    in the original training script.

    Includes system + user + assistant turns.
    """
    # Format context
    context_text = format_context(example.get("context", []))

    # Determine if we need thinking process
    has_thinking = (
        example.get("thinking_process") is not None
        and example.get("thinking_process") != ""
    )

    # System prompt
    if has_thinking:
        system_prompt = (
            "You are an expert legal assistant specializing in Indian law. "
            "For complex cases, provide detailed step-by-step reasoning before "
            "your conclusion. Use the provided context to support your analysis."
        )
    else:
        system_prompt = (
            "You are an expert legal assistant specializing in Indian law. "
            "Use the provided context to answer questions accurately and cite "
            "relevant sections when applicable."
        )

    # User message
    user_message = f"Context:\n{context_text}\n\nQuestion: {example['question']}"

    # Assistant message
    if has_thinking:
        assistant_message = (
            f"Let me analyze this step by step:\n\n"
            f"{example['thinking_process']}\n\n"
            f"Conclusion: {example['answer']}"
        )
    else:
        assistant_message = example['answer']

    # Build messages list
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_message},
    ]

    return messages


def _build_infer_messages(
    question: str,
    context_sections: Optional[List[Dict]] = None,
) -> List[Dict]:
    """
    Build inference messages — exactly matching build_llama_prompt(question, context_sections)
    in the original inference script.

    Includes system + user turns only (no assistant turn).
    """
    # Format context
    context_text = format_context(context_sections)

    # System prompt for inference (general purpose)
    system_prompt = (
        "You are an expert legal assistant specializing in Indian law. "
        "Use the provided context to answer questions accurately and cite "
        "relevant sections when applicable."
    )

    # User message
    user_message = f"Context:\n{context_text}\n\nQuestion: {question}"

    # Build messages list (no assistant message for generation)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    return messages
