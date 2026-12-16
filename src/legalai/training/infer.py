"""Batch inference on the test set (``legalai infer --model <key>``).

Variants for ablations: ``--no-rag`` (no retrieved context) and ``--no-adapter`` (base model).
Each run writes ``results/generation/<run>/predictions.jsonl`` plus ``run.json`` metadata.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from legalai.config import Settings
from legalai.io import read_jsonl, write_json
from legalai.training.handler import get_handler, load_model_config
from legalai.training.prompts import build_infer_messages, context_entries

logger = logging.getLogger(__name__)


def run_name(model_key: str, use_adapter: bool, use_rag: bool) -> str:
    return model_key + ("" if use_adapter else "-base") + ("" if use_rag else "-norag")


def run_inference(
    settings: Settings,
    model: str,
    use_rag: bool = True,
    use_adapter: bool = True,
    adapter: str | None = None,
    test_file: str | None = None,
    output_dir: str | None = None,
    limit: int | None = None,
) -> Path:
    config = load_model_config(model, settings.paths.model_configs)
    handler = get_handler(config)
    rows = [
        r
        for r in read_jsonl(Path(test_file or settings.paths.sft / "test.jsonl"))
        if r.get("question")
    ]
    rows = rows[:limit] if limit else rows
    out_dir = Path(
        output_dir
        or settings.paths.results / "generation" / run_name(config["key"], use_adapter, use_rag)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    context_chars = settings.section("sft").get("context_chars")
    contexts: list[list[dict]] = [[] for _ in rows]
    if use_rag:
        from legalai.retrieval.vector_store import VectorStore

        store = VectorStore.from_settings(settings)
        hits = store.query_batch([r["question"] for r in rows])
        contexts = [context_entries(h, context_chars) for h in hits]

    token = os.getenv("HF_TOKEN") or None
    tokenizer = handler.load_tokenizer(token)
    model_obj = handler.load_model(token, for_training=False)
    adapter_id = adapter or config.get("hub_model_id")
    if use_adapter:
        if not adapter_id:
            raise ValueError("No adapter: set hub_model_id in the model config or pass --adapter")
        from peft import PeftModel

        model_obj = PeftModel.from_pretrained(model_obj, adapter_id, token=token)
    model_obj.eval()

    predictions = out_dir / "predictions.jsonl"
    with predictions.open(
        "w", encoding="utf-8"
    ) as handle:  # streamed so partial runs keep their work
        for index, (row, context) in enumerate(zip(rows, contexts), 1):
            messages = build_infer_messages(row["question"], context, settings.domain)
            record = {
                "id": row.get("id"),
                "question": row["question"],
                "generated_answer": handler.generate(model_obj, tokenizer, messages),
                "ground_truth_answer": row.get("answer", ""),
                "context_used": context,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 10 == 0:
                logger.info("Generated %d/%d", index, len(rows))

    write_json(
        out_dir / "run.json",
        {
            "model": config["model_name"],
            "adapter": adapter_id if use_adapter else None,
            "rag": use_rag,
            "generation": config.get("generation", {}),
            "test_file": str(test_file or settings.paths.sft / "test.jsonl"),
            "examples": len(rows),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    logger.info("Predictions written to %s", predictions)
    return predictions
