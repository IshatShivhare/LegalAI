"""Command-line interface: ``legalai <command>`` (or ``python -m legalai <command>``)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from legalai import __version__
from legalai.config import Settings, load_settings

logger = logging.getLogger("legalai")


def _print(data) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


# --------------------------------------------------------------------------- generate / status
def cmd_generate(settings: Settings, args) -> int:
    from legalai.datagen.pipeline import ALL_STAGES, DatasetPipeline

    pipeline = DatasetPipeline(settings)
    pdfs = [Path(p) for p in args.pdfs] if args.pdfs else None
    stages = tuple(args.stages) if args.stages else ALL_STAGES
    _print(pipeline.run(pdfs, stages=stages, force=args.force))
    return 0


def cmd_status(settings: Settings, args) -> int:
    from legalai.datagen.pipeline import DatasetPipeline
    from legalai.io import document_name

    pipeline = DatasetPipeline(settings)
    names = args.documents or [document_name(p) for p in pipeline.discover_pdfs()]
    _print({name: pipeline.status(name) for name in names})
    return 0


# --------------------------------------------------------------------------- index
def cmd_index(settings: Settings, args) -> int:
    from legalai.retrieval.vector_store import VectorStore

    store = VectorStore.from_settings(settings)
    if args.index_command == "build":
        from legalai.io import read_json

        if args.reset:
            store.reset()
        excluded = set(settings.excluded_documents)
        files = sorted((settings.paths.processed / "extractor").glob("*.json"))
        files = [
            f
            for f in files
            if f.stem not in excluded and (not args.documents or f.stem in args.documents)
        ]
        if not files:
            logger.error(
                "No extractor outputs found; run `legalai generate --stages extract` first"
            )
            return 1
        counts = {f.stem: store.index_sections(read_json(f).get("sections", [])) for f in files}
        _print({"indexed_documents": counts, "total_in_index": store.count()})
    elif args.index_command == "stats":
        _print({"total": store.count(), "per_act": store.acts()})
    elif args.index_command == "query":
        hits = store.query(args.text, n_results=args.k, rerank=not args.no_rerank)
        _print(
            [
                {
                    k: h.get(k)
                    for k in ("act", "section_id", "title", "similarity_score", "rerank_score")
                }
                | {"text": h["text"][:300]}
                for h in hits
            ]
        )
    return 0


# --------------------------------------------------------------------------- dataset
def cmd_dataset(settings: Settings, args) -> int:
    if args.dataset_command == "build":
        from legalai.dataset.assemble import DATASET_TYPES, assemble

        _print(assemble(settings, args.types or DATASET_TYPES))
    elif args.dataset_command == "sft":
        from legalai.dataset.sft import build_sft

        if args.no_retrieval:
            settings.data.setdefault("sft", {})["retrieve_context"] = False
        _print(build_sft(settings))
    elif args.dataset_command == "testset":
        from legalai.dataset.testset import build_testset

        output = Path(args.output or settings.paths.sft / "test.jsonl")
        grounding = Path(args.grounding or settings.paths.dataset / "grounding.json")
        _print(build_testset([Path(p) for p in args.review], grounding, output))
    return 0


# --------------------------------------------------------------------------- models
def cmd_models(settings: Settings, args) -> int:
    from legalai.training.handler import available_models, load_model_config

    _print(
        {
            key: load_model_config(key, settings.paths.model_configs)["model_name"]
            for key in available_models(settings.paths.model_configs)
        }
    )
    return 0


def cmd_train(settings: Settings, args) -> int:
    from legalai.training.train import train

    push = False if args.no_push else None
    out = train(
        settings,
        args.model,
        output_dir=args.output_dir,
        push_to_hub=push,
        max_steps=args.max_steps,
        resume=args.resume,
    )
    print(f"Adapter saved to {out}")
    return 0


def cmd_infer(settings: Settings, args) -> int:
    from legalai.training.infer import run_inference

    path = run_inference(
        settings,
        args.model,
        use_rag=not args.no_rag,
        use_adapter=not args.no_adapter,
        adapter=args.adapter,
        test_file=args.test_file,
        output_dir=args.output_dir,
        limit=args.limit,
    )
    print(f"Predictions written to {path}")
    return 0


# --------------------------------------------------------------------------- evaluate
def cmd_evaluate(settings: Settings, args) -> int:
    from legalai.io import write_json

    paths = settings.paths
    if args.evaluate_command == "generation":
        from legalai.evaluation.generation import evaluate_predictions

        predictions = Path(args.predictions)
        report = evaluate_predictions(
            predictions,
            Path(args.test_file or paths.sft / "test.jsonl"),
            paths.dataset / "grounding.json",
        )
        output = Path(args.output or predictions.with_name("metrics.json"))
    elif args.evaluate_command == "retrieval":
        from legalai.evaluation.retrieval import compare_reranking, load_items
        from legalai.retrieval.vector_store import VectorStore

        items = load_items(paths.dataset / "grounding.json")
        report = compare_reranking(VectorStore.from_settings(settings), items, k=args.k)
        output = Path(
            args.output or paths.results / "retrieval" / f"reranking_comparison_k{args.k}.json"
        )
    else:  # judge
        from legalai.evaluation.judge import judge_predictions
        from legalai.llm import create_llm

        predictions = Path(args.predictions)
        report = judge_predictions(
            create_llm(settings.section("llm")), predictions, settings.domain, args.limit
        )
        output = Path(args.output or predictions.with_name("judge.json"))
    write_json(output, report)
    _print(report["summary"])
    print(f"Report written to {output}")
    return 0


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    from legalai.datagen.pipeline import ALL_STAGES
    from legalai.dataset.assemble import DATASET_TYPES

    parser = argparse.ArgumentParser(prog="legalai", description=__doc__)
    parser.add_argument("--config", help="pipeline YAML (default: configs/pipeline.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument("--version", action="version", version=f"legalai {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="run LLM data-generation stages over statute PDFs")
    p.add_argument("pdfs", nargs="*", help="PDFs to process (default: every PDF in data/raw)")
    p.add_argument("--stages", nargs="+", choices=ALL_STAGES, help="stages to run (default: all)")
    p.add_argument("--force", action="store_true", help="regenerate outputs that already exist")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("status", help="show which stage outputs exist per document")
    p.add_argument("documents", nargs="*", help="document names (default: all PDFs in data/raw)")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("index", help="build, inspect or query the vector index")
    index_sub = p.add_subparsers(dest="index_command", required=True)
    b = index_sub.add_parser("build", help="index extracted sections")
    b.add_argument("documents", nargs="*", help="only these documents (default: all)")
    b.add_argument("--reset", action="store_true", help="drop the collection first")
    index_sub.add_parser("stats", help="documents per act")
    q = index_sub.add_parser("query", help="retrieve sections for a question")
    q.add_argument("text")
    q.add_argument("-k", type=int, default=None)
    q.add_argument("--no-rerank", action="store_true")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("dataset", help="assemble datasets, build SFT splits or the test set")
    ds_sub = p.add_subparsers(dest="dataset_command", required=True)
    b = ds_sub.add_parser("build", help="data/processed -> data/dataset/<type>.json")
    b.add_argument("--types", nargs="+", choices=DATASET_TYPES)
    s = ds_sub.add_parser(
        "sft", help="data/dataset -> data/sft/{train,val}.jsonl (leakage-free split)"
    )
    s.add_argument("--no-retrieval", action="store_true", help="skip RAG context retrieval")
    t = ds_sub.add_parser("testset", help="expert review form -> data/sft/test.jsonl")
    t.add_argument("--review", nargs="+", required=True, help="review form export(s), JSON")
    t.add_argument("--grounding", help="grounding dataset (default: data/dataset/grounding.json)")
    t.add_argument("--output", help="default: data/sft/test.jsonl")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("models", help="list fine-tunable model configs")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("train", help="LoRA fine-tune a model (GPU)")
    p.add_argument("--model", required=True, help="config name in configs/models, or a YAML path")
    p.add_argument("--output-dir")
    p.add_argument("--no-push", action="store_true", help="do not push the adapter to the HF Hub")
    p.add_argument("--max-steps", type=int, help="stop early (smoke tests)")
    p.add_argument("--resume", action="store_true", help="resume from the last checkpoint")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("infer", help="generate answers for the test set (GPU recommended)")
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", help="adapter repo id or local path (default: hub_model_id)")
    p.add_argument("--no-adapter", action="store_true", help="evaluate the base model")
    p.add_argument("--no-rag", action="store_true", help="answer without retrieved context")
    p.add_argument("--test-file")
    p.add_argument("--output-dir")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("evaluate", help="score retrieval or generated answers")
    ev_sub = p.add_subparsers(dest="evaluate_command", required=True)
    g = ev_sub.add_parser("generation", help="ROUGE-L, token F1, citation and context metrics")
    g.add_argument("predictions")
    g.add_argument("--test-file")
    g.add_argument("--output")
    r = ev_sub.add_parser("retrieval", help="Hit@k / MRR@k with and without reranking")
    r.add_argument("-k", type=int, default=5)
    r.add_argument("--output")
    j = ev_sub.add_parser("judge", help="LLM-as-judge correctness scores (uses the llm config)")
    j.add_argument("predictions")
    j.add_argument("--limit", type=int)
    j.add_argument("--output")
    p.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "chromadb", "urllib3", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = load_settings(args.config)
    try:
        return args.func(settings, args)
    except KeyboardInterrupt:
        logger.warning("Interrupted; completed stage outputs are kept and will be reused")
        return 130


if __name__ == "__main__":
    sys.exit(main())
