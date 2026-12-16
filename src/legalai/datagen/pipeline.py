"""Orchestrates the data-generation stages over a set of statute PDFs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from legalai.config import Settings
from legalai.datagen.common import STAGE_DIRS
from legalai.datagen.synthetic import CORPUS_KINDS, PER_ACT_KINDS
from legalai.io import document_name

logger = logging.getLogger(__name__)

CORE_STAGES = ("extract", "qna", "verify", "paraphrase")
PER_ACT_STAGES = CORE_STAGES + PER_ACT_KINDS
ALL_STAGES = PER_ACT_STAGES + CORPUS_KINDS


def stage_output(settings: Settings, stage: str, name: str) -> Path:
    if stage in STAGE_DIRS:
        ext = "json" if stage == "extract" else "jsonl"
        return settings.paths.processed_file(STAGE_DIRS[stage], name, ext)
    return settings.paths.processed_file(stage, name)


class DatasetPipeline:
    """Runs the requested stages for every document. Completed outputs are reused unless
    ``force`` is set, so an interrupted run can simply be restarted."""

    def __init__(self, settings: Settings, llm=None, retriever=None):
        self.settings = settings
        self._llm = llm
        self._retriever = retriever

    @property
    def llm(self):
        if self._llm is None:
            from legalai.llm import create_llm

            self._llm = create_llm(self.settings.section("llm"))
        return self._llm

    @property
    def retriever(self):
        if self._retriever is None:
            from legalai.retrieval.vector_store import VectorStore

            self._retriever = VectorStore.from_settings(self.settings)
        return self._retriever

    def discover_pdfs(self) -> list[Path]:
        excluded = set(self.settings.excluded_documents)
        return sorted(
            p for p in self.settings.paths.raw.glob("*.pdf") if document_name(p) not in excluded
        )

    def run(
        self,
        pdfs: list[Path] | None = None,
        stages: tuple[str, ...] = ALL_STAGES,
        force: bool = False,
    ) -> dict[str, Any]:
        unknown = set(stages) - set(ALL_STAGES)
        if unknown:
            raise ValueError(f"Unknown stages {sorted(unknown)}; valid: {list(ALL_STAGES)}")
        pdfs = pdfs if pdfs is not None else self.discover_pdfs()
        delay = float(self.settings.section("llm").get("request_delay", 1.0))
        paths = self.settings.paths
        summary: dict[str, Any] = {"documents": {}, "corpus": {}}

        agents = self._build_agents(stages, delay)
        indexed = set(self.retriever.acts()) if "extract" in stages else set()
        for pdf in pdfs:
            act = document_name(pdf)
            counts: dict[str, int] = {}
            if "extract" in stages:
                sections = agents["extract"].run(pdf, act, force=force)
                counts["extract"] = len(sections)
                # Later stages retrieve neighbouring sections, so make sure the act is indexed.
                if sections and (force or act not in indexed):
                    self.retriever.index_sections(sections)
            for stage in ("qna", "verify", "paraphrase"):
                if stage in stages:
                    counts[stage] = len(agents[stage].run(act, force=force))
            for kind in PER_ACT_KINDS:
                if kind in stages:
                    counts[kind] = len(agents["synthetic"].run_act(kind, act, force=force))
            summary["documents"][act] = counts
            logger.info("Finished %s: %s", act, counts)

        covered = [document_name(p) for p in self.discover_pdfs()]
        for kind in CORPUS_KINDS:
            if kind in stages:
                summary["corpus"][kind] = agents["synthetic"].run_corpus(kind, covered, force=force)
        logger.info("Outputs written under %s", paths.processed)
        return summary

    def _build_agents(self, stages: tuple[str, ...], delay: float) -> dict[str, Any]:
        from legalai.datagen.extractor import Extractor
        from legalai.datagen.paraphraser import Paraphraser
        from legalai.datagen.qna import QnAGenerator
        from legalai.datagen.synthetic import SyntheticGenerator
        from legalai.datagen.verifier import Verifier

        s, paths = self.settings, self.settings.paths
        agents: dict[str, Any] = {}
        if "extract" in stages:
            agents["extract"] = Extractor(self.llm, paths, s.section("extractor"), delay)
        if "qna" in stages:
            agents["qna"] = QnAGenerator(self.llm, self.retriever, paths, s.section("qna"), delay)
        if "verify" in stages:
            agents["verify"] = Verifier(
                self.llm, self.retriever, paths, s.section("verifier"), delay
            )
        if "paraphrase" in stages:
            agents["paraphrase"] = Paraphraser(self.llm, paths, s.section("paraphraser"), delay)
        if set(stages) & set(PER_ACT_KINDS + CORPUS_KINDS):
            agents["synthetic"] = SyntheticGenerator(
                self.llm, paths, s.section("synthetic"), s.domain, delay
            )
        return agents

    def status(self, act: str) -> dict[str, bool]:
        """Which per-act stage outputs exist for ``act``."""
        return {stage: stage_output(self.settings, stage, act).exists() for stage in PER_ACT_STAGES}
