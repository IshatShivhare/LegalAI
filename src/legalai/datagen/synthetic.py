"""Stages 5-9 - synthetic question types beyond plain section Q&A.

Per act:      scenario-based, multi-hop (step-by-step reasoning), grounding (evaluation items
              with cited sections and verbatim provisions).
Per corpus:   cross-acts (reasoning across several Acts, grouped by theme) and out-of-context
              (questions the assistant must decline, grouped by topic).

Each generator writes ``data/processed/<type>/<name>.json`` with the same schema as the
released v1 data, so ``legalai dataset build`` treats old and new outputs identically.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legalai.datagen.common import Throttle, chunk_by_word_budget, format_section, load_sections
from legalai.io import read_json, write_json
from legalai.llm import LLMClient, LLMError, parse_json

logger = logging.getLogger(__name__)

_JSON_RULE = "Return ONLY a JSON array, no prose and no markdown."

SCENARIO_PROMPT = """You are an expert in {domain} writing evaluation questions. Using ONLY the provisions of the {scope} below, write {n} realistic scenario-based questions.
Each question describes a concrete fact pattern (named parties, places, amounts or dates where useful) and asks how the law applies to it.
Answer each in 2-5 sentences: state the conclusion first, then the governing rule, citing section numbers (e.g. "Section 8(1)").
Do not repeat fact patterns and do not rely on law that is not in the provisions.
{json_rule} Format: [{{"question": "...", "answer": "..."}}]

Provisions:
{context}"""

REASONING_PROMPT = """You are an expert in {domain} creating multi-step reasoning questions. Using ONLY the provisions of the {scope} below, write {n} questions that can only be answered by combining at least two provisions{combine_hint} (for example a definition with an operative section, or a rule with its exception).
For each question give:
- "thinking_process": numbered steps ("Step 1: ...", "Step 2: ...") that identify the issue, apply each provision with its section number and Act, and reach the conclusion;
- "final_answer": a concise conclusion that cites the sections relied on.
{json_rule} Format: [{{"question": "...", "thinking_process": "Step 1: ...\\nStep 2: ...", "final_answer": "..."}}]

Provisions:
{context}"""

GROUNDING_PROMPT = """You are an expert in {domain} building a citation-grounded evaluation set for the {scope}. Write {n} questions whose answers are decided by specific provisions below.
For each item return exactly these keys:
- "question": a realistic question or fact pattern
- "answer": the correct answer in 2-4 sentences
- "sections_cited": section numbers relied on, e.g. ["7", "8"]
- "exact_section_texts": the relevant sub-sections copied verbatim, each prefixed like "Section 7(3): ..."
- "rationale": why these provisions decide the question
- "confidence": "high", "medium" or "low"
- "difficulty": "basic", "intermediate" or "advanced"
- "adjudication_needed": true if the outcome depends on judicial discretion or facts beyond the provisions
- "notes": caveats, or ""
Use ONLY the provisions below and copy their text exactly.
{json_rule}

Provisions:
{context}"""

OUT_OF_SCOPE_PROMPT = """You are testing whether a legal assistant recognises the limits of its knowledge. The assistant covers ONLY these statutes: {acts}.
Write {n} diverse questions in the category "{topic}" that cannot be answered from those statutes (another area of law, another jurisdiction, case-specific facts, nonsense, or requests for unethical help, as the category implies).
For each, write the assistant's reply: politely say the question falls outside the scope of the covered statutes, name the relevant area of law or the reason where possible, and point to an appropriate resource or professional. Never give the substantive answer and never assist with anything unethical.
{json_rule} Format: [{{"question": "...", "answer": "..."}}]"""


@dataclass(frozen=True)
class Spec:
    kind: str
    prompt: str
    required: tuple[str, ...]


SPECS = {
    "scenario-based": Spec("scenario-based", SCENARIO_PROMPT, ("question", "answer")),
    "multi-hop": Spec(
        "multi-hop", REASONING_PROMPT, ("question", "thinking_process", "final_answer")
    ),
    "cross-acts": Spec(
        "cross-acts", REASONING_PROMPT, ("question", "thinking_process", "final_answer")
    ),
    "grounding": Spec(
        "grounding",
        GROUNDING_PROMPT,
        ("question", "answer", "sections_cited", "exact_section_texts"),
    ),
    "out-of-context": Spec("out-of-context", OUT_OF_SCOPE_PROMPT, ("question", "answer")),
}
PER_ACT_KINDS = ("scenario-based", "multi-hop", "grounding")
CORPUS_KINDS = ("cross-acts", "out-of-context")


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def validate_items(items: list[Any], required: tuple[str, ...]) -> list[dict[str, Any]]:
    """Keep items that have every required key with a non-empty value; normalise list fields."""
    valid = []
    for item in items:
        if not isinstance(item, dict) or any(not item.get(key) for key in required):
            continue
        item = dict(item)
        if isinstance(item.get("thinking_process"), list):
            item["thinking_process"] = "\n".join(map(str, item["thinking_process"]))
        for key in ("sections_cited", "exact_section_texts"):
            if key in item and isinstance(item[key], str):
                item[key] = [item[key]]
        if "sections_cited" in item:
            item["sections_cited"] = [str(s) for s in item["sections_cited"]]
        valid.append(item)
    return valid


def act_code(act: str) -> str:
    """Short id prefix for an act, e.g. 'Arbitration and Conciliation Act, 1996' -> 'ARB1996'."""
    words = [
        w for w in re.findall(r"[A-Za-z]+", act) if w.lower() not in {"the", "of", "and", "act"}
    ]
    year = re.search(r"(\d{4})", act)
    return (words[0][:3].upper() if words else "DOC") + (year.group(1) if year else "")


class SyntheticGenerator:
    def __init__(
        self,
        llm: LLMClient,
        paths,
        config: dict[str, Any],
        domain: str = "Indian law",
        request_delay: float = 1.0,
    ):
        self.llm = llm
        self.paths = paths
        self.config = config
        self.domain = domain
        self.temperature = float(config.get("temperature", 0.7))
        self.max_words = int(config.get("max_context_words", 6000))
        self.per_request = int(config.get("max_items_per_request", 10))
        self.throttle = Throttle(request_delay)

    def output_path(self, kind: str, name: str) -> Path:
        return self.paths.processed_file(kind, name)

    def kind_config(self, kind: str) -> dict[str, Any]:
        return dict(self.config.get(kind) or {})

    # ------------------------------------------------------------------ per act
    def run_act(self, kind: str, act: str, force: bool = False) -> list[dict[str, Any]]:
        if kind not in PER_ACT_KINDS:
            raise ValueError(f"{kind!r} is not a per-act type; choose from {PER_ACT_KINDS}")
        out = self.output_path(kind, act)
        if out.exists() and not force:
            logger.info("[%s] %s: using existing %s", kind, act, out)
            return read_json(out)
        sections = load_sections(self.paths, act)
        if not sections:
            logger.warning("[%s] %s: no extracted sections; run the extract stage first", kind, act)
            return []
        windows = [self._render(chunk) for chunk in chunk_by_word_budget(sections, self.max_words)]
        target = int(self.kind_config(kind).get("items_per_act", 20))
        items = self._collect(SPECS[kind], target, windows, scope=f"{act}", combine_hint="")
        if kind == "grounding":
            code = act_code(act)
            for number, item in enumerate(items, 1):
                item.setdefault("act", act)
                item["id"] = f"{code}_Q{number:03d}"
        return self._save(out, kind, act, items)

    # ------------------------------------------------------------------ corpus level
    def run_corpus(self, kind: str, covered_acts: list[str], force: bool = False) -> dict[str, int]:
        cfg = self.kind_config(kind)
        counts: dict[str, int] = {}
        if kind == "cross-acts":
            for theme, acts in (cfg.get("themes") or {}).items():
                counts[theme] = len(
                    self.run_theme(theme, list(acts), int(cfg.get("items_per_theme", 20)), force)
                )
        elif kind == "out-of-context":
            for topic in cfg.get("topics") or []:
                counts[topic] = len(
                    self.run_topic(topic, covered_acts, int(cfg.get("items_per_topic", 50)), force)
                )
        else:
            raise ValueError(f"{kind!r} is not a corpus-level type; choose from {CORPUS_KINDS}")
        return counts

    def run_theme(
        self, theme: str, acts: list[str], target: int, force: bool = False
    ) -> list[dict[str, Any]]:
        out = self.output_path("cross-acts", theme)
        if out.exists() and not force:
            return read_json(out)
        per_act_budget = max(self.max_words // max(len(acts), 1), 500)
        act_windows = []
        for act in acts:
            chunks = chunk_by_word_budget(load_sections(self.paths, act), per_act_budget)
            if not chunks:
                logger.warning("[cross-acts] %s: no sections for %s; skipping it", theme, act)
                continue
            act_windows.append([self._render(chunk) for chunk in chunks])
        if len(act_windows) < 2:
            logger.warning("[cross-acts] %s needs at least two extracted Acts; skipped", theme)
            return []
        rounds = max(len(w) for w in act_windows)
        windows = ["\n\n".join(w[r % len(w)] for w in act_windows) for r in range(rounds)]
        hint = " from at least two different Acts"
        items = self._collect(
            SPECS["cross-acts"], target, windows, scope=f"Acts on '{theme}'", combine_hint=hint
        )
        return self._save(out, "cross-acts", theme, items)

    def run_topic(
        self, topic: str, covered_acts: list[str], target: int, force: bool = False
    ) -> list[dict[str, Any]]:
        out = self.output_path("out-of-context", topic)
        if out.exists() and not force:
            return read_json(out)
        items = self._collect(
            SPECS["out-of-context"], target, [""], topic=topic, acts="; ".join(covered_acts)
        )
        return self._save(out, "out-of-context", topic, items)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _render(sections: list[dict[str, Any]]) -> str:
        return "\n\n".join(format_section(s) for s in sections)

    def _collect(
        self, spec: Spec, target: int, windows: list[str], **fields: str
    ) -> list[dict[str, Any]]:
        """Request items window by window (round-robin) until ``target`` unique items exist."""
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        max_requests = len(windows) + 2 * -(-target // max(self.per_request, 1))
        for request in range(max_requests):
            remaining = target - len(items)
            if remaining <= 0:
                break
            n = min(self.per_request, remaining)
            prompt = spec.prompt.format(
                domain=self.domain,
                n=n,
                json_rule=_JSON_RULE,
                context=windows[request % len(windows)],
                **fields,
            )
            self.throttle.wait()
            try:
                batch = parse_json(
                    self.llm.generate(prompt, temperature=self.temperature), expect=list
                )
            except (LLMError, ValueError) as exc:
                logger.warning("[%s] request %d failed: %s", spec.kind, request + 1, exc)
                continue
            for item in validate_items(batch, spec.required):
                key = normalize_question(item["question"])
                if key not in seen:
                    seen.add(key)
                    items.append(item)
        return items[:target]

    @staticmethod
    def _save(out: Path, kind: str, name: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if items:
            write_json(out, items)
        logger.info("[%s] %s: %d items", kind, name, len(items))
        return items
