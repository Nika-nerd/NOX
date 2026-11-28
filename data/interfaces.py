"""Interface contracts and data transfer objects for thematic strata and rounds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Protocol


class StratumTopic(str, Enum):
    """Four independent thematic strata used in NOX benchmarks."""

    LITERATURE = "literature"
    MATH = "math"
    NEWS = "news"
    TECH_RULES = "tech_rules"


class DatasetSplit(str, Enum):
    """Dataset partition identifiers."""

    ROUND_1 = "round_1"
    ROUND_2 = "round_2"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class ThematicStratum:
    """Description of a single thematic knowledge stratum introduced at a round."""

    stratum_id: str
    topic: str
    description: str
    round_index: int
    literal_seeds: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RoundSample:
    """Single prompt/target sample presented during an experimental round."""

    sample_id: str
    round_index: int
    topic: str
    prompt: str
    expected_answer: str
    context_tags: tuple[str, ...] = ()
    exact_fragments: tuple[str, ...] = ()
    is_revision: bool = False
    supersedes_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "round_index": self.round_index,
            "topic": self.topic,
            "prompt": self.prompt,
            "expected_answer": self.expected_answer,
            "context_tags": list(self.context_tags),
            "exact_fragments": list(self.exact_fragments),
            "is_revision": self.is_revision,
            "supersedes_id": self.supersedes_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RoundSample:
        return cls(
            sample_id=str(data["sample_id"]),
            round_index=int(data["round_index"]),
            topic=str(data["topic"]),
            prompt=str(data["prompt"]),
            expected_answer=str(data["expected_answer"]),
            context_tags=tuple(str(x) for x in data.get("context_tags", ())),
            exact_fragments=tuple(str(x) for x in data.get("exact_fragments", ())),
            is_revision=bool(data.get("is_revision", False)),
            supersedes_id=(
                str(data["supersedes_id"]) if data.get("supersedes_id") is not None else None
            ),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkDataset:
    """Unified benchmark dataset shared by CLL and LoRA SFT across all strata and splits."""

    seed: int
    cases_per_stratum: int
    strata: tuple[ThematicStratum, ...]
    round_1: tuple[RoundSample, ...]
    round_2: tuple[RoundSample, ...]
    test_slice: tuple[RoundSample, ...]

    def all_samples(self) -> tuple[RoundSample, ...]:
        return (*self.round_1, *self.round_2, *self.test_slice)

    def by_topic(self, topic: str) -> dict[str, tuple[RoundSample, ...]]:
        return {
            "round_1": tuple(s for s in self.round_1 if s.topic == topic),
            "round_2": tuple(s for s in self.round_2 if s.topic == topic),
            "test": tuple(s for s in self.test_slice if s.topic == topic),
        }

    def summary(self) -> dict[str, Any]:
        topics = sorted({s.topic for s in self.all_samples()})
        per_topic: dict[str, dict[str, int]] = {}
        for topic in topics:
            parts = self.by_topic(topic)
            combined = (*parts["round_1"], *parts["round_2"], *parts["test"])
            per_topic[topic] = {
                "round_1": len(parts["round_1"]),
                "round_2": len(parts["round_2"]),
                "test": len(parts["test"]),
                "total": len(combined),
                "revisions": sum(1 for s in combined if s.is_revision),
                "literals": sum(1 for s in combined if "kind:literal" in s.context_tags or "kind:test_literal_exact" in s.context_tags),
                "rules_with_exceptions": sum(
                    1 for s in combined if "has_exception" in s.context_tags
                ),
                "routine_noise": sum(
                    1 for s in combined if "kind:routine_noise" in s.context_tags
                ),
                "ood": sum(1 for s in combined if "ood" in s.context_tags),
            }

        all_items = self.all_samples()
        return {
            "seed": self.seed,
            "cases_per_stratum": self.cases_per_stratum,
            "round_1": len(self.round_1),
            "round_2": len(self.round_2),
            "test": len(self.test_slice),
            "total": len(all_items),
            "revisions": sum(1 for s in all_items if s.is_revision),
            "literals": sum(
                1
                for s in all_items
                if "kind:literal" in s.context_tags or "kind:test_literal_exact" in s.context_tags
            ),
            "rules_with_exceptions": sum(
                1 for s in all_items if "has_exception" in s.context_tags
            ),
            "routine_noise": sum(
                1 for s in all_items if "kind:routine_noise" in s.context_tags
            ),
            "ood": sum(1 for s in all_items if "ood" in s.context_tags),
            "per_topic": per_topic,
        }

    def save_jsonl(self, output_dir: str) -> dict[str, str]:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        splits = {
            "round_1": self.round_1,
            "round_2": self.round_2,
            "test": self.test_slice,
        }
        paths: dict[str, str] = {}
        for name, items in splits.items():
            path = root / f"{name}.jsonl"
            lines = [json.dumps(item.to_dict(), ensure_ascii=False) for item in items]
            path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            paths[name] = str(path)

        summary_path = root / "summary.json"
        summary_path.write_text(
            json.dumps(self.summary(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths["summary"] = str(summary_path)
        return paths


class DatasetGenerator(Protocol):
    """Contract for generating thematic strata and sequential round samples."""

    def generate_stratum(self, topic: str, round_index: int) -> ThematicStratum:
        """Create a thematic stratum definition for the given topic and round."""
        ...

    def generate_round(self, round_index: int) -> list[RoundSample]:
        """Generate all samples belonging to the specified round."""
        ...
