"""Interface contracts for the 5 NOX experiments and clean leakage-free metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from memory.schemas import PredictionEpisode


class ExperimentID(str, Enum):
    """Identifiers for the five benchmark experiments in NOX."""

    EXP1_SEQUENTIAL_RETENTION = "exp1_sequential_retention"
    EXP2_BELIEF_REVISION = "exp2_belief_revision"
    EXP3_LITERAL_FIDELITY = "exp3_literal_fidelity"
    EXP4_TRIGGER_EFFICIENCY = "exp4_trigger_efficiency"
    EXP5_LORA_VS_CLL_COMPUTE = "exp5_lora_vs_cll_compute"


class MetricCategory(str, Enum):
    """Evaluation slices tracked independently to prevent metric conflation."""

    LITERAL = "LITERAL"
    RULE_CHAIN = "RULE_CHAIN"
    CONFLICT_REVISION = "CONFLICT_REVISION"
    RETENTION = "RETENTION"


@dataclass(frozen=True, slots=True)
class EvalRecord:
    """Single isolated test evaluation outcome for a system."""

    sample_id: str
    topic: str
    category: MetricCategory
    prompt: str
    expected_answer: str
    exact_fragments: tuple[str, ...] = ()
    raw_prediction: str = ""
    parsed_prediction: str = ""
    truncated_thought: bool = False
    superseded_answer: str | None = None
    memory_node_retired: bool | None = None


@dataclass(frozen=True, slots=True)
class ExperimentMetrics:
    """Aggregated evaluation metrics for one system at a given round."""

    experiment_id: ExperimentID
    system_name: str
    round_index: int
    accuracy: float
    retention_score: float
    revision_accuracy: float
    literal_exact_match: float
    hallucination_rate: float
    wall_time_sec: float
    rule_chain_accuracy: float = 0.0
    conflict_revision_accuracy: float = 0.0
    truncated_thought_count: int = 0
    total_eval_samples: int = 0
    domain: str = "all"
    counts_by_category: tuple[tuple[str, int], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id.value,
            "system_name": self.system_name,
            "domain": self.domain,
            "round_index": self.round_index,
            "total_eval_samples": self.total_eval_samples,
            "accuracy": self.accuracy,
            "literal_exact_match": self.literal_exact_match,
            "rule_chain_accuracy": self.rule_chain_accuracy,
            "conflict_revision_accuracy": self.conflict_revision_accuracy,
            "revision_accuracy": self.revision_accuracy,
            "retention_score": self.retention_score,
            "hallucination_rate": self.hallucination_rate,
            "truncated_thought_count": self.truncated_thought_count,
            "wall_time_sec": self.wall_time_sec,
            "counts_by_category": dict(self.counts_by_category),
        }


class MetricsCalculator(Protocol):
    """Contract for computing per-round evaluation metrics from PredictionEpisodes."""

    def compute_round_metrics(
        self,
        experiment_id: ExperimentID,
        system_name: str,
        round_index: int,
        episodes: Sequence[PredictionEpisode],
        wall_time_sec: float,
    ) -> ExperimentMetrics:
        """Aggregate metrics for a completed round."""
        ...


class ExperimentRunner(Protocol):
    """Contract for executing individual or all NOX benchmark experiments."""

    def run_experiment(self, experiment_id: ExperimentID) -> list[ExperimentMetrics]:
        """Run a single experiment and return per-round metrics."""
        ...

    def run_all(self) -> dict[ExperimentID, list[ExperimentMetrics]]:
        """Run all five NOX experiments and return metrics keyed by ExperimentID."""
        ...
