"""Interface contracts for the 5 NOX experiments and metrics calculation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from memory.schemas import PredictionEpisode


class ExperimentID(str, Enum):
    """Identifiers for the five benchmark experiments in NOX."""

    EXP1_SEQUENTIAL_RETENTION = "exp1_sequential_retention"
    EXP2_BELIEF_REVISION = "exp2_belief_revision"
    EXP3_LITERAL_FIDELITY = "exp3_literal_fidelity"
    EXP4_TRIGGER_EFFICIENCY = "exp4_trigger_efficiency"
    EXP5_LORA_VS_CLL_COMPUTE = "exp5_lora_vs_cll_compute"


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
