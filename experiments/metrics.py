"""Skeleton metrics calculator for NOX experiments."""

from __future__ import annotations

from collections.abc import Sequence

from experiments.interfaces import ExperimentID, ExperimentMetrics, MetricsCalculator
from memory.schemas import PredictionEpisode


class DefaultMetricsCalculator(MetricsCalculator):
    """Computes retention, revision, literal fidelity, and efficiency metrics (skeleton)."""

    def compute_round_metrics(
        self,
        experiment_id: ExperimentID,
        system_name: str,
        round_index: int,
        episodes: Sequence[PredictionEpisode],
        wall_time_sec: float,
    ) -> ExperimentMetrics:
        raise NotImplementedError("DefaultMetricsCalculator.compute_round_metrics is not implemented yet")
