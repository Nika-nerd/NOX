"""Skeleton runner for the five NOX benchmark experiments."""

from __future__ import annotations

from baselines.interfaces import LoRASFTBaseline
from data.interfaces import DatasetGenerator
from experiments.interfaces import (
    ExperimentID,
    ExperimentMetrics,
    ExperimentRunner,
    MetricsCalculator,
)
from loop.interfaces import CognitiveLearningLoop


class NOXExperimentRunner(ExperimentRunner):
    """Coordinates execution of all 5 experiments comparing CLL and LoRA SFT (skeleton)."""

    def __init__(
        self,
        dataset_generator: DatasetGenerator,
        cll_loop: CognitiveLearningLoop,
        lora_baseline: LoRASFTBaseline,
        metrics_calculator: MetricsCalculator,
    ) -> None:
        self.dataset_generator = dataset_generator
        self.cll_loop = cll_loop
        self.lora_baseline = lora_baseline
        self.metrics_calculator = metrics_calculator

    def run_experiment(self, experiment_id: ExperimentID) -> list[ExperimentMetrics]:
        raise NotImplementedError("NOXExperimentRunner.run_experiment is not implemented yet")

    def run_all(self) -> dict[ExperimentID, list[ExperimentMetrics]]:
        raise NotImplementedError("NOXExperimentRunner.run_all is not implemented yet")
