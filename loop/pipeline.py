"""End-to-end Cognitive Learning Loop pipeline (Wake -> Intermediate -> Sleep -> Permanent)."""

from __future__ import annotations

from collections.abc import Sequence

from data.interfaces import RoundSample
from loop.interfaces import CognitiveLearningLoop, SleepPhaseResult, WakePhaseResult
from loop.sleep import SleepStage
from loop.wake import WakeStage
from memory.interfaces import BufferTrigger, EpisodeBuffer, PermanentMemoryStore


class CognitiveLoopPipeline(CognitiveLearningLoop):
    """Coordinates WakeStage, IntermediateBuffer, BufferTrigger, and SleepStage across rounds."""

    def __init__(
        self,
        wake_stage: WakeStage,
        sleep_stage: SleepStage,
        episode_buffer: EpisodeBuffer,
        trigger: BufferTrigger,
        memory_store: PermanentMemoryStore,
    ) -> None:
        self.wake_stage = wake_stage
        self.sleep_stage = sleep_stage
        self.episode_buffer = episode_buffer
        self.trigger = trigger
        self.memory_store = memory_store

    def run_round(
        self,
        samples: Sequence[RoundSample],
        round_index: int,
        *,
        end_of_round: bool = True,
        force_sleep: bool = False,
    ) -> tuple[list[WakePhaseResult], SleepPhaseResult | None]:
        wake_results = self.wake_stage.run_batch(
            samples,
            round_index=round_index,
            end_of_round=end_of_round,
        )
        _, sleep_result = self.sleep_stage.run_if_triggered(
            self.episode_buffer,
            self.trigger,
            round_index,
            force=force_sleep,
            end_of_round=end_of_round,
        )
        return wake_results, sleep_result
