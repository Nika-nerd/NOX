"""Controllable clock-free buffer trigger policies for Sleep consolidation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from memory.interfaces import (
    BufferTrigger,
    ErrorAggregation,
    TriggerDecision,
    TriggerMode,
)
from memory.schemas import PredictionEpisode, SchemaValidationError


def _require_pos_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SchemaValidationError(f"{field_name} must be an int >= 1, got {value!r}")
    return value


def _require_non_neg_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SchemaValidationError(f"{field_name} must be an int >= 0, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class BufferTriggerConfig:
    """Deterministic configuration for BufferTrigger with zero reliance on system clocks."""

    modes: tuple[TriggerMode, ...] = (TriggerMode.MAX_EPISODES,)
    max_episodes: int | None = None
    error_threshold: float | None = None
    error_aggregation: ErrorAggregation = ErrorAggregation.SUM
    min_episodes_for_error: int = 1
    window_size_rounds: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.modes, tuple) or len(self.modes) == 0:
            raise SchemaValidationError("modes must be a non-empty tuple of TriggerMode")
        for idx, mode in enumerate(self.modes):
            if not isinstance(mode, TriggerMode):
                raise SchemaValidationError(
                    f"modes[{idx}] must be a TriggerMode, got {type(mode).__name__}"
                )
        if len(set(self.modes)) != len(self.modes):
            raise SchemaValidationError("modes must contain unique TriggerMode values")

        if not isinstance(self.error_aggregation, ErrorAggregation):
            raise SchemaValidationError(
                f"error_aggregation must be an ErrorAggregation, got {type(self.error_aggregation).__name__}"
            )

        _require_pos_int(self.min_episodes_for_error, "min_episodes_for_error")
        _require_pos_int(self.window_size_rounds, "window_size_rounds")

        if self.max_episodes is not None:
            _require_pos_int(self.max_episodes, "max_episodes")
        if TriggerMode.MAX_EPISODES in self.modes and self.max_episodes is None:
            raise SchemaValidationError("max_episodes is required when MAX_EPISODES mode is enabled")

        if self.error_threshold is not None:
            if isinstance(self.error_threshold, bool) or not isinstance(
                self.error_threshold, (int, float)
            ):
                raise SchemaValidationError(
                    f"error_threshold must be an int or float, got {type(self.error_threshold).__name__}"
                )
            thresh = float(self.error_threshold)
            if not math.isfinite(thresh) or thresh <= 0.0:
                raise SchemaValidationError(
                    f"error_threshold must be finite and > 0.0, got {self.error_threshold!r}"
                )
            if self.error_aggregation == ErrorAggregation.PEAK and thresh > 1.0:
                raise SchemaValidationError(
                    f"error_threshold must be <= 1.0 when aggregation is PEAK, got {thresh}"
                )
            object.__setattr__(self, "error_threshold", thresh)

        if TriggerMode.ERROR_THRESHOLD in self.modes and self.error_threshold is None:
            raise SchemaValidationError(
                "error_threshold is required when ERROR_THRESHOLD mode is enabled"
            )


class ConfigurableBufferTrigger(BufferTrigger):
    """Controllable buffer trigger supporting count, prediction-error, and round-boundary modes."""

    def __init__(self, config: BufferTriggerConfig) -> None:
        if not isinstance(config, BufferTriggerConfig):
            raise SchemaValidationError(
                f"config must be a BufferTriggerConfig, got {type(config).__name__}"
            )
        self.config = config

    @classmethod
    def for_max_episodes(cls, max_episodes: int) -> ConfigurableBufferTrigger:
        return cls(
            BufferTriggerConfig(
                modes=(TriggerMode.MAX_EPISODES,),
                max_episodes=max_episodes,
            )
        )

    @classmethod
    def for_error_threshold(
        cls,
        error_threshold: float,
        *,
        aggregation: ErrorAggregation = ErrorAggregation.SUM,
        min_episodes: int = 1,
    ) -> ConfigurableBufferTrigger:
        return cls(
            BufferTriggerConfig(
                modes=(TriggerMode.ERROR_THRESHOLD,),
                error_threshold=error_threshold,
                error_aggregation=aggregation,
                min_episodes_for_error=min_episodes,
            )
        )

    @classmethod
    def for_round_boundary(
        cls,
        *,
        window_size_rounds: int = 1,
    ) -> ConfigurableBufferTrigger:
        return cls(
            BufferTriggerConfig(
                modes=(TriggerMode.ROUND_BOUNDARY,),
                window_size_rounds=window_size_rounds,
            )
        )

    def evaluate(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
        *,
        force: bool = False,
        end_of_round: bool = False,
    ) -> TriggerDecision:
        _require_non_neg_int(round_index, "round_index")
        for idx, ep in enumerate(episodes):
            if not isinstance(ep, PredictionEpisode):
                raise SchemaValidationError(
                    f"episodes[{idx}] must be a PredictionEpisode, got {type(ep).__name__}"
                )

        episode_count = float(len(episodes))
        sum_error = float(sum(ep.prediction_error for ep in episodes))
        peak_error = max((ep.prediction_error for ep in episodes), default=0.0)
        metrics = (
            ("episode_count", episode_count),
            ("sum_error", sum_error),
            ("peak_error", peak_error),
            ("round_index", float(round_index)),
        )

        if len(episodes) == 0:
            return TriggerDecision(
                should_consolidate=False,
                reason="buffer_empty",
                metrics=metrics,
                triggered_mode=None,
            )

        enabled = set(self.config.modes)

        if TriggerMode.ROUND_BOUNDARY in enabled:
            if force:
                return TriggerDecision(
                    should_consolidate=True,
                    reason="manual_trigger",
                    metrics=metrics,
                    triggered_mode=TriggerMode.ROUND_BOUNDARY,
                )
            if end_of_round and ((round_index + 1) % self.config.window_size_rounds == 0):
                return TriggerDecision(
                    should_consolidate=True,
                    reason="round_boundary",
                    metrics=metrics,
                    triggered_mode=TriggerMode.ROUND_BOUNDARY,
                )
            min_ep_round = min(ep.round_index for ep in episodes)
            if (round_index // self.config.window_size_rounds) > (
                min_ep_round // self.config.window_size_rounds
            ):
                return TriggerDecision(
                    should_consolidate=True,
                    reason="round_window_crossed",
                    metrics=metrics,
                    triggered_mode=TriggerMode.ROUND_BOUNDARY,
                )

        if TriggerMode.MAX_EPISODES in enabled:
            assert self.config.max_episodes is not None
            if len(episodes) >= self.config.max_episodes:
                return TriggerDecision(
                    should_consolidate=True,
                    reason="max_episodes_reached",
                    metrics=metrics,
                    triggered_mode=TriggerMode.MAX_EPISODES,
                )

        if TriggerMode.ERROR_THRESHOLD in enabled:
            assert self.config.error_threshold is not None
            if len(episodes) >= self.config.min_episodes_for_error:
                if (
                    self.config.error_aggregation == ErrorAggregation.SUM
                    and sum_error >= self.config.error_threshold
                ):
                    return TriggerDecision(
                        should_consolidate=True,
                        reason="cumulative_error_threshold_reached",
                        metrics=metrics,
                        triggered_mode=TriggerMode.ERROR_THRESHOLD,
                    )
                if (
                    self.config.error_aggregation == ErrorAggregation.PEAK
                    and peak_error >= self.config.error_threshold
                ):
                    return TriggerDecision(
                        should_consolidate=True,
                        reason="peak_error_threshold_reached",
                        metrics=metrics,
                        triggered_mode=TriggerMode.ERROR_THRESHOLD,
                    )

        return TriggerDecision(
            should_consolidate=False,
            reason="threshold_not_met",
            metrics=metrics,
            triggered_mode=None,
        )

    def force_trigger(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
    ) -> TriggerDecision:
        return self.evaluate(episodes, round_index, force=True)


class AdaptiveBufferTrigger(ConfigurableBufferTrigger):
    """Combined controllable buffer trigger preserving the original constructor signature."""

    def __init__(
        self,
        *,
        min_episodes: int = 8,
        max_episodes: int = 32,
        error_threshold: float = 0.35,
        error_aggregation: ErrorAggregation = ErrorAggregation.SUM,
        window_size_rounds: int = 1,
        modes: tuple[TriggerMode, ...] = (
            TriggerMode.MAX_EPISODES,
            TriggerMode.ERROR_THRESHOLD,
            TriggerMode.ROUND_BOUNDARY,
        ),
    ) -> None:
        self.min_episodes = min_episodes
        self.max_episodes = max_episodes
        self.error_threshold = error_threshold
        super().__init__(
            BufferTriggerConfig(
                modes=modes,
                max_episodes=max_episodes,
                error_threshold=error_threshold,
                error_aggregation=error_aggregation,
                min_episodes_for_error=min_episodes,
                window_size_rounds=window_size_rounds,
            )
        )
