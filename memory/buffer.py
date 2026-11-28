"""Intermediate Wake-phase buffer storing PredictionEpisodes without time-based decay."""

from __future__ import annotations

from collections.abc import Sequence

from memory.interfaces import EpisodeBuffer
from memory.schemas import (
    PredictionEpisode,
    ReferentialIntegrityError,
    SchemaValidationError,
)


class BufferCapacityError(ValueError):
    """Raised when appending to IntermediateBuffer would exceed its configured capacity."""


class IntermediateBuffer(EpisodeBuffer):
    """In-memory buffer holding Wake-phase PredictionEpisodes without time-based decay."""

    def __init__(self, capacity: int | None = None) -> None:
        if capacity is not None:
            if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
                raise SchemaValidationError(
                    f"capacity must be a positive int or None, got {capacity!r}"
                )
        self.capacity = capacity
        self._items: list[PredictionEpisode] = []
        self._episode_ids: set[str] = set()

    def append(self, episode: PredictionEpisode) -> None:
        if not isinstance(episode, PredictionEpisode):
            raise SchemaValidationError(
                f"episode must be a PredictionEpisode, got {type(episode).__name__}"
            )
        if episode.episode_id in self._episode_ids:
            raise ReferentialIntegrityError(
                f"Duplicate episode_id in IntermediateBuffer: {episode.episode_id!r}"
            )
        if self.capacity is not None and len(self._items) >= self.capacity:
            raise BufferCapacityError(
                f"IntermediateBuffer capacity ({self.capacity}) reached; drain before appending"
            )
        self._items.append(episode)
        self._episode_ids.add(episode.episode_id)

    def extend(self, episodes: Sequence[PredictionEpisode]) -> None:
        batch_ids: set[str] = set()
        for episode in episodes:
            if not isinstance(episode, PredictionEpisode):
                raise SchemaValidationError(
                    f"episodes items must be PredictionEpisode, got {type(episode).__name__}"
                )
            if episode.episode_id in self._episode_ids or episode.episode_id in batch_ids:
                raise ReferentialIntegrityError(
                    f"Duplicate episode_id in IntermediateBuffer: {episode.episode_id!r}"
                )
            batch_ids.add(episode.episode_id)

        if self.capacity is not None and len(self._items) + len(episodes) > self.capacity:
            raise BufferCapacityError(
                f"Appending {len(episodes)} episodes exceeds capacity ({self.capacity})"
            )

        for episode in episodes:
            self._items.append(episode)
            self._episode_ids.add(episode.episode_id)

    def list_pending(self) -> tuple[PredictionEpisode, ...]:
        return tuple(self._items)

    def count(self) -> int:
        return len(self._items)

    def is_empty(self) -> bool:
        return len(self._items) == 0

    def drain(self) -> tuple[PredictionEpisode, ...]:
        snapshot = tuple(self._items)
        self._items.clear()
        self._episode_ids.clear()
        return snapshot

    def clear(self) -> None:
        self._items.clear()
        self._episode_ids.clear()

    def total_prediction_error(self) -> float:
        return float(sum(ep.prediction_error for ep in self._items))

    def peak_prediction_error(self) -> float:
        return max((ep.prediction_error for ep in self._items), default=0.0)

    def peek_by_round(self, round_index: int) -> tuple[PredictionEpisode, ...]:
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
            raise SchemaValidationError(
                f"round_index must be a non-negative int, got {round_index!r}"
            )
        return tuple(ep for ep in self._items if ep.round_index == round_index)


InMemoryEpisodeBuffer = IntermediateBuffer
