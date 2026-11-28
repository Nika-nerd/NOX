"""Interface contracts for the Wake/Sleep Cognitive Learning Loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol

from data.interfaces import RoundSample
from memory.interfaces import TriggerDecision
from memory.schemas import NodeStatus, PredictionEpisode, SchemaValidationError


class EpisodeFilterMode(str, Enum):
    """Wake-stage episode admission filter policy for the IntermediateBuffer."""

    ALL = "all"
    TOP_50_PERCENT = "top_50_percent"
    THRESHOLD = "threshold"


@dataclass(frozen=True, slots=True)
class WakeFilterConfig:
    """Configuration controlling which Wake episodes enter IntermediateBuffer."""

    mode: EpisodeFilterMode = EpisodeFilterMode.ALL
    error_threshold: float = 0.0
    top_fraction: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.mode, EpisodeFilterMode):
            raise SchemaValidationError(
                f"mode must be an EpisodeFilterMode, got {type(self.mode).__name__}"
            )
        if isinstance(self.error_threshold, bool) or not isinstance(
            self.error_threshold, (int, float)
        ):
            raise SchemaValidationError("error_threshold must be an int or float")
        err = float(self.error_threshold)
        if not math.isfinite(err) or err < 0.0 or err > 1.0:
            raise SchemaValidationError(f"error_threshold must be in [0.0, 1.0], got {err}")
        object.__setattr__(self, "error_threshold", err)

        if isinstance(self.top_fraction, bool) or not isinstance(
            self.top_fraction, (int, float)
        ):
            raise SchemaValidationError("top_fraction must be an int or float")
        frac = float(self.top_fraction)
        if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
            raise SchemaValidationError(f"top_fraction must be in (0.0, 1.0], got {frac}")
        object.__setattr__(self, "top_fraction", frac)


class ModelInferenceClient(Protocol):
    """Minimal inference client contract (e.g., local gemma4:e4b via MLX or Ollama)."""

    model_id: str

    def predict(self, prompt: str, context: Sequence[str] = ()) -> str:
        """Generate a model prediction given a prompt and optional retrieved context."""
        ...


@dataclass(frozen=True, slots=True)
class WakePhaseResult:
    """Output of a single Wake step."""

    episode: PredictionEpisode
    retrieved_literal_ids: tuple[str, ...]
    retrieved_rule_ids: tuple[str, ...]
    trigger_decision: TriggerDecision
    buffered: bool = True


@dataclass(frozen=True, slots=True)
class CleanedEpisodeBatch:
    """Result of Sleep step 1: noise filtering and episode deduplication."""

    episodes: tuple[PredictionEpisode, ...]
    dropped_episode_ids: tuple[str, ...] = ()
    merged_duplicate_count: int = 0


@dataclass(frozen=True, slots=True)
class ExtractedLiteralDraft:
    """Intermediate literal fact candidate produced during Sleep step 2."""

    key: str
    content: str
    topic: str
    source: str
    conflicts_with_id: str | None = None
    conflict_resolution: NodeStatus | None = None
    revision_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ExtractedRuleDraft:
    """Intermediate rule-chain candidate produced during Sleep step 2."""

    key: str
    subject_x: str
    condition_y: str
    consequence_z: str
    exceptions_w: tuple[str, ...] = ()
    literal_keys: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConflictResolutionRecord:
    """Audit record for a conflict resolved during Sleep step 4."""

    target_literal_id: str
    transitions: tuple[NodeStatus, ...]
    reason: str
    replacement_literal_id: str | None = None
    affected_rule_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SleepPhaseResult:
    """Summary of an offline Sleep consolidation cycle."""

    round_index: int
    consolidated_episode_ids: tuple[str, ...]
    created_literal_ids: tuple[str, ...]
    updated_literal_ids: tuple[str, ...]
    created_rule_ids: tuple[str, ...]
    updated_rule_ids: tuple[str, ...]
    dropped_episode_ids: tuple[str, ...] = ()
    conflict_resolutions: tuple[ConflictResolutionRecord, ...] = ()
    trigger_decision: TriggerDecision | None = None


class WakeEngine(Protocol):
    """Active Wake phase: retrieval, inference, prediction-error scoring, buffering."""

    def step(self, sample: RoundSample) -> WakePhaseResult:
        """Process one sample during the Wake phase."""
        ...


class SleepConsolidator(Protocol):
    """Offline Sleep phase: extract literals/rules, resolve revisions, validate graph."""

    def consolidate(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
    ) -> SleepPhaseResult:
        """Consolidate buffered episodes into permanent memory."""
        ...


class CognitiveLearningLoop(Protocol):
    """Orchestrates Wake steps and trigger-gated Sleep cycles across rounds."""

    def run_round(
        self,
        samples: Sequence[RoundSample],
        round_index: int,
    ) -> tuple[list[WakePhaseResult], SleepPhaseResult | None]:
        """Run one round of Wake steps and optional Sleep consolidation."""
        ...
