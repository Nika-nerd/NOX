"""Cognitive Learning Loop (Wake and Sleep phases) and local gemma4:e4b adapters for NOX."""

from loop.interfaces import (
    CleanedEpisodeBatch,
    CognitiveLearningLoop,
    ConflictResolutionRecord,
    EpisodeFilterMode,
    ExtractedLiteralDraft,
    ExtractedRuleDraft,
    ModelInferenceClient,
    SleepConsolidator,
    SleepPhaseResult,
    WakeEngine,
    WakeFilterConfig,
    WakePhaseResult,
)
from loop.llm import (
    MLXLocalClient,
    MockLLMClient,
    OllamaClient,
    ParsedModelOutput,
    build_prompt_with_context,
    create_local_client,
    parse_gemma_output,
)
from loop.pipeline import CognitiveLoopPipeline
from loop.sleep import DefaultSleepConsolidator, SleepStage
from loop.wake import (
    DefaultWakeEngine,
    WakeStage,
    compute_prediction_error,
    filter_episodes_by_error,
)

__all__ = [
    "CleanedEpisodeBatch",
    "CognitiveLearningLoop",
    "CognitiveLoopPipeline",
    "ConflictResolutionRecord",
    "DefaultSleepConsolidator",
    "DefaultWakeEngine",
    "EpisodeFilterMode",
    "ExtractedLiteralDraft",
    "ExtractedRuleDraft",
    "MLXLocalClient",
    "MockLLMClient",
    "ModelInferenceClient",
    "OllamaClient",
    "ParsedModelOutput",
    "SleepConsolidator",
    "SleepPhaseResult",
    "SleepStage",
    "WakeEngine",
    "WakeFilterConfig",
    "WakePhaseResult",
    "WakeStage",
    "build_prompt_with_context",
    "compute_prediction_error",
    "create_local_client",
    "filter_episodes_by_error",
    "parse_gemma_output",
]
