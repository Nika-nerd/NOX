"""Active WakeStage engine: real-time inference, prediction-error scoring, and buffer admission."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import inspect
import math
import re
import statistics

from data.interfaces import RoundSample
from loop.interfaces import (
    EpisodeFilterMode,
    ModelInferenceClient,
    WakeEngine,
    WakeFilterConfig,
    WakePhaseResult,
)
from memory.interfaces import BufferTrigger, EpisodeBuffer, PermanentMemoryStore
from memory.schemas import PredictionEpisode

_TOKEN_RE = re.compile(r"\w+(?:[.,/^-]\w+)*%?", re.UNICODE)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).casefold()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def _call_model_predict(
    client: ModelInferenceClient,
    prompt: str,
    *,
    context: Sequence[str],
    max_tokens: int,
    context_label: str,
) -> str:
    params = inspect.signature(client.predict).parameters
    kwargs: dict[str, object] = {}
    if "max_tokens" in params:
        kwargs["max_tokens"] = max_tokens
    if "context_label" in params:
        kwargs["context_label"] = context_label
    return client.predict(prompt, context=context, **kwargs)


def compute_prediction_error(
    prediction: str,
    expected: str,
    exact_fragments: Sequence[str] = (),
) -> float:
    """Compute bounded prediction error in [0.0, 1.0] from response vs reference & fragments."""
    norm_pred = _normalize_ws(prediction)
    norm_exp = _normalize_ws(expected)
    if norm_pred == norm_exp and norm_exp != "":
        return 0.0

    pred_tokens = _tokenize(prediction)
    exp_tokens = _tokenize(expected)
    if not pred_tokens or not exp_tokens:
        token_f1 = 0.0
    else:
        pred_counts = Counter(pred_tokens)
        exp_counts = Counter(exp_tokens)
        overlap = sum((pred_counts & exp_counts).values())
        if overlap == 0:
            token_f1 = 0.0
        else:
            precision = overlap / len(pred_tokens)
            recall = overlap / len(exp_tokens)
            token_f1 = 2.0 * precision * recall / (precision + recall)

    token_error = 1.0 - token_f1
    if not exact_fragments:
        return max(0.0, min(1.0, token_error))

    matched_fragments = sum(
        1 for frag in exact_fragments if _normalize_ws(frag) in norm_pred
    )
    fragment_recall = matched_fragments / len(exact_fragments)
    fragment_error = 1.0 - fragment_recall
    combined = 0.5 * token_error + 0.5 * fragment_error
    return max(0.0, min(1.0, combined))


def filter_episodes_by_error(
    episodes: Sequence[PredictionEpisode],
    config: WakeFilterConfig,
) -> tuple[PredictionEpisode, ...]:
    """Select episodes admitted into IntermediateBuffer according to WakeFilterConfig."""
    if config.mode == EpisodeFilterMode.ALL:
        return tuple(episodes)
    if config.mode == EpisodeFilterMode.THRESHOLD:
        return tuple(ep for ep in episodes if ep.prediction_error >= config.error_threshold)
    if config.mode == EpisodeFilterMode.TOP_50_PERCENT:
        if not episodes:
            return ()
        keep_count = max(1, math.ceil(len(episodes) * config.top_fraction))
        ranked_indices = sorted(
            range(len(episodes)),
            key=lambda idx: (-episodes[idx].prediction_error, idx),
        )
        selected = set(ranked_indices[:keep_count])
        return tuple(episodes[idx] for idx in range(len(episodes)) if idx in selected)
    raise ValueError(f"Unsupported filter mode: {config.mode!r}")


class WakeStage(WakeEngine):
    """Active Wake phase executing tasks in real time and buffering error-filtered episodes."""

    def __init__(
        self,
        model_client: ModelInferenceClient,
        memory_store: PermanentMemoryStore,
        episode_buffer: EpisodeBuffer,
        trigger: BufferTrigger,
        *,
        filter_config: WakeFilterConfig | None = None,
        error_fn: Callable[[str, str, Sequence[str]], float] | None = None,
        max_retrieved_literals: int = 12,
        max_retrieved_rules: int = 12,
        wake_max_tokens: int = 1024,
    ) -> None:
        self.model_client = model_client
        self.memory_store = memory_store
        self.episode_buffer = episode_buffer
        self.trigger = trigger
        self.filter_config = filter_config or WakeFilterConfig()
        self.error_fn = error_fn or compute_prediction_error
        self.max_retrieved_literals = max_retrieved_literals
        self.max_retrieved_rules = max_retrieved_rules
        self.wake_max_tokens = wake_max_tokens
        self._episode_counter = 0
        self._seen_errors: list[float] = []

    def _retrieve_context(
        self,
        sample: RoundSample,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        literals_by_id: dict[str, object] = {}
        ordered_literals = []
        for lit in self.memory_store.find_active_literals(topic=sample.topic):
            if lit.id not in literals_by_id:
                literals_by_id[lit.id] = lit
                ordered_literals.append(lit)
            if len(ordered_literals) >= self.max_retrieved_literals:
                break

        if len(ordered_literals) < self.max_retrieved_literals:
            for token in _tokenize(sample.prompt):
                if len(token) < 3:
                    continue
                for lit in self.memory_store.find_active_literals(query=token):
                    if lit.id not in literals_by_id:
                        literals_by_id[lit.id] = lit
                        ordered_literals.append(lit)
                    if len(ordered_literals) >= self.max_retrieved_literals:
                        break
                if len(ordered_literals) >= self.max_retrieved_literals:
                    break

        rules_by_id: dict[str, object] = {}
        ordered_rules = []
        for lit in ordered_literals:
            for rule in self.memory_store.find_active_rule_chains(literal_id=lit.id):
                if rule.id not in rules_by_id:
                    rules_by_id[rule.id] = rule
                    ordered_rules.append(rule)
                if len(ordered_rules) >= self.max_retrieved_rules:
                    break
            if len(ordered_rules) >= self.max_retrieved_rules:
                break

        context_lines: list[str] = []
        for lit in ordered_literals:
            context_lines.append(f"[LITERAL {lit.id} | source={lit.metadata.source}] {lit.content}")
        for rule in ordered_rules:
            exc_part = f" | Исключения: {', '.join(rule.exceptions)}" if rule.exceptions else ""
            context_lines.append(
                f"[RULE {rule.id}] {rule.condition} -> {rule.consequence}"
                f"{exc_part} (refs={list(rule.literal_ids)})"
            )

        return (
            tuple(lit.id for lit in ordered_literals),
            tuple(rule.id for rule in ordered_rules),
            tuple(context_lines),
        )

    def evaluate_sample(
        self,
        sample: RoundSample,
        *,
        max_tokens: int | None = None,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        """Read-only inference using VERIFIED memory without modifying buffer or store."""
        lit_ids, rule_ids, context_lines = self._retrieve_context(sample)
        prediction = _call_model_predict(
            self.model_client,
            sample.prompt,
            context=context_lines,
            max_tokens=max_tokens if max_tokens is not None else self.wake_max_tokens,
            context_label=f"eval:{sample.sample_id}",
        )
        return prediction, lit_ids, rule_ids

    def _execute_sample(
        self,
        sample: RoundSample,
    ) -> tuple[PredictionEpisode, tuple[str, ...], tuple[str, ...]]:
        lit_ids, rule_ids, context_lines = self._retrieve_context(sample)
        prediction = _call_model_predict(
            self.model_client,
            sample.prompt,
            context=context_lines,
            max_tokens=self.wake_max_tokens,
            context_label=f"wake:r{sample.round_index}:{sample.sample_id}",
        )
        exact_fragments = (
            sample.exact_fragments if sample.exact_fragments else (sample.expected_answer,)
        )
        error_score = float(self.error_fn(prediction, sample.expected_answer, exact_fragments))

        tags_list: list[str] = [
            f"topic:{sample.topic}",
            f"sample:{sample.sample_id}",
            *sample.context_tags,
        ]
        if sample.is_revision:
            tags_list.append("revision")
        if sample.supersedes_id:
            tags_list.append(f"supersedes:{sample.supersedes_id}")
        unique_tags = tuple(dict.fromkeys(tag for tag in tags_list if tag.strip() != ""))

        self._episode_counter += 1
        episode = PredictionEpisode(
            episode_id=f"ep-r{sample.round_index}-{sample.sample_id}-{self._episode_counter}",
            input_text=sample.prompt,
            model_expectation=prediction,
            actual_reference=sample.expected_answer,
            prediction_error=error_score,
            context_tags=unique_tags,
            exact_fragments=exact_fragments,
            round_index=sample.round_index,
        )
        return episode, lit_ids, rule_ids

    def _should_buffer_single(self, error_score: float) -> bool:
        mode = self.filter_config.mode
        if mode == EpisodeFilterMode.ALL:
            return True
        if mode == EpisodeFilterMode.THRESHOLD:
            return error_score >= self.filter_config.error_threshold
        if mode == EpisodeFilterMode.TOP_50_PERCENT:
            if not self._seen_errors:
                self._seen_errors.append(error_score)
                return True
            cutoff = statistics.median(self._seen_errors)
            self._seen_errors.append(error_score)
            return error_score >= cutoff
        raise ValueError(f"Unsupported filter mode: {mode!r}")

    def step(self, sample: RoundSample, *, end_of_round: bool = False) -> WakePhaseResult:
        episode, lit_ids, rule_ids = self._execute_sample(sample)
        should_buffer = self._should_buffer_single(episode.prediction_error)
        if should_buffer:
            self.episode_buffer.append(episode)
        decision = self.trigger.evaluate(
            self.episode_buffer.list_pending(),
            sample.round_index,
            end_of_round=end_of_round,
        )
        return WakePhaseResult(
            episode=episode,
            retrieved_literal_ids=lit_ids,
            retrieved_rule_ids=rule_ids,
            trigger_decision=decision,
            buffered=should_buffer,
        )

    def run_batch(
        self,
        samples: Sequence[RoundSample],
        *,
        round_index: int | None = None,
        end_of_round: bool = False,
    ) -> list[WakePhaseResult]:
        if not samples:
            return []

        executed = [self._execute_sample(sample) for sample in samples]
        all_episodes = [item[0] for item in executed]
        admitted_ids = {
            ep.episode_id for ep in filter_episodes_by_error(all_episodes, self.filter_config)
        }
        for episode in all_episodes:
            if episode.episode_id in admitted_ids:
                self.episode_buffer.append(episode)

        effective_round = round_index if round_index is not None else samples[-1].round_index
        decision = self.trigger.evaluate(
            self.episode_buffer.list_pending(),
            effective_round,
            end_of_round=end_of_round,
        )
        return [
            WakePhaseResult(
                episode=episode,
                retrieved_literal_ids=lit_ids,
                retrieved_rule_ids=rule_ids,
                trigger_decision=decision,
                buffered=(episode.episode_id in admitted_ids),
            )
            for episode, lit_ids, rule_ids in executed
        ]


DefaultWakeEngine = WakeStage
