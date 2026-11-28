"""Offline SleepStage consolidator: clean/dedup, separate, chain-assemble, and revise."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from loop.interfaces import (
    CleanedEpisodeBatch,
    ConflictResolutionRecord,
    ExtractedLiteralDraft,
    ExtractedRuleDraft,
    ModelInferenceClient,
    SleepConsolidator,
    SleepPhaseResult,
)
from memory.interfaces import BufferTrigger, EpisodeBuffer, PermanentMemoryStore, TriggerDecision
from memory.schemas import (
    LiteralMetadata,
    LiteralNode,
    NodeStatus,
    PredictionEpisode,
    RuleChainNode,
    validate_rule_chain_references,
)

_ACTIVE_STATUSES = frozenset({NodeStatus.VERIFIED, NodeStatus.CONTESTED})


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _extract_tag_value(tags: Sequence[str], prefix: str) -> str | None:
    for tag in tags:
        if tag.startswith(prefix):
            val = tag[len(prefix) :].strip()
            if val:
                return val
    return None


def _strip_code_fences(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _sanitize_field_against_literal(
    field_text: str,
    literal: LiteralNode,
    *,
    min_duplication_length: int = 8,
) -> str:
    norm_lit = _norm(literal.content)
    norm_field = _norm(field_text)
    if len(norm_lit) < min_duplication_length:
        if norm_field == norm_lit:
            return f"Условие по источнику {literal.id}"
        return field_text

    if norm_lit not in norm_field:
        return field_text

    tokens = literal.content.split()
    if not tokens:
        return field_text
    pattern = re.compile(r"\s+".join(re.escape(tok) for tok in tokens), re.IGNORECASE)
    sanitized = pattern.sub(f"[ref:{literal.id}]", field_text).strip()
    return sanitized if sanitized else f"[ref:{literal.id}]"


class SleepStage(SleepConsolidator):
    """Trigger-gated offline consolidation stage executing 4 sequential steps."""

    def __init__(
        self,
        model_client: ModelInferenceClient,
        memory_store: PermanentMemoryStore,
        *,
        min_signal_error: float = 0.0,
        drop_zero_error: bool = False,
        allow_heuristic_fallback: bool = True,
        sanitize_literal_duplication: bool = True,
    ) -> None:
        self.model_client = model_client
        self.memory_store = memory_store
        self.min_signal_error = min_signal_error
        self.drop_zero_error = drop_zero_error
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.sanitize_literal_duplication = sanitize_literal_duplication
        self._literal_seq = 0
        self._rule_seq = 0

    def _next_literal_id(self, round_index: int) -> str:
        while True:
            self._literal_seq += 1
            candidate = f"lit-r{round_index}-{self._literal_seq}"
            if (
                self.memory_store.get_literal(candidate) is None
                and self.memory_store.get_rule_chain(candidate) is None
            ):
                return candidate

    def _next_rule_id(self, round_index: int) -> str:
        while True:
            self._rule_seq += 1
            candidate = f"rule-r{round_index}-{self._rule_seq}"
            if (
                self.memory_store.get_rule_chain(candidate) is None
                and self.memory_store.get_literal(candidate) is None
            ):
                return candidate

    def run_if_triggered(
        self,
        episode_buffer: EpisodeBuffer,
        trigger: BufferTrigger,
        round_index: int,
        *,
        force: bool = False,
        end_of_round: bool = False,
    ) -> tuple[TriggerDecision, SleepPhaseResult | None]:
        """Run Sleep consolidation ONLY when BufferTrigger fires."""
        pending = episode_buffer.list_pending()
        decision = trigger.evaluate(
            pending,
            round_index,
            force=force,
            end_of_round=end_of_round,
        )
        if not decision.should_consolidate:
            return decision, None

        episodes = episode_buffer.drain()
        result = self.consolidate(episodes, round_index, trigger_decision=decision)
        return decision, result

    # Step 1: Clean and deduplicate noisy / repeated episodes
    def clean_and_deduplicate(
        self,
        episodes: Sequence[PredictionEpisode],
    ) -> CleanedEpisodeBatch:
        dropped_ids: list[str] = []
        merged_count = 0
        grouped: dict[tuple[str, str], PredictionEpisode] = {}

        for ep in episodes:
            if (self.drop_zero_error and ep.prediction_error == 0.0) or (
                ep.prediction_error < self.min_signal_error
            ):
                dropped_ids.append(ep.episode_id)
                continue

            key = (_norm(ep.input_text), _norm(ep.actual_reference))
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = ep
                continue

            merged_count += 1
            winner, loser = (
                (ep, existing)
                if ep.prediction_error > existing.prediction_error
                else (existing, ep)
            )
            dropped_ids.append(loser.episode_id)
            merged_tags = tuple(dict.fromkeys((*winner.context_tags, *loser.context_tags)))
            merged_frags = tuple(
                dict.fromkeys((*winner.exact_fragments, *loser.exact_fragments))
            )
            grouped[key] = PredictionEpisode(
                episode_id=winner.episode_id,
                input_text=winner.input_text,
                model_expectation=winner.model_expectation,
                actual_reference=winner.actual_reference,
                prediction_error=winner.prediction_error,
                context_tags=merged_tags,
                exact_fragments=merged_frags,
                round_index=max(winner.round_index, loser.round_index),
                created_at=winner.created_at,
            )

        return CleanedEpisodeBatch(
            episodes=tuple(grouped.values()),
            dropped_episode_ids=tuple(dropped_ids),
            merged_duplicate_count=merged_count,
        )

    # Step 2: Separate into literal facts (LITERAL) and generalizations (RULE / CHAIN)
    def separate_literals_and_rules(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
    ) -> tuple[list[ExtractedLiteralDraft], list[ExtractedRuleDraft]]:
        if not episodes:
            return [], []

        active_literals = self.memory_store.list_literals(status=NodeStatus.VERIFIED)
        existing_context = [
            f"[ACTIVE LITERAL {lit.id} topic={lit.metadata.topic}] {lit.content}"
            for lit in active_literals
        ]
        episodes_payload = [
            {
                "episode_id": ep.episode_id,
                "input_text": ep.input_text,
                "model_expectation": ep.model_expectation,
                "actual_reference": ep.actual_reference,
                "prediction_error": ep.prediction_error,
                "context_tags": list(ep.context_tags),
                "exact_fragments": list(ep.exact_fragments),
            }
            for ep in episodes
        ]
        prompt = (
            "SLEEP_CONSOLIDATION_EXTRACT_JSON\n"
            "Раздели эпизоды на JSON-объект с полями 'literals' (дословные факты) и "
            "'rules' (цепочки 'если X при условии Y -> Z, кроме W' со ссылками literal_keys).\n"
            f"round_index={round_index}\n"
            f"episodes={json.dumps(episodes_payload, ensure_ascii=False)}"
        )
        raw_response = self.model_client.predict(prompt, context=existing_context)
        parsed = self._parse_llm_extraction(raw_response)
        if parsed is not None:
            return parsed

        if not self.allow_heuristic_fallback:
            raise ValueError(
                f"Sleep model output could not be parsed as structured JSON: {raw_response!r}"
            )
        return self._heuristic_extraction(episodes, round_index)

    def _parse_llm_extraction(
        self,
        raw_response: str,
    ) -> tuple[list[ExtractedLiteralDraft], list[ExtractedRuleDraft]] | None:
        cleaned = _strip_code_fences(raw_response)
        if not cleaned:
            return None
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        if "literals" not in data and "rules" not in data:
            return None

        lit_drafts: list[ExtractedLiteralDraft] = []
        for idx, item in enumerate(data.get("literals", [])):
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("key") or f"lit_key_{idx}")
            content = str(item.get("content", ""))
            topic = str(item.get("topic") or "general")
            source = str(item.get("source") or "sleep_extraction")
            conflicts_with = item.get("conflicts_with_id")
            if conflicts_with is not None:
                conflicts_with = str(conflicts_with)
            raw_res = item.get("conflict_resolution")
            resolution = NodeStatus(str(raw_res)) if raw_res is not None else None
            reason = item.get("revision_reason")
            if reason is not None:
                reason = str(reason)
            lit_drafts.append(
                ExtractedLiteralDraft(
                    key=key,
                    content=content,
                    topic=topic,
                    source=source,
                    conflicts_with_id=conflicts_with,
                    conflict_resolution=resolution,
                    revision_reason=reason,
                )
            )

        rule_drafts: list[ExtractedRuleDraft] = []
        for idx, item in enumerate(data.get("rules", [])):
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("key") or f"rule_key_{idx}")
            subject_x = str(item.get("subject_x") or "").strip()
            condition_y = str(item.get("condition_y") or "").strip()
            consequence_z = str(item.get("consequence_z") or "").strip()
            exceptions_w = tuple(
                str(exc).strip()
                for exc in item.get("exceptions_w", ())
                if str(exc).strip()
            )
            literal_keys = tuple(
                str(lk).strip()
                for lk in item.get("literal_keys", ())
                if str(lk).strip()
            )
            if subject_x and consequence_z and literal_keys:
                rule_drafts.append(
                    ExtractedRuleDraft(
                        key=key,
                        subject_x=subject_x,
                        condition_y=condition_y,
                        consequence_z=consequence_z,
                        exceptions_w=exceptions_w,
                        literal_keys=literal_keys,
                    )
                )

        return lit_drafts, rule_drafts

    def _heuristic_extraction(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
    ) -> tuple[list[ExtractedLiteralDraft], list[ExtractedRuleDraft]]:
        lit_drafts: list[ExtractedLiteralDraft] = []
        rule_drafts: list[ExtractedRuleDraft] = []

        for idx, ep in enumerate(episodes):
            lit_key = f"k_lit_{idx}"
            topic = _extract_tag_value(ep.context_tags, "topic:") or "general"
            supersedes_id = _extract_tag_value(ep.context_tags, "supersedes:")
            content = ep.exact_fragments[0] if ep.exact_fragments else ep.actual_reference

            lit_drafts.append(
                ExtractedLiteralDraft(
                    key=lit_key,
                    content=content,
                    topic=topic,
                    source=f"episode:{ep.episode_id}",
                    conflicts_with_id=supersedes_id,
                    conflict_resolution=(
                        NodeStatus.SUPERSEDED if supersedes_id is not None else None
                    ),
                    revision_reason=(
                        f"Superseded by round {round_index} episode {ep.episode_id}"
                        if supersedes_id is not None
                        else None
                    ),
                )
            )
            rule_drafts.append(
                ExtractedRuleDraft(
                    key=f"k_rule_{idx}",
                    subject_x=f"запрос по теме {topic}",
                    condition_y=f"актуальный контекст раунда {round_index}",
                    consequence_z=f"Применить верифицированное положение из источника {ep.episode_id}",
                    exceptions_w=(),
                    literal_keys=(lit_key,),
                )
            )

        return lit_drafts, rule_drafts

    # Step 3: Logical chain assembly "Если X при условии Y -> Z, кроме W" bound to literal_ids
    def assemble_rule_chains(
        self,
        rule_drafts: Sequence[ExtractedRuleDraft],
        literal_key_to_id: Mapping[str, str],
        literals_by_id: Mapping[str, LiteralNode],
        round_index: int,
    ) -> list[RuleChainNode]:
        assembled: list[RuleChainNode] = []
        for draft in rule_drafts:
            resolved_ids = tuple(
                dict.fromkeys(
                    literal_key_to_id[k]
                    for k in draft.literal_keys
                    if k in literal_key_to_id
                )
            )
            active_ids = tuple(
                lid
                for lid in resolved_ids
                if lid in literals_by_id and literals_by_id[lid].status in _ACTIVE_STATUSES
            )
            if not active_ids:
                continue

            condition = (
                f"Если {draft.subject_x} при условии {draft.condition_y}"
                if draft.condition_y.strip()
                else f"Если {draft.subject_x}"
            )
            consequence = draft.consequence_z
            exceptions = tuple(dict.fromkeys(draft.exceptions_w))

            if self.sanitize_literal_duplication:
                for lid in active_ids:
                    lit = literals_by_id[lid]
                    condition = _sanitize_field_against_literal(condition, lit)
                    consequence = _sanitize_field_against_literal(consequence, lit)
                    exceptions = tuple(
                        dict.fromkeys(
                            _sanitize_field_against_literal(exc, lit) for exc in exceptions
                        )
                    )

            rule_node = RuleChainNode(
                id=self._next_rule_id(round_index),
                condition=condition,
                consequence=consequence,
                literal_ids=active_ids,
                exceptions=exceptions,
                version=1,
                status=NodeStatus.VERIFIED,
                revision_reason=None,
            )
            validate_rule_chain_references(rule_node, literals_by_id)
            assembled.append(rule_node)

        return assembled

    # Step 4: Conflict resolution & commit to PermanentMemoryStore
    def resolve_conflicts_and_commit(
        self,
        literal_drafts: Sequence[ExtractedLiteralDraft],
        rule_drafts: Sequence[ExtractedRuleDraft],
        round_index: int,
    ) -> tuple[
        list[str],
        list[str],
        list[str],
        list[str],
        list[ConflictResolutionRecord],
    ]:
        literal_key_to_id: dict[str, str] = {}
        created_literal_ids: list[str] = []
        updated_literal_ids: list[str] = []
        created_rule_ids: list[str] = []
        updated_rule_ids: list[str] = []
        conflict_resolutions: list[ConflictResolutionRecord] = []

        for draft in literal_drafts:
            target_id = draft.conflicts_with_id
            existing_target = (
                self.memory_store.get_literal(target_id) if target_id is not None else None
            )

            if target_id is not None and existing_target is not None and existing_target.status in _ACTIVE_STATUSES:
                reason = draft.revision_reason or f"Conflicting evidence in round {round_index}"
                final_status = draft.conflict_resolution or NodeStatus.SUPERSEDED
                transitions: list[NodeStatus] = []
                affected_rule_ids: list[str] = []

                if existing_target.status == NodeStatus.VERIFIED:
                    contested_res = self.memory_store.contest_literal(
                        target_id,
                        reason=reason,
                        cascade_to_rules=True,
                    )
                    transitions.append(NodeStatus.CONTESTED)
                    affected_rule_ids.extend(r.id for r in contested_res.affected_rules)

                if final_status == NodeStatus.CONTESTED:
                    updated_literal_ids.append(target_id)
                    updated_rule_ids.extend(affected_rule_ids)
                    conflict_resolutions.append(
                        ConflictResolutionRecord(
                            target_literal_id=target_id,
                            transitions=tuple(transitions) if transitions else (NodeStatus.CONTESTED,),
                            reason=reason,
                            replacement_literal_id=None,
                            affected_rule_ids=tuple(dict.fromkeys(affected_rule_ids)),
                        )
                    )
                    continue

                is_pure_invalidation = (
                    final_status == NodeStatus.INVALIDATED
                    and draft.content.strip() in ("", "__INVALIDATED__")
                )
                if is_pure_invalidation:
                    inv_res = self.memory_store.invalidate_literal(target_id, reason=reason)
                    transitions.append(NodeStatus.INVALIDATED)
                    affected_rule_ids.extend(r.id for r in inv_res.affected_rules)
                    updated_literal_ids.append(target_id)
                    updated_rule_ids.extend(affected_rule_ids)
                    conflict_resolutions.append(
                        ConflictResolutionRecord(
                            target_literal_id=target_id,
                            transitions=tuple(transitions),
                            reason=reason,
                            replacement_literal_id=None,
                            affected_rule_ids=tuple(dict.fromkeys(affected_rule_ids)),
                        )
                    )
                    continue

                new_id = self._next_literal_id(round_index)
                rev_res = self.memory_store.revise_literal(
                    target_id,
                    new_literal_id=new_id,
                    new_content=draft.content,
                    reason=reason,
                    round_index=round_index,
                    source=draft.source,
                    topic=draft.topic,
                    old_status=final_status,
                )
                transitions.append(final_status)
                affected_rule_ids.extend(r.id for r in rev_res.affected_rules)
                literal_key_to_id[draft.key] = new_id
                created_literal_ids.append(new_id)
                updated_literal_ids.append(target_id)
                updated_rule_ids.extend(affected_rule_ids)
                conflict_resolutions.append(
                    ConflictResolutionRecord(
                        target_literal_id=target_id,
                        transitions=tuple(transitions),
                        reason=reason,
                        replacement_literal_id=new_id,
                        affected_rule_ids=tuple(dict.fromkeys(affected_rule_ids)),
                    )
                )
                continue

            # Non-conflicting literal: reuse identical active VERIFIED literal if present
            reused_id = None
            for active_lit in self.memory_store.find_active_literals(topic=draft.topic):
                if active_lit.content == draft.content:
                    reused_id = active_lit.id
                    break
            if reused_id is not None:
                literal_key_to_id[draft.key] = reused_id
                continue

            new_id = self._next_literal_id(round_index)
            lit_node = LiteralNode(
                id=new_id,
                content=draft.content,
                metadata=LiteralMetadata(
                    topic=draft.topic,
                    source=draft.source,
                    version=1,
                    round_index=round_index,
                ),
                status=NodeStatus.VERIFIED,
                revision_reason=None,
            )
            self.memory_store.upsert_literal(lit_node)
            literal_key_to_id[draft.key] = new_id
            created_literal_ids.append(new_id)

        literals_by_id = {lit.id: lit for lit in self.memory_store.list_literals()}
        assembled_rules = self.assemble_rule_chains(
            rule_drafts,
            literal_key_to_id,
            literals_by_id,
            round_index,
        )

        existing_active_rules = self.memory_store.list_rule_chains(status=NodeStatus.VERIFIED)
        for rule in assembled_rules:
            duplicate = any(
                existing.condition == rule.condition
                and existing.consequence == rule.consequence
                and existing.exceptions == rule.exceptions
                and existing.literal_ids == rule.literal_ids
                for existing in existing_active_rules
            )
            if duplicate:
                continue
            self.memory_store.upsert_rule_chain(rule)
            created_rule_ids.append(rule.id)

        self.memory_store.validate_integrity()
        return (
            created_literal_ids,
            updated_literal_ids,
            created_rule_ids,
            list(dict.fromkeys(updated_rule_ids)),
            conflict_resolutions,
        )

    def consolidate(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
        *,
        trigger_decision: TriggerDecision | None = None,
    ) -> SleepPhaseResult:
        cleaned = self.clean_and_deduplicate(episodes)
        literal_drafts, rule_drafts = self.separate_literals_and_rules(
            cleaned.episodes,
            round_index,
        )
        (
            created_lits,
            updated_lits,
            created_rules,
            updated_rules,
            resolutions,
        ) = self.resolve_conflicts_and_commit(
            literal_drafts,
            rule_drafts,
            round_index,
        )
        return SleepPhaseResult(
            round_index=round_index,
            consolidated_episode_ids=tuple(ep.episode_id for ep in cleaned.episodes),
            created_literal_ids=tuple(created_lits),
            updated_literal_ids=tuple(updated_lits),
            created_rule_ids=tuple(created_rules),
            updated_rule_ids=tuple(updated_rules),
            dropped_episode_ids=cleaned.dropped_episode_ids,
            conflict_resolutions=tuple(resolutions),
            trigger_decision=trigger_decision,
        )


DefaultSleepConsolidator = SleepStage
