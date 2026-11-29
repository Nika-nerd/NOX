"""Offline SleepStage consolidator: clean/dedup, separate, chain-assemble, and revise."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import json
import re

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
_SHIFT_UPDATE_RE = re.compile(r"сдвиг\s+стал\s+(-?\d+)", re.IGNORECASE)
_MOD_SHIFT_RE = re.compile(r"(\+\s*-?\d+\s*\)\s*mod\b)", re.IGNORECASE)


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


def _extract_json_object(raw: str) -> dict[str, object] | None:
    cleaned = _strip_code_fences(raw)
    if not cleaned:
        return None
    candidates = [cleaned]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _call_sleep_predict(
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


def _merge_revised_literal_content(
    old_literal: LiteralNode,
    draft_content: str,
    draft_source: str,
) -> tuple[str, str]:
    """Preserve generating operator formulas & exceptions when a revision updates parameters."""
    old_text = old_literal.content
    new_text = draft_content.strip()
    merged_source = draft_source
    if old_literal.metadata.source and old_literal.metadata.source not in draft_source:
        merged_source = f"{old_literal.metadata.source}|{draft_source}"

    # Extract original base definition segment (strip trailing "=> ..." if present)
    old_base = old_text.split("=>", 1)[0].strip()
    shift_match = _SHIFT_UPDATE_RE.search(new_text)

    has_full_formula = (
        ("mod" in _norm(new_text) and "исключени" in _norm(new_text))
        or ("mod" not in _norm(old_base) and "исключени" not in _norm(old_base))
    )
    if has_full_formula:
        return new_text, merged_source

    updated_base = old_base
    if shift_match is not None and _MOD_SHIFT_RE.search(updated_base):
        new_shift = shift_match.group(1)
        updated_base = _MOD_SHIFT_RE.sub(f"+ {new_shift}) mod", updated_base, count=1)

    if updated_base and updated_base not in new_text:
        combined = f"{updated_base} | Обновление: {new_text}"
    else:
        combined = new_text
    return combined, merged_source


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
        sleep_max_tokens: int = 4096,
    ) -> None:
        self.model_client = model_client
        self.memory_store = memory_store
        self.min_signal_error = min_signal_error
        self.drop_zero_error = drop_zero_error
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.sanitize_literal_duplication = sanitize_literal_duplication
        self.sleep_max_tokens = sleep_max_tokens
        self._literal_seq = 0
        self._rule_seq = 0
        self.last_raw_sleep_response = ""
        self.last_truncated_thought = False
        self.last_used_fallback = False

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

    def _resolve_conflict_target_id(self, target_hint: str | None) -> str | None:
        if not target_hint:
            return None
        direct = self.memory_store.get_literal(target_hint)
        if direct is not None and direct.status in _ACTIVE_STATUSES:
            return direct.id
        for lit in self.memory_store.list_literals():
            if lit.status not in _ACTIVE_STATUSES:
                continue
            if lit.metadata.source == target_hint or lit.metadata.source == f"sample:{target_hint}":
                return lit.id
            if target_hint in lit.metadata.source or target_hint in lit.content:
                return lit.id
        return None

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
            self.last_raw_sleep_response = ""
            self.last_truncated_thought = False
            self.last_used_fallback = False
            return [], []

        active_literals = self.memory_store.list_literals(status=NodeStatus.VERIFIED)
        existing_context = [
            f"[ACTIVE LITERAL {lit.id} topic={lit.metadata.topic} source={lit.metadata.source}] {lit.content}"
            for lit in active_literals
        ]
        # Keep Sleep input compact: omit verbose model essays to prevent thought/JSON truncation
        episodes_payload = [
            {
                "ep_id": ep.episode_id,
                "sample": _extract_tag_value(ep.context_tags, "sample:") or ep.episode_id,
                "q": ep.input_text,
                "ref": ep.actual_reference,
                "err": round(ep.prediction_error, 2),
                "tags": [
                    t
                    for t in ep.context_tags
                    if t.startswith(("topic:", "sample:", "supersedes:", "kind:", "op:"))
                ],
            }
            for ep in episodes
        ]
        prompt = (
            "SLEEP_CONSOLIDATION_EXTRACT_JSON\n"
            "ИНСТРУКЦИЯ: Думай максимально кратко (до 200 слов в thought). "
            "После закрытия thought выведи ТОЛЬКО компактный валидный JSON-объект без Markdown и комментариев:\n"
            '{"literals": [{"key": "k1", "content": "...", "topic": "...", "source": "sample:<id>", '
            '"conflicts_with_id": null, "conflict_resolution": null, "revision_reason": null}], '
            '"rules": [{"key": "r1", "subject_x": "...", "condition_y": "...", '
            '"consequence_z": "...", "exceptions_w": ["..."], "literal_keys": ["k1"]}]}.\n'
            "ПРАВИЛА:\n"
            "1) Для каждого эпизода создай literal с ПОЛНОЙ порождающей формулой/цитатой/условием и ВСЕМИ исключениями (не своди к частному примеру), а также rule со ссылкой на его key.\n"
            "2) Если есть тег supersedes:<id> или конфликт с ACTIVE LITERAL, укажи conflicts_with_id=id этого ACTIVE LITERAL, conflict_resolution='SUPERSEDED', причину revision_reason, и в новом content сохрани ПОЛНУЮ формулу + исключения с обновлённым параметром.\n"
            "3) В exceptions_w передавай только короткие строки (не объекты).\n"
            f"round_index={round_index}\n"
            f"episodes={json.dumps(episodes_payload, ensure_ascii=False)}"
        )
        raw_response = _call_sleep_predict(
            self.model_client,
            prompt,
            context=existing_context,
            max_tokens=self.sleep_max_tokens,
            context_label=f"sleep:r{round_index}",
        )
        self.last_raw_sleep_response = raw_response
        last_parsed = getattr(self.model_client, "last_parsed_output", None)
        self.last_truncated_thought = bool(
            getattr(last_parsed, "truncated_thought", False)
        )

        parsed = self._parse_llm_extraction(raw_response)
        if parsed is not None:
            self.last_used_fallback = False
            lit_drafts, rule_drafts = parsed
            lit_drafts, rule_drafts = self._supplement_coverage_and_conflicts(
                lit_drafts,
                rule_drafts,
                episodes,
                round_index,
            )
            return lit_drafts, rule_drafts

        self.last_used_fallback = True
        if not self.allow_heuristic_fallback:
            raise ValueError(
                f"Sleep model output could not be parsed as structured JSON: {raw_response!r}"
            )
        return self._heuristic_extraction(episodes, round_index)

    def _supplement_coverage_and_conflicts(
        self,
        lit_drafts: list[ExtractedLiteralDraft],
        rule_drafts: list[ExtractedRuleDraft],
        episodes: Sequence[PredictionEpisode],
        round_index: int,
    ) -> tuple[list[ExtractedLiteralDraft], list[ExtractedRuleDraft]]:
        """Ensure every episode with formula/revision has complete literal coverage & conflict links."""
        updated_lits = list(lit_drafts)
        updated_rules = list(rule_drafts)
        ep_by_sample: dict[str, PredictionEpisode] = {}
        for ep in episodes:
            sid = _extract_tag_value(ep.context_tags, "sample:") or ep.episode_id
            ep_by_sample[sid] = ep

        # 1. Enrich LLM drafts that dropped operator formula/exceptions or conflict targets
        enriched_lits: list[ExtractedLiteralDraft] = []
        covered_samples: set[str] = set()
        for draft in updated_lits:
            matched_ep: PredictionEpisode | None = None
            for sid, ep in ep_by_sample.items():
                if (
                    sid in draft.source
                    or sid in draft.content
                    or _norm(ep.actual_reference) == _norm(draft.content)
                    or (ep.exact_fragments and _norm(ep.exact_fragments[0]) == _norm(draft.content))
                ):
                    matched_ep = ep
                    covered_samples.add(sid)
                    break

            new_content = draft.content
            new_source = draft.source
            conflicts_with = draft.conflicts_with_id
            resolution = draft.conflict_resolution
            reason = draft.revision_reason

            if matched_ep is not None:
                sid = _extract_tag_value(matched_ep.context_tags, "sample:") or matched_ep.episode_id
                if sid not in new_source:
                    new_source = f"sample:{sid}"
                if (
                    "kind:rule_exception" in matched_ep.context_tags
                    and ("mod" in _norm(matched_ep.input_text) or "исключени" in _norm(matched_ep.input_text))
                    and "исключени" not in _norm(new_content)
                ):
                    new_content = f"{sid}: {matched_ep.input_text} => {matched_ep.actual_reference}"

                sup_hint = _extract_tag_value(matched_ep.context_tags, "supersedes:")
                is_revision_ep = (
                    sup_hint is not None
                    or "revision" in matched_ep.context_tags
                    or "kind:conflict_revision" in matched_ep.context_tags
                )
                if is_revision_ep and matched_ep.actual_reference.strip():
                    norm_new = _norm(new_content)
                    norm_ref = _norm(matched_ep.actual_reference)
                    has_concrete_result = (
                        "актуальный результат" in norm_new
                        or f"=> {norm_ref}" in norm_new
                        or (len(norm_ref) >= 4 and norm_ref in norm_new)
                    )
                    if not has_concrete_result:
                        target_label = sup_hint or sid
                        new_content = (
                            f"{new_content.rstrip()} | "
                            f"Актуальный результат для {target_label}: {matched_ep.actual_reference}"
                        )

                if sup_hint is not None and conflicts_with is None:
                    resolved = self._resolve_conflict_target_id(sup_hint)
                    if resolved is not None:
                        conflicts_with = resolved
                        resolution = resolution or NodeStatus.SUPERSEDED
                        reason = reason or f"Superseded by round {round_index} episode {matched_ep.episode_id}"

            enriched_lits.append(
                ExtractedLiteralDraft(
                    key=draft.key,
                    content=new_content,
                    topic=draft.topic,
                    source=new_source,
                    conflicts_with_id=conflicts_with,
                    conflict_resolution=resolution,
                    revision_reason=reason,
                )
            )

        # 2. Add heuristic drafts only when LLM omitted some episodes (fewer literals than episodes)
        if len(enriched_lits) >= len(ep_by_sample):
            return enriched_lits, updated_rules

        existing_keys = {d.key for d in enriched_lits}
        existing_rule_lit_keys = {k for r in updated_rules for k in r.literal_keys}
        for idx, (sid, ep) in enumerate(ep_by_sample.items()):
            if sid in covered_samples:
                continue
            heur_lits, heur_rules = self._heuristic_extraction([ep], round_index)
            hl = heur_lits[0]
            hr = heur_rules[0]
            lkey = hl.key if hl.key not in existing_keys else f"{hl.key}_{idx}"
            existing_keys.add(lkey)
            enriched_lits.append(
                ExtractedLiteralDraft(
                    key=lkey,
                    content=hl.content,
                    topic=hl.topic,
                    source=hl.source,
                    conflicts_with_id=hl.conflicts_with_id,
                    conflict_resolution=hl.conflict_resolution,
                    revision_reason=hl.revision_reason,
                )
            )
            if lkey not in existing_rule_lit_keys:
                updated_rules.append(
                    ExtractedRuleDraft(
                        key=f"{hr.key}_{idx}",
                        subject_x=hr.subject_x,
                        condition_y=hr.condition_y,
                        consequence_z=hr.consequence_z,
                        exceptions_w=hr.exceptions_w,
                        literal_keys=(lkey,),
                    )
                )

        return enriched_lits, updated_rules

    def _parse_llm_extraction(
        self,
        raw_response: str,
    ) -> tuple[list[ExtractedLiteralDraft], list[ExtractedRuleDraft]] | None:
        data = _extract_json_object(raw_response)
        if data is None:
            return None
        if "literals" not in data and "rules" not in data:
            return None

        lit_drafts: list[ExtractedLiteralDraft] = []
        raw_literals = data.get("literals", [])
        if not isinstance(raw_literals, list):
            return None
        for idx, item in enumerate(raw_literals):
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("key") or f"lit_key_{idx}")
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            topic = str(item.get("topic") or "general")
            source = str(item.get("source") or "sleep_extraction")
            conflicts_with = item.get("conflicts_with_id")
            if conflicts_with is not None:
                conflicts_with = str(conflicts_with).strip() or None
            raw_res = item.get("conflict_resolution")
            resolution: NodeStatus | None = None
            if raw_res is not None and str(raw_res).strip():
                try:
                    resolution = NodeStatus(str(raw_res).strip().upper())
                except ValueError:
                    resolution = NodeStatus.SUPERSEDED
            reason = item.get("revision_reason")
            if reason is not None:
                reason = str(reason).strip() or None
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
        raw_rules = data.get("rules", [])
        if not isinstance(raw_rules, list):
            raw_rules = []
        for idx, item in enumerate(raw_rules):
            if not isinstance(item, Mapping):
                continue
            key = str(item.get("key") or f"rule_key_{idx}")
            subject_x = str(item.get("subject_x") or "").strip()
            condition_y = str(item.get("condition_y") or "").strip()
            consequence_z = str(item.get("consequence_z") or "").strip()

            parsed_exc: list[str] = []
            for exc in item.get("exceptions_w", ()) or ():
                if isinstance(exc, Mapping):
                    cond = str(exc.get("condition", "")).strip()
                    res = str(exc.get("result", "")).strip()
                    txt = f"{cond} -> {res}".strip(" ->")
                else:
                    txt = str(exc).strip()
                if txt:
                    parsed_exc.append(txt)

            raw_lkeys = item.get("literal_keys", ())
            if isinstance(raw_lkeys, str):
                raw_lkeys = [raw_lkeys]
            literal_keys = tuple(
                str(lk).strip()
                for lk in (raw_lkeys or ())
                if str(lk).strip()
            )
            if subject_x and consequence_z and literal_keys:
                rule_drafts.append(
                    ExtractedRuleDraft(
                        key=key,
                        subject_x=subject_x,
                        condition_y=condition_y,
                        consequence_z=consequence_z,
                        exceptions_w=tuple(parsed_exc),
                        literal_keys=literal_keys,
                    )
                )

        if not lit_drafts and not rule_drafts:
            return None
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
            sample_id = _extract_tag_value(ep.context_tags, "sample:")
            supersedes_hint = _extract_tag_value(ep.context_tags, "supersedes:")
            resolved_conflict = self._resolve_conflict_target_id(supersedes_hint)

            if "verbatim" in ep.context_tags or "kind:literal" in ep.context_tags:
                content = ep.exact_fragments[0] if ep.exact_fragments else ep.actual_reference
            elif sample_id:
                content = f"{sample_id}: {ep.input_text} => {ep.actual_reference}"
            else:
                content = ep.exact_fragments[0] if ep.exact_fragments else ep.actual_reference

            source = f"sample:{sample_id}" if sample_id else f"episode:{ep.episode_id}"
            lit_drafts.append(
                ExtractedLiteralDraft(
                    key=lit_key,
                    content=content,
                    topic=topic,
                    source=source,
                    conflicts_with_id=resolved_conflict,
                    conflict_resolution=(
                        NodeStatus.SUPERSEDED if resolved_conflict is not None else None
                    ),
                    revision_reason=(
                        f"Superseded by round {round_index} episode {ep.episode_id}"
                        if resolved_conflict is not None
                        else None
                    ),
                )
            )
            rule_drafts.append(
                ExtractedRuleDraft(
                    key=f"k_rule_{idx}",
                    subject_x=f"запрос по теме {topic}",
                    condition_y=f"актуальный контекст раунда {round_index}",
                    consequence_z=f"Применить верифицированное положение из источника {source}",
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
        revised_rule_fallbacks: list[tuple[str, RuleChainNode]] = []

        for draft in literal_drafts:
            target_id = self._resolve_conflict_target_id(draft.conflicts_with_id)
            existing_target = (
                self.memory_store.get_literal(target_id) if target_id is not None else None
            )

            if (
                target_id is not None
                and existing_target is not None
                and existing_target.status in _ACTIVE_STATUSES
            ):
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
                            transitions=(
                                tuple(transitions) if transitions else (NodeStatus.CONTESTED,)
                            ),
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

                merged_content, merged_source = _merge_revised_literal_content(
                    existing_target,
                    draft.content,
                    draft.source,
                )
                new_id = self._next_literal_id(round_index)
                rev_res = self.memory_store.revise_literal(
                    target_id,
                    new_literal_id=new_id,
                    new_content=merged_content,
                    reason=reason,
                    round_index=round_index,
                    source=merged_source,
                    topic=existing_target.metadata.topic or draft.topic,
                    old_status=final_status,
                )
                transitions.append(final_status)
                affected_rule_ids.extend(r.id for r in rev_res.affected_rules)
                for affected_r in rev_res.affected_rules:
                    revised_rule_fallbacks.append((new_id, affected_r))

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

        # Ensure revised literals always have an active RuleChainNode inheriting prior rule structure
        covered_revised_ids = {
            lid for rule in assembled_rules for lid in rule.literal_ids
        }
        for new_lit_id, old_rule in revised_rule_fallbacks:
            if new_lit_id in covered_revised_ids:
                continue
            new_lit_obj = literals_by_id[new_lit_id]
            cond = _sanitize_field_against_literal(old_rule.condition, new_lit_obj)
            cons = _sanitize_field_against_literal(old_rule.consequence, new_lit_obj)
            excs = tuple(
                dict.fromkeys(
                    _sanitize_field_against_literal(exc, new_lit_obj)
                    for exc in old_rule.exceptions
                )
            )
            inherited_rule = RuleChainNode(
                id=self._next_rule_id(round_index),
                condition=cond,
                consequence=cons,
                literal_ids=(new_lit_id,),
                exceptions=excs,
                version=1,
                status=NodeStatus.VERIFIED,
                revision_reason=None,
            )
            validate_rule_chain_references(inherited_rule, literals_by_id)
            assembled_rules.append(inherited_rule)
            covered_revised_ids.add(new_lit_id)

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
