"""Strict, DB-agnostic data schemas and referential-integrity validators for NOX."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import math
from typing import Any


class SchemaValidationError(ValueError):
    """Raised when a schema payload violates type, domain, or invariant rules."""


class ReferentialIntegrityError(ValueError):
    """Raised when references or uniqueness invariants across memory nodes fail."""


class LiteralDuplicationError(ReferentialIntegrityError):
    """Raised when a RuleChainNode duplicates LiteralNode content instead of referencing its id."""


class NodeStatus(str, Enum):
    """Lifecycle status of permanent memory nodes."""

    VERIFIED = "VERIFIED"
    CONTESTED = "CONTESTED"
    SUPERSEDED = "SUPERSEDED"
    INVALIDATED = "INVALIDATED"


_ACTIVE_STATUSES = frozenset({NodeStatus.VERIFIED, NodeStatus.CONTESTED})
_INACTIVE_STATUSES = frozenset({NodeStatus.SUPERSEDED, NodeStatus.INVALIDATED})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"{field_name} must be a str, got {type(value).__name__}")
    if value.strip() == "":
        raise SchemaValidationError(f"{field_name} must be a non-empty string")
    return value


def _require_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"{field_name} must be a str, got {type(value).__name__}")
    return value


def _require_int(value: Any, field_name: str, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise SchemaValidationError(f"{field_name} must be >= {min_value}, got {value}")
    return value


def _require_float_in_range(
    value: Any,
    field_name: str,
    *,
    min_value: float,
    max_value: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaValidationError(
            f"{field_name} must be an int or float, got {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise SchemaValidationError(f"{field_name} must be finite, got {value!r}")
    if result < min_value or result > max_value:
        raise SchemaValidationError(
            f"{field_name} must be in [{min_value}, {max_value}], got {result}"
        )
    return result


def _require_str_tuple(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = True,
    unique: bool = False,
) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise SchemaValidationError(f"{field_name} must be a tuple[str, ...], got {type(value).__name__}")
    for idx, item in enumerate(value):
        _require_non_empty_str(item, f"{field_name}[{idx}]")
    if not allow_empty and len(value) == 0:
        raise SchemaValidationError(f"{field_name} must not be empty")
    if unique and len(set(value)) != len(value):
        raise SchemaValidationError(f"{field_name} must contain unique items")
    return value


def _coerce_sequence_to_str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise SchemaValidationError(
            f"{field_name} must be a list or tuple of strings, got {type(value).__name__}"
        )
    return tuple(value)


def _require_status(value: Any, field_name: str = "status") -> NodeStatus:
    if not isinstance(value, NodeStatus):
        raise SchemaValidationError(
            f"{field_name} must be a NodeStatus, got {type(value).__name__}"
        )
    return value


def _parse_status(value: Any, field_name: str = "status") -> NodeStatus:
    if isinstance(value, NodeStatus):
        return value
    if isinstance(value, str):
        try:
            return NodeStatus(value)
        except ValueError as exc:
            raise SchemaValidationError(f"Invalid {field_name}: {value!r}") from exc
    raise SchemaValidationError(f"{field_name} must be a NodeStatus or str, got {type(value).__name__}")


def _validate_revision_reason(
    status: NodeStatus,
    version: int,
    revision_reason: Any,
) -> None:
    if revision_reason is not None:
        _require_non_empty_str(revision_reason, "revision_reason")
    if (status != NodeStatus.VERIFIED or version > 1) and revision_reason is None:
        raise SchemaValidationError(
            "revision_reason is required when status != VERIFIED or version > 1"
        )


def _validate_iso_timestamp(value: Any, field_name: str) -> str:
    text = _require_non_empty_str(value, field_name)
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise SchemaValidationError(f"{field_name} must be a valid ISO-8601 timestamp: {text!r}") from exc
    return text


def _validate_exact_keys(
    data: Any,
    required: frozenset[str],
    optional: frozenset[str],
    cls_name: str,
) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise SchemaValidationError(f"{cls_name} payload must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    allowed = required | optional
    missing = sorted(required - keys)
    if missing:
        raise SchemaValidationError(f"{cls_name} missing required field(s): {', '.join(missing)}")
    unknown = sorted(keys - allowed)
    if unknown:
        raise SchemaValidationError(f"{cls_name} has unexpected field(s): {', '.join(unknown)}")
    return data


def _decode_json_str_list(raw: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(raw, str):
        raise SchemaValidationError(
            f"SQLite column {field_name} must be a JSON-encoded str, got {type(raw).__name__}"
        )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON in SQLite column {field_name}: {exc}") from exc
    if not isinstance(parsed, list):
        raise SchemaValidationError(f"SQLite column {field_name} must decode to a JSON array")
    return tuple(parsed)


def _parse_json_mapping(raw: str, cls_name: str) -> Mapping[str, Any]:
    if not isinstance(raw, str):
        raise SchemaValidationError(f"{cls_name}.from_json expects a str, got {type(raw).__name__}")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(f"Invalid JSON for {cls_name}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise SchemaValidationError(f"{cls_name} JSON must decode to an object")
    return parsed


def _normalize_text(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True, slots=True)
class PredictionEpisode:
    """Single Wake-phase prediction experience stored in the intermediate buffer."""

    episode_id: str
    input_text: str
    model_expectation: str
    actual_reference: str
    prediction_error: float
    context_tags: tuple[str, ...] = ()
    exact_fragments: tuple[str, ...] = ()
    round_index: int = 0
    created_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.episode_id, "episode_id")
        _require_non_empty_str(self.input_text, "input_text")
        _require_str(self.model_expectation, "model_expectation")
        _require_non_empty_str(self.actual_reference, "actual_reference")
        err = _require_float_in_range(
            self.prediction_error, "prediction_error", min_value=0.0, max_value=1.0
        )
        object.__setattr__(self, "prediction_error", err)
        _require_str_tuple(self.context_tags, "context_tags", allow_empty=True, unique=True)
        _require_str_tuple(self.exact_fragments, "exact_fragments", allow_empty=True, unique=False)
        _require_int(self.round_index, "round_index", min_value=0)
        _validate_iso_timestamp(self.created_at, "created_at")

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "input_text": self.input_text,
            "model_expectation": self.model_expectation,
            "actual_reference": self.actual_reference,
            "prediction_error": self.prediction_error,
            "context_tags": list(self.context_tags),
            "exact_fragments": list(self.exact_fragments),
            "round_index": self.round_index,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PredictionEpisode:
        required = frozenset(
            {
                "episode_id",
                "input_text",
                "model_expectation",
                "actual_reference",
                "prediction_error",
            }
        )
        optional = frozenset({"context_tags", "exact_fragments", "round_index", "created_at"})
        mapping = _validate_exact_keys(data, required, optional, cls.__name__)
        return cls(
            episode_id=mapping["episode_id"],
            input_text=mapping["input_text"],
            model_expectation=mapping["model_expectation"],
            actual_reference=mapping["actual_reference"],
            prediction_error=mapping["prediction_error"],
            context_tags=_coerce_sequence_to_str_tuple(
                mapping.get("context_tags", ()), "context_tags"
            ),
            exact_fragments=_coerce_sequence_to_str_tuple(
                mapping.get("exact_fragments", ()), "exact_fragments"
            ),
            round_index=mapping.get("round_index", 0),
            created_at=mapping["created_at"] if "created_at" in mapping else _utc_now_iso(),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> PredictionEpisode:
        return cls.from_dict(_parse_json_mapping(raw, cls.__name__))

    def to_sqlite_row(self) -> dict[str, str | int | float | None]:
        return {
            "episode_id": self.episode_id,
            "input_text": self.input_text,
            "model_expectation": self.model_expectation,
            "actual_reference": self.actual_reference,
            "prediction_error": self.prediction_error,
            "context_tags": json.dumps(list(self.context_tags), ensure_ascii=False),
            "exact_fragments": json.dumps(list(self.exact_fragments), ensure_ascii=False),
            "round_index": self.round_index,
            "created_at": self.created_at,
        }

    @classmethod
    def from_sqlite_row(cls, row: Mapping[str, Any]) -> PredictionEpisode:
        required = frozenset(
            {
                "episode_id",
                "input_text",
                "model_expectation",
                "actual_reference",
                "prediction_error",
                "context_tags",
                "exact_fragments",
                "round_index",
                "created_at",
            }
        )
        mapping = _validate_exact_keys(row, required, frozenset(), cls.__name__)
        return cls(
            episode_id=mapping["episode_id"],
            input_text=mapping["input_text"],
            model_expectation=mapping["model_expectation"],
            actual_reference=mapping["actual_reference"],
            prediction_error=mapping["prediction_error"],
            context_tags=_decode_json_str_list(mapping["context_tags"], "context_tags"),
            exact_fragments=_decode_json_str_list(mapping["exact_fragments"], "exact_fragments"),
            round_index=mapping["round_index"],
            created_at=mapping["created_at"],
        )


@dataclass(frozen=True, slots=True)
class LiteralMetadata:
    """Provenance and versioning metadata for a LiteralNode."""

    topic: str
    source: str
    version: int = 1
    round_index: int = 0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.topic, "metadata.topic")
        _require_non_empty_str(self.source, "metadata.source")
        _require_int(self.version, "metadata.version", min_value=1)
        _require_int(self.round_index, "metadata.round_index", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "topic": self.topic,
            "source": self.source,
            "version": self.version,
            "round_index": self.round_index,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LiteralMetadata:
        required = frozenset({"topic", "source"})
        optional = frozenset({"version", "round_index"})
        mapping = _validate_exact_keys(data, required, optional, cls.__name__)
        return cls(
            topic=mapping["topic"],
            source=mapping["source"],
            version=mapping.get("version", 1),
            round_index=mapping.get("round_index", 0),
        )


@dataclass(frozen=True, slots=True)
class LiteralNode:
    """Verbatim quote, fact, or formula stored once and referenced by RuleChainNodes."""

    id: str
    content: str
    metadata: LiteralMetadata
    status: NodeStatus = NodeStatus.VERIFIED
    revision_reason: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.content, "content")
        if not isinstance(self.metadata, LiteralMetadata):
            raise SchemaValidationError(
                f"metadata must be a LiteralMetadata, got {type(self.metadata).__name__}"
            )
        _require_status(self.status, "status")
        _validate_revision_reason(self.status, self.metadata.version, self.revision_reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata.to_dict(),
            "status": self.status.value,
            "revision_reason": self.revision_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LiteralNode:
        required = frozenset({"id", "content", "metadata"})
        optional = frozenset({"status", "revision_reason"})
        mapping = _validate_exact_keys(data, required, optional, cls.__name__)
        raw_meta = mapping["metadata"]
        metadata = (
            raw_meta
            if isinstance(raw_meta, LiteralMetadata)
            else LiteralMetadata.from_dict(raw_meta)
        )
        status = _parse_status(mapping["status"], "status") if "status" in mapping else NodeStatus.VERIFIED
        return cls(
            id=mapping["id"],
            content=mapping["content"],
            metadata=metadata,
            status=status,
            revision_reason=mapping.get("revision_reason", None),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> LiteralNode:
        return cls.from_dict(_parse_json_mapping(raw, cls.__name__))

    def to_sqlite_row(self) -> dict[str, str | int | float | None]:
        return {
            "id": self.id,
            "content": self.content,
            "topic": self.metadata.topic,
            "source": self.metadata.source,
            "version": self.metadata.version,
            "round_index": self.metadata.round_index,
            "status": self.status.value,
            "revision_reason": self.revision_reason,
        }

    @classmethod
    def from_sqlite_row(cls, row: Mapping[str, Any]) -> LiteralNode:
        required = frozenset(
            {
                "id",
                "content",
                "topic",
                "source",
                "version",
                "round_index",
                "status",
                "revision_reason",
            }
        )
        mapping = _validate_exact_keys(row, required, frozenset(), cls.__name__)
        metadata = LiteralMetadata(
            topic=mapping["topic"],
            source=mapping["source"],
            version=mapping["version"],
            round_index=mapping["round_index"],
        )
        return cls(
            id=mapping["id"],
            content=mapping["content"],
            metadata=metadata,
            status=_parse_status(mapping["status"], "status"),
            revision_reason=mapping["revision_reason"],
        )


@dataclass(frozen=True, slots=True)
class RuleChainNode:
    """Structured reasoning rule linking condition, consequence, exceptions, and literal_ids."""

    id: str
    condition: str
    consequence: str
    literal_ids: tuple[str, ...]
    exceptions: tuple[str, ...] = ()
    version: int = 1
    status: NodeStatus = NodeStatus.VERIFIED
    revision_reason: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.id, "id")
        _require_non_empty_str(self.condition, "condition")
        _require_non_empty_str(self.consequence, "consequence")
        _require_str_tuple(self.literal_ids, "literal_ids", allow_empty=False, unique=True)
        _require_str_tuple(self.exceptions, "exceptions", allow_empty=True, unique=True)
        _require_int(self.version, "version", min_value=1)
        _require_status(self.status, "status")
        _validate_revision_reason(self.status, self.version, self.revision_reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "condition": self.condition,
            "consequence": self.consequence,
            "literal_ids": list(self.literal_ids),
            "exceptions": list(self.exceptions),
            "version": self.version,
            "status": self.status.value,
            "revision_reason": self.revision_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuleChainNode:
        required = frozenset({"id", "condition", "consequence", "literal_ids"})
        optional = frozenset({"exceptions", "version", "status", "revision_reason"})
        mapping = _validate_exact_keys(data, required, optional, cls.__name__)
        status = _parse_status(mapping["status"], "status") if "status" in mapping else NodeStatus.VERIFIED
        return cls(
            id=mapping["id"],
            condition=mapping["condition"],
            consequence=mapping["consequence"],
            literal_ids=_coerce_sequence_to_str_tuple(mapping["literal_ids"], "literal_ids"),
            exceptions=_coerce_sequence_to_str_tuple(mapping.get("exceptions", ()), "exceptions"),
            version=mapping.get("version", 1),
            status=status,
            revision_reason=mapping.get("revision_reason", None),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> RuleChainNode:
        return cls.from_dict(_parse_json_mapping(raw, cls.__name__))

    def to_sqlite_row(self) -> dict[str, str | int | float | None]:
        return {
            "id": self.id,
            "condition": self.condition,
            "consequence": self.consequence,
            "literal_ids": json.dumps(list(self.literal_ids), ensure_ascii=False),
            "exceptions": json.dumps(list(self.exceptions), ensure_ascii=False),
            "version": self.version,
            "status": self.status.value,
            "revision_reason": self.revision_reason,
        }

    @classmethod
    def from_sqlite_row(cls, row: Mapping[str, Any]) -> RuleChainNode:
        required = frozenset(
            {
                "id",
                "condition",
                "consequence",
                "literal_ids",
                "exceptions",
                "version",
                "status",
                "revision_reason",
            }
        )
        mapping = _validate_exact_keys(row, required, frozenset(), cls.__name__)
        return cls(
            id=mapping["id"],
            condition=mapping["condition"],
            consequence=mapping["consequence"],
            literal_ids=_decode_json_str_list(mapping["literal_ids"], "literal_ids"),
            exceptions=_decode_json_str_list(mapping["exceptions"], "exceptions"),
            version=mapping["version"],
            status=_parse_status(mapping["status"], "status"),
            revision_reason=mapping["revision_reason"],
        )


def validate_rule_chain_references(
    rule: RuleChainNode,
    literals_by_id: Mapping[str, LiteralNode],
    *,
    check_duplication: bool = True,
    min_duplication_length: int = 8,
    allow_historical_for_inactive: bool = True,
) -> None:
    """Validate literal references, status consistency, and no literal-text duplication."""
    if not isinstance(rule, RuleChainNode):
        raise SchemaValidationError(f"rule must be a RuleChainNode, got {type(rule).__name__}")

    missing_ids = [lit_id for lit_id in rule.literal_ids if lit_id not in literals_by_id]
    if missing_ids:
        raise ReferentialIntegrityError(
            f"RuleChainNode {rule.id!r} references missing literal_ids: {missing_ids}"
        )

    rule_is_active = rule.status in _ACTIVE_STATUSES
    for lit_id in rule.literal_ids:
        literal = literals_by_id[lit_id]
        if literal.status in _INACTIVE_STATUSES:
            if rule_is_active or not allow_historical_for_inactive:
                raise ReferentialIntegrityError(
                    f"RuleChainNode {rule.id!r} ({rule.status.value}) cannot reference "
                    f"inactive LiteralNode {literal.id!r} ({literal.status.value})"
                )

    if not check_duplication:
        return

    fields_to_check: list[tuple[str, str]] = [
        ("condition", rule.condition),
        ("consequence", rule.consequence),
    ]
    for exc_text in rule.exceptions:
        fields_to_check.append(("exception", exc_text))

    for lit_id in rule.literal_ids:
        literal = literals_by_id[lit_id]
        norm_lit = _normalize_text(literal.content)
        for field_name, field_value in fields_to_check:
            norm_field = _normalize_text(field_value)
            duplicated = (
                (len(norm_lit) >= min_duplication_length and norm_lit in norm_field)
                or (len(norm_lit) < min_duplication_length and norm_lit == norm_field)
            )
            if duplicated:
                raise LiteralDuplicationError(
                    f"RuleChainNode {rule.id!r} duplicates content of LiteralNode "
                    f"{literal.id!r} in field {field_name!r}"
                )


def validate_memory_graph(
    literals: Sequence[LiteralNode],
    rule_chains: Sequence[RuleChainNode],
    *,
    check_duplication: bool = True,
    min_duplication_length: int = 8,
    allow_historical_for_inactive: bool = True,
) -> None:
    """Validate ID uniqueness across nodes and referential integrity of all rule chains."""
    literals_by_id: dict[str, LiteralNode] = {}
    for literal in literals:
        if not isinstance(literal, LiteralNode):
            raise SchemaValidationError(
                f"literals elements must be LiteralNode, got {type(literal).__name__}"
            )
        if literal.id in literals_by_id:
            raise ReferentialIntegrityError(f"Duplicate LiteralNode id: {literal.id!r}")
        literals_by_id[literal.id] = literal

    seen_rule_ids: set[str] = set()
    for rule in rule_chains:
        if not isinstance(rule, RuleChainNode):
            raise SchemaValidationError(
                f"rule_chains elements must be RuleChainNode, got {type(rule).__name__}"
            )
        if rule.id in seen_rule_ids:
            raise ReferentialIntegrityError(f"Duplicate RuleChainNode id: {rule.id!r}")
        if rule.id in literals_by_id:
            raise ReferentialIntegrityError(
                f"ID collision between LiteralNode and RuleChainNode: {rule.id!r}"
            )
        seen_rule_ids.add(rule.id)

    for rule in rule_chains:
        validate_rule_chain_references(
            rule,
            literals_by_id,
            check_duplication=check_duplication,
            min_duplication_length=min_duplication_length,
            allow_historical_for_inactive=allow_historical_for_inactive,
        )


@dataclass(frozen=True, slots=True)
class MemorySnapshot:
    """DB-agnostic snapshot of episodes, literal nodes, and rule chains."""

    episodes: tuple[PredictionEpisode, ...] = ()
    literals: tuple[LiteralNode, ...] = ()
    rule_chains: tuple[RuleChainNode, ...] = ()
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        _require_non_empty_str(self.schema_version, "schema_version")
        if not isinstance(self.episodes, tuple):
            raise SchemaValidationError(
                f"episodes must be a tuple, got {type(self.episodes).__name__}"
            )
        if not isinstance(self.literals, tuple):
            raise SchemaValidationError(
                f"literals must be a tuple, got {type(self.literals).__name__}"
            )
        if not isinstance(self.rule_chains, tuple):
            raise SchemaValidationError(
                f"rule_chains must be a tuple, got {type(self.rule_chains).__name__}"
            )

        seen_episode_ids: set[str] = set()
        for episode in self.episodes:
            if not isinstance(episode, PredictionEpisode):
                raise SchemaValidationError(
                    f"episodes elements must be PredictionEpisode, got {type(episode).__name__}"
                )
            if episode.episode_id in seen_episode_ids:
                raise ReferentialIntegrityError(
                    f"Duplicate PredictionEpisode episode_id: {episode.episode_id!r}"
                )
            seen_episode_ids.add(episode.episode_id)

        validate_memory_graph(self.literals, self.rule_chains)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episodes": [ep.to_dict() for ep in self.episodes],
            "literals": [lit.to_dict() for lit in self.literals],
            "rule_chains": [rc.to_dict() for rc in self.rule_chains],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemorySnapshot:
        optional = frozenset({"episodes", "literals", "rule_chains", "schema_version"})
        mapping = _validate_exact_keys(data, frozenset(), optional, cls.__name__)

        raw_episodes = mapping.get("episodes", ())
        raw_literals = mapping.get("literals", ())
        raw_rules = mapping.get("rule_chains", ())
        if not isinstance(raw_episodes, (list, tuple)):
            raise SchemaValidationError("episodes must be a list or tuple")
        if not isinstance(raw_literals, (list, tuple)):
            raise SchemaValidationError("literals must be a list or tuple")
        if not isinstance(raw_rules, (list, tuple)):
            raise SchemaValidationError("rule_chains must be a list or tuple")

        episodes = tuple(
            item if isinstance(item, PredictionEpisode) else PredictionEpisode.from_dict(item)
            for item in raw_episodes
        )
        literals = tuple(
            item if isinstance(item, LiteralNode) else LiteralNode.from_dict(item)
            for item in raw_literals
        )
        rule_chains = tuple(
            item if isinstance(item, RuleChainNode) else RuleChainNode.from_dict(item)
            for item in raw_rules
        )
        return cls(
            episodes=episodes,
            literals=literals,
            rule_chains=rule_chains,
            schema_version=mapping.get("schema_version", "1.0"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> MemorySnapshot:
        return cls.from_dict(_parse_json_mapping(raw, cls.__name__))
