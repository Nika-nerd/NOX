"""Interface contracts for the episode buffer, permanent memory store, and buffer trigger."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from memory.schemas import (
    LiteralNode,
    MemorySnapshot,
    NodeStatus,
    PredictionEpisode,
    RuleChainNode,
)


class TriggerMode(str, Enum):
    """Supported experimental trigger modes for Sleep consolidation."""

    MAX_EPISODES = "max_episodes"
    ERROR_THRESHOLD = "error_threshold"
    ROUND_BOUNDARY = "round_boundary"


class ErrorAggregation(str, Enum):
    """Aggregation strategy for prediction error in BufferTrigger."""

    SUM = "sum"
    PEAK = "peak"


@dataclass(frozen=True, slots=True)
class TriggerDecision:
    """Result returned by BufferTrigger indicating whether Sleep consolidation should run."""

    should_consolidate: bool
    reason: str
    metrics: tuple[tuple[str, float], ...] = ()
    triggered_mode: TriggerMode | None = None


@dataclass(frozen=True, slots=True)
class LiteralRevisionResult:
    """Outcome of contesting, revising, or invalidating a LiteralNode."""

    retired_literal: LiteralNode
    new_literal: LiteralNode | None
    affected_rules: tuple[RuleChainNode, ...] = ()


@dataclass(frozen=True, slots=True)
class RevisionDependencyGraph:
    """Dependency neighborhood of a LiteralNode used during conflict resolution and revision."""

    root_literal_id: str
    root_literal: LiteralNode
    dependent_rules: tuple[RuleChainNode, ...] = ()
    co_referenced_literals: tuple[LiteralNode, ...] = ()
    superseded_by_id: str | None = None
    supersedes_id: str | None = None


class EpisodeBuffer(Protocol):
    """Intermediate Wake-phase buffer holding PredictionEpisode items prior to Sleep."""

    def append(self, episode: PredictionEpisode) -> None:
        """Append a validated PredictionEpisode to the buffer."""
        ...

    def list_pending(self) -> tuple[PredictionEpisode, ...]:
        """Return currently buffered episodes without removing them."""
        ...

    def count(self) -> int:
        """Return the number of pending episodes in the buffer."""
        ...

    def drain(self) -> tuple[PredictionEpisode, ...]:
        """Return and remove all pending episodes atomically."""
        ...

    def clear(self) -> None:
        """Discard all pending episodes from the buffer."""
        ...


class PermanentMemoryStore(Protocol):
    """DB-agnostic contract for storing LiteralNode and RuleChainNode graphs."""

    def upsert_literal(self, node: LiteralNode) -> None:
        """Insert or update a LiteralNode without rewriting existing content."""
        ...

    def get_literal(self, node_id: str) -> LiteralNode | None:
        """Fetch a LiteralNode by id, or None if absent."""
        ...

    def list_literals(
        self,
        *,
        status: NodeStatus | None = None,
        topic: str | None = None,
    ) -> tuple[LiteralNode, ...]:
        """List stored LiteralNodes filtered optionally by status and/or topic."""
        ...

    def upsert_rule_chain(self, node: RuleChainNode) -> None:
        """Insert or update a RuleChainNode after checking referential integrity."""
        ...

    def get_rule_chain(self, node_id: str) -> RuleChainNode | None:
        """Fetch a RuleChainNode by id, or None if absent."""
        ...

    def list_rule_chains(
        self,
        *,
        status: NodeStatus | None = None,
    ) -> tuple[RuleChainNode, ...]:
        """List stored RuleChainNodes filtered optionally by status."""
        ...

    def find_active_literals(
        self,
        *,
        topic: str | None = None,
        query: str | None = None,
    ) -> tuple[LiteralNode, ...]:
        """Search active (VERIFIED) LiteralNodes by topic and/or substring query."""
        ...

    def find_active_rule_chains(
        self,
        *,
        literal_id: str | None = None,
        query: str | None = None,
    ) -> tuple[RuleChainNode, ...]:
        """Search active (VERIFIED) RuleChainNodes by referenced literal_id and/or query."""
        ...

    def find_dependent_rules(
        self,
        literal_id: str,
        *,
        active_only: bool = False,
    ) -> tuple[RuleChainNode, ...]:
        """Return RuleChainNodes referencing the given literal_id."""
        ...

    def get_rule_dependencies(self, rule_id: str) -> tuple[LiteralNode, ...]:
        """Return the LiteralNodes referenced by the given RuleChainNode."""
        ...

    def get_revision_dependency_graph(
        self,
        literal_id: str,
        *,
        active_only: bool = False,
    ) -> RevisionDependencyGraph:
        """Return dependent rules, co-referenced literals, and lineage for a LiteralNode."""
        ...

    def contest_literal(
        self,
        literal_id: str,
        *,
        reason: str,
        cascade_to_rules: bool = True,
    ) -> LiteralRevisionResult:
        """Mark a LiteralNode (and optionally its verified dependent rules) as CONTESTED."""
        ...

    def revise_literal(
        self,
        old_literal_id: str,
        *,
        new_literal_id: str,
        new_content: str,
        reason: str,
        round_index: int,
        source: str | None = None,
        topic: str | None = None,
        old_status: NodeStatus = NodeStatus.SUPERSEDED,
    ) -> LiteralRevisionResult:
        """Retire an existing LiteralNode and create a new version without rewriting old text."""
        ...

    def invalidate_literal(
        self,
        literal_id: str,
        *,
        reason: str,
    ) -> LiteralRevisionResult:
        """Mark a LiteralNode and its active dependent rules as INVALIDATED."""
        ...

    def export_snapshot(self) -> MemorySnapshot:
        """Export a validated DB-agnostic MemorySnapshot of the store."""
        ...

    def validate_integrity(self) -> None:
        """Validate referential integrity and anti-duplication across all stored nodes."""
        ...


class BufferTrigger(Protocol):
    """Controllable policy deciding when buffered episodes trigger Sleep consolidation."""

    def evaluate(
        self,
        episodes: Sequence[PredictionEpisode],
        round_index: int,
        *,
        force: bool = False,
        end_of_round: bool = False,
    ) -> TriggerDecision:
        """Evaluate buffered episodes and return a consolidation TriggerDecision."""
        ...
