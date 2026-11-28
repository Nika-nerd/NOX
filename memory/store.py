"""PermanentMemoryStore implementations (InMemory, SQLite, and JSON) with strict revision invariants."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile

from memory.interfaces import (
    LiteralRevisionResult,
    PermanentMemoryStore,
    RevisionDependencyGraph,
)
from memory.schemas import (
    LiteralMetadata,
    LiteralNode,
    MemorySnapshot,
    NodeStatus,
    ReferentialIntegrityError,
    RuleChainNode,
    SchemaValidationError,
    validate_memory_graph,
    validate_rule_chain_references,
)

_ACTIVE_STATUSES = frozenset({NodeStatus.VERIFIED, NodeStatus.CONTESTED})
_TERMINAL_STATUSES = frozenset({NodeStatus.SUPERSEDED, NodeStatus.INVALIDATED})


class LiteralImmutabilityError(ValueError):
    """Raised when an update attempts to rewrite or paraphrase an existing LiteralNode's content."""


class InvalidStatusTransitionError(ValueError):
    """Raised on illegal lifecycle status or version transitions for memory nodes."""


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise SchemaValidationError(f"{field_name} must be a non-empty string")
    return value


class InMemoryPermanentStore(PermanentMemoryStore):
    """In-memory PermanentMemoryStore enforcing literal immutability and graph integrity."""

    def __init__(self) -> None:
        self._literals: dict[str, LiteralNode] = {}
        self._rule_chains: dict[str, RuleChainNode] = {}
        self._superseded_by: dict[str, str] = {}
        self._supersedes: dict[str, str] = {}

    def _clone(self) -> InMemoryPermanentStore:
        cloned = InMemoryPermanentStore()
        cloned._literals = dict(self._literals)
        cloned._rule_chains = dict(self._rule_chains)
        cloned._superseded_by = dict(self._superseded_by)
        cloned._supersedes = dict(self._supersedes)
        return cloned

    def upsert_literal(self, node: LiteralNode) -> None:
        if not isinstance(node, LiteralNode):
            raise SchemaValidationError(
                f"node must be a LiteralNode, got {type(node).__name__}"
            )
        if node.id in self._rule_chains:
            raise ReferentialIntegrityError(
                f"ID collision: {node.id!r} already exists as a RuleChainNode"
            )

        existing = self._literals.get(node.id)
        if existing is not None:
            if existing == node:
                return
            if node.content != existing.content:
                raise LiteralImmutabilityError(
                    f"Cannot rewrite content of existing LiteralNode {node.id!r}; "
                    "use revise_literal() to retire it and create a new version"
                )
            if existing.status in _TERMINAL_STATUSES:
                raise InvalidStatusTransitionError(
                    f"Cannot mutate terminal LiteralNode {node.id!r} ({existing.status.value})"
                )
            if node.metadata.version < existing.metadata.version:
                raise InvalidStatusTransitionError(
                    f"LiteralNode {node.id!r} version cannot decrease "
                    f"({existing.metadata.version} -> {node.metadata.version})"
                )
            if node.status in _TERMINAL_STATUSES:
                active_dependents = [
                    rule.id
                    for rule in self._rule_chains.values()
                    if node.id in rule.literal_ids and rule.status in _ACTIVE_STATUSES
                ]
                if active_dependents:
                    raise ReferentialIntegrityError(
                        f"Cannot transition LiteralNode {node.id!r} to {node.status.value} "
                        f"while active RuleChainNodes still reference it: {sorted(active_dependents)}"
                    )

        self._literals[node.id] = node

    def get_literal(self, node_id: str) -> LiteralNode | None:
        return self._literals.get(node_id)

    def list_literals(
        self,
        *,
        status: NodeStatus | None = None,
        topic: str | None = None,
    ) -> tuple[LiteralNode, ...]:
        items = [
            lit
            for lit in self._literals.values()
            if (status is None or lit.status == status)
            and (topic is None or lit.metadata.topic == topic)
        ]
        items.sort(key=lambda item: item.id)
        return tuple(items)

    def upsert_rule_chain(self, node: RuleChainNode) -> None:
        if not isinstance(node, RuleChainNode):
            raise SchemaValidationError(
                f"node must be a RuleChainNode, got {type(node).__name__}"
            )
        if node.id in self._literals:
            raise ReferentialIntegrityError(
                f"ID collision: {node.id!r} already exists as a LiteralNode"
            )

        existing = self._rule_chains.get(node.id)
        if existing is not None:
            if existing == node:
                return
            if existing.status in _TERMINAL_STATUSES:
                raise InvalidStatusTransitionError(
                    f"Cannot mutate terminal RuleChainNode {node.id!r} ({existing.status.value})"
                )
            if node.version < existing.version:
                raise InvalidStatusTransitionError(
                    f"RuleChainNode {node.id!r} version cannot decrease "
                    f"({existing.version} -> {node.version})"
                )

        validate_rule_chain_references(node, self._literals)
        self._rule_chains[node.id] = node

    def get_rule_chain(self, node_id: str) -> RuleChainNode | None:
        return self._rule_chains.get(node_id)

    def list_rule_chains(
        self,
        *,
        status: NodeStatus | None = None,
    ) -> tuple[RuleChainNode, ...]:
        items = [
            rule
            for rule in self._rule_chains.values()
            if status is None or rule.status == status
        ]
        items.sort(key=lambda item: item.id)
        return tuple(items)

    def find_active_literals(
        self,
        *,
        topic: str | None = None,
        query: str | None = None,
    ) -> tuple[LiteralNode, ...]:
        needle = query.strip().casefold() if query is not None and query.strip() != "" else None
        matches: list[LiteralNode] = []
        for lit in self.list_literals(status=NodeStatus.VERIFIED, topic=topic):
            if needle is not None:
                haystack = (
                    f"{lit.content}\n{lit.metadata.topic}\n{lit.metadata.source}".casefold()
                )
                if needle not in haystack:
                    continue
            matches.append(lit)
        return tuple(matches)

    def find_active_rule_chains(
        self,
        *,
        literal_id: str | None = None,
        query: str | None = None,
    ) -> tuple[RuleChainNode, ...]:
        needle = query.strip().casefold() if query is not None and query.strip() != "" else None
        matches: list[RuleChainNode] = []
        for rule in self.list_rule_chains(status=NodeStatus.VERIFIED):
            if literal_id is not None and literal_id not in rule.literal_ids:
                continue
            if needle is not None:
                parts = [rule.condition, rule.consequence, *rule.exceptions]
                if needle not in "\n".join(parts).casefold():
                    continue
            matches.append(rule)
        return tuple(matches)

    def find_dependent_rules(
        self,
        literal_id: str,
        *,
        active_only: bool = False,
    ) -> tuple[RuleChainNode, ...]:
        if literal_id not in self._literals:
            raise ReferentialIntegrityError(f"Unknown LiteralNode id: {literal_id!r}")
        rules = [
            rule
            for rule in self._rule_chains.values()
            if literal_id in rule.literal_ids
            and (not active_only or rule.status in _ACTIVE_STATUSES)
        ]
        rules.sort(key=lambda item: item.id)
        return tuple(rules)

    def get_rule_dependencies(self, rule_id: str) -> tuple[LiteralNode, ...]:
        rule = self._rule_chains.get(rule_id)
        if rule is None:
            raise ReferentialIntegrityError(f"Unknown RuleChainNode id: {rule_id!r}")
        return tuple(self._literals[lid] for lid in rule.literal_ids)

    def get_revision_dependency_graph(
        self,
        literal_id: str,
        *,
        active_only: bool = False,
    ) -> RevisionDependencyGraph:
        root = self._literals.get(literal_id)
        if root is None:
            raise ReferentialIntegrityError(f"Unknown LiteralNode id: {literal_id!r}")
        dependent_rules = self.find_dependent_rules(literal_id, active_only=active_only)
        co_ref_ids = sorted(
            {
                lid
                for rule in dependent_rules
                for lid in rule.literal_ids
                if lid != literal_id
            }
        )
        co_refs = tuple(self._literals[lid] for lid in co_ref_ids)
        return RevisionDependencyGraph(
            root_literal_id=literal_id,
            root_literal=root,
            dependent_rules=dependent_rules,
            co_referenced_literals=co_refs,
            superseded_by_id=self._superseded_by.get(literal_id),
            supersedes_id=self._supersedes.get(literal_id),
        )

    def contest_literal(
        self,
        literal_id: str,
        *,
        reason: str,
        cascade_to_rules: bool = True,
    ) -> LiteralRevisionResult:
        _require_non_empty_str(reason, "reason")
        existing = self._literals.get(literal_id)
        if existing is None:
            raise ReferentialIntegrityError(f"Unknown LiteralNode id: {literal_id!r}")
        if existing.status in _TERMINAL_STATUSES:
            raise InvalidStatusTransitionError(
                f"Cannot contest terminal LiteralNode {literal_id!r} ({existing.status.value})"
            )

        contested_lit = LiteralNode(
            id=existing.id,
            content=existing.content,
            metadata=existing.metadata,
            status=NodeStatus.CONTESTED,
            revision_reason=reason,
        )

        affected_rules: list[RuleChainNode] = []
        if cascade_to_rules:
            for rule in self.find_dependent_rules(literal_id, active_only=True):
                if rule.status == NodeStatus.VERIFIED:
                    affected_rules.append(
                        RuleChainNode(
                            id=rule.id,
                            condition=rule.condition,
                            consequence=rule.consequence,
                            literal_ids=rule.literal_ids,
                            exceptions=rule.exceptions,
                            version=rule.version + 1,
                            status=NodeStatus.CONTESTED,
                            revision_reason=f"Referenced literal {literal_id!r} contested: {reason}",
                        )
                    )

        self._literals[literal_id] = contested_lit
        for updated_rule in affected_rules:
            self._rule_chains[updated_rule.id] = updated_rule
        self.validate_integrity()

        return LiteralRevisionResult(
            retired_literal=contested_lit,
            new_literal=None,
            affected_rules=tuple(affected_rules),
        )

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
        _require_non_empty_str(reason, "reason")
        _require_non_empty_str(new_literal_id, "new_literal_id")
        if old_status not in _TERMINAL_STATUSES:
            raise InvalidStatusTransitionError(
                f"old_status must be SUPERSEDED or INVALIDATED, got {old_status!r}"
            )

        old = self._literals.get(old_literal_id)
        if old is None:
            raise ReferentialIntegrityError(f"Unknown LiteralNode id: {old_literal_id!r}")
        if old.status in _TERMINAL_STATUSES:
            raise InvalidStatusTransitionError(
                f"Cannot revise terminal LiteralNode {old_literal_id!r} ({old.status.value})"
            )
        if (
            new_literal_id == old_literal_id
            or new_literal_id in self._literals
            or new_literal_id in self._rule_chains
        ):
            raise ReferentialIntegrityError(
                f"new_literal_id {new_literal_id!r} already exists or matches old_literal_id"
            )

        retired_old = LiteralNode(
            id=old.id,
            content=old.content,
            metadata=old.metadata,
            status=old_status,
            revision_reason=reason,
        )
        new_lit = LiteralNode(
            id=new_literal_id,
            content=new_content,
            metadata=LiteralMetadata(
                topic=topic if topic is not None else old.metadata.topic,
                source=source if source is not None else old.metadata.source,
                version=old.metadata.version + 1,
                round_index=round_index,
            ),
            status=NodeStatus.VERIFIED,
            revision_reason=reason,
        )

        affected_rules: list[RuleChainNode] = []
        for rule in self.find_dependent_rules(old_literal_id, active_only=True):
            affected_rules.append(
                RuleChainNode(
                    id=rule.id,
                    condition=rule.condition,
                    consequence=rule.consequence,
                    literal_ids=rule.literal_ids,
                    exceptions=rule.exceptions,
                    version=rule.version + 1,
                    status=old_status,
                    revision_reason=(
                        f"Referenced literal {old_literal_id!r} {old_status.value}: {reason}"
                    ),
                )
            )

        staged = self._clone()
        staged._literals[old_literal_id] = retired_old
        staged._literals[new_literal_id] = new_lit
        for updated_rule in affected_rules:
            staged._rule_chains[updated_rule.id] = updated_rule
        staged.validate_integrity()

        self._literals[old_literal_id] = retired_old
        self._literals[new_literal_id] = new_lit
        for updated_rule in affected_rules:
            self._rule_chains[updated_rule.id] = updated_rule
        self._superseded_by[old_literal_id] = new_literal_id
        self._supersedes[new_literal_id] = old_literal_id

        return LiteralRevisionResult(
            retired_literal=retired_old,
            new_literal=new_lit,
            affected_rules=tuple(affected_rules),
        )

    def invalidate_literal(
        self,
        literal_id: str,
        *,
        reason: str,
    ) -> LiteralRevisionResult:
        _require_non_empty_str(reason, "reason")
        old = self._literals.get(literal_id)
        if old is None:
            raise ReferentialIntegrityError(f"Unknown LiteralNode id: {literal_id!r}")
        if old.status in _TERMINAL_STATUSES:
            raise InvalidStatusTransitionError(
                f"Cannot invalidate terminal LiteralNode {literal_id!r} ({old.status.value})"
            )

        invalidated = LiteralNode(
            id=old.id,
            content=old.content,
            metadata=old.metadata,
            status=NodeStatus.INVALIDATED,
            revision_reason=reason,
        )
        affected_rules = [
            RuleChainNode(
                id=rule.id,
                condition=rule.condition,
                consequence=rule.consequence,
                literal_ids=rule.literal_ids,
                exceptions=rule.exceptions,
                version=rule.version + 1,
                status=NodeStatus.INVALIDATED,
                revision_reason=f"Referenced literal {literal_id!r} invalidated: {reason}",
            )
            for rule in self.find_dependent_rules(literal_id, active_only=True)
        ]

        staged = self._clone()
        staged._literals[literal_id] = invalidated
        for updated_rule in affected_rules:
            staged._rule_chains[updated_rule.id] = updated_rule
        staged.validate_integrity()

        self._literals[literal_id] = invalidated
        for updated_rule in affected_rules:
            self._rule_chains[updated_rule.id] = updated_rule

        return LiteralRevisionResult(
            retired_literal=invalidated,
            new_literal=None,
            affected_rules=tuple(affected_rules),
        )

    def export_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            episodes=(),
            literals=self.list_literals(),
            rule_chains=self.list_rule_chains(),
        )

    def validate_integrity(self) -> None:
        validate_memory_graph(
            tuple(self._literals.values()),
            tuple(self._rule_chains.values()),
        )


class SQLiteMemoryStore(PermanentMemoryStore):
    """SQLite-backed PermanentMemoryStore adapter with transactional persistence."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._cache = InMemoryPermanentStore()
        self._init_schema()
        self._load_from_db()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS literal_nodes (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    source TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    round_index INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    revision_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS rule_chain_nodes (
                    id TEXT PRIMARY KEY,
                    condition TEXT NOT NULL,
                    consequence TEXT NOT NULL,
                    literal_ids TEXT NOT NULL,
                    exceptions TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    revision_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS literal_revisions (
                    old_literal_id TEXT PRIMARY KEY,
                    new_literal_id TEXT NOT NULL UNIQUE
                );
                """
            )

    def _load_from_db(self) -> None:
        cache = InMemoryPermanentStore()
        for row in self._conn.execute("SELECT * FROM literal_nodes ORDER BY id"):
            node = LiteralNode.from_sqlite_row(dict(row))
            cache._literals[node.id] = node
        for row in self._conn.execute("SELECT * FROM rule_chain_nodes ORDER BY id"):
            rule = RuleChainNode.from_sqlite_row(dict(row))
            cache._rule_chains[rule.id] = rule
        for row in self._conn.execute(
            "SELECT old_literal_id, new_literal_id FROM literal_revisions"
        ):
            old_id = row["old_literal_id"]
            new_id = row["new_literal_id"]
            cache._superseded_by[old_id] = new_id
            cache._supersedes[new_id] = old_id
        cache.validate_integrity()
        self._cache = cache

    def _upsert_literal_row(self, node: LiteralNode) -> None:
        self._conn.execute(
            """
            INSERT INTO literal_nodes (
                id, content, topic, source, version, round_index, status, revision_reason
            ) VALUES (
                :id, :content, :topic, :source, :version, :round_index, :status, :revision_reason
            )
            ON CONFLICT(id) DO UPDATE SET
                content = excluded.content,
                topic = excluded.topic,
                source = excluded.source,
                version = excluded.version,
                round_index = excluded.round_index,
                status = excluded.status,
                revision_reason = excluded.revision_reason
            """,
            node.to_sqlite_row(),
        )

    def _upsert_rule_row(self, node: RuleChainNode) -> None:
        self._conn.execute(
            """
            INSERT INTO rule_chain_nodes (
                id, condition, consequence, literal_ids, exceptions, version, status, revision_reason
            ) VALUES (
                :id, :condition, :consequence, :literal_ids, :exceptions,
                :version, :status, :revision_reason
            )
            ON CONFLICT(id) DO UPDATE SET
                condition = excluded.condition,
                consequence = excluded.consequence,
                literal_ids = excluded.literal_ids,
                exceptions = excluded.exceptions,
                version = excluded.version,
                status = excluded.status,
                revision_reason = excluded.revision_reason
            """,
            node.to_sqlite_row(),
        )

    def upsert_literal(self, node: LiteralNode) -> None:
        staged = self._cache._clone()
        staged.upsert_literal(node)
        with self._conn:
            self._upsert_literal_row(node)
        self._cache = staged

    def get_literal(self, node_id: str) -> LiteralNode | None:
        return self._cache.get_literal(node_id)

    def list_literals(
        self,
        *,
        status: NodeStatus | None = None,
        topic: str | None = None,
    ) -> tuple[LiteralNode, ...]:
        return self._cache.list_literals(status=status, topic=topic)

    def upsert_rule_chain(self, node: RuleChainNode) -> None:
        staged = self._cache._clone()
        staged.upsert_rule_chain(node)
        with self._conn:
            self._upsert_rule_row(node)
        self._cache = staged

    def get_rule_chain(self, node_id: str) -> RuleChainNode | None:
        return self._cache.get_rule_chain(node_id)

    def list_rule_chains(
        self,
        *,
        status: NodeStatus | None = None,
    ) -> tuple[RuleChainNode, ...]:
        return self._cache.list_rule_chains(status=status)

    def find_active_literals(
        self,
        *,
        topic: str | None = None,
        query: str | None = None,
    ) -> tuple[LiteralNode, ...]:
        return self._cache.find_active_literals(topic=topic, query=query)

    def find_active_rule_chains(
        self,
        *,
        literal_id: str | None = None,
        query: str | None = None,
    ) -> tuple[RuleChainNode, ...]:
        return self._cache.find_active_rule_chains(literal_id=literal_id, query=query)

    def find_dependent_rules(
        self,
        literal_id: str,
        *,
        active_only: bool = False,
    ) -> tuple[RuleChainNode, ...]:
        return self._cache.find_dependent_rules(literal_id, active_only=active_only)

    def get_rule_dependencies(self, rule_id: str) -> tuple[LiteralNode, ...]:
        return self._cache.get_rule_dependencies(rule_id)

    def get_revision_dependency_graph(
        self,
        literal_id: str,
        *,
        active_only: bool = False,
    ) -> RevisionDependencyGraph:
        return self._cache.get_revision_dependency_graph(literal_id, active_only=active_only)

    def contest_literal(
        self,
        literal_id: str,
        *,
        reason: str,
        cascade_to_rules: bool = True,
    ) -> LiteralRevisionResult:
        staged = self._cache._clone()
        result = staged.contest_literal(
            literal_id,
            reason=reason,
            cascade_to_rules=cascade_to_rules,
        )
        with self._conn:
            self._upsert_literal_row(result.retired_literal)
            for updated_rule in result.affected_rules:
                self._upsert_rule_row(updated_rule)
        self._cache = staged
        return result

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
        staged = self._cache._clone()
        result = staged.revise_literal(
            old_literal_id,
            new_literal_id=new_literal_id,
            new_content=new_content,
            reason=reason,
            round_index=round_index,
            source=source,
            topic=topic,
            old_status=old_status,
        )
        assert result.new_literal is not None
        with self._conn:
            self._upsert_literal_row(result.retired_literal)
            self._upsert_literal_row(result.new_literal)
            for updated_rule in result.affected_rules:
                self._upsert_rule_row(updated_rule)
            self._conn.execute(
                """
                INSERT INTO literal_revisions (old_literal_id, new_literal_id)
                VALUES (?, ?)
                """,
                (old_literal_id, new_literal_id),
            )
        self._cache = staged
        return result

    def invalidate_literal(
        self,
        literal_id: str,
        *,
        reason: str,
    ) -> LiteralRevisionResult:
        staged = self._cache._clone()
        result = staged.invalidate_literal(literal_id, reason=reason)
        with self._conn:
            self._upsert_literal_row(result.retired_literal)
            for updated_rule in result.affected_rules:
                self._upsert_rule_row(updated_rule)
        self._cache = staged
        return result

    def export_snapshot(self) -> MemorySnapshot:
        return self._cache.export_snapshot()

    def validate_integrity(self) -> None:
        self._cache.validate_integrity()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteMemoryStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class JsonMemoryStore(InMemoryPermanentStore):
    """JSON-file-backed PermanentMemoryStore adapter with atomic persistence."""

    def __init__(self, json_path: str) -> None:
        super().__init__()
        self.json_path = json_path
        path = Path(json_path)
        if path.exists():
            raw = path.read_text(encoding="utf-8")
            if raw.strip() != "":
                snapshot = MemorySnapshot.from_json(raw)
                for lit in snapshot.literals:
                    self._literals[lit.id] = lit
                for rule in snapshot.rule_chains:
                    self._rule_chains[rule.id] = rule
                self.validate_integrity()

    def _persist(self) -> None:
        target = Path(self.json_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_snapshot().to_json()
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def upsert_literal(self, node: LiteralNode) -> None:
        super().upsert_literal(node)
        self._persist()

    def upsert_rule_chain(self, node: RuleChainNode) -> None:
        super().upsert_rule_chain(node)
        self._persist()

    def contest_literal(
        self,
        literal_id: str,
        *,
        reason: str,
        cascade_to_rules: bool = True,
    ) -> LiteralRevisionResult:
        result = super().contest_literal(
            literal_id,
            reason=reason,
            cascade_to_rules=cascade_to_rules,
        )
        self._persist()
        return result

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
        result = super().revise_literal(
            old_literal_id,
            new_literal_id=new_literal_id,
            new_content=new_content,
            reason=reason,
            round_index=round_index,
            source=source,
            topic=topic,
            old_status=old_status,
        )
        self._persist()
        return result

    def invalidate_literal(
        self,
        literal_id: str,
        *,
        reason: str,
    ) -> LiteralRevisionResult:
        result = super().invalidate_literal(literal_id, reason=reason)
        self._persist()
        return result
