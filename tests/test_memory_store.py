"""Unit tests for PermanentMemoryStore backends, literal immutability, search, and revision lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import tempfile
import unittest

from memory.interfaces import PermanentMemoryStore
from memory.schemas import (
    LiteralDuplicationError,
    LiteralMetadata,
    LiteralNode,
    NodeStatus,
    ReferentialIntegrityError,
    RuleChainNode,
)
from memory.store import (
    InMemoryPermanentStore,
    InvalidStatusTransitionError,
    JsonMemoryStore,
    LiteralImmutabilityError,
    SQLiteMemoryStore,
)


def _lit(
    node_id: str,
    content: str,
    *,
    topic: str = "physics",
    source: str = "handbook_v1.md",
    version: int = 1,
    round_index: int = 0,
    status: NodeStatus = NodeStatus.VERIFIED,
    revision_reason: str | None = None,
) -> LiteralNode:
    return LiteralNode(
        id=node_id,
        content=content,
        metadata=LiteralMetadata(
            topic=topic,
            source=source,
            version=version,
            round_index=round_index,
        ),
        status=status,
        revision_reason=revision_reason,
    )


def _rule(
    rule_id: str,
    *,
    condition: str = "When baseline thermal regime applies",
    consequence: str = "Use statutory limit from referenced clause",
    literal_ids: tuple[str, ...] = ("lit-1",),
    exceptions: tuple[str, ...] = (),
    version: int = 1,
    status: NodeStatus = NodeStatus.VERIFIED,
    revision_reason: str | None = None,
) -> RuleChainNode:
    return RuleChainNode(
        id=rule_id,
        condition=condition,
        consequence=consequence,
        literal_ids=literal_ids,
        exceptions=exceptions,
        version=version,
        status=status,
        revision_reason=revision_reason,
    )


class TestPermanentMemoryStoreBackends(unittest.TestCase):
    def _run_for_all_backends(self, check: Callable[[PermanentMemoryStore], None]) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            sqlite_path = str(Path(tmp_dir) / "memory.sqlite")
            json_path = str(Path(tmp_dir) / "memory.json")

            backends: list[tuple[str, PermanentMemoryStore]] = [
                ("in_memory", InMemoryPermanentStore()),
                ("sqlite_memory", SQLiteMemoryStore(":memory:")),
                ("sqlite_file", SQLiteMemoryStore(sqlite_path)),
                ("json_file", JsonMemoryStore(json_path)),
            ]
            for name, store in backends:
                with self.subTest(backend=name):
                    try:
                        check(store)
                    finally:
                        close = getattr(store, "close", None)
                        if callable(close):
                            close()

    def test_literal_immutability_blocks_rewriting(self) -> None:
        def check(store: PermanentMemoryStore) -> None:
            lit = _lit("lit-1", "Max pressure = 10.5 bar")
            store.upsert_literal(lit)

            # Re-upserting identical literal is idempotent
            store.upsert_literal(lit)

            # Rewriting/paraphrasing content with same id is strictly forbidden
            rewritten = _lit("lit-1", "Maximum pressure is roughly 10.5 bar")
            with self.assertRaises(LiteralImmutabilityError):
                store.upsert_literal(rewritten)
            self.assertEqual(store.get_literal("lit-1"), lit)

        self._run_for_all_backends(check)

    def test_conflict_contest_revise_and_invalidate_transitions(self) -> None:
        def check(store: PermanentMemoryStore) -> None:
            lit1 = _lit("lit-1", "Standard deduction rate = 12.0%", topic="tax", round_index=0)
            lit2 = _lit("lit-2", "Regional surcharge = 1.5%", topic="tax", round_index=0)
            rule1 = _rule(
                "rule-1",
                condition="For standard regional taxpayers",
                consequence="Combine baseline deduction and surcharge clauses",
                literal_ids=("lit-1", "lit-2"),
            )
            store.upsert_literal(lit1)
            store.upsert_literal(lit2)
            store.upsert_rule_chain(rule1)

            # 1. Conflict detected -> contest literal and cascade to dependent verified rules
            contested = store.contest_literal(
                "lit-1",
                reason="Round 1 introduced conflicting deduction rate",
                cascade_to_rules=True,
            )
            self.assertEqual(contested.retired_literal.status, NodeStatus.CONTESTED)
            self.assertEqual(contested.retired_literal.content, lit1.content)
            self.assertEqual(len(contested.affected_rules), 1)
            self.assertEqual(contested.affected_rules[0].status, NodeStatus.CONTESTED)
            self.assertEqual(contested.affected_rules[0].version, 2)

            # Contested nodes are excluded from VERIFIED search
            self.assertEqual(store.find_active_literals(topic="tax"), (lit2,))
            self.assertEqual(store.find_active_rule_chains(), ())

            # 2. Resolution -> revise_literal retires lit-1 as SUPERSEDED and creates lit-1-v2
            revised = store.revise_literal(
                "lit-1",
                new_literal_id="lit-1-v2",
                new_content="Standard deduction rate = 14.0%",
                reason="Confirmed new statutory rate in round 1",
                round_index=1,
                source="handbook_v2.md",
                old_status=NodeStatus.SUPERSEDED,
            )
            self.assertEqual(revised.retired_literal.status, NodeStatus.SUPERSEDED)
            self.assertEqual(revised.retired_literal.content, lit1.content)
            self.assertIsNotNone(revised.new_literal)
            assert revised.new_literal is not None
            self.assertEqual(revised.new_literal.id, "lit-1-v2")
            self.assertEqual(revised.new_literal.status, NodeStatus.VERIFIED)
            self.assertEqual(revised.new_literal.metadata.version, 2)
            self.assertEqual(revised.new_literal.metadata.round_index, 1)
            self.assertEqual(revised.affected_rules[0].status, NodeStatus.SUPERSEDED)
            self.assertEqual(revised.affected_rules[0].version, 3)

            # Create updated rule referencing new literal
            rule2 = _rule(
                "rule-2",
                condition="For standard regional taxpayers after round 1",
                consequence="Apply updated deduction and surcharge clauses",
                literal_ids=("lit-1-v2", "lit-2"),
            )
            store.upsert_rule_chain(rule2)
            store.validate_integrity()

            # Check dependency graph & lineage
            graph = store.get_revision_dependency_graph("lit-1")
            self.assertEqual(graph.superseded_by_id, "lit-1-v2")
            self.assertEqual([r.id for r in graph.dependent_rules], ["rule-1"])
            self.assertEqual([l.id for l in graph.co_referenced_literals], ["lit-2"])
            self.assertEqual(store.get_rule_dependencies("rule-2"), (revised.new_literal, lit2))

            # Terminal node cannot be mutated or revised again
            with self.assertRaises(InvalidStatusTransitionError):
                store.contest_literal("lit-1", reason="Cannot contest superseded")
            with self.assertRaises(InvalidStatusTransitionError):
                store.upsert_literal(
                    _lit(
                        "lit-1",
                        lit1.content,
                        topic="tax",
                        status=NodeStatus.VERIFIED,
                        version=2,
                        revision_reason="Attempted revival",
                    )
                )

            # 3. Direct invalidation retires lit-2 and dependent active rule-2
            inv = store.invalidate_literal("lit-2", reason="Regional surcharge repealed")
            self.assertEqual(inv.retired_literal.status, NodeStatus.INVALIDATED)
            self.assertEqual([r.id for r in inv.affected_rules], ["rule-2"])
            self.assertEqual(inv.affected_rules[0].status, NodeStatus.INVALIDATED)
            self.assertEqual(store.find_active_literals(topic="tax"), (revised.new_literal,))
            self.assertEqual(store.find_active_rule_chains(), ())
            store.validate_integrity()

        self._run_for_all_backends(check)

    def test_active_search_anti_duplication_and_guards(self) -> None:
        def check(store: PermanentMemoryStore) -> None:
            lit_a = _lit("lit-a", "Formula: F = m * a", topic="mechanics")
            lit_b = _lit("lit-b", "Water boils at 100 C under 1 atm", topic="thermo")
            store.upsert_literal(lit_a)
            store.upsert_literal(lit_b)

            rule_a = _rule(
                "rule-a",
                condition="When net force acts on rigid body",
                consequence="Compute acceleration via second law literal",
                literal_ids=("lit-a",),
            )
            store.upsert_rule_chain(rule_a)

            self.assertEqual(store.find_active_literals(topic="mechanics"), (lit_a,))
            self.assertEqual(store.find_active_literals(query="100 c"), (lit_b,))
            self.assertEqual(store.find_active_rule_chains(literal_id="lit-a"), (rule_a,))
            self.assertEqual(store.find_active_rule_chains(query="rigid body"), (rule_a,))

            # Cross-type ID collision rejected
            with self.assertRaises(ReferentialIntegrityError):
                store.upsert_rule_chain(_rule("lit-a", literal_ids=("lit-b",)))
            with self.assertRaises(ReferentialIntegrityError):
                store.upsert_literal(_lit("rule-a", "Colliding id"))

            # Pasting literal content into rule rejected
            with self.assertRaises(LiteralDuplicationError):
                store.upsert_rule_chain(
                    _rule(
                        "rule-dup",
                        consequence="Use Formula: F = m * a directly",
                        literal_ids=("lit-a",),
                    )
                )

            # Direct upsert_literal to SUPERSEDED fails if active rule still references it
            with self.assertRaises(ReferentialIntegrityError):
                store.upsert_literal(
                    _lit(
                        "lit-a",
                        lit_a.content,
                        topic="mechanics",
                        status=NodeStatus.SUPERSEDED,
                        revision_reason="Direct retire without retiring rule",
                    )
                )

        self._run_for_all_backends(check)

    def test_file_persistence_reload_for_sqlite_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = str(Path(tmp_dir) / "nox.db")
            json_path = str(Path(tmp_dir) / "nox.json")

            lit1 = _lit("lit-1", "Original fact v1", topic="chem", round_index=0)
            rule1 = _rule(
                "rule-1",
                condition="Under standard lab conditions",
                consequence="Use baseline reaction coefficient",
                literal_ids=("lit-1",),
            )

            with SQLiteMemoryStore(db_path) as store:
                store.upsert_literal(lit1)
                store.upsert_rule_chain(rule1)
                store.revise_literal(
                    "lit-1",
                    new_literal_id="lit-2",
                    new_content="Updated fact v2",
                    reason="Corrected measurement",
                    round_index=1,
                )

            with SQLiteMemoryStore(db_path) as reopened_db:
                self.assertEqual(reopened_db.get_literal("lit-1").status, NodeStatus.SUPERSEDED)
                self.assertEqual(reopened_db.get_literal("lit-1").content, "Original fact v1")
                self.assertEqual(reopened_db.get_literal("lit-2").status, NodeStatus.VERIFIED)
                self.assertEqual(reopened_db.get_rule_chain("rule-1").status, NodeStatus.SUPERSEDED)
                graph = reopened_db.get_revision_dependency_graph("lit-1")
                self.assertEqual(graph.superseded_by_id, "lit-2")

            jstore = JsonMemoryStore(json_path)
            jstore.upsert_literal(lit1)
            jstore.upsert_rule_chain(rule1)
            jstore.contest_literal("lit-1", reason="Conflict in round 1")

            reopened_json = JsonMemoryStore(json_path)
            self.assertEqual(reopened_json.get_literal("lit-1").status, NodeStatus.CONTESTED)
            self.assertEqual(reopened_json.get_rule_chain("rule-1").status, NodeStatus.CONTESTED)
            reopened_json.validate_integrity()


if __name__ == "__main__":
    unittest.main()
