"""Unit tests for strict schema validation, immutability, JSON, and SQLite row round-trips."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import sqlite3
import unittest

from memory.schemas import (
    LiteralMetadata,
    LiteralNode,
    MemorySnapshot,
    NodeStatus,
    PredictionEpisode,
    RuleChainNode,
    SchemaValidationError,
)


def _sample_literal(
    node_id: str = "lit-1",
    content: str = "  E = mc^2  ",
    status: NodeStatus = NodeStatus.VERIFIED,
    version: int = 1,
    revision_reason: str | None = None,
) -> LiteralNode:
    return LiteralNode(
        id=node_id,
        content=content,
        metadata=LiteralMetadata(
            topic="physics",
            source="relativity_notes.md",
            version=version,
            round_index=2,
        ),
        status=status,
        revision_reason=revision_reason,
    )


def _sample_rule(
    rule_id: str = "rule-1",
    condition: str = "When mass-energy equivalence applies in rest frame",
    consequence: str = "Compute energy from mass and speed of light squared",
    literal_ids: tuple[str, ...] = ("lit-1",),
    exceptions: tuple[str, ...] = ("Massless particles require momentum term",),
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


def _sample_episode(episode_id: str = "ep-1") -> PredictionEpisode:
    return PredictionEpisode(
        episode_id=episode_id,
        input_text="Какова формула эквивалентности массы и энергии?",
        model_expectation="E = mc",
        actual_reference="E = mc^2",
        prediction_error=1,
        context_tags=("physics", "relativity"),
        exact_fragments=("E = mc^2",),
        round_index=2,
        created_at="2026-11-28T12:00:00+00:00",
    )


class TestSchemaCreationAndValidation(unittest.TestCase):
    def test_valid_creation_immutability_and_verbatim_content(self) -> None:
        ep = _sample_episode()
        self.assertIsInstance(ep.prediction_error, float)
        self.assertEqual(ep.prediction_error, 1.0)
        with self.assertRaises(FrozenInstanceError):
            ep.prediction_error = 0.0  # type: ignore[misc]

        verbatim = "  α -> β  \n  γ = ∑ x_i  "
        lit = _sample_literal(content=verbatim)
        self.assertEqual(lit.content, verbatim)
        with self.assertRaises(FrozenInstanceError):
            lit.content = "mutated"  # type: ignore[misc]

        for status in (
            NodeStatus.CONTESTED,
            NodeStatus.SUPERSEDED,
            NodeStatus.INVALIDATED,
        ):
            revised_lit = _sample_literal(
                status=status,
                version=2,
                revision_reason=f"Updated for {status.value}",
            )
            self.assertEqual(revised_lit.status, status)

        rule = _sample_rule()
        self.assertEqual(rule.literal_ids, ("lit-1",))
        with self.assertRaises(FrozenInstanceError):
            rule.condition = "changed"  # type: ignore[misc]

    def test_prediction_episode_validation_errors(self) -> None:
        base_kwargs = {
            "episode_id": "ep-1",
            "input_text": "prompt",
            "model_expectation": "",
            "actual_reference": "answer",
            "prediction_error": 0.25,
            "context_tags": ("tag-a",),
            "exact_fragments": ("answer",),
            "round_index": 0,
            "created_at": "2026-11-28T12:00:00+00:00",
        }
        # Empty model_expectation string is valid; None is invalid.
        valid = PredictionEpisode(**base_kwargs)
        self.assertEqual(valid.model_expectation, "")

        invalid_cases = [
            {"episode_id": "   "},
            {"input_text": ""},
            {"model_expectation": None},
            {"actual_reference": "\t\n"},
            {"prediction_error": -0.01},
            {"prediction_error": 1.01},
            {"prediction_error": float("nan")},
            {"prediction_error": float("inf")},
            {"prediction_error": True},
            {"round_index": -1},
            {"round_index": False},
            {"context_tags": ("dup", "dup")},
            {"context_tags": ("   ",)},
            {"exact_fragments": ("",)},
            {"created_at": "not-a-timestamp"},
        ]
        for override in invalid_cases:
            kwargs = dict(base_kwargs, **override)
            with self.subTest(override=override), self.assertRaises(SchemaValidationError):
                PredictionEpisode(**kwargs)  # type: ignore[arg-type]

    def test_literal_node_validation_errors(self) -> None:
        with self.assertRaises(SchemaValidationError):
            LiteralMetadata(topic=" ", source="src")
        with self.assertRaises(SchemaValidationError):
            LiteralMetadata(topic="t", source="")
        with self.assertRaises(SchemaValidationError):
            LiteralMetadata(topic="t", source="s", version=0)
        with self.assertRaises(SchemaValidationError):
            LiteralMetadata(topic="t", source="s", version=True)  # type: ignore[arg-type]
        with self.assertRaises(SchemaValidationError):
            LiteralMetadata(topic="t", source="s", round_index=-1)
        with self.assertRaises(SchemaValidationError):
            LiteralMetadata(topic="t", source="s", round_index=False)  # type: ignore[arg-type]

        meta = LiteralMetadata(topic="law", source="statute_v1")
        with self.assertRaises(SchemaValidationError):
            LiteralNode(id=" ", content="text", metadata=meta)
        with self.assertRaises(SchemaValidationError):
            LiteralNode(id="lit-1", content="   ", metadata=meta)
        with self.assertRaises(SchemaValidationError):
            LiteralNode(id="lit-1", content="text", metadata="bad")  # type: ignore[arg-type]
        with self.assertRaises(SchemaValidationError):
            LiteralNode(id="lit-1", content="text", metadata=meta, status="VERIFIED")  # type: ignore[arg-type]

        for status in (
            NodeStatus.CONTESTED,
            NodeStatus.SUPERSEDED,
            NodeStatus.INVALIDATED,
        ):
            with self.assertRaises(SchemaValidationError):
                LiteralNode(id="lit-1", content="text", metadata=meta, status=status)
            with self.assertRaises(SchemaValidationError):
                LiteralNode(
                    id="lit-1",
                    content="text",
                    metadata=meta,
                    status=status,
                    revision_reason="   ",
                )

        # version > 1 requires revision_reason even when VERIFIED
        meta_v2 = LiteralMetadata(topic="law", source="statute_v2", version=2)
        with self.assertRaises(SchemaValidationError):
            LiteralNode(id="lit-1", content="text", metadata=meta_v2, status=NodeStatus.VERIFIED)

    def test_rule_chain_node_validation_errors(self) -> None:
        with self.assertRaises(SchemaValidationError):
            _sample_rule(rule_id="")
        with self.assertRaises(SchemaValidationError):
            _sample_rule(condition="  ")
        with self.assertRaises(SchemaValidationError):
            _sample_rule(consequence="\n")
        with self.assertRaises(SchemaValidationError):
            _sample_rule(literal_ids=())
        with self.assertRaises(SchemaValidationError):
            _sample_rule(literal_ids=("lit-1", "lit-1"))
        with self.assertRaises(SchemaValidationError):
            _sample_rule(literal_ids=(" ",))
        with self.assertRaises(SchemaValidationError):
            _sample_rule(exceptions=("",))
        with self.assertRaises(SchemaValidationError):
            _sample_rule(exceptions=("exc", "exc"))
        with self.assertRaises(SchemaValidationError):
            _sample_rule(version=0)
        with self.assertRaises(SchemaValidationError):
            _sample_rule(status=NodeStatus.CONTESTED, revision_reason=None)
        with self.assertRaises(SchemaValidationError):
            _sample_rule(version=2, status=NodeStatus.VERIFIED, revision_reason=None)


class TestSerializationRoundTrips(unittest.TestCase):
    def test_json_and_dict_round_trips(self) -> None:
        ep = _sample_episode()
        self.assertEqual(PredictionEpisode.from_dict(ep.to_dict()), ep)
        self.assertEqual(PredictionEpisode.from_json(ep.to_json()), ep)

        lit = _sample_literal(
            content="Закон №1: лимит = 42.5 МДж/кг",
            status=NodeStatus.CONTESTED,
            version=2,
            revision_reason="Появилось уточнение из раунда 2",
        )
        self.assertEqual(LiteralNode.from_dict(lit.to_dict()), lit)
        self.assertEqual(LiteralNode.from_json(lit.to_json()), lit)

        rule = _sample_rule(
            condition="При расчёте теплотворности топлива",
            consequence="Использовать нормативный предел из источника",
            literal_ids=("lit-1",),
            exceptions=("Исключение для криогенных смесей",),
            version=2,
            status=NodeStatus.CONTESTED,
            revision_reason="Требуется проверка нового коэффициента",
        )
        self.assertEqual(RuleChainNode.from_dict(rule.to_dict()), rule)
        self.assertEqual(RuleChainNode.from_json(rule.to_json()), rule)

        snap = MemorySnapshot(episodes=(ep,), literals=(lit,), rule_chains=(rule,))
        self.assertEqual(MemorySnapshot.from_dict(snap.to_dict()), snap)
        self.assertEqual(MemorySnapshot.from_json(snap.to_json()), snap)

    def test_negative_deserialization_rejects_malformed_payloads(self) -> None:
        for cls in (PredictionEpisode, LiteralNode, RuleChainNode, MemorySnapshot):
            with self.subTest(cls=cls.__name__):
                with self.assertRaises(SchemaValidationError):
                    cls.from_json("{invalid json")
                with self.assertRaises(SchemaValidationError):
                    cls.from_json("[]")

        ep_dict = _sample_episode().to_dict()
        ep_dict["unexpected_extra"] = 123
        with self.assertRaises(SchemaValidationError):
            PredictionEpisode.from_dict(ep_dict)

        ep_missing = _sample_episode().to_dict()
        del ep_missing["actual_reference"]
        with self.assertRaises(SchemaValidationError):
            PredictionEpisode.from_dict(ep_missing)

        ep_bad_tags = _sample_episode().to_dict()
        ep_bad_tags["context_tags"] = "not-a-list"
        with self.assertRaises(SchemaValidationError):
            PredictionEpisode.from_dict(ep_bad_tags)

        lit_bad_status = _sample_literal().to_dict()
        lit_bad_status["status"] = "UNKNOWN"
        with self.assertRaises(SchemaValidationError):
            LiteralNode.from_dict(lit_bad_status)

        rule_bad_lits = _sample_rule().to_dict()
        rule_bad_lits["literal_ids"] = "lit-1"
        with self.assertRaises(SchemaValidationError):
            RuleChainNode.from_dict(rule_bad_lits)

    def test_sqlite_row_serialization_and_in_memory_db_round_trip(self) -> None:
        ep = _sample_episode()
        lit = _sample_literal()
        rule = _sample_rule()

        for row in (ep.to_sqlite_row(), lit.to_sqlite_row(), rule.to_sqlite_row()):
            for val in row.values():
                self.assertIsInstance(val, (str, int, float, type(None)))

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(
                """
                CREATE TABLE prediction_episodes (
                    episode_id TEXT PRIMARY KEY,
                    input_text TEXT NOT NULL,
                    model_expectation TEXT NOT NULL,
                    actual_reference TEXT NOT NULL,
                    prediction_error REAL NOT NULL,
                    context_tags TEXT NOT NULL,
                    exact_fragments TEXT NOT NULL,
                    round_index INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE literal_nodes (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    source TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    round_index INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    revision_reason TEXT
                );
                CREATE TABLE rule_chain_nodes (
                    id TEXT PRIMARY KEY,
                    condition TEXT NOT NULL,
                    consequence TEXT NOT NULL,
                    literal_ids TEXT NOT NULL,
                    exceptions TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    revision_reason TEXT
                );
                """
            )
            ep_row = ep.to_sqlite_row()
            conn.execute(
                """
                INSERT INTO prediction_episodes VALUES (
                    :episode_id, :input_text, :model_expectation, :actual_reference,
                    :prediction_error, :context_tags, :exact_fragments, :round_index, :created_at
                )
                """,
                ep_row,
            )
            lit_row = lit.to_sqlite_row()
            conn.execute(
                """
                INSERT INTO literal_nodes VALUES (
                    :id, :content, :topic, :source, :version,
                    :round_index, :status, :revision_reason
                )
                """,
                lit_row,
            )
            rule_row = rule.to_sqlite_row()
            conn.execute(
                """
                INSERT INTO rule_chain_nodes VALUES (
                    :id, :condition, :consequence, :literal_ids, :exceptions,
                    :version, :status, :revision_reason
                )
                """,
                rule_row,
            )

            fetched_ep = dict(conn.execute("SELECT * FROM prediction_episodes").fetchone())
            fetched_lit = dict(conn.execute("SELECT * FROM literal_nodes").fetchone())
            fetched_rule = dict(conn.execute("SELECT * FROM rule_chain_nodes").fetchone())

            self.assertEqual(PredictionEpisode.from_sqlite_row(fetched_ep), ep)
            self.assertEqual(LiteralNode.from_sqlite_row(fetched_lit), lit)
            self.assertEqual(RuleChainNode.from_sqlite_row(fetched_rule), rule)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
