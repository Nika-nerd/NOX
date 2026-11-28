"""Unit tests for referential integrity and anti-duplication between RuleChainNode and LiteralNode."""

from __future__ import annotations

import json
import unittest

from memory.schemas import (
    LiteralDuplicationError,
    LiteralMetadata,
    LiteralNode,
    MemorySnapshot,
    NodeStatus,
    PredictionEpisode,
    ReferentialIntegrityError,
    RuleChainNode,
    validate_memory_graph,
    validate_rule_chain_references,
)


def _lit(
    node_id: str,
    content: str,
    *,
    status: NodeStatus = NodeStatus.VERIFIED,
    version: int = 1,
    revision_reason: str | None = None,
) -> LiteralNode:
    return LiteralNode(
        id=node_id,
        content=content,
        metadata=LiteralMetadata(
            topic="tax_code",
            source=f"doc_{node_id}.txt",
            version=version,
            round_index=1,
        ),
        status=status,
        revision_reason=revision_reason,
    )


def _rule(
    rule_id: str,
    *,
    condition: str = "When corporate entity qualifies as small business",
    consequence: str = "Apply reduced statutory rate defined in referenced clauses",
    literal_ids: tuple[str, ...] = ("lit-1",),
    exceptions: tuple[str, ...] = (),
    status: NodeStatus = NodeStatus.VERIFIED,
    version: int = 1,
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


class TestReferentialIntegrity(unittest.TestCase):
    def test_valid_single_and_multi_literal_references(self) -> None:
        lit1 = _lit("lit-1", "Article 42: standard rate is 15% per fiscal year")
        lit2 = _lit(
            "lit-2",
            "Amendment B: exemption applies only to R&D grants",
            status=NodeStatus.CONTESTED,
            version=2,
            revision_reason="Disputed interpretation in round 2",
        )
        rule = _rule(
            "rule-1",
            literal_ids=("lit-1", "lit-2"),
            exceptions=("Exclude holding companies under separate audit",),
        )
        literals_by_id = {lit1.id: lit1, lit2.id: lit2}
        validate_rule_chain_references(rule, literals_by_id)
        validate_memory_graph([lit1, lit2], [rule])

    def test_dangling_literal_id_raises_referential_integrity_error(self) -> None:
        lit1 = _lit("lit-1", "Clause 1: baseline threshold is 100k")
        rule = _rule("rule-1", literal_ids=("lit-1", "lit-missing"))
        with self.assertRaises(ReferentialIntegrityError):
            validate_rule_chain_references(rule, {lit1.id: lit1})
        with self.assertRaises(ReferentialIntegrityError):
            validate_memory_graph([lit1], [rule])

    def test_active_rule_cannot_reference_inactive_literal(self) -> None:
        for inactive_status in (NodeStatus.SUPERSEDED, NodeStatus.INVALIDATED):
            lit = _lit(
                "lit-old",
                "Old statute text that was replaced",
                status=inactive_status,
                version=2,
                revision_reason="Replaced by newer statute",
            )
            for active_status in (NodeStatus.VERIFIED, NodeStatus.CONTESTED):
                reason = "Pending review" if active_status == NodeStatus.CONTESTED else None
                rule = _rule(
                    "rule-active",
                    literal_ids=("lit-old",),
                    status=active_status,
                    revision_reason=reason,
                )
                with self.subTest(
                    inactive_status=inactive_status,
                    active_status=active_status,
                ), self.assertRaises(ReferentialIntegrityError):
                    validate_rule_chain_references(rule, {lit.id: lit})

    def test_inactive_rule_referencing_inactive_literal_policy(self) -> None:
        lit_old = _lit(
            "lit-old",
            "Deprecated formula alpha = 0.42",
            status=NodeStatus.SUPERSEDED,
            version=2,
            revision_reason="Superseded by alpha = 0.50",
        )
        rule_old = _rule(
            "rule-old",
            literal_ids=("lit-old",),
            status=NodeStatus.SUPERSEDED,
            version=2,
            revision_reason="Superseded alongside lit-old",
        )
        validate_rule_chain_references(
            rule_old,
            {lit_old.id: lit_old},
            allow_historical_for_inactive=True,
        )
        with self.assertRaises(ReferentialIntegrityError):
            validate_rule_chain_references(
                rule_old,
                {lit_old.id: lit_old},
                allow_historical_for_inactive=False,
            )

    def test_anti_duplication_rejects_pasted_literal_text_in_all_rule_fields(self) -> None:
        verbatim = "Rate = 12.5% for Tier-A entities"
        lit = _lit("lit-1", verbatim)
        literals_by_id = {lit.id: lit}

        # Duplicated in condition (with differing whitespace and casing)
        dup_condition = _rule(
            "rule-dup-cond",
            condition="If rate =   12.5% for tier-a entities is active",
            literal_ids=("lit-1",),
        )
        with self.assertRaises(LiteralDuplicationError) as ctx:
            validate_rule_chain_references(dup_condition, literals_by_id)
        self.assertIsInstance(ctx.exception, ReferentialIntegrityError)

        # Duplicated in consequence
        dup_consequence = _rule(
            "rule-dup-cons",
            consequence=f"Apply {verbatim}",
            literal_ids=("lit-1",),
        )
        with self.assertRaises(LiteralDuplicationError):
            validate_rule_chain_references(dup_consequence, literals_by_id)

        # Duplicated in exceptions
        dup_exception = _rule(
            "rule-dup-exc",
            literal_ids=("lit-1",),
            exceptions=(f"Unless {verbatim.lower()}",),
        )
        with self.assertRaises(LiteralDuplicationError):
            validate_rule_chain_references(dup_exception, literals_by_id)

    def test_short_literal_anti_duplication_handles_exact_vs_incidental(self) -> None:
        short_lit = _lit("lit-short", "p = 1")
        literals_by_id = {short_lit.id: short_lit}

        # Exact match of short literal raises LiteralDuplicationError
        exact_dup = _rule(
            "rule-short-exact",
            consequence="p = 1",
            literal_ids=("lit-short",),
        )
        with self.assertRaises(LiteralDuplicationError):
            validate_rule_chain_references(exact_dup, literals_by_id)

        # Incidental containment of short string inside normal prose does not false-positive
        non_dup = _rule(
            "rule-short-ok",
            condition="When parameter p = 1 is observed in experiment step 10",
            consequence="Classify branch as unitary regime",
            literal_ids=("lit-short",),
        )
        validate_rule_chain_references(non_dup, literals_by_id)

    def test_graph_uniqueness_and_snapshot_integrity(self) -> None:
        lit1 = _lit("node-1", "Literal statement one with enough length")
        lit2 = _lit("node-2", "Literal statement two with enough length")
        rule1 = _rule("rule-1", literal_ids=("node-1",))

        # Duplicate LiteralNode.id
        with self.assertRaises(ReferentialIntegrityError):
            validate_memory_graph([lit1, lit1], [rule1])

        # Duplicate RuleChainNode.id
        with self.assertRaises(ReferentialIntegrityError):
            validate_memory_graph([lit1, lit2], [rule1, rule1])

        # Cross-type ID collision
        colliding_rule = _rule("node-1", literal_ids=("node-2",))
        with self.assertRaises(ReferentialIntegrityError):
            validate_memory_graph([lit1, lit2], [colliding_rule])

        # Duplicate PredictionEpisode.episode_id in MemorySnapshot
        ep = PredictionEpisode(
            episode_id="ep-1",
            input_text="q",
            model_expectation="a",
            actual_reference="b",
            prediction_error=0.5,
        )
        with self.assertRaises(ReferentialIntegrityError):
            MemorySnapshot(episodes=(ep, ep), literals=(lit1,), rule_chains=(rule1,))

        # Snapshot JSON tampering with dangling literal_ids must fail on load
        snap = MemorySnapshot(episodes=(ep,), literals=(lit1,), rule_chains=(rule1,))
        payload = json.loads(snap.to_json())
        payload["rule_chains"][0]["literal_ids"] = ["non-existent-id"]
        with self.assertRaises(ReferentialIntegrityError):
            MemorySnapshot.from_json(json.dumps(payload))


if __name__ == "__main__":
    unittest.main()
