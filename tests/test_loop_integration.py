"""Integration test for full Cognitive Learning Loop: Round 1 -> Sleep -> Round 2 (contradiction) -> Sleep -> Round 3."""

from __future__ import annotations

from collections.abc import Callable
import json
import re
import unittest

from data.interfaces import RoundSample
from loop.interfaces import EpisodeFilterMode, WakeFilterConfig
from loop.llm import MockLLMClient
from loop.pipeline import CognitiveLoopPipeline
from loop.sleep import SleepStage
from loop.wake import WakeStage
from memory.buffer import IntermediateBuffer
from memory.interfaces import PermanentMemoryStore
from memory.schemas import NodeStatus
from memory.store import InMemoryPermanentStore, SQLiteMemoryStore
from memory.trigger import ConfigurableBufferTrigger


def _build_mock_gemma_responder() -> Callable[[str, tuple[str, ...]], str]:
    def respond(prompt: str, context: tuple[str, ...]) -> str:
        # Offline Sleep consolidation call
        if prompt.startswith("SLEEP_CONSOLIDATION_EXTRACT_JSON"):
            if "round_index=0" in prompt:
                return json.dumps(
                    {
                        "literals": [
                            {
                                "key": "tax_v1",
                                "content": "Стандартная ставка налога = 12%",
                                "topic": "tax",
                                "source": "round0_tax",
                            },
                            {
                                "key": "boil_v1",
                                "content": "Точка кипения воды при 1 атм = 100 C",
                                "topic": "thermo",
                                "source": "round0_thermo",
                            },
                            {
                                "key": "rnd_v1",
                                "content": "Льгота на НИОКР = 5%",
                                "topic": "grants",
                                "source": "round0_grants",
                            },
                        ],
                        "rules": [
                            {
                                "key": "r_tax",
                                "subject_x": "компания рассчитывает базовый налог",
                                "condition_y": "применяется стандартный режим",
                                "consequence_z": "Использовать норматив из tax_v1",
                                "exceptions_w": ["Кроме резидентов ОЭЗ"],
                                "literal_keys": ["tax_v1"],
                            },
                            {
                                "key": "r_boil",
                                "subject_x": "определяется фазовый переход воды",
                                "condition_y": "давление равно 1 атм",
                                "consequence_z": "Применять константу из boil_v1",
                                "exceptions_w": [],
                                "literal_keys": ["boil_v1"],
                            },
                            {
                                "key": "r_rnd",
                                "subject_x": "организация ведёт научные разработки",
                                "condition_y": "расходы подтверждены аудитом",
                                "consequence_z": "Применять вычет из rnd_v1",
                                "exceptions_w": [],
                                "literal_keys": ["rnd_v1"],
                            },
                        ],
                    },
                    ensure_ascii=False,
                )

            if "round_index=1" in prompt:
                old_tax_id = None
                for line in context:
                    if "Стандартная ставка налога = 12%" in line:
                        match = re.search(r"\[ACTIVE LITERAL ([^\s]+)", line)
                        if match:
                            old_tax_id = match.group(1)
                            break
                return json.dumps(
                    {
                        "literals": [
                            {
                                "key": "tax_v2",
                                "content": "Стандартная ставка налога = 15%",
                                "topic": "tax",
                                "source": "round1_amendment",
                                "conflicts_with_id": old_tax_id,
                                "conflict_resolution": "SUPERSEDED",
                                "revision_reason": "Раунд 2 повысил стандартную ставку с 12% до 15%",
                            }
                        ],
                        "rules": [
                            {
                                "key": "r_tax_v2",
                                "subject_x": "компания рассчитывает базовый налог",
                                "condition_y": "действует поправка раунда 2",
                                "consequence_z": "Использовать обновлённый норматив из tax_v2",
                                "exceptions_w": ["Кроме резидентов ОЭЗ"],
                                "literal_keys": ["tax_v2"],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )

        # Real-time Wake inference: answer from retrieved VERIFIED context if available
        for line in context:
            if line.startswith("[LITERAL "):
                return line.split("] ", 1)[1]
        return "неизвестно"

    return respond


class TestCognitiveLoopIntegration(unittest.TestCase):
    def _run_full_cycle(self, store: PermanentMemoryStore) -> None:
        mock_llm = MockLLMClient(_build_mock_gemma_responder(), model_id="gemma4:e4b")
        buffer = IntermediateBuffer()
        trigger = ConfigurableBufferTrigger.for_round_boundary(window_size_rounds=1)
        wake = WakeStage(
            model_client=mock_llm,
            memory_store=store,
            episode_buffer=buffer,
            trigger=trigger,
            filter_config=WakeFilterConfig(
                mode=EpisodeFilterMode.THRESHOLD,
                error_threshold=0.5,
            ),
        )
        sleep = SleepStage(
            model_client=mock_llm,
            memory_store=store,
            drop_zero_error=True,
        )
        pipeline = CognitiveLoopPipeline(
            wake_stage=wake,
            sleep_stage=sleep,
            episode_buffer=buffer,
            trigger=trigger,
            memory_store=store,
        )

        # --- ROUND 1 (round_index=0): introduce 3 facts + 1 noisy duplicate ---
        round1_samples = [
            RoundSample(
                sample_id="tax-1",
                round_index=0,
                topic="tax",
                prompt="Какова стандартная ставка налога?",
                expected_answer="Стандартная ставка налога = 12%",
                exact_fragments=("Стандартная ставка налога = 12%",),
            ),
            RoundSample(
                sample_id="tax-1-dup",
                round_index=0,
                topic="tax",
                prompt="  какова   стандартная ставка налога? ",
                expected_answer="Стандартная ставка налога = 12%",
                exact_fragments=("Стандартная ставка налога = 12%",),
            ),
            RoundSample(
                sample_id="boil-1",
                round_index=0,
                topic="thermo",
                prompt="При какой температуре кипит вода при 1 атм?",
                expected_answer="Точка кипения воды при 1 атм = 100 C",
                exact_fragments=("Точка кипения воды при 1 атм = 100 C",),
            ),
            RoundSample(
                sample_id="rnd-1",
                round_index=0,
                topic="grants",
                prompt="Какова льгота на НИОКР?",
                expected_answer="Льгота на НИОКР = 5%",
                exact_fragments=("Льгота на НИОКР = 5%",),
            ),
        ]

        # Mid-round Wake check: before round boundary, Sleep must NOT trigger
        wake_mid = wake.run_batch(round1_samples[:2], round_index=0, end_of_round=False)
        self.assertEqual(len(wake_mid), 2)
        self.assertEqual(buffer.count(), 2)
        dec_mid, sleep_mid = sleep.run_if_triggered(buffer, trigger, round_index=0, end_of_round=False)
        self.assertFalse(dec_mid.should_consolidate)
        self.assertIsNone(sleep_mid)
        self.assertEqual(buffer.count(), 2)

        # Complete Round 1 and trigger Sleep 1
        wake_rest, sleep1 = pipeline.run_round(round1_samples[2:], round_index=0, end_of_round=True)
        self.assertEqual(len(wake_rest), 2)
        assert sleep1 is not None
        self.assertEqual(buffer.count(), 0)
        self.assertEqual(len(sleep1.consolidated_episode_ids), 3)
        self.assertEqual(len(sleep1.dropped_episode_ids), 1)
        self.assertEqual(len(sleep1.created_literal_ids), 3)
        self.assertEqual(len(sleep1.created_rule_ids), 3)

        tax_lit_v1 = store.find_active_literals(topic="tax")[0]
        boil_lit_v1 = store.find_active_literals(topic="thermo")[0]
        rnd_lit_v1 = store.find_active_literals(topic="grants")[0]
        tax_rule_v1 = store.find_active_rule_chains(literal_id=tax_lit_v1.id)[0]
        boil_rule_v1 = store.find_active_rule_chains(literal_id=boil_lit_v1.id)[0]
        rnd_rule_v1 = store.find_active_rule_chains(literal_id=rnd_lit_v1.id)[0]

        # --- ROUND 2 (round_index=1): contradict tax fact while neighbors remain valid ---
        round2_samples = [
            RoundSample(
                sample_id="tax-rev",
                round_index=1,
                topic="tax",
                prompt="Какова стандартная ставка налога?",
                expected_answer="Стандартная ставка налога = 15%",
                exact_fragments=("Стандартная ставка налога = 15%",),
                is_revision=True,
                supersedes_id=tax_lit_v1.id,
            ),
            RoundSample(
                sample_id="boil-check",
                round_index=1,
                topic="thermo",
                prompt="При какой температуре кипит вода при 1 атм?",
                expected_answer="Точка кипения воды при 1 атм = 100 C",
                exact_fragments=("Точка кипения воды при 1 атм = 100 C",),
            ),
            RoundSample(
                sample_id="rnd-check",
                round_index=1,
                topic="grants",
                prompt="Какова льгота на НИОКР?",
                expected_answer="Льгота на НИОКР = 5%",
                exact_fragments=("Льгота на НИОКР = 5%",),
            ),
        ]

        wake2, sleep2 = pipeline.run_round(round2_samples, round_index=1, end_of_round=True)
        # Neighboring queries answered accurately using Round 1 memory -> filtered out of buffer
        self.assertTrue(wake2[0].buffered)
        self.assertGreater(wake2[0].episode.prediction_error, 0.5)
        self.assertFalse(wake2[1].buffered)
        self.assertEqual(wake2[1].episode.prediction_error, 0.0)
        self.assertFalse(wake2[2].buffered)
        self.assertEqual(wake2[2].episode.prediction_error, 0.0)

        # Sleep 2 resolved the contradiction without harming neighbor knowledge
        assert sleep2 is not None
        self.assertEqual(buffer.count(), 0)
        self.assertEqual(len(sleep2.conflict_resolutions), 1)
        conflict_rec = sleep2.conflict_resolutions[0]
        self.assertEqual(conflict_rec.target_literal_id, tax_lit_v1.id)
        self.assertEqual(conflict_rec.transitions, (NodeStatus.CONTESTED, NodeStatus.SUPERSEDED))
        self.assertIn("15%", conflict_rec.reason)

        # Old literal kept verbatim text and transitioned to SUPERSEDED with reason
        old_tax = store.get_literal(tax_lit_v1.id)
        assert old_tax is not None
        self.assertEqual(old_tax.status, NodeStatus.SUPERSEDED)
        self.assertEqual(old_tax.content, "Стандартная ставка налога = 12%")
        self.assertIsNotNone(old_tax.revision_reason)

        old_tax_rule = store.get_rule_chain(tax_rule_v1.id)
        assert old_tax_rule is not None
        self.assertEqual(old_tax_rule.status, NodeStatus.SUPERSEDED)

        # New tax literal & rule are VERIFIED
        active_tax = store.find_active_literals(topic="tax")
        self.assertEqual(len(active_tax), 1)
        self.assertEqual(active_tax[0].content, "Стандартная ставка налога = 15%")
        self.assertEqual(active_tax[0].metadata.version, 2)
        self.assertEqual(len(store.find_active_rule_chains(literal_id=active_tax[0].id)), 1)

        # Valid neighboring literals and rules were NOT touched
        self.assertEqual(store.get_literal(boil_lit_v1.id), boil_lit_v1)
        self.assertEqual(store.get_literal(rnd_lit_v1.id), rnd_lit_v1)
        self.assertEqual(store.get_rule_chain(boil_rule_v1.id), boil_rule_v1)
        self.assertEqual(store.get_rule_chain(rnd_rule_v1.id), rnd_rule_v1)

        # --- ROUND 3 verification: Wake retrieves updated tax fact and answers with zero error ---
        verify_sample = RoundSample(
            sample_id="tax-verify-r3",
            round_index=2,
            topic="tax",
            prompt="Какова стандартная ставка налога?",
            expected_answer="Стандартная ставка налога = 15%",
            exact_fragments=("Стандартная ставка налога = 15%",),
        )
        verify_res = wake.step(verify_sample)
        self.assertEqual(verify_res.retrieved_literal_ids, (active_tax[0].id,))
        self.assertEqual(verify_res.episode.prediction_error, 0.0)
        self.assertFalse(verify_res.buffered)
        store.validate_integrity()

    def test_full_cycle_in_memory_and_sqlite_stores(self) -> None:
        self._run_full_cycle(InMemoryPermanentStore())
        with SQLiteMemoryStore(":memory:") as sqlite_store:
            self._run_full_cycle(sqlite_store)


if __name__ == "__main__":
    unittest.main()
