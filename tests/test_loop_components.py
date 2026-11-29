"""Unit tests for loop LLM adapters, WakeStage filtering, and SleepStage 4-step consolidation."""

from __future__ import annotations

import json
import unittest

from data.interfaces import RoundSample
from loop.interfaces import EpisodeFilterMode, WakeFilterConfig
from loop.llm import MLXLocalClient, MockLLMClient, OllamaClient, create_local_client
from loop.sleep import SleepStage
from loop.wake import WakeStage, compute_prediction_error
from memory.buffer import IntermediateBuffer
from memory.schemas import (
    LiteralMetadata,
    LiteralNode,
    NodeStatus,
    PredictionEpisode,
    RuleChainNode,
)
from memory.store import InMemoryPermanentStore
from memory.trigger import ConfigurableBufferTrigger


def _sample(
    sample_id: str,
    *,
    prompt: str = "Каков лимит?",
    expected: str = "Лимит равен 10",
    topic: str = "policy",
    round_index: int = 0,
) -> RoundSample:
    return RoundSample(
        sample_id=sample_id,
        round_index=round_index,
        topic=topic,
        prompt=prompt,
        expected_answer=expected,
        exact_fragments=(expected,),
    )


class TestLocalLLMAdapters(unittest.TestCase):
    def test_ollama_client_with_mock_transport(self) -> None:
        captured: dict[str, object] = {}

        def fake_transport(url: str, payload: dict[str, object], timeout: float) -> dict[str, object]:
            captured["url"] = url
            captured["payload"] = payload
            captured["timeout"] = timeout
            return {"response": "  Ответ модели gemma4:e4b  "}

        client = OllamaClient(
            model_id="gemma4:e4b",
            base_url="http://localhost:11434/",
            timeout_sec=15.0,
            transport=fake_transport,
        )
        out = client.predict("Вопрос", context=["[LITERAL l1] Факт 1"])
        self.assertEqual(out, "Ответ модели gemma4:e4b")
        self.assertEqual(captured["url"], "http://localhost:11434/api/generate")
        payload = captured["payload"]
        assert isinstance(payload, dict)
        self.assertEqual(payload["model"], "gemma4:e4b")
        self.assertIn("Факт 1", str(payload["prompt"]))
        self.assertEqual(payload["stream"], False)

    def test_mlx_client_with_runner_and_factory(self) -> None:
        mlx_client = create_local_client(
            "mlx",
            model_id="gemma4:e4b",
            adapter_path="/tmp/adapter",
            runner=lambda model, prompt, adapter, max_tok: f"{model}|{adapter}|{max_tok}|{prompt}",
        )
        self.assertIsInstance(mlx_client, MLXLocalClient)
        out = mlx_client.predict("Тест")
        self.assertEqual(out, "gemma4:e4b|/tmp/adapter|1024|Тест")

        mock_client = create_local_client("mock", responder={"Тест": "OK"})
        self.assertIsInstance(mock_client, MockLLMClient)
        self.assertEqual(mock_client.predict("Тест"), "OK")

        with self.assertRaises(ValueError):
            create_local_client("unknown_backend")


class TestWakeStage(unittest.TestCase):
    def test_prediction_error_scoring(self) -> None:
        self.assertEqual(compute_prediction_error("E = mc^2", "e = mc^2"), 0.0)
        partial = compute_prediction_error("E = mc", "E = mc^2", exact_fragments=("E = mc^2",))
        self.assertGreater(partial, 0.0)
        self.assertLessEqual(partial, 1.0)
        wrong = compute_prediction_error("полностью неверно", "E = mc^2", exact_fragments=("E = mc^2",))
        self.assertEqual(wrong, 1.0)

    def test_wake_filter_modes_all_threshold_and_top_50(self) -> None:
        samples = [
            _sample("s1", prompt="p1", expected="answer one"),
            _sample("s2", prompt="p2", expected="answer two"),
            _sample("s3", prompt="p3", expected="answer three"),
            _sample("s4", prompt="p4", expected="answer four"),
        ]
        # p1 exact (err=0.0), p2 partial (err>0), p3 wrong (err=1.0), p4 wrong (err=1.0)
        responses = {
            "p1": "answer one",
            "p2": "answer",
            "p3": "wrong",
            "p4": "wrong",
        }

        # 1. ALL
        buf_all = IntermediateBuffer()
        wake_all = WakeStage(
            MockLLMClient(responses),
            InMemoryPermanentStore(),
            buf_all,
            ConfigurableBufferTrigger.for_round_boundary(),
            filter_config=WakeFilterConfig(mode=EpisodeFilterMode.ALL),
        )
        res_all = wake_all.run_batch(samples, round_index=0)
        self.assertEqual(buf_all.count(), 4)
        self.assertTrue(all(r.buffered for r in res_all))

        # 2. THRESHOLD >= 0.8
        buf_thr = IntermediateBuffer()
        wake_thr = WakeStage(
            MockLLMClient(responses),
            InMemoryPermanentStore(),
            buf_thr,
            ConfigurableBufferTrigger.for_round_boundary(),
            filter_config=WakeFilterConfig(mode=EpisodeFilterMode.THRESHOLD, error_threshold=0.8),
        )
        res_thr = wake_thr.run_batch(samples, round_index=0)
        self.assertEqual([r.buffered for r in res_thr], [False, False, True, True])
        self.assertEqual(buf_thr.count(), 2)

        # 3. TOP_50_PERCENT -> top 2 of 4
        buf_top = IntermediateBuffer()
        wake_top = WakeStage(
            MockLLMClient(responses),
            InMemoryPermanentStore(),
            buf_top,
            ConfigurableBufferTrigger.for_round_boundary(),
            filter_config=WakeFilterConfig(mode=EpisodeFilterMode.TOP_50_PERCENT),
        )
        res_top = wake_top.run_batch(samples, round_index=0)
        self.assertEqual([r.buffered for r in res_top], [False, False, True, True])
        self.assertEqual(buf_top.count(), 2)


class TestSleepStage(unittest.TestCase):
    def test_sleep_only_runs_when_trigger_fires_and_deduplicates(self) -> None:
        store = InMemoryPermanentStore()
        buf = IntermediateBuffer()
        trigger = ConfigurableBufferTrigger.for_max_episodes(3)
        sleep = SleepStage(MockLLMClient(), store, drop_zero_error=True)

        ep_dup_1 = PredictionEpisode(
            episode_id="ep-1",
            input_text="Лимит скорости?",
            model_expectation="40",
            actual_reference="60 км/ч",
            prediction_error=0.6,
            context_tags=("topic:traffic",),
            exact_fragments=("60 км/ч",),
        )
        ep_dup_2 = PredictionEpisode(
            episode_id="ep-2",
            input_text="  лимит   скорости? ",
            model_expectation="30",
            actual_reference="60 КМ/Ч",
            prediction_error=0.9,
            context_tags=("topic:traffic", "city"),
            exact_fragments=("60 км/ч",),
        )
        ep_zero = PredictionEpisode(
            episode_id="ep-zero",
            input_text="Сколько дней в неделе?",
            model_expectation="7",
            actual_reference="7",
            prediction_error=0.0,
            context_tags=("topic:calendar",),
        )
        buf.extend([ep_dup_1, ep_dup_2])

        # Only 2 episodes, max_episodes=3 -> trigger does not fire, Sleep does not run
        decision_wait, result_wait = sleep.run_if_triggered(buf, trigger, round_index=0)
        self.assertFalse(decision_wait.should_consolidate)
        self.assertIsNone(result_wait)
        self.assertEqual(buf.count(), 2)

        buf.append(ep_zero)
        decision_go, result_go = sleep.run_if_triggered(buf, trigger, round_index=0)
        self.assertTrue(decision_go.should_consolidate)
        assert result_go is not None
        self.assertEqual(buf.count(), 0)
        self.assertEqual(result_go.consolidated_episode_ids, ("ep-2",))
        self.assertEqual(set(result_go.dropped_episode_ids), {"ep-1", "ep-zero"})
        self.assertEqual(len(result_go.created_literal_ids), 1)
        self.assertEqual(len(result_go.created_rule_ids), 1)
        store.validate_integrity()

    def test_step3_logical_chain_sanitizes_literal_duplication_and_invalidation(self) -> None:
        store = InMemoryPermanentStore()
        lit_target = LiteralNode(
            id="lit-old",
            content="Временная льгота = 25% в пилотном регионе",
            metadata=LiteralMetadata(topic="tax", source="pilot.md", version=1, round_index=0),
            status=NodeStatus.VERIFIED,
        )
        lit_neighbor = LiteralNode(
            id="lit-neighbor",
            content="Базовый НДС = 20%",
            metadata=LiteralMetadata(topic="tax", source="vat.md", version=1, round_index=0),
            status=NodeStatus.VERIFIED,
        )
        rule_target = RuleChainNode(
            id="rule-old",
            condition="Если компания работает в пилотном регионе",
            consequence="Применить льготу из положения",
            literal_ids=("lit-old",),
            version=1,
            status=NodeStatus.VERIFIED,
        )
        rule_neighbor = RuleChainNode(
            id="rule-neighbor",
            condition="Если продажа облагается НДС",
            consequence="Применить базовую ставку из источника",
            literal_ids=("lit-neighbor",),
            version=1,
            status=NodeStatus.VERIFIED,
        )
        store.upsert_literal(lit_target)
        store.upsert_literal(lit_neighbor)
        store.upsert_rule_chain(rule_target)
        store.upsert_rule_chain(rule_neighbor)

        # LLM intentionally tries to paste literal content into rule consequence AND invalidates lit-old
        llm_payload = json.dumps(
            {
                "literals": [
                    {
                        "key": "inv_pilot",
                        "content": "__INVALIDATED__",
                        "topic": "tax",
                        "source": "repeal_r1.md",
                        "conflicts_with_id": "lit-old",
                        "conflict_resolution": "INVALIDATED",
                        "revision_reason": "Пилотная льгота отменена",
                    },
                    {
                        "key": "new_cap",
                        "content": "Максимальный вычет для стартапов = 1000000 руб",
                        "topic": "tax",
                        "source": "startup_r1.md",
                    },
                ],
                "rules": [
                    {
                        "key": "r_cap",
                        "subject_x": "заявитель является стартапом",
                        "condition_y": "подана отчётность в срок",
                        "consequence_z": "Действует Максимальный вычет для стартапов = 1000000 руб",
                        "exceptions_w": ["Кроме аффилированных холдингов"],
                        "literal_keys": ["new_cap"],
                    }
                ],
            },
            ensure_ascii=False,
        )

        sleep = SleepStage(MockLLMClient(default_response=llm_payload), store)
        ep = PredictionEpisode(
            episode_id="ep-r1",
            input_text="Действует ли пилотная льгота и каков вычет для стартапов?",
            model_expectation="Льгота 25%",
            actual_reference="Пилотная льгота отменена, вычет 1000000 руб",
            prediction_error=0.95,
            context_tags=("topic:tax",),
        )
        res = sleep.consolidate([ep], round_index=1)

        # lit-old and rule-old transitioned CONTESTED -> INVALIDATED
        self.assertEqual(store.get_literal("lit-old").status, NodeStatus.INVALIDATED)
        self.assertEqual(store.get_rule_chain("rule-old").status, NodeStatus.INVALIDATED)
        self.assertEqual(res.conflict_resolutions[0].transitions, (NodeStatus.CONTESTED, NodeStatus.INVALIDATED))

        # Neighbor nodes untouched
        self.assertEqual(store.get_literal("lit-neighbor"), lit_neighbor)
        self.assertEqual(store.get_rule_chain("rule-neighbor"), rule_neighbor)

        # Assembled rule uses "Если X при условии Y" and sanitized literal duplication
        self.assertEqual(len(res.created_rule_ids), 1)
        created_rule = store.get_rule_chain(res.created_rule_ids[0])
        assert created_rule is not None
        self.assertTrue(created_rule.condition.startswith("Если заявитель является стартапом при условии"))
        self.assertNotIn("Максимальный вычет для стартапов = 1000000 руб", created_rule.consequence)
        self.assertEqual(created_rule.exceptions, ("Кроме аффилированных холдингов",))
        store.validate_integrity()


if __name__ == "__main__":
    unittest.main()
