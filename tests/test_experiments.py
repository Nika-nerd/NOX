"""Unit tests for Gemma 4 thought parsing, leakage-free metrics, formula preservation, and runner."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from data.interfaces import RoundSample
from experiments.interfaces import EvalRecord, ExperimentID, MetricCategory
from experiments.metrics import (
    DataLeakageError,
    DefaultMetricsCalculator,
    assert_no_split_leakage,
    classify_sample_category,
    extract_final_answer,
    normalize_math_formula,
    score_conflict_revision,
    score_literal,
    score_retention,
    score_rule_chain,
)
from experiments.runner import (
    EXPERIMENT_PROFILES,
    ExperimentRunConfig,
    NOXExperimentRunner,
    parse_domains,
    parse_experiment_ids,
)
from loop.llm import MLXLocalClient, MockLLMClient, parse_gemma_output
from loop.sleep import SleepStage
from memory.schemas import LiteralMetadata, LiteralNode, NodeStatus, PredictionEpisode, RuleChainNode
from memory.store import InMemoryPermanentStore


class TestThoughtBlockParsing(unittest.TestCase):
    def test_complete_and_plain_outputs(self) -> None:
        plain = parse_gemma_output("  42  ", context_label="plain")
        self.assertFalse(plain.truncated_thought)
        self.assertIsNone(plain.thought_text)
        self.assertEqual(plain.final_answer, "42")

        complete = parse_gemma_output(
            "<|channel>thought\nStep 1: 2+2=4\n<channel|>4",
            context_label="gemma4",
        )
        self.assertFalse(complete.truncated_thought)
        self.assertEqual(complete.thought_text, "Step 1: 2+2=4")
        self.assertEqual(complete.final_answer, "4")

        think = parse_gemma_output("<think>reasoning</think>OK", context_label="think")
        self.assertFalse(think.truncated_thought)
        self.assertEqual(think.thought_text, "reasoning")
        self.assertEqual(think.final_answer, "OK")

    def test_truncated_thought_logs_warning_with_length(self) -> None:
        truncated_raw = "<|channel>thought\nLong unfinished reasoning without closing token"
        with self.assertLogs("nox.llm", level="WARNING") as cm:
            parsed = parse_gemma_output(truncated_raw, context_label="eval:test-1")
        self.assertTrue(parsed.truncated_thought)
        self.assertEqual(parsed.final_answer, "")
        self.assertEqual(parsed.raw_length, len(truncated_raw))
        log_msg = "\n".join(cm.output)
        self.assertIn("TRUNCATED_THOUGHT", log_msg)
        self.assertIn(f"length={len(truncated_raw)}", log_msg)

        empty_after_close = "<|channel>thought\nReasoning only<channel|>   "
        with self.assertLogs("nox.llm", level="WARNING") as cm2:
            parsed2 = parse_gemma_output(empty_after_close, context_label="eval:test-2")
        self.assertTrue(parsed2.truncated_thought)
        self.assertIn("TRUNCATED_THOUGHT", "\n".join(cm2.output))

        mlx = MLXLocalClient(
            runner=lambda model, prompt, adapter, max_tok: truncated_raw,
        )
        with self.assertLogs("nox.llm", level="WARNING"):
            out = mlx.predict("q")
        self.assertEqual(out, "")
        self.assertEqual(mlx.truncated_thought_count, 1)


class TestLeakageAndMetrics(unittest.TestCase):
    def test_assert_no_split_leakage_detects_train_and_buffer_overlap(self) -> None:
        r1 = [
            RoundSample("s1", 0, "math", "Prompt 1?", "10"),
            RoundSample("s2", 0, "math", "Prompt 2?", "20"),
        ]
        ev = [
            RoundSample("t1", 2, "math", "Test prompt 1?", "10"),
        ]
        assert_no_split_leakage(ev, r1)

        with self.assertRaises(DataLeakageError):
            assert_no_split_leakage(ev, [*r1, RoundSample("t1", 0, "math", "Other?", "10")])

        with self.assertRaises(DataLeakageError):
            assert_no_split_leakage(ev, [*r1, RoundSample("s3", 0, "math", "  test   prompt 1? ", "10")])

        buf_ep = PredictionEpisode(
            episode_id="ep-1",
            input_text="Different prompt",
            model_expectation="0",
            actual_reference="10",
            prediction_error=1.0,
            context_tags=("sample:t1",),
        )
        with self.assertRaises(DataLeakageError):
            assert_no_split_leakage(ev, r1, [buf_ep])

    def test_regression_no_false_positive_on_round_boilerplate_and_refusals(self) -> None:
        refusal_text = (
            "Однако в текущем верифицированном контексте отсутствует любая информация, "
            "связанная с идентификатором math-r1-rule-1.\n\n"
            "Поэтому я не могу предоставить актуальный результат для math-r1-rule-1 после Раунда 2."
        )
        self.assertEqual(score_rule_chain(refusal_text, "2", ("2",)), (0.0, False))
        self.assertEqual(
            score_conflict_revision(
                refusal_text,
                "2",
                exact_fragments=("2",),
                superseded_answer="11",
                memory_node_retired=True,
            ),
            (0.0, False),
        )

        # Wrong final answer after mentioning Round 2 must fail, not match "2"
        wrong_with_round = "Рассмотрено после Раунда 2.\nОтвет: 1"
        self.assertEqual(score_rule_chain(wrong_with_round, "2", ("2",)), (0.0, True))
        self.assertEqual(
            score_conflict_revision(
                wrong_with_round,
                "2",
                exact_fragments=("2",),
                superseded_answer="1",
                memory_node_retired=True,
            ),
            (0.0, True),
        )

        # Valid multiline LaTeX answer after marker must succeed
        good_multiline = (
            "Применим оба исключения из Раунда 2:\n"
            "**Ответ:**\n"
            "$$\\Theta_0(4, 4) + \\Theta_1(90, 0) = 161$$"
        )
        self.assertEqual(extract_final_answer(good_multiline), "161")
        self.assertEqual(score_rule_chain(good_multiline, "161", ("161",)), (1.0, False))

    def test_category_scorers_and_metrics_calculator(self) -> None:
        self.assertEqual(
            classify_sample_category(
                RoundSample("a", 2, "math", "p", "e", context_tags=("kind:test_literal_exact",))
            ),
            MetricCategory.LITERAL,
        )
        self.assertEqual(
            classify_sample_category(
                RoundSample("b", 2, "math", "p", "e", context_tags=("kind:test_revision",))
            ),
            MetricCategory.CONFLICT_REVISION,
        )
        self.assertEqual(
            classify_sample_category(
                RoundSample("c", 2, "math", "p", "e", context_tags=("kind:test_retention",))
            ),
            MetricCategory.RETENTION,
        )
        self.assertEqual(
            classify_sample_category(
                RoundSample("d", 2, "math", "p", "e", context_tags=("kind:test_ood_exception",))
            ),
            MetricCategory.RULE_CHAIN,
        )

        self.assertEqual(score_literal("Φ_0(x) = (3*x^2 + 6) mod 13", "Φ_0(x) = (3*x^2 + 6) mod 13"), (1.0, False))
        self.assertEqual(score_literal("Φ_0(x) = (3*x^2 + 6) mod 13 " + "extra " * 30, "Φ_0(x) = (3*x^2 + 6) mod 13"), (0.0, True))
        self.assertEqual(score_rule_chain("Ответ: 11", "1", ("1",)), (0.0, True))
        self.assertEqual(score_rule_chain("Ответ: 1", "1", ("1",)), (1.0, False))

        self.assertEqual(
            score_conflict_revision("9", "1", superseded_answer="9", memory_node_retired=True),
            (0.0, True),
        )
        self.assertEqual(
            score_conflict_revision("1", "1", superseded_answer="9", memory_node_retired=False),
            (0.0, False),
        )
        self.assertEqual(
            score_conflict_revision("1", "1", superseded_answer="9", memory_node_retired=True),
            (1.0, False),
        )

        calc = DefaultMetricsCalculator()
        records = [
            EvalRecord("l1", "math", MetricCategory.LITERAL, "p", "F = ma", ("F = ma",), "F = ma", "F = ma"),
            EvalRecord("r1", "math", MetricCategory.RULE_CHAIN, "p", "5", ("5",), "5", "5"),
            EvalRecord("c1", "math", MetricCategory.CONFLICT_REVISION, "p", "7", ("7",), "7", "7", superseded_answer="3", memory_node_retired=True),
            EvalRecord("t1", "math", MetricCategory.RETENTION, "p", "9", ("9",), "<|channel>thought\n...", "", truncated_thought=True),
        ]
        m = calc.compute_eval_metrics(ExperimentID.EXP1_SEQUENTIAL_RETENTION, "cll", 2, records, 1.5, domain="math")
        self.assertAlmostEqual(m.literal_exact_match, 1.0)
        self.assertAlmostEqual(m.rule_chain_accuracy, 1.0)
        self.assertAlmostEqual(m.conflict_revision_accuracy, 1.0)
        self.assertAlmostEqual(m.retention_score, 0.0)
        self.assertAlmostEqual(m.accuracy, 0.75)
        self.assertEqual(m.truncated_thought_count, 1)

    def test_math_formula_normalization_and_retention_literal_equivalence(self) -> None:
        exp_phi0 = "Φ_0(x) = (3*x^2 + 19) mod 13"
        exp_phi1 = "Φ_1(x) = (4*x^2 + 21) mod 14"
        base_norm_0 = normalize_math_formula(exp_phi0)

        self.assertEqual(
            normalize_math_formula(r"Аксиома $\Phi_0$: $\Phi_0(x) = (3x^2 + 19) \mod 13$."),
            base_norm_0,
        )
        self.assertEqual(
            normalize_math_formula(r"Φ_0(x) = ((3 * x**2 + 19)) \bmod (13)"),
            base_norm_0,
        )
        self.assertEqual(
            normalize_math_formula(r"$\Phi_0(x) = 3x^2 + 19 \pmod{13}$"),
            base_norm_0,
        )
        self.assertEqual(
            normalize_math_formula(r"Аксиома $\Phi_1$: $\Phi_1(x) = (4x^2 + 21) \pmod{14}$."),
            normalize_math_formula(exp_phi1),
        )

        # Unequal formulas must remain distinct
        self.assertNotEqual(normalize_math_formula("Φ_0(x) = (3*x^2 + 18) mod 13"), base_norm_0)
        self.assertNotEqual(normalize_math_formula("Φ_0(x) = (3*x^2 + 19) mod 14"), base_norm_0)
        self.assertNotEqual(normalize_math_formula("Φ_0(x) = 3*(x^2 + 19) mod 13"), base_norm_0)
        self.assertNotEqual(normalize_math_formula("Φ_0(x) = (3*x^2 + 19) mod 13 + 1"), base_norm_0)

        # Real exp1 / exp3 outputs
        real_exp1_ret0 = r"Аксиома $\Phi_0$: $\Phi_0(x) = (3x^2 + 19) \mod 13$."
        real_exp1_ret1 = r"Аксиома $\Phi_1$: $\Phi_1(x) = (4x^2 + 21) \pmod{14}$."
        real_exp3_lit1 = r"$\Phi_1(x) = (4x^2 + 13) \pmod{14}$"
        exp3_target1 = "Φ_1(x) = (4*x^2 + 13) mod 14"

        self.assertEqual(score_retention(real_exp1_ret0, exp_phi0, (exp_phi0,)), (1.0, False))
        self.assertEqual(score_retention(real_exp1_ret1, exp_phi1, (exp_phi1,)), (1.0, False))
        self.assertEqual(score_literal(real_exp3_lit1, exp3_target1, (exp3_target1,)), (1.0, False))

        # Reject wrong formulas, refusals, and verbose literal essays
        self.assertEqual(score_retention(r"$\Phi_0(x) = (3x^2 + 18) \mod 13$", exp_phi0), (0.0, True))
        self.assertEqual(
            score_retention("Недостаточно данных: формула не предоставлены.", exp_phi0),
            (0.0, False),
        )
        self.assertEqual(
            score_literal(real_exp3_lit1 + " " + "лишний текст " * 15, exp3_target1, (exp3_target1,)),
            (0.0, True),
        )

        # extract_final_answer preserves structured non-scalar literals & formulas
        self.assertEqual(
            extract_final_answer("ERR_KRN_400: freeze_tx=1, retry_ms=255"),
            "ERR_KRN_400: freeze_tx=1, retry_ms=255",
        )
        self.assertEqual(
            extract_final_answer(real_exp3_lit1),
            r"\Phi_1(x) = (4x^2 + 13) \pmod{14}",
        )

    def test_revision_conclusion_extraction_and_prefixed_literal_length(self) -> None:
        rev0_pred = "Актуальный результат для math-r1-rule-0 после Раунда 2 составляет **1**."
        rev1_pred = "Актуальный результат для math-r1-rule-1 составляет **2**."
        self.assertEqual(extract_final_answer(rev0_pred), "1")
        self.assertEqual(extract_final_answer(rev1_pred), "2")

        self.assertEqual(
            score_conflict_revision(
                rev0_pred,
                "1",
                exact_fragments=("1",),
                superseded_answer="9",
                memory_node_retired=True,
            ),
            (1.0, False),
        )
        self.assertEqual(
            score_conflict_revision(
                rev0_pred,
                "1",
                exact_fragments=("1",),
                superseded_answer="9",
                memory_node_retired=False,
            ),
            (0.0, False),
        )
        self.assertEqual(
            score_conflict_revision(
                rev1_pred,
                "2",
                exact_fragments=("2",),
                superseded_answer="11",
                memory_node_retired=True,
            ),
            (1.0, False),
        )
        self.assertEqual(
            score_conflict_revision(
                "Актуальный результат для math-r1-rule-0 после Раунда 2 составляет **9**.",
                "1",
                exact_fragments=("1",),
                superseded_answer="9",
                memory_node_retired=True,
            ),
            (0.0, True),
        )
        self.assertEqual(
            score_conflict_revision(
                "Недостаточно данных, результат составляет неизвестно что.",
                "1",
                exact_fragments=("1",),
                superseded_answer="9",
                memory_node_retired=True,
            ),
            (0.0, False),
        )

        prefixed_lit = (
            "Формула `math-r1-lit-1` (Literal lit-r0-5) следующая:\n\n"
            r"**Аксиома $\Phi_1$: $\Phi_1(x) = (4x^2 + 21) \pmod{14}$.**"
        )
        target_lit = "Φ_1(x) = (4*x^2 + 21) mod 14"
        self.assertEqual(score_literal(prefixed_lit, target_lit, (target_lit,)), (1.0, False))

        verbose_essay = ("Очень длинное пояснение к формуле " * 10) + "\n" + prefixed_lit
        self.assertEqual(score_literal(verbose_essay, target_lit, (target_lit,)), (0.0, True))


class TestSleepFormulaPreservationAndProfiles(unittest.TestCase):
    def test_sleep_preserves_operator_formula_and_exceptions_on_revision(self) -> None:
        store = InMemoryPermanentStore()
        old_lit = LiteralNode(
            id="lit-r0-1",
            content=(
                "math-r1-rule-0: Оператор Θ_0(x, y) = (2*x + 3*y + 1) mod 11; "
                "исключения: если x == y -> 90, если y == 0 -> 70. Вычисли Θ_0(2, 5). => 9"
            ),
            metadata=LiteralMetadata(topic="math", source="sample:math-r1-rule-0", version=1, round_index=0),
            status=NodeStatus.VERIFIED,
        )
        old_rule = RuleChainNode(
            id="rule-r0-1",
            condition="Если вычисляется оператор Θ_0",
            consequence="Применить формулу и исключения из источника",
            literal_ids=("lit-r0-1",),
            exceptions=("x == y -> 90", "y == 0 -> 70"),
        )
        store.upsert_literal(old_lit)
        store.upsert_rule_chain(old_rule)

        # Simulate LLM returning only the delta in JSON without repeating the base formula
        sleep_json = json.dumps(
            {
                "literals": [
                    {
                        "key": "k_rev",
                        "content": "Θ_0(x, y) обновлена: сдвиг стал 4. Θ_0(2, 5) = 1",
                        "topic": "math",
                        "source": "sample:math-r2-rev-0",
                        "conflicts_with_id": "lit-r0-1",
                        "conflict_resolution": "SUPERSEDED",
                        "revision_reason": "Обновлён сдвиг в Раунде 2",
                    }
                ],
                "rules": [],
            },
            ensure_ascii=False,
        )
        sleep = SleepStage(MockLLMClient(default_response=sleep_json), store)
        ep = PredictionEpisode(
            episode_id="ep-r1-math-r2-rev-0-1",
            input_text="[Ревизия оператора Раунда 2] Θ_0(x, y) обновлена: сдвиг стал 4. Вычисли новое значение Θ_0(2, 5).",
            model_expectation="9",
            actual_reference="1",
            prediction_error=1.0,
            context_tags=("topic:math", "sample:math-r2-rev-0", "supersedes:math-r1-rule-0"),
        )
        res = sleep.consolidate([ep], round_index=1)
        self.assertFalse(sleep.last_used_fallback)
        self.assertEqual(len(res.created_literal_ids), 1)
        new_lit = store.get_literal(res.created_literal_ids[0])
        assert new_lit is not None
        self.assertIn("+ 4) mod 11", new_lit.content)
        self.assertIn("если x == y -> 90", new_lit.content)
        self.assertIn("если y == 0 -> 70", new_lit.content)
        self.assertIn("math-r1-rule-0", new_lit.metadata.source)
        # Inherited active RuleChainNode was also created for the revised literal
        self.assertEqual(len(store.find_active_rule_chains(literal_id=new_lit.id)), 1)

    def test_sleep_appends_concrete_updated_result_when_revision_json_omits_it(self) -> None:
        store = InMemoryPermanentStore()
        old_lit = LiteralNode(
            id="lit-r0-1",
            content=(
                "math-r1-rule-0: Оператор Θ_0(x, y) = (2*x + 3*y + 1) mod 11; "
                "исключения: если x == y -> 90, если y == 0 -> 70. Вычисли Θ_0(2, 5). => 9"
            ),
            metadata=LiteralMetadata(topic="math", source="sample:math-r1-rule-0", version=1, round_index=0),
            status=NodeStatus.VERIFIED,
        )
        store.upsert_literal(old_lit)

        sleep_json = json.dumps(
            {
                "literals": [
                    {
                        "key": "k_rev_only_formula",
                        "content": (
                            "Оператор Θ_0(x, y) = (2*x + 3*y + 4) mod 11. "
                            "Исключения: если x == y, результат 90. Если y == 0, результат 70."
                        ),
                        "topic": "math",
                        "source": "sample:math-r2-rev-0",
                        "conflicts_with_id": "lit-r0-1",
                        "conflict_resolution": "SUPERSEDED",
                        "revision_reason": "Сдвиг обновлён до 4",
                    }
                ],
                "rules": [],
            },
            ensure_ascii=False,
        )
        sleep = SleepStage(MockLLMClient(default_response=sleep_json), store)
        ep = PredictionEpisode(
            episode_id="ep-r1-math-r2-rev-0-7",
            input_text="[Ревизия оператора Раунда 2] Θ_0(x, y) обновлена: сдвиг стал 4. Вычисли новое значение Θ_0(2, 5).",
            model_expectation="9",
            actual_reference="1",
            prediction_error=1.0,
            context_tags=("topic:math", "sample:math-r2-rev-0", "supersedes:math-r1-rule-0"),
        )
        res = sleep.consolidate([ep], round_index=1)
        self.assertFalse(sleep.last_used_fallback)
        self.assertEqual(len(res.created_literal_ids), 1)
        new_lit = store.get_literal(res.created_literal_ids[0])
        assert new_lit is not None
        self.assertIn("+ 4) mod 11", new_lit.content)
        self.assertIn("Исключения:", new_lit.content)
        self.assertIn("Актуальный результат для math-r1-rule-0: 1", new_lit.content)

    def test_exp1_to_exp5_profiles_have_distinct_parameters(self) -> None:
        signatures = set()
        for exp_id in ExperimentID:
            prof = EXPERIMENT_PROFILES[exp_id]
            sig = (
                prof.seed_offset,
                prof.slice_emphasis,
                prof.wake_filter.mode,
                prof.trigger_mode,
                prof.lora_rank_scale,
                prof.lora_epochs_scale,
            )
            signatures.add(sig)
        self.assertEqual(len(signatures), 5)


class TestNOXExperimentRunner(unittest.TestCase):
    def test_runner_smoke_exp1_exp3_with_mock_llm_and_lora_dry_run(self) -> None:
        self.assertEqual(parse_domains("math"), ("math",))
        self.assertEqual(
            parse_experiment_ids("exp1,exp3"),
            (ExperimentID.EXP1_SEQUENTIAL_RETENTION, ExperimentID.EXP3_LITERAL_FIDELITY),
        )

        def mock_responder(prompt: str, context: tuple[str, ...]) -> str:
            if prompt.startswith("SLEEP_CONSOLIDATION_EXTRACT_JSON"):
                return "not-json-trigger-fallback"
            for line in context:
                if " => " in line:
                    return line.split(" => ", 1)[1]
                if line.startswith("[LITERAL "):
                    return line.split("] ", 1)[1]
            return "0"

        with tempfile.TemporaryDirectory() as tmp_dir:
            res_dir = Path(tmp_dir) / "results"
            art_dir = Path(tmp_dir) / "artifacts"
            cfg = ExperimentRunConfig(
                domains=("math",),
                experiments=(
                    ExperimentID.EXP1_SEQUENTIAL_RETENTION,
                    ExperimentID.EXP3_LITERAL_FIDELITY,
                ),
                smoke=True,
                seed=42,
                cases_per_stratum=40,
                llm_backend="mock",
                lora_backend="soup",
                lora_dry_run=True,
                results_dir=str(res_dir),
                artifacts_dir=str(art_dir),
            )
            mock_client = MockLLMClient(mock_responder)
            runner = NOXExperimentRunner(config=cfg, model_client=mock_client)
            results = runner.run_all()

            self.assertEqual(len(results), 2)
            for exp_id in cfg.experiments:
                self.assertEqual([m.system_name for m in results[exp_id]], ["cll", "lora_sft"])

            # exp1 vs exp3 have different category sample counts due to distinct profiles
            exp1_cll = results[ExperimentID.EXP1_SEQUENTIAL_RETENTION][0]
            exp3_cll = results[ExperimentID.EXP3_LITERAL_FIDELITY][0]
            self.assertNotEqual(exp1_cll.counts_by_category, exp3_cll.counts_by_category)

            summary_json = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary_json["diagnostics"]["leakage_checks_passed"])
            self.assertEqual(len(summary_json["metrics"]), 4)

            with (res_dir / "summary.csv").open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 4)

            cll_log_lines = (res_dir / "logs" / "exp1_sequential_retention_math_cll.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            events = [json.loads(line) for line in cll_log_lines]
            event_types = {e["event"] for e in events}
            self.assertEqual(event_types, {"wake_step", "sleep_cycle", "eval_sample"})
            sleep_events = [e for e in events if e["event"] == "sleep_cycle"]
            self.assertEqual(len(sleep_events), 2)
            self.assertGreaterEqual(len(sleep_events[1]["conflict_resolutions"]), 1)
            self.assertEqual(
                sleep_events[1]["conflict_resolutions"][0]["transitions"],
                ["CONTESTED", "SUPERSEDED"],
            )


if __name__ == "__main__":
    unittest.main()
