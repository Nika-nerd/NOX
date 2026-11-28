"""Unit tests for the unified 4-stratum ThematicRoundGenerator."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from data.generator import ThematicRoundGenerator
from data.interfaces import RoundSample, StratumTopic


class TestThematicRoundGenerator(unittest.TestCase):
    def test_starter_control_benchmark_40_60_80_cases_per_stratum(self) -> None:
        expected_topics = {t.value for t in StratumTopic}
        for count in (40, 60, 80):
            with self.subTest(cases_per_stratum=count):
                gen = ThematicRoundGenerator(seed=42, cases_per_stratum=count)
                dataset = gen.generate_benchmark()
                summary = dataset.summary()

                self.assertEqual(summary["total"], 4 * count)
                self.assertEqual(set(summary["per_topic"].keys()), expected_topics)

                all_samples = dataset.all_samples()
                self.assertEqual(len(all_samples), 4 * count)
                # Global sample_id and prompt uniqueness
                self.assertEqual(len({s.sample_id for s in all_samples}), len(all_samples))

                r1_by_id = {s.sample_id: s for s in dataset.round_1}
                for topic in expected_topics:
                    splits = dataset.by_topic(topic)
                    r1 = splits["round_1"]
                    r2 = splits["round_2"]
                    test_slice = splits["test"]
                    combined = (*r1, *r2, *test_slice)

                    self.assertEqual(len(combined), count)
                    self.assertGreater(len(r1), 0)
                    self.assertGreater(len(r2), 0)
                    self.assertGreater(len(test_slice), 0)

                    # Required ingredients in every stratum
                    self.assertTrue(any("has_exception" in s.context_tags for s in r1))
                    self.assertTrue(any("kind:literal" in s.context_tags for s in r1))
                    self.assertTrue(any("kind:routine_noise" in s.context_tags for s in r1))
                    self.assertTrue(any("kind:routine_noise" in s.context_tags for s in r2))
                    self.assertTrue(any("ood" in s.context_tags for s in test_slice))

                    revisions = [s for s in r2 if s.is_revision]
                    self.assertGreaterEqual(len(revisions), 2)
                    for rev in revisions:
                        self.assertIsNotNone(rev.supersedes_id)
                        assert rev.supersedes_id is not None
                        self.assertIn(rev.supersedes_id, r1_by_id)
                        orig = r1_by_id[rev.supersedes_id]
                        self.assertEqual(orig.topic, topic)
                        self.assertNotEqual(orig.expected_answer, rev.expected_answer)

                    # Every sample has non-empty prompt, answer, and exact_fragments
                    for sample in combined:
                        self.assertTrue(sample.prompt.strip())
                        self.assertTrue(sample.expected_answer.strip())
                        self.assertGreaterEqual(len(sample.exact_fragments), 1)

    def test_determinism_generate_round_and_save_jsonl(self) -> None:
        gen_a = ThematicRoundGenerator(seed=123, cases_per_stratum=60)
        gen_b = ThematicRoundGenerator(seed=123, cases_per_stratum=60)
        self.assertEqual(gen_a.generate_benchmark(), gen_b.generate_benchmark())

        self.assertEqual(len(gen_a.generate_round(0)), 4 * 24)
        self.assertEqual(len(gen_a.generate_round(1)), 4 * 18)
        self.assertEqual(len(gen_a.generate_round(2)), 4 * 18)

        stratum = gen_a.generate_stratum("news", 0)
        self.assertEqual(stratum.topic, "news")
        self.assertGreater(len(stratum.literal_seeds), 0)

        with self.assertRaises(ValueError):
            gen_a.generate_round(3)
        with self.assertRaises(ValueError):
            gen_a.generate_stratum("unknown", 0)
        with self.assertRaises(ValueError):
            ThematicRoundGenerator(cases_per_stratum=8)

        dataset = gen_a.generate_benchmark()
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = dataset.save_jsonl(tmp_dir)
            r1_lines = Path(paths["round_1"]).read_text(encoding="utf-8").splitlines()
            r2_lines = Path(paths["round_2"]).read_text(encoding="utf-8").splitlines()
            test_lines = Path(paths["test"]).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(r1_lines), len(dataset.round_1))
            self.assertEqual(len(r2_lines), len(dataset.round_2))
            self.assertEqual(len(test_lines), len(dataset.test_slice))
            reconstructed = RoundSample.from_dict(json.loads(r1_lines[0]))
            self.assertEqual(reconstructed, dataset.round_1[0])
            summary_json = json.loads(Path(paths["summary"]).read_text(encoding="utf-8"))
            self.assertEqual(summary_json["total"], 240)


if __name__ == "__main__":
    unittest.main()
