"""Unit tests for the SoupMLXLoRABaseline wrapper, soup.yaml generation, and JSONL preparation."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from baselines.interfaces import CommandExecutionResult, LoRASFTConfig
from baselines.lora_sft import (
    SoupMLXLoRABaseline,
    resolve_mlx_model_name,
)
from data.generator import ThematicRoundGenerator
from loop.llm import MockLLMClient


class TestLoRASFTBaseline(unittest.TestCase):
    def test_config_validation_and_model_alias_resolution(self) -> None:
        self.assertEqual(
            resolve_mlx_model_name("gemma4:e4b"),
            "lmstudio-community/gemma-4-E4B-it-MLX-4bit",
        )
        self.assertEqual(
            resolve_mlx_model_name("lmstudio-community/gemma-4-E4B-it-MLX-4bit"),
            "lmstudio-community/gemma-4-E4B-it-MLX-4bit",
        )

        with self.assertRaises(ValueError):
            LoRASFTConfig(lora_rank=0)
        with self.assertRaises(ValueError):
            LoRASFTConfig(epochs=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LoRASFTConfig(backend="pytorch")
        with self.assertRaises(ValueError):
            LoRASFTConfig(jsonl_format="csv")
        with self.assertRaises(ValueError):
            LoRASFTConfig(learning_rate=-1e-4)
        with self.assertRaises(ValueError):
            LoRASFTConfig(quantization="2bit")
        with self.assertRaises(ValueError):
            LoRASFTConfig(val_split=0.8)

    def test_prepare_dataset_and_dry_run_mlx_and_soup(self) -> None:
        gen = ThematicRoundGenerator(seed=42, cases_per_stratum=40)
        r1_samples = gen.generate_round(0)
        r2_samples = gen.generate_round(1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            adapter_root = Path(tmp_dir) / "adapters"
            # 1. MLX backend in dry_run mode, messages JSONL
            mlx_cfg = LoRASFTConfig(
                model_name="gemma4:e4b",
                backend="mlx",
                lora_rank=16,
                epochs=4,
                batch_size=4,
                adapter_output_dir=str(adapter_root / "mlx"),
                dry_run=True,
                jsonl_format="messages",
            )
            mlx_baseline = SoupMLXLoRABaseline(mlx_cfg)
            r1_jsonl = mlx_baseline.prepare_dataset(
                r1_samples,
                str(Path(tmp_dir) / "r1_messages.jsonl"),
            )
            lines = Path(r1_jsonl).read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), len(r1_samples))
            first_obj = json.loads(lines[0])
            self.assertEqual(first_obj["messages"][0]["role"], "user")
            self.assertEqual(first_obj["messages"][1]["content"], r1_samples[0].expected_answer)
            self.assertNotIn("metadata", first_obj)

            train_r1 = mlx_baseline.train_round(r1_jsonl, round_index=0)
            self.assertTrue(train_r1.dry_run)
            self.assertEqual(train_r1.lora_rank, 16)
            self.assertEqual(train_r1.epochs, 4)
            self.assertEqual(train_r1.train_samples, len(r1_samples))
            self.assertIn("mlx_lm.lora", train_r1.command)
            self.assertIn("lmstudio-community/gemma-4-E4B-it-MLX-4bit", train_r1.command)
            self.assertIn("16", train_r1.command)
            manifest = json.loads(
                (Path(train_r1.adapter_path) / "dry_run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["dry_run"])
            self.assertEqual(manifest["lora_rank"], 16)
            self.assertEqual(manifest["epochs"], 4)

            pred = mlx_baseline.predict("Тест?", adapter_path=train_r1.adapter_path)
            self.assertIn("DRY_RUN", pred)

            # 2. soup-cli backend in dry_run mode, soup.yaml + prompt_completion JSONL
            soup_cfg = LoRASFTConfig(
                model_name="gemma4:e4b",
                backend="soup",
                soup_cli_bin="soup-cli",
                lora_rank=4,
                epochs=1,
                adapter_output_dir=str(adapter_root / "soup"),
                dry_run=True,
                jsonl_format="prompt_completion",
            )
            soup_baseline = SoupMLXLoRABaseline(soup_cfg)
            r2_jsonl = soup_baseline.prepare_dataset(
                r2_samples,
                str(Path(tmp_dir) / "r2_pc.jsonl"),
            )
            pc_obj = json.loads(Path(r2_jsonl).read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("prompt", pc_obj)
            self.assertIn("completion", pc_obj)

            train_r2 = soup_baseline.train_round(
                r2_jsonl,
                round_index=1,
                resume_adapter_path=train_r1.adapter_path,
            )
            self.assertEqual(train_r2.command[0], "soup-cli")
            self.assertIn("train", train_r2.command)
            self.assertIn("--config", train_r2.command)
            self.assertIn("--yes", train_r2.command)
            self.assertIn("--resume", train_r2.command)
            assert train_r2.config_path is not None
            soup_yaml = Path(train_r2.config_path).read_text(encoding="utf-8")
            self.assertIn('base: "lmstudio-community/gemma-4-E4B-it-MLX-4bit"', soup_yaml)
            self.assertIn('backend: "mlx"', soup_yaml)
            self.assertIn("r: 4", soup_yaml)
            self.assertIn("epochs: 1", soup_yaml)

    def test_validate_dataset_and_non_dry_run_with_mock_runner(self) -> None:
        gen = ThematicRoundGenerator(seed=42, cases_per_stratum=40)
        r1_samples = gen.generate_round(0)[:8]
        recorded_commands: list[tuple[str, ...]] = []

        def ok_runner(cmd: tuple[str, ...] | list[str]) -> CommandExecutionResult:
            recorded_commands.append(tuple(cmd))
            return CommandExecutionResult(
                returncode=0,
                stdout="Iter 10: Train loss 0.812\nIter 20: Train loss 0.345\n",
                stderr="",
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            cfg = LoRASFTConfig(
                model_name="gemma4:e4b",
                backend="soup",
                soup_cli_bin="soup",
                lora_rank=4,
                epochs=1,
                batch_size=2,
                adapter_output_dir=str(Path(tmp_dir) / "adapters"),
                dry_run=False,
            )
            mock_client = MockLLMClient(default_response="adapted answer")
            baseline = SoupMLXLoRABaseline(
                cfg,
                command_runner=ok_runner,
                inference_client=mock_client,
            )
            ds_path = baseline.prepare_dataset(r1_samples, str(Path(tmp_dir) / "train.jsonl"))
            val_res = baseline.validate_dataset(ds_path)
            self.assertEqual(val_res.returncode, 0)
            self.assertIn("validate", recorded_commands[0])
            self.assertIn("chatml", recorded_commands[0])

            result = baseline.train_round(ds_path, round_index=0)
            self.assertFalse(result.dry_run)
            self.assertEqual(len(recorded_commands), 2)
            self.assertIn("train", recorded_commands[1])
            self.assertIn("--yes", recorded_commands[1])
            self.assertAlmostEqual(result.train_loss or 0.0, 0.345)
            self.assertEqual(baseline.predict("q", adapter_path=result.adapter_path), "adapted answer")

            failing = SoupMLXLoRABaseline(
                cfg,
                command_runner=lambda _: CommandExecutionResult(returncode=2, stderr="oom"),
            )
            with self.assertRaises(RuntimeError):
                failing.train_round(ds_path, round_index=0)


if __name__ == "__main__":
    unittest.main()
