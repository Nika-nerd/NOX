"""LoRA SFT baseline wrapper using soup-cli / MLX for gemma4:e4b with dry-run support."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import math
from pathlib import Path
import re
import subprocess
import time

from baselines.interfaces import (
    CommandExecutionResult,
    LoRASFTBaseline,
    LoRASFTConfig,
    LoRATrainResult,
)
from data.interfaces import RoundSample
from loop.interfaces import ModelInferenceClient
from loop.llm import MLXLocalClient

_LOSS_RE = re.compile(r"(?:train[_\s]+loss|loss)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def _default_command_runner(command: Sequence[str]) -> CommandExecutionResult:
    proc = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        check=False,
    )
    return CommandExecutionResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def _extract_train_loss(stdout: str, stderr: str) -> float | None:
    combined = f"{stdout}\n{stderr}"
    matches = _LOSS_RE.findall(combined)
    if not matches:
        return None
    return float(matches[-1])


class SoupMLXLoRABaseline(LoRASFTBaseline):
    """LoRA SFT baseline wrapper invoking soup-cli / MLX with configurable rank, epochs, and dry-run."""

    def __init__(
        self,
        config: LoRASFTConfig | None = None,
        *,
        command_runner: Callable[[Sequence[str]], CommandExecutionResult] | None = None,
        inference_client: ModelInferenceClient | None = None,
    ) -> None:
        self.config = config or LoRASFTConfig()
        self._command_runner = command_runner or _default_command_runner
        self._inference_client = inference_client

    def prepare_dataset(self, samples: Sequence[RoundSample], output_path: str) -> str:
        if not samples:
            raise ValueError("samples must not be empty when preparing an SFT dataset")

        lines: list[str] = []
        for idx, sample in enumerate(samples):
            if not isinstance(sample, RoundSample):
                raise ValueError(
                    f"samples[{idx}] must be a RoundSample, got {type(sample).__name__}"
                )
            metadata = {
                "sample_id": sample.sample_id,
                "round_index": sample.round_index,
                "topic": sample.topic,
                "is_revision": sample.is_revision,
                "supersedes_id": sample.supersedes_id,
            }
            if self.config.jsonl_format == "messages":
                record = {
                    "messages": [
                        {"role": "user", "content": sample.prompt},
                        {"role": "assistant", "content": sample.expected_answer},
                    ],
                    "metadata": metadata,
                }
            else:
                record = {
                    "prompt": sample.prompt,
                    "completion": sample.expected_answer,
                    "metadata": metadata,
                }
            lines.append(json.dumps(record, ensure_ascii=False))

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(target)

    def build_train_command(
        self,
        dataset_path: str,
        round_index: int,
        *,
        adapter_path: str,
        train_samples: int,
        resume_adapter_path: str | None = None,
    ) -> tuple[str, ...]:
        steps_per_epoch = max(1, math.ceil(train_samples / self.config.batch_size))
        effective_iters = max(1, steps_per_epoch * self.config.epochs)

        if self.config.backend in ("soup", "soup-cli"):
            cmd = [
                self.config.soup_cli_bin,
                "train",
                "--backend",
                "mlx",
                "--model",
                self.config.model_name,
                "--data",
                dataset_path,
                "--output",
                adapter_path,
                "--lora-r",
                str(self.config.lora_rank),
                "--lora-alpha",
                str(self.config.lora_alpha),
                "--epochs",
                str(self.config.epochs),
                "--batch-size",
                str(self.config.batch_size),
                "--lr",
                str(self.config.learning_rate),
            ]
            if resume_adapter_path:
                cmd.extend(["--resume-adapter", resume_adapter_path])
            return tuple(cmd)

        cmd = [
            self.config.mlx_python_bin,
            "-m",
            "mlx_lm.lora",
            "--model",
            self.config.model_name,
            "--train",
            "--data",
            dataset_path,
            "--adapter-path",
            adapter_path,
            "--batch-size",
            str(self.config.batch_size),
            "--iters",
            str(effective_iters),
            "--learning-rate",
            str(self.config.learning_rate),
            "--lora-rank",
            str(self.config.lora_rank),
            "--lora-alpha",
            str(self.config.lora_alpha),
        ]
        if resume_adapter_path:
            cmd.extend(["--resume-adapter-file", resume_adapter_path])
        return tuple(cmd)

    def _count_valid_jsonl_records(self, dataset_path: str) -> int:
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
        raw_lines = [
            line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() != ""
        ]
        if not raw_lines:
            raise ValueError(f"Dataset file is empty: {dataset_path}")
        for idx, line in enumerate(raw_lines):
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"Line {idx + 1} in {dataset_path} must be a JSON object")
        return len(raw_lines)

    def train_round(
        self,
        dataset_path: str,
        round_index: int,
        *,
        dry_run: bool | None = None,
        resume_adapter_path: str | None = None,
    ) -> LoRATrainResult:
        if isinstance(round_index, bool) or not isinstance(round_index, int) or round_index < 0:
            raise ValueError(f"round_index must be a non-negative int, got {round_index!r}")

        train_samples = self._count_valid_jsonl_records(dataset_path)
        effective_dry_run = self.config.dry_run if dry_run is None else dry_run
        adapter_dir = (
            Path(self.config.adapter_output_dir)
            / f"round_{round_index}_r{self.config.lora_rank}_e{self.config.epochs}"
        )
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = str(adapter_dir)

        command = self.build_train_command(
            dataset_path,
            round_index,
            adapter_path=adapter_path,
            train_samples=train_samples,
            resume_adapter_path=resume_adapter_path,
        )

        start = time.perf_counter()
        if effective_dry_run:
            manifest = {
                "dry_run": True,
                "model_name": self.config.model_name,
                "backend": self.config.backend,
                "round_index": round_index,
                "dataset_path": dataset_path,
                "train_samples": train_samples,
                "lora_rank": self.config.lora_rank,
                "lora_alpha": self.config.lora_alpha,
                "epochs": self.config.epochs,
                "batch_size": self.config.batch_size,
                "learning_rate": self.config.learning_rate,
                "resume_adapter_path": resume_adapter_path,
                "command": list(command),
            }
            (adapter_dir / "dry_run_manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            elapsed = time.perf_counter() - start
            return LoRATrainResult(
                adapter_path=adapter_path,
                round_index=round_index,
                train_samples=train_samples,
                wall_time_sec=elapsed,
                train_loss=None,
                command=command,
                dry_run=True,
                epochs=self.config.epochs,
                lora_rank=self.config.lora_rank,
                stdout="dry_run",
                stderr="",
            )

        exec_result = self._command_runner(command)
        elapsed = time.perf_counter() - start
        if exec_result.returncode != 0:
            raise RuntimeError(
                f"LoRA SFT training command failed with exit code {exec_result.returncode}: "
                f"{exec_result.stderr.strip() or exec_result.stdout.strip()}"
            )
        return LoRATrainResult(
            adapter_path=adapter_path,
            round_index=round_index,
            train_samples=train_samples,
            wall_time_sec=elapsed,
            train_loss=_extract_train_loss(exec_result.stdout, exec_result.stderr),
            command=command,
            dry_run=False,
            epochs=self.config.epochs,
            lora_rank=self.config.lora_rank,
            stdout=exec_result.stdout,
            stderr=exec_result.stderr,
        )

    def predict(self, prompt: str, adapter_path: str | None = None) -> str:
        if self._inference_client is not None:
            return self._inference_client.predict(prompt)
        if self.config.dry_run:
            return f"[DRY_RUN:{self.config.model_name}|adapter={adapter_path}] {prompt[:80]}"
        client = MLXLocalClient(
            model_id=self.config.model_name,
            adapter_path=adapter_path,
        )
        return client.predict(prompt)
