"""LoRA SFT baseline wrapper using soup-cli / MLX for gemma4:e4b with dry-run support."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
import math
from pathlib import Path
import re
import shutil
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

MODEL_ALIASES: dict[str, str] = {
    "gemma4:e4b": "lmstudio-community/gemma-4-E4B-it-MLX-4bit",
    "gemma4:latest": "lmstudio-community/gemma-4-E4B-it-MLX-4bit",
}

_LOSS_RE = re.compile(r"(?:train[_\s]+loss|loss)\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def resolve_mlx_model_name(model_name: str) -> str:
    """Resolve short aliases like 'gemma4:e4b' to their HuggingFace MLX repo ID."""
    return MODEL_ALIASES.get(model_name.strip(), model_name)


def resolve_soup_bin(soup_cli_bin: str) -> str:
    """Resolve the soup CLI executable path, falling back to local .venv/bin/soup."""
    if soup_cli_bin == "soup" and shutil.which("soup") is None:
        local_venv_soup = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "soup"
        if local_venv_soup.exists():
            return str(local_venv_soup)
    return soup_cli_bin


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


def _yaml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _find_adapter_dir(output_dir: Path) -> Path:
    if (output_dir / "adapters.safetensors").exists() or (output_dir / "adapter_config.json").exists():
        return output_dir
    for marker in ("adapters.safetensors", "adapter_config.json"):
        matches = sorted(output_dir.rglob(marker))
        if matches:
            return matches[0].parent
    return output_dir


def _resolve_resume_adapter_file(resume_adapter_path: str) -> Path:
    target = Path(resume_adapter_path)
    if target.is_file():
        return target
    if target.is_dir():
        candidate = _find_adapter_dir(target) / "adapters.safetensors"
        if candidate.is_file():
            return candidate
    return target


def _format_sft_prompt(sample: RoundSample, *, include_sample_id_prefix: bool) -> str:
    if not include_sample_id_prefix:
        return sample.prompt
    has_sample_id = sample.sample_id in sample.prompt
    has_supersedes = not sample.supersedes_id or sample.supersedes_id in sample.prompt
    if has_sample_id and has_supersedes:
        return sample.prompt
    if sample.is_revision and sample.supersedes_id:
        prefix = f"[{sample.sample_id} | обновление для {sample.supersedes_id}]"
    else:
        prefix = f"[{sample.sample_id}]"
    return f"{prefix} {sample.prompt}"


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
        self._mlx_clients: dict[tuple[str, str | None], MLXLocalClient] = {}

    def _soup_data_format(self) -> str:
        return "chatml" if self.config.jsonl_format == "messages" else "auto"

    def prepare_dataset(self, samples: Sequence[RoundSample], output_path: str) -> str:
        if not samples:
            raise ValueError("samples must not be empty when preparing an SFT dataset")

        lines: list[str] = []
        for idx, sample in enumerate(samples):
            if not isinstance(sample, RoundSample):
                raise ValueError(
                    f"samples[{idx}] must be a RoundSample, got {type(sample).__name__}"
                )
            formatted_prompt = _format_sft_prompt(
                sample,
                include_sample_id_prefix=self.config.include_sample_id_prefix,
            )
            if self.config.jsonl_format == "messages":
                record: dict[str, object] = {
                    "messages": [
                        {"role": "user", "content": formatted_prompt},
                        {"role": "assistant", "content": sample.expected_answer},
                    ]
                }
            else:
                record = {
                    "prompt": formatted_prompt,
                    "completion": sample.expected_answer,
                }
            if self.config.include_metadata:
                record["metadata"] = {
                    "sample_id": sample.sample_id,
                    "round_index": sample.round_index,
                    "topic": sample.topic,
                    "is_revision": sample.is_revision,
                    "supersedes_id": sample.supersedes_id,
                }
            lines.append(json.dumps(record, ensure_ascii=False))

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return str(target)

    def write_soup_config(
        self,
        dataset_path: str,
        adapter_dir: Path,
        *,
        config_path: Path | None = None,
    ) -> str:
        resolved_model = resolve_mlx_model_name(self.config.model_name)
        abs_dataset = str(Path(dataset_path).resolve())
        abs_output = str(adapter_dir.resolve())
        alpha_val: int | float = (
            int(self.config.lora_alpha)
            if float(self.config.lora_alpha).is_integer()
            else float(self.config.lora_alpha)
        )
        yaml_lines = [
            f"base: {_yaml_quote(resolved_model)}",
            'task: "sft"',
            'backend: "mlx"',
            "data:",
            f"  train: {_yaml_quote(abs_dataset)}",
            f"  format: {_yaml_quote(self._soup_data_format())}",
            f"  val_split: {self.config.val_split}",
            "training:",
            f"  epochs: {self.config.epochs}",
            f"  lr: {self.config.learning_rate}",
            f"  batch_size: {self.config.batch_size}",
            f"  gradient_accumulation_steps: {self.config.gradient_accumulation_steps}",
            f"  warmup_ratio: {self.config.warmup_ratio}",
            f"  logging_steps: {self.config.logging_steps}",
            f"  quantization: {_yaml_quote(self.config.quantization)}",
            "  lora:",
            f"    r: {self.config.lora_rank}",
            f"    alpha: {alpha_val}",
            f"    dropout: {self.config.lora_dropout}",
        ]
        if self.config.target_modules:
            yaml_lines.append("    target_modules:")
            for mod in self.config.target_modules:
                yaml_lines.append(f"      - {_yaml_quote(mod)}")
        yaml_lines.append(f"output: {_yaml_quote(abs_output)}")
        target = config_path or (adapter_dir / "soup.yaml")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        return str(target)

    def validate_dataset(self, dataset_path: str) -> CommandExecutionResult:
        abs_dataset = str(Path(dataset_path).resolve())
        soup_bin = resolve_soup_bin(self.config.soup_cli_bin)
        cmd = (
            soup_bin,
            "--no-audit-log",
            "--no-telemetry",
            "data",
            "validate",
            abs_dataset,
            "--format",
            self._soup_data_format(),
            "--min-valid-fraction",
            "1.0",
        )
        result = self._command_runner(cmd)
        if result.returncode != 0:
            raise RuntimeError(
                f"soup data validate failed with exit code {result.returncode}: "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )
        return result

    def build_train_command(
        self,
        dataset_path: str,
        round_index: int,
        *,
        adapter_path: str,
        train_samples: int,
        resume_adapter_path: str | None = None,
        config_path: str | None = None,
    ) -> tuple[str, ...]:
        if self.config.backend in ("soup", "soup-cli"):
            soup_bin = resolve_soup_bin(self.config.soup_cli_bin)
            resolved_cfg = config_path or str(Path(adapter_path) / "soup.yaml")
            cmd: list[str] = [
                soup_bin,
                "--no-audit-log",
                "--no-telemetry",
                "train",
                "--config",
                resolved_cfg,
                "--yes",
            ]
            if resume_adapter_path:
                resume_target = _resolve_resume_adapter_file(resume_adapter_path)
                cmd.extend(["--resume", str(resume_target)])
            return tuple(cmd)

        steps_per_epoch = max(1, math.ceil(train_samples / self.config.batch_size))
        effective_iters = max(1, steps_per_epoch * self.config.epochs)
        resolved_model = resolve_mlx_model_name(self.config.model_name)
        cmd = [
            self.config.mlx_python_bin,
            "-m",
            "mlx_lm.lora",
            "--model",
            resolved_model,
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
            resume_target = _resolve_resume_adapter_file(resume_adapter_path)
            cmd.extend(["--resume-adapter-file", str(resume_target)])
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

        config_path: str | None = None
        if self.config.backend in ("soup", "soup-cli"):
            config_path = self.write_soup_config(dataset_path, adapter_dir)
            if not effective_dry_run and resume_adapter_path:
                resolved_resume = _resolve_resume_adapter_file(resume_adapter_path)
                if not resolved_resume.is_file():
                    raise FileNotFoundError(
                        f"Resume adapter file not found: {resolved_resume}"
                    )

        command = self.build_train_command(
            dataset_path,
            round_index,
            adapter_path=adapter_path,
            train_samples=train_samples,
            resume_adapter_path=resume_adapter_path,
            config_path=config_path,
        )

        start = time.perf_counter()
        if effective_dry_run:
            manifest = {
                "dry_run": True,
                "model_name": self.config.model_name,
                "resolved_model": resolve_mlx_model_name(self.config.model_name),
                "backend": self.config.backend,
                "round_index": round_index,
                "dataset_path": dataset_path,
                "config_path": config_path,
                "train_samples": train_samples,
                "lora_rank": self.config.lora_rank,
                "lora_alpha": self.config.lora_alpha,
                "lora_dropout": self.config.lora_dropout,
                "target_modules": list(self.config.target_modules),
                "epochs": self.config.epochs,
                "batch_size": self.config.batch_size,
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                "warmup_ratio": self.config.warmup_ratio,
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
                config_path=config_path,
                learning_rate=self.config.learning_rate,
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            )

        exec_result = self._command_runner(command)
        elapsed = time.perf_counter() - start
        if exec_result.returncode != 0:
            raise RuntimeError(
                f"LoRA SFT training command failed with exit code {exec_result.returncode}: "
                f"{exec_result.stderr.strip() or exec_result.stdout.strip()}"
            )

        resolved_adapter_path = (
            str(_find_adapter_dir(adapter_dir))
            if self.config.backend in ("soup", "soup-cli")
            else adapter_path
        )
        return LoRATrainResult(
            adapter_path=resolved_adapter_path,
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
            config_path=config_path,
            learning_rate=self.config.learning_rate,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
        )

    def predict(self, prompt: str, adapter_path: str | None = None) -> str:
        if self._inference_client is not None:
            return self._inference_client.predict(prompt)
        if self.config.dry_run:
            return f"[DRY_RUN:{self.config.model_name}|adapter={adapter_path}] {prompt[:80]}"

        if adapter_path is not None:
            adapter_dir = Path(adapter_path)
            if not adapter_dir.is_dir():
                raise FileNotFoundError(
                    f"LoRA adapter directory does not exist: {adapter_dir}"
                )
            for required_name in ("adapter_config.json", "adapters.safetensors"):
                required_file = adapter_dir / required_name
                if not required_file.is_file():
                    raise FileNotFoundError(
                        f"LoRA adapter directory {adapter_dir} is missing required file: {required_name}"
                    )

        resolved_model = resolve_mlx_model_name(self.config.model_name)
        cache_key = (resolved_model, adapter_path)
        client = self._mlx_clients.get(cache_key)
        if client is None:
            client = MLXLocalClient(
                model_id=resolved_model,
                adapter_path=adapter_path,
                max_tokens=self.config.max_tokens,
            )
            self._mlx_clients[cache_key] = client
        return client.predict(prompt)
