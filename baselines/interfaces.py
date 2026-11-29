"""Interface contracts and configuration DTOs for LoRA SFT baselines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Protocol

from data.interfaces import RoundSample

_SUPPORTED_BACKENDS = frozenset({"mlx", "soup", "soup-cli"})
_SUPPORTED_FORMATS = frozenset({"messages", "prompt_completion"})
_SUPPORTED_QUANTIZATIONS = frozenset({"none", "4bit", "8bit"})


@dataclass(frozen=True, slots=True)
class LoRASFTConfig:
    """Configuration for classical LoRA SFT baseline via soup-cli / MLX."""

    model_name: str = "gemma4:e4b"
    backend: str = "mlx"
    soup_cli_bin: str = "soup"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    learning_rate: float = 1e-4
    num_iters: int = 200
    batch_size: int = 2
    adapter_output_dir: str = "artifacts/lora_adapters"
    epochs: int = 3
    dry_run: bool = False
    jsonl_format: str = "messages"
    mlx_python_bin: str = "python3"
    quantization: str = "none"
    val_split: float = 0.0
    max_tokens: int = 1024
    include_metadata: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or self.model_name.strip() == "":
            raise ValueError("model_name must be a non-empty string")
        if self.backend not in _SUPPORTED_BACKENDS:
            raise ValueError(
                f"backend must be one of {sorted(_SUPPORTED_BACKENDS)}, got {self.backend!r}"
            )
        if not isinstance(self.soup_cli_bin, str) or self.soup_cli_bin.strip() == "":
            raise ValueError("soup_cli_bin must be a non-empty string")
        if not isinstance(self.mlx_python_bin, str) or self.mlx_python_bin.strip() == "":
            raise ValueError("mlx_python_bin must be a non-empty string")
        if self.jsonl_format not in _SUPPORTED_FORMATS:
            raise ValueError(
                f"jsonl_format must be one of {sorted(_SUPPORTED_FORMATS)}, got {self.jsonl_format!r}"
            )
        if self.quantization not in _SUPPORTED_QUANTIZATIONS:
            raise ValueError(
                f"quantization must be one of {sorted(_SUPPORTED_QUANTIZATIONS)}, got {self.quantization!r}"
            )
        for name, val in (
            ("lora_rank", self.lora_rank),
            ("num_iters", self.num_iters),
            ("batch_size", self.batch_size),
            ("epochs", self.epochs),
            ("max_tokens", self.max_tokens),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")
        for name, val in (
            ("lora_alpha", self.lora_alpha),
            ("learning_rate", self.learning_rate),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be a positive float, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(f"{name} must be finite and > 0.0, got {val!r}")
        if isinstance(self.val_split, bool) or not isinstance(self.val_split, (int, float)):
            raise ValueError("val_split must be a float in [0.0, 0.5)")
        vsplit = float(self.val_split)
        if not math.isfinite(vsplit) or vsplit < 0.0 or vsplit >= 0.5:
            raise ValueError(f"val_split must be in [0.0, 0.5), got {vsplit!r}")
        if not isinstance(self.dry_run, bool):
            raise ValueError("dry_run must be a bool")
        if not isinstance(self.include_metadata, bool):
            raise ValueError("include_metadata must be a bool")


@dataclass(frozen=True, slots=True)
class CommandExecutionResult:
    """Result of executing an external training CLI command."""

    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True, slots=True)
class LoRATrainResult:
    """Metadata produced by a single round of LoRA SFT training."""

    adapter_path: str
    round_index: int
    train_samples: int
    wall_time_sec: float
    train_loss: float | None = None
    command: tuple[str, ...] = ()
    dry_run: bool = False
    epochs: int = 1
    lora_rank: int = 8
    stdout: str = ""
    stderr: str = ""
    config_path: str | None = None


class LoRASFTBaseline(Protocol):
    """Contract for LoRA SFT baseline wrappers (soup-cli / MLX)."""

    def prepare_dataset(self, samples: Sequence[RoundSample], output_path: str) -> str:
        """Convert RoundSamples into an SFT dataset file and return its path."""
        ...

    def train_round(self, dataset_path: str, round_index: int) -> LoRATrainResult:
        """Run LoRA fine-tuning for one round and return training metadata."""
        ...

    def predict(self, prompt: str, adapter_path: str | None = None) -> str:
        """Run inference using the base model with optional LoRA adapter."""
        ...
