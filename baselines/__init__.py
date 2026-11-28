"""Baseline model wrappers (LoRA SFT via soup-cli / MLX) for NOX."""

from baselines.interfaces import (
    CommandExecutionResult,
    LoRASFTBaseline,
    LoRASFTConfig,
    LoRATrainResult,
)
from baselines.lora_sft import SoupMLXLoRABaseline

__all__ = [
    "CommandExecutionResult",
    "LoRASFTBaseline",
    "LoRASFTConfig",
    "LoRATrainResult",
    "SoupMLXLoRABaseline",
]
