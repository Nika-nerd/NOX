"""Baseline model wrappers (LoRA SFT via soup-cli / MLX) for NOX."""

from baselines.interfaces import (
    CommandExecutionResult,
    LoRASFTBaseline,
    LoRASFTConfig,
    LoRATrainResult,
)
from baselines.lora_sft import (
    MODEL_ALIASES,
    SoupMLXLoRABaseline,
    resolve_mlx_model_name,
    resolve_soup_bin,
)

__all__ = [
    "CommandExecutionResult",
    "LoRASFTBaseline",
    "LoRASFTConfig",
    "LoRATrainResult",
    "MODEL_ALIASES",
    "SoupMLXLoRABaseline",
    "resolve_mlx_model_name",
    "resolve_soup_bin",
]
