"""Modular experiment runner, differentiated exp1..exp5 profiles, logging, and CLI for NOX."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
from dataclasses import dataclass
import gc
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

from baselines.interfaces import LoRASFTBaseline, LoRASFTConfig
from baselines.lora_sft import SoupMLXLoRABaseline
from data.generator import ThematicRoundGenerator
from data.interfaces import DatasetGenerator, RoundSample, StratumTopic
from experiments.interfaces import (
    EvalRecord,
    ExperimentID,
    ExperimentMetrics,
    ExperimentRunner,
    MetricCategory,
    MetricsCalculator,
)
from experiments.metrics import (
    DefaultMetricsCalculator,
    assert_no_split_leakage,
    classify_sample_category,
    score_eval_record,
)
from loop.interfaces import (
    CognitiveLearningLoop,
    EpisodeFilterMode,
    ModelInferenceClient,
    WakeFilterConfig,
)
from loop.llm import create_local_client, parse_gemma_output
from loop.pipeline import CognitiveLoopPipeline
from loop.sleep import SleepStage
from loop.wake import WakeStage
from memory.buffer import IntermediateBuffer
from memory.interfaces import PermanentMemoryStore, TriggerMode
from memory.schemas import NodeStatus
from memory.store import InMemoryPermanentStore
from memory.trigger import ConfigurableBufferTrigger

EXPERIMENT_ALIASES: dict[str, ExperimentID] = {
    "exp1": ExperimentID.EXP1_SEQUENTIAL_RETENTION,
    "exp2": ExperimentID.EXP2_BELIEF_REVISION,
    "exp3": ExperimentID.EXP3_LITERAL_FIDELITY,
    "exp4": ExperimentID.EXP4_TRIGGER_EFFICIENCY,
    "exp5": ExperimentID.EXP5_LORA_VS_CLL_COMPUTE,
    **{exp.value: exp for exp in ExperimentID},
}

_ALL_DOMAINS = tuple(topic.value for topic in StratumTopic)
_ALL_SYSTEMS = ("cll", "lora_sft")
_LOGGER = logging.getLogger("nox.runner")
_EXP4_TRIGGER_SYSTEMS = (
    "cll_trigger_max_episodes",
    "cll_trigger_error_threshold",
    "cll_trigger_round_boundary",
)
_RESUME_COMPATIBILITY_KEYS = (
    "smoke",
    "seed",
    "cases_per_stratum",
    "model_name",
    "llm_backend",
    "wake_max_tokens",
    "sleep_max_tokens",
    "eval_max_tokens",
    "lora_rank",
    "lora_alpha",
    "lora_epochs",
    "lora_lr",
    "lora_grad_accum",
    "lora_dry_run",
)


def _expected_systems_for_experiment(
    experiment_id: ExperimentID,
    systems: Sequence[str] = _ALL_SYSTEMS,
) -> tuple[str, ...]:
    if experiment_id == ExperimentID.EXP4_TRIGGER_EFFICIENCY:
        return _EXP4_TRIGGER_SYSTEMS if "cll" in systems else ()
    return tuple(sys_name for sys_name in _ALL_SYSTEMS if sys_name in systems)


@dataclass(frozen=True, slots=True)
class _ResumeState:
    completed_metrics: dict[tuple[ExperimentID, str], list[ExperimentMetrics]]
    completed_diags: dict[tuple[ExperimentID, str], list[dict[str, Any]]]
    preserved_metrics: dict[tuple[ExperimentID, str], list[ExperimentMetrics]]
    preserved_diags: dict[tuple[ExperimentID, str], list[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class ExperimentProfile:
    """Per-experiment configuration differentiating exp1..exp5 parameters and splits."""

    experiment_id: ExperimentID
    seed_offset: int
    slice_emphasis: str
    wake_filter: WakeFilterConfig
    trigger_mode: TriggerMode
    drop_zero_error: bool = False
    max_retrieved_literals: int = 16
    max_retrieved_rules: int = 12
    lora_rank_scale: int = 1
    lora_epochs_scale: int = 1


EXPERIMENT_PROFILES: dict[ExperimentID, ExperimentProfile] = {
    ExperimentID.EXP1_SEQUENTIAL_RETENTION: ExperimentProfile(
        experiment_id=ExperimentID.EXP1_SEQUENTIAL_RETENTION,
        seed_offset=0,
        slice_emphasis="balanced",
        wake_filter=WakeFilterConfig(mode=EpisodeFilterMode.ALL),
        trigger_mode=TriggerMode.ROUND_BOUNDARY,
        drop_zero_error=False,
        max_retrieved_literals=16,
        max_retrieved_rules=12,
        lora_rank_scale=1,
        lora_epochs_scale=1,
    ),
    ExperimentID.EXP2_BELIEF_REVISION: ExperimentProfile(
        experiment_id=ExperimentID.EXP2_BELIEF_REVISION,
        seed_offset=101,
        slice_emphasis="revision",
        wake_filter=WakeFilterConfig(mode=EpisodeFilterMode.THRESHOLD, error_threshold=0.25),
        trigger_mode=TriggerMode.ERROR_THRESHOLD,
        drop_zero_error=True,
        max_retrieved_literals=16,
        max_retrieved_rules=12,
        lora_rank_scale=1,
        lora_epochs_scale=1,
    ),
    ExperimentID.EXP3_LITERAL_FIDELITY: ExperimentProfile(
        experiment_id=ExperimentID.EXP3_LITERAL_FIDELITY,
        seed_offset=202,
        slice_emphasis="literal",
        wake_filter=WakeFilterConfig(mode=EpisodeFilterMode.TOP_50_PERCENT, top_fraction=0.5),
        trigger_mode=TriggerMode.MAX_EPISODES,
        drop_zero_error=False,
        max_retrieved_literals=20,
        max_retrieved_rules=8,
        lora_rank_scale=1,
        lora_epochs_scale=1,
    ),
    ExperimentID.EXP4_TRIGGER_EFFICIENCY: ExperimentProfile(
        experiment_id=ExperimentID.EXP4_TRIGGER_EFFICIENCY,
        seed_offset=303,
        slice_emphasis="balanced",
        wake_filter=WakeFilterConfig(mode=EpisodeFilterMode.THRESHOLD, error_threshold=0.15),
        trigger_mode=TriggerMode.ROUND_BOUNDARY,
        drop_zero_error=True,
        max_retrieved_literals=16,
        max_retrieved_rules=12,
        lora_rank_scale=1,
        lora_epochs_scale=1,
    ),
    ExperimentID.EXP5_LORA_VS_CLL_COMPUTE: ExperimentProfile(
        experiment_id=ExperimentID.EXP5_LORA_VS_CLL_COMPUTE,
        seed_offset=404,
        slice_emphasis="balanced",
        wake_filter=WakeFilterConfig(mode=EpisodeFilterMode.TOP_50_PERCENT, top_fraction=0.5),
        trigger_mode=TriggerMode.ROUND_BOUNDARY,
        drop_zero_error=True,
        max_retrieved_literals=16,
        max_retrieved_rules=12,
        lora_rank_scale=2,
        lora_epochs_scale=2,
    ),
}


def parse_experiment_ids(raw: str) -> tuple[ExperimentID, ...]:
    items: list[ExperimentID] = []
    for part in raw.split(","):
        key = part.strip().casefold()
        if not key:
            continue
        if key not in EXPERIMENT_ALIASES:
            raise ValueError(
                f"Unknown experiment {part!r}; expected one of {sorted(EXPERIMENT_ALIASES)}"
            )
        exp_id = EXPERIMENT_ALIASES[key]
        if exp_id not in items:
            items.append(exp_id)
    if not items:
        raise ValueError("At least one experiment must be specified")
    return tuple(items)


def parse_domains(raw: str) -> tuple[str, ...]:
    if raw.strip().casefold() == "all":
        return _ALL_DOMAINS
    items: list[str] = []
    for part in raw.split(","):
        key = part.strip().casefold()
        if not key:
            continue
        if key not in _ALL_DOMAINS:
            raise ValueError(f"Unknown domain {part!r}; expected one of {_ALL_DOMAINS}")
        if key not in items:
            items.append(key)
    if not items:
        raise ValueError("At least one domain must be specified")
    return tuple(items)


def parse_systems(raw: str) -> tuple[str, ...]:
    if raw.strip().casefold() == "all":
        return _ALL_SYSTEMS
    items: list[str] = []
    for part in raw.split(","):
        key = part.strip().casefold()
        if not key:
            continue
        if key not in _ALL_SYSTEMS:
            raise ValueError(f"Unknown system {part!r}; expected one of {_ALL_SYSTEMS} or 'all'")
        if key not in items:
            items.append(key)
    if not items:
        raise ValueError("At least one system must be specified")
    return tuple(items)


@dataclass(frozen=True, slots=True)
class ExperimentRunConfig:
    """Configuration controlling domains, experiments, smoke slicing, token budgets, and outputs."""

    domains: tuple[str, ...] = ("math",)
    experiments: tuple[ExperimentID, ...] = (
        ExperimentID.EXP1_SEQUENTIAL_RETENTION,
        ExperimentID.EXP3_LITERAL_FIDELITY,
    )
    smoke: bool = False
    seed: int = 42
    cases_per_stratum: int = 40
    model_name: str = "lmstudio-community/gemma-4-E4B-it-MLX-4bit"
    llm_backend: str = "mlx"
    wake_max_tokens: int = 1536
    sleep_max_tokens: int = 4096
    eval_max_tokens: int = 1536
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_epochs: int = 10
    lora_lr: float = 3e-4
    lora_batch_size: int = 2
    lora_grad_accum: int = 1
    lora_backend: str = "soup"
    lora_dry_run: bool = False
    systems: tuple[str, ...] = _ALL_SYSTEMS
    results_dir: str = "results"
    artifacts_dir: str = "artifacts/experiments"
    resume: bool = False

    def __post_init__(self) -> None:
        for name, val in (
            ("lora_rank", self.lora_rank),
            ("lora_epochs", self.lora_epochs),
            ("lora_batch_size", self.lora_batch_size),
            ("lora_grad_accum", self.lora_grad_accum),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")
        for name, val in (
            ("lora_alpha", self.lora_alpha),
            ("lora_lr", self.lora_lr),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be a positive float, got {val!r}")
        if not self.systems or any(s not in _ALL_SYSTEMS for s in self.systems):
            raise ValueError(
                f"systems must be a non-empty subset of {_ALL_SYSTEMS}, got {self.systems!r}"
            )


def select_aligned_smoke_splits(
    r1: Sequence[RoundSample],
    r2: Sequence[RoundSample],
    test_slice: Sequence[RoundSample],
    *,
    emphasis: str = "balanced",
) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
    """Select a small, referentially aligned smoke subset tailored by experiment emphasis."""
    if emphasis == "literal":
        r1_rules_n, r1_lits_n, r1_noise_n = 2, 3, 1
        r2_rev_n, r2_val_n, r2_noise_n = 2, 1, 1
        t_rev_n, t_ret_n, t_lit_n, t_ood_n = 2, 1, 4, 1
    elif emphasis == "revision":
        r1_rules_n, r1_lits_n, r1_noise_n = 3, 2, 1
        r2_rev_n, r2_val_n, r2_noise_n = 3, 1, 0
        t_rev_n, t_ret_n, t_lit_n, t_ood_n = 4, 2, 1, 1
    else:
        # balanced: include 3 operators (Θ_0, Θ_1, Θ_2) so both OOD test cases have full defs
        r1_rules_n, r1_lits_n, r1_noise_n = 3, 2, 1
        r2_rev_n, r2_val_n, r2_noise_n = 2, 1, 1
        t_rev_n, t_ret_n, t_lit_n, t_ood_n = 2, 2, 2, 2

    r1_rules = [s for s in r1 if "kind:rule_exception" in s.context_tags][:r1_rules_n]
    r1_lits = [s for s in r1 if "kind:literal" in s.context_tags][:r1_lits_n]
    r1_noise = [s for s in r1 if "kind:routine_noise" in s.context_tags][:r1_noise_n]
    r1_sel = [*r1_rules, *r1_lits, *r1_noise]
    selected_r1_ids = {s.sample_id for s in r1_sel}

    r2_revs = [
        s for s in r2 if s.is_revision and s.supersedes_id in selected_r1_ids
    ][:r2_rev_n]
    if len(r2_revs) < r2_rev_n:
        for s in r2:
            if s.is_revision and s not in r2_revs:
                r2_revs.append(s)
            if len(r2_revs) >= r2_rev_n:
                break
    r2_valid = [s for s in r2 if "kind:retention_valid" in s.context_tags][:r2_val_n]
    r2_noise = [s for s in r2 if "kind:routine_noise" in s.context_tags][:r2_noise_n]
    r2_sel = [*r2_revs, *r2_valid, *r2_noise]

    revised_orig_ids = {s.supersedes_id for s in r2_revs if s.supersedes_id}
    test_rev_pool = [s for s in test_slice if "kind:test_revision" in s.context_tags]
    test_rev = [
        s for s in test_rev_pool if any(oid in s.prompt for oid in revised_orig_ids)
    ][:t_rev_n]
    if len(test_rev) < t_rev_n:
        for s in test_rev_pool:
            if s not in test_rev:
                test_rev.append(s)
            if len(test_rev) >= t_rev_n:
                break

    test_ret = [s for s in test_slice if "kind:test_retention" in s.context_tags][:t_ret_n]
    test_lit = [s for s in test_slice if "kind:test_literal_exact" in s.context_tags][:t_lit_n]
    test_ood = [s for s in test_slice if "kind:test_ood_exception" in s.context_tags][:t_ood_n]
    test_sel = [*test_rev, *test_ret, *test_lit, *test_ood]

    assert_no_split_leakage(test_sel, [*r1_sel, *r2_sel])
    return r1_sel, r2_sel, test_sel


def _build_trigger_for_profile(
    profile: ExperimentProfile,
    *,
    smoke: bool,
) -> ConfigurableBufferTrigger:
    if profile.trigger_mode == TriggerMode.MAX_EPISODES:
        return ConfigurableBufferTrigger.for_max_episodes(2 if smoke else 8)
    if profile.trigger_mode == TriggerMode.ERROR_THRESHOLD:
        return ConfigurableBufferTrigger.for_error_threshold(0.8)
    return ConfigurableBufferTrigger.for_round_boundary(window_size_rounds=1)


def _snapshot_store_counts(store: PermanentMemoryStore) -> dict[str, int]:
    literals = store.list_literals()
    rules = store.list_rule_chains()
    counts: dict[str, int] = {
        "literals_total": len(literals),
        "rules_total": len(rules),
    }
    for status in NodeStatus:
        counts[f"literals_{status.value}"] = sum(1 for n in literals if n.status == status)
        counts[f"rules_{status.value}"] = sum(1 for n in rules if n.status == status)
    return counts


def _diff_counts(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {
        key: after.get(key, 0) - before.get(key, 0)
        for key in sorted(set(before) | set(after))
        if after.get(key, 0) != before.get(key, 0)
    }


def _release_mlx_memory(client: ModelInferenceClient | None) -> None:
    unload = getattr(client, "unload", None)
    if callable(unload):
        unload()
    gc.collect()
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        clear_cache = getattr(mx, "clear_cache", None)
        if callable(clear_cache):
            clear_cache()


def _write_jsonl_log(path: Path, events: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(evt, ensure_ascii=False) for evt in events]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _normalize_eval_prediction(
    parsed_pred: str | None,
    last_parsed: Any,
    *,
    context_label: str = "",
) -> tuple[str, str, bool]:
    """Normalize eval output, keeping truncated thought predictions empty without double-logging."""
    pred_str = "" if parsed_pred is None else str(parsed_pred)
    if last_parsed is not None:
        raw_val = getattr(last_parsed, "raw_text", pred_str)
        raw_str = "" if raw_val is None else str(raw_val)
        truncated = bool(getattr(last_parsed, "truncated_thought", False))
        final_pred = "" if truncated else pred_str
        return raw_str, final_pred, truncated
    if "<|channel>" in pred_str or "<channel|>" in pred_str or "<think>" in pred_str.casefold():
        parsed = parse_gemma_output(pred_str, context_label=context_label)
        final_pred = "" if parsed.truncated_thought else parsed.final_answer
        return parsed.raw_text, final_pred, parsed.truncated_thought
    return pred_str, pred_str, False


class NOXExperimentRunner(ExperimentRunner):
    """Modular runner executing NOX benchmark experiments with isolated eval and full logging."""

    def __init__(
        self,
        dataset_generator: DatasetGenerator | None = None,
        cll_loop: CognitiveLearningLoop | None = None,
        lora_baseline: LoRASFTBaseline | None = None,
        metrics_calculator: MetricsCalculator | None = None,
        *,
        config: ExperimentRunConfig | None = None,
        model_client: ModelInferenceClient | None = None,
        lora_baseline_factory: Callable[[LoRASFTConfig], LoRASFTBaseline] | None = None,
    ) -> None:
        self.config = config or ExperimentRunConfig()
        self._custom_dataset_generator = dataset_generator
        self.dataset_generator = dataset_generator or ThematicRoundGenerator(
            seed=self.config.seed,
            cases_per_stratum=self.config.cases_per_stratum,
        )
        self.cll_loop = cll_loop
        self.lora_baseline = lora_baseline
        self.metrics_calculator = (
            metrics_calculator
            if isinstance(metrics_calculator, DefaultMetricsCalculator)
            else DefaultMetricsCalculator()
        )
        self._injected_model_client = model_client
        self._lora_baseline_factory = lora_baseline_factory
        self._last_diagnostics: dict[str, Any] = {}
        self._preserved_metrics: dict[tuple[ExperimentID, str], list[ExperimentMetrics]] = {}
        self._preserved_diags: dict[tuple[ExperimentID, str], list[dict[str, Any]]] = {}

    def _resume_config_snapshot(self) -> dict[str, Any]:
        return {
            "smoke": self.config.smoke,
            "seed": self.config.seed,
            "cases_per_stratum": self.config.cases_per_stratum,
            "model_name": self.config.model_name,
            "llm_backend": self.config.llm_backend,
            "wake_max_tokens": self.config.wake_max_tokens,
            "sleep_max_tokens": self.config.sleep_max_tokens,
            "eval_max_tokens": self.config.eval_max_tokens,
            "lora_rank": self.config.lora_rank,
            "lora_alpha": self.config.lora_alpha,
            "lora_epochs": self.config.lora_epochs,
            "lora_lr": self.config.lora_lr,
            "lora_grad_accum": self.config.lora_grad_accum,
            "lora_dry_run": self.config.lora_dry_run,
        }

    def _load_resume_state(self) -> _ResumeState:
        if not self.config.resume:
            return _ResumeState({}, {}, {}, {})

        summary_path = Path(self.config.results_dir) / "summary.json"
        if not summary_path.exists():
            _LOGGER.info("Resume requested, but %s does not exist; starting fresh", summary_path)
            return _ResumeState({}, {}, {}, {})

        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            _LOGGER.warning("Failed to read %s for resume (%s); starting fresh", summary_path, exc)
            return _ResumeState({}, {}, {}, {})

        if not isinstance(payload, dict):
            _LOGGER.warning("Invalid summary.json structure in %s; starting fresh", summary_path)
            return _ResumeState({}, {}, {}, {})

        saved_cfg = payload.get("config")
        if not isinstance(saved_cfg, dict):
            _LOGGER.warning("Missing config block in %s; starting fresh", summary_path)
            return _ResumeState({}, {}, {}, {})

        current_cfg = self._resume_config_snapshot()
        mismatches = [
            key
            for key in _RESUME_COMPATIBILITY_KEYS
            if saved_cfg.get(key) != current_cfg[key]
        ]
        if mismatches:
            _LOGGER.warning(
                "Resume config mismatch on %s (saved vs current); starting fresh without skipping",
                mismatches,
            )
            return _ResumeState({}, {}, {}, {})

        raw_metrics = payload.get("metrics", [])
        if not isinstance(raw_metrics, list):
            _LOGGER.warning("Invalid metrics list in %s; starting fresh", summary_path)
            return _ResumeState({}, {}, {}, {})

        metrics_by_pair: dict[tuple[ExperimentID, str], dict[str, ExperimentMetrics]] = {}
        for item in raw_metrics:
            if not isinstance(item, dict):
                continue
            try:
                metric = ExperimentMetrics.from_dict(item)
            except (KeyError, TypeError, ValueError) as exc:
                _LOGGER.warning("Skipping malformed metric entry during resume: %s", exc)
                continue
            pair_key = (metric.experiment_id, metric.domain)
            metrics_by_pair.setdefault(pair_key, {})[metric.system_name] = metric

        diags_by_pair: dict[tuple[ExperimentID, str], dict[tuple[str, str], dict[str, Any]]] = {}
        raw_details = payload.get("diagnostics", {}).get("details", {})
        if isinstance(raw_details, dict):
            for exp_val, entries in raw_details.items():
                if not isinstance(entries, list):
                    continue
                try:
                    exp_id = ExperimentID(str(exp_val))
                except ValueError:
                    continue
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    dom = str(entry.get("domain", ""))
                    sys_name = str(entry.get("system", ""))
                    if not dom or not sys_name:
                        continue
                    diags_by_pair.setdefault((exp_id, dom), {})[(dom, sys_name)] = dict(entry)

        logs_root = Path(self.config.results_dir) / "logs"
        completed_metrics: dict[tuple[ExperimentID, str], list[ExperimentMetrics]] = {}
        completed_diags: dict[tuple[ExperimentID, str], list[dict[str, Any]]] = {}
        preserved_metrics: dict[tuple[ExperimentID, str], list[ExperimentMetrics]] = {}
        preserved_diags: dict[tuple[ExperimentID, str], list[dict[str, Any]]] = {}
        for pair_key, sys_map in metrics_by_pair.items():
            exp_id, domain = pair_key
            preserved_metrics[pair_key] = [
                m for m in sys_map.values() if m.total_eval_samples > 0
            ]
            pair_diag_map = diags_by_pair.get(pair_key, {})
            if pair_diag_map:
                preserved_diags[pair_key] = list(pair_diag_map.values())

            expected_systems = _expected_systems_for_experiment(exp_id, self.config.systems)
            if not expected_systems:
                continue
            if not all(
                sys_name in sys_map and sys_map[sys_name].total_eval_samples > 0
                for sys_name in expected_systems
            ):
                _LOGGER.info(
                    "Resume found incomplete pair (%s, %s); will re-run",
                    exp_id.value,
                    domain,
                )
                continue
            missing_logs = [
                sys_name
                for sys_name in expected_systems
                if not (logs_root / f"{exp_id.value}_{domain}_{sys_name}.jsonl").exists()
            ]
            if missing_logs:
                _LOGGER.debug(
                    "Resume pair (%s, %s) missing log files %s; keeping summary metrics",
                    exp_id.value,
                    domain,
                    missing_logs,
                )
            completed_metrics[pair_key] = [sys_map[sys_name] for sys_name in expected_systems]
            completed_diags[pair_key] = [
                pair_diag_map[(domain, sys_name)]
                for sys_name in expected_systems
                if (domain, sys_name) in pair_diag_map
            ]

        _LOGGER.info(
            "Loaded %d completed (experiment_id, domain) pair(s) from %s",
            len(completed_metrics),
            summary_path,
        )
        return _ResumeState(
            completed_metrics=completed_metrics,
            completed_diags=completed_diags,
            preserved_metrics=preserved_metrics,
            preserved_diags=preserved_diags,
        )

    def _get_or_create_client(self) -> ModelInferenceClient:
        if self._injected_model_client is not None:
            return self._injected_model_client
        kwargs: dict[str, Any] = {"model_id": self.config.model_name}
        if self.config.llm_backend == "mlx":
            kwargs["max_tokens"] = self.config.wake_max_tokens
        elif self.config.llm_backend == "ollama":
            kwargs["num_predict"] = self.config.wake_max_tokens
        return create_local_client(self.config.llm_backend, **kwargs)

    def _load_domain_splits(
        self,
        domain: str,
        profile: ExperimentProfile,
    ) -> tuple[list[RoundSample], list[RoundSample], list[RoundSample]]:
        generator = (
            self._custom_dataset_generator
            if self._custom_dataset_generator is not None
            else ThematicRoundGenerator(
                seed=self.config.seed + profile.seed_offset,
                cases_per_stratum=self.config.cases_per_stratum,
            )
        )
        if isinstance(generator, ThematicRoundGenerator):
            splits = generator.generate_stratum_splits(domain)
            r1 = list(splits["round_1"])
            r2 = list(splits["round_2"])
            test_slice = list(splits["test"])
        else:
            r1 = [s for s in generator.generate_round(0) if s.topic == domain]
            r2 = [s for s in generator.generate_round(1) if s.topic == domain]
            test_slice = [s for s in generator.generate_round(2) if s.topic == domain]

        if self.config.smoke:
            return select_aligned_smoke_splits(
                r1,
                r2,
                test_slice,
                emphasis=profile.slice_emphasis,
            )
        assert_no_split_leakage(test_slice, [*r1, *r2])
        return r1, r2, test_slice

    def _build_superseded_lookup(
        self,
        r1: Sequence[RoundSample],
        r2: Sequence[RoundSample],
    ) -> dict[str, tuple[str, str]]:
        r1_by_id = {s.sample_id: s for s in r1}
        lookup: dict[str, tuple[str, str]] = {}
        for rev in r2:
            if rev.is_revision and rev.supersedes_id and rev.supersedes_id in r1_by_id:
                orig = r1_by_id[rev.supersedes_id]
                lookup[orig.sample_id] = (orig.sample_id, orig.expected_answer)
        return lookup

    def _check_node_retired(
        self,
        store: PermanentMemoryStore,
        orig_sample_id: str,
    ) -> bool:
        for lit in store.list_literals():
            if orig_sample_id in lit.metadata.source or orig_sample_id in lit.content:
                if lit.status in (NodeStatus.SUPERSEDED, NodeStatus.INVALIDATED):
                    return True
                if lit.status == NodeStatus.VERIFIED:
                    return False
        return False

    def _run_cll_condition(
        self,
        *,
        experiment_id: ExperimentID,
        profile: ExperimentProfile,
        domain: str,
        system_name: str,
        r1: Sequence[RoundSample],
        r2: Sequence[RoundSample],
        test_slice: Sequence[RoundSample],
        trigger: ConfigurableBufferTrigger,
        client: ModelInferenceClient,
    ) -> tuple[ExperimentMetrics, list[dict[str, Any]], dict[str, Any]]:
        store = InMemoryPermanentStore()
        buffer = IntermediateBuffer()
        wake = WakeStage(
            client,
            store,
            buffer,
            trigger,
            filter_config=profile.wake_filter,
            max_retrieved_literals=profile.max_retrieved_literals,
            max_retrieved_rules=profile.max_retrieved_rules,
            wake_max_tokens=self.config.wake_max_tokens,
        )
        sleep = SleepStage(
            client,
            store,
            drop_zero_error=profile.drop_zero_error,
            sleep_max_tokens=self.config.sleep_max_tokens,
        )
        pipeline = CognitiveLoopPipeline(wake, sleep, buffer, trigger, store)

        logs: list[dict[str, Any]] = []
        sleep_summaries: list[dict[str, Any]] = []
        wake_trunc_count = 0
        sleep_trunc_count = 0
        start_time = time.perf_counter()

        call_records = getattr(client, "call_log", None)
        if not isinstance(call_records, list):
            call_records = getattr(client, "calls", None)

        for round_idx, round_samples in ((0, r1), (1, r2)):
            before_counts = _snapshot_store_counts(store)
            calls_before = len(call_records) if isinstance(call_records, list) else 0
            force_final_flush = (
                round_idx == 1
                and profile.trigger_mode != TriggerMode.ROUND_BOUNDARY
            )
            wake_results, sleep_result = pipeline.run_round(
                round_samples,
                round_index=round_idx,
                end_of_round=True,
                force_sleep=force_final_flush,
            )
            for offset, wr in enumerate(wake_results):
                per_call_trunc = False
                if isinstance(call_records, list) and (calls_before + offset) < len(call_records):
                    per_call_trunc = bool(
                        call_records[calls_before + offset].get("truncated_thought", False)
                    )
                if per_call_trunc:
                    wake_trunc_count += 1
                logs.append(
                    {
                        "event": "wake_step",
                        "experiment_id": experiment_id.value,
                        "domain": domain,
                        "system": system_name,
                        "round_index": round_idx,
                        "episode_id": wr.episode.episode_id,
                        "prediction_error": wr.episode.prediction_error,
                        "buffered": wr.buffered,
                        "retrieved_literal_ids": list(wr.retrieved_literal_ids),
                        "retrieved_rule_ids": list(wr.retrieved_rule_ids),
                        "trigger_should_consolidate": wr.trigger_decision.should_consolidate,
                        "trigger_reason": wr.trigger_decision.reason,
                        "trigger_mode": (
                            wr.trigger_decision.triggered_mode.value
                            if wr.trigger_decision.triggered_mode
                            else None
                        ),
                        "model_expectation": wr.episode.model_expectation,
                        "actual_reference": wr.episode.actual_reference,
                        "truncated_thought": per_call_trunc,
                    }
                )

            after_counts = _snapshot_store_counts(store)
            if sleep_result is not None:
                if sleep.last_truncated_thought:
                    sleep_trunc_count += 1
                sleep_summary = {
                    "event": "sleep_cycle",
                    "experiment_id": experiment_id.value,
                    "domain": domain,
                    "system": system_name,
                    "round_index": round_idx,
                    "consolidated_episodes": len(sleep_result.consolidated_episode_ids),
                    "dropped_episodes": len(sleep_result.dropped_episode_ids),
                    "created_literal_ids": list(sleep_result.created_literal_ids),
                    "updated_literal_ids": list(sleep_result.updated_literal_ids),
                    "created_rule_ids": list(sleep_result.created_rule_ids),
                    "updated_rule_ids": list(sleep_result.updated_rule_ids),
                    "conflict_resolutions": [
                        {
                            "target_literal_id": rec.target_literal_id,
                            "transitions": [s.value for s in rec.transitions],
                            "replacement_literal_id": rec.replacement_literal_id,
                            "affected_rule_ids": list(rec.affected_rule_ids),
                            "reason": rec.reason,
                        }
                        for rec in sleep_result.conflict_resolutions
                    ],
                    "store_before": before_counts,
                    "store_after": after_counts,
                    "store_diff": _diff_counts(before_counts, after_counts),
                    "raw_sleep_response": sleep.last_raw_sleep_response,
                    "sleep_truncated_thought": sleep.last_truncated_thought,
                    "sleep_used_fallback": sleep.last_used_fallback,
                }
                logs.append(sleep_summary)
                sleep_summaries.append(sleep_summary)

        assert_no_split_leakage(test_slice, [*r1, *r2], buffer.list_pending())

        superseded_lookup = self._build_superseded_lookup(r1, r2)
        eval_records: list[EvalRecord] = []
        for sample in test_slice:
            category = classify_sample_category(sample)
            parsed_pred, ret_lits, ret_rules = wake.evaluate_sample(
                sample,
                max_tokens=self.config.eval_max_tokens,
            )
            last_parsed = getattr(client, "last_parsed_output", None)
            raw_pred, parsed_pred, truncated = _normalize_eval_prediction(
                parsed_pred,
                last_parsed,
                context_label=f"eval:{sample.sample_id}",
            )

            sup_ans: str | None = None
            retired: bool | None = None
            if category == MetricCategory.CONFLICT_REVISION:
                for orig_id, old_ans in superseded_lookup.values():
                    if orig_id in sample.prompt:
                        sup_ans = old_ans
                        retired = self._check_node_retired(store, orig_id)
                        break

            record = EvalRecord(
                sample_id=sample.sample_id,
                topic=sample.topic,
                category=category,
                prompt=sample.prompt,
                expected_answer=sample.expected_answer,
                exact_fragments=sample.exact_fragments,
                raw_prediction=raw_pred,
                parsed_prediction=parsed_pred,
                truncated_thought=truncated,
                superseded_answer=sup_ans,
                memory_node_retired=retired,
            )
            score, hallucinated = score_eval_record(record)
            eval_records.append(record)
            logs.append(
                {
                    "event": "eval_sample",
                    "experiment_id": experiment_id.value,
                    "domain": domain,
                    "system": system_name,
                    "sample_id": sample.sample_id,
                    "category": category.value,
                    "retrieved_literal_ids": list(ret_lits),
                    "retrieved_rule_ids": list(ret_rules),
                    "expected_answer": sample.expected_answer,
                    "raw_prediction": raw_pred,
                    "parsed_prediction": parsed_pred,
                    "truncated_thought": truncated,
                    "score": score,
                    "hallucinated": hallucinated,
                    "memory_node_retired": retired,
                }
            )

        elapsed = time.perf_counter() - start_time
        metrics = self.metrics_calculator.compute_eval_metrics(
            experiment_id,
            system_name,
            round_index=2,
            records=eval_records,
            wall_time_sec=elapsed,
            domain=domain,
        )
        diag = {
            "profile": {
                "seed_offset": profile.seed_offset,
                "slice_emphasis": profile.slice_emphasis,
                "wake_filter_mode": profile.wake_filter.mode.value,
                "trigger_mode": trigger.config.modes[0].value,
                "drop_zero_error": profile.drop_zero_error,
            },
            "wake_truncated_thoughts": wake_trunc_count,
            "sleep_truncated_thoughts": sleep_trunc_count,
            "eval_truncated_thoughts": metrics.truncated_thought_count,
            "sleep_cycles": sleep_summaries,
            "final_store_counts": _snapshot_store_counts(store),
        }
        return metrics, logs, diag

    def _run_lora_condition(
        self,
        *,
        experiment_id: ExperimentID,
        profile: ExperimentProfile,
        domain: str,
        r1: Sequence[RoundSample],
        r2: Sequence[RoundSample],
        test_slice: Sequence[RoundSample],
    ) -> tuple[ExperimentMetrics, list[dict[str, Any]]]:
        assert_no_split_leakage(test_slice, [*r1, *r2])
        exp_dir = Path(self.config.artifacts_dir) / experiment_id.value / domain / "lora_sft"
        exp_dir.mkdir(parents=True, exist_ok=True)

        if self.lora_baseline is not None:
            baseline = self.lora_baseline
        else:
            effective_rank = self.config.lora_rank * profile.lora_rank_scale
            effective_alpha = self.config.lora_alpha * profile.lora_rank_scale
            effective_epochs = self.config.lora_epochs * profile.lora_epochs_scale
            lora_cfg = LoRASFTConfig(
                model_name=self.config.model_name,
                backend=self.config.lora_backend,
                lora_rank=effective_rank,
                lora_alpha=effective_alpha,
                learning_rate=self.config.lora_lr,
                epochs=effective_epochs,
                batch_size=self.config.lora_batch_size,
                gradient_accumulation_steps=self.config.lora_grad_accum,
                adapter_output_dir=str(exp_dir / "adapters"),
                dry_run=self.config.lora_dry_run,
                max_tokens=self.config.eval_max_tokens,
            )
            if self._lora_baseline_factory is not None:
                baseline = self._lora_baseline_factory(lora_cfg)
            else:
                baseline = SoupMLXLoRABaseline(
                    lora_cfg,
                    inference_client=(
                        self._injected_model_client
                        if self._injected_model_client is not None and self.config.llm_backend == "mock"
                        else None
                    ),
                )

        logs: list[dict[str, Any]] = []
        start_time = time.perf_counter()

        r1_jsonl = baseline.prepare_dataset(r1, str(exp_dir / "round_0.jsonl"))
        if hasattr(baseline, "validate_dataset") and not self.config.lora_dry_run and self.config.lora_backend in ("soup", "soup-cli"):
            baseline.validate_dataset(r1_jsonl)  # type: ignore[attr-defined]
        res1 = baseline.train_round(r1_jsonl, round_index=0)
        logs.append(
            {
                "event": "lora_train",
                "experiment_id": experiment_id.value,
                "domain": domain,
                "round_index": 0,
                "train_samples": res1.train_samples,
                "lora_rank": res1.lora_rank,
                "lora_alpha": baseline.config.lora_alpha,
                "learning_rate": res1.learning_rate if res1.learning_rate is not None else baseline.config.learning_rate,
                "gradient_accumulation_steps": res1.gradient_accumulation_steps,
                "epochs": res1.epochs,
                "adapter_path": res1.adapter_path,
                "train_loss": res1.train_loss,
                "wall_time_sec": res1.wall_time_sec,
                "dry_run": res1.dry_run,
            }
        )

        r2_jsonl = baseline.prepare_dataset(r2, str(exp_dir / "round_1.jsonl"))
        if hasattr(baseline, "validate_dataset") and not self.config.lora_dry_run and self.config.lora_backend in ("soup", "soup-cli"):
            baseline.validate_dataset(r2_jsonl)  # type: ignore[attr-defined]
        res2 = baseline.train_round(r2_jsonl, round_index=1, resume_adapter_path=res1.adapter_path)
        logs.append(
            {
                "event": "lora_train",
                "experiment_id": experiment_id.value,
                "domain": domain,
                "round_index": 1,
                "train_samples": res2.train_samples,
                "lora_rank": res2.lora_rank,
                "lora_alpha": baseline.config.lora_alpha,
                "learning_rate": res2.learning_rate if res2.learning_rate is not None else baseline.config.learning_rate,
                "gradient_accumulation_steps": res2.gradient_accumulation_steps,
                "epochs": res2.epochs,
                "adapter_path": res2.adapter_path,
                "train_loss": res2.train_loss,
                "wall_time_sec": res2.wall_time_sec,
                "dry_run": res2.dry_run,
            }
        )

        superseded_lookup = self._build_superseded_lookup(r1, r2)
        eval_records: list[EvalRecord] = []
        for sample in test_slice:
            category = classify_sample_category(sample)
            parsed_pred = baseline.predict(sample.prompt, adapter_path=res2.adapter_path)

            last_parsed = None
            inf_client = getattr(baseline, "_inference_client", None)
            if inf_client is not None:
                last_parsed = getattr(inf_client, "last_parsed_output", None)
            if last_parsed is None:
                mlx_clients = getattr(baseline, "_mlx_clients", None)
                if isinstance(mlx_clients, dict):
                    for key, client_obj in mlx_clients.items():
                        lp = getattr(client_obj, "last_parsed_output", None)
                        if lp is not None:
                            last_parsed = lp
                            if isinstance(key, tuple) and len(key) >= 2 and key[1] == res2.adapter_path:
                                break
            raw_pred, parsed_pred, truncated = _normalize_eval_prediction(
                parsed_pred,
                last_parsed,
                context_label=f"eval:lora:{sample.sample_id}",
            )

            sup_ans: str | None = None
            if category == MetricCategory.CONFLICT_REVISION:
                for orig_id, old_ans in superseded_lookup.values():
                    if orig_id in sample.prompt:
                        sup_ans = old_ans
                        break

            record = EvalRecord(
                sample_id=sample.sample_id,
                topic=sample.topic,
                category=category,
                prompt=sample.prompt,
                expected_answer=sample.expected_answer,
                exact_fragments=sample.exact_fragments,
                raw_prediction=raw_pred,
                parsed_prediction=parsed_pred,
                truncated_thought=truncated,
                superseded_answer=sup_ans,
                memory_node_retired=None,
            )
            score, hallucinated = score_eval_record(record)
            eval_records.append(record)
            logs.append(
                {
                    "event": "eval_sample",
                    "experiment_id": experiment_id.value,
                    "domain": domain,
                    "system": "lora_sft",
                    "sample_id": sample.sample_id,
                    "category": category.value,
                    "expected_answer": sample.expected_answer,
                    "raw_prediction": raw_pred,
                    "parsed_prediction": parsed_pred,
                    "truncated_thought": truncated,
                    "score": score,
                    "hallucinated": hallucinated,
                }
            )

        if isinstance(getattr(baseline, "_mlx_clients", None), dict):
            for client_obj in baseline._mlx_clients.values():  # type: ignore[attr-defined]
                _release_mlx_memory(client_obj)

        elapsed = time.perf_counter() - start_time
        metrics = self.metrics_calculator.compute_eval_metrics(
            experiment_id,
            "lora_sft",
            round_index=2,
            records=eval_records,
            wall_time_sec=elapsed,
            domain=domain,
        )
        return metrics, logs

    def run_experiment(
        self,
        experiment_id: ExperimentID,
        *,
        _results_map: dict[ExperimentID, list[ExperimentMetrics]] | None = None,
        _resume_state: _ResumeState | None = None,
    ) -> list[ExperimentMetrics]:
        if _resume_state is None and self.config.resume:
            _resume_state = self._load_resume_state()
            self._preserved_metrics = dict(_resume_state.preserved_metrics)
            self._preserved_diags = dict(_resume_state.preserved_diags)

        profile = EXPERIMENT_PROFILES[experiment_id]
        results_root = Path(self.config.results_dir)
        logs_root = results_root / "logs"
        all_metrics: list[ExperimentMetrics] = []
        exp_diags: list[dict[str, Any]] = []

        if (
            experiment_id == ExperimentID.EXP4_TRIGGER_EFFICIENCY
            and "cll" not in self.config.systems
        ):
            _LOGGER.info(
                "Skipping %s because 'cll' is not included in systems=%s",
                experiment_id.value,
                self.config.systems,
            )
            self._last_diagnostics[experiment_id.value] = exp_diags
            return all_metrics

        for domain in self.config.domains:
            if (
                self.config.resume
                and _resume_state is not None
                and (experiment_id, domain) in _resume_state.completed_metrics
            ):
                _LOGGER.info(
                    "Resuming: skipping completed pair (%s, %s)",
                    experiment_id.value,
                    domain,
                )
                all_metrics.extend(_resume_state.completed_metrics[(experiment_id, domain)])
                exp_diags.extend(_resume_state.completed_diags.get((experiment_id, domain), []))
                self._last_diagnostics[experiment_id.value] = list(exp_diags)
                if _results_map is not None:
                    _results_map[experiment_id] = list(all_metrics)
                continue

            r1, r2, test_slice = self._load_domain_splits(domain, profile)
            if experiment_id == ExperimentID.EXP4_TRIGGER_EFFICIENCY:
                client = self._get_or_create_client()
                triggers = [
                    ("cll_trigger_max_episodes", ConfigurableBufferTrigger.for_max_episodes(2 if self.config.smoke else 8)),
                    ("cll_trigger_error_threshold", ConfigurableBufferTrigger.for_error_threshold(0.8)),
                    ("cll_trigger_round_boundary", ConfigurableBufferTrigger.for_round_boundary(window_size_rounds=1)),
                ]
                try:
                    for sys_name, trig in triggers:
                        m, logs, diag = self._run_cll_condition(
                            experiment_id=experiment_id,
                            profile=profile,
                            domain=domain,
                            system_name=sys_name,
                            r1=r1,
                            r2=r2,
                            test_slice=test_slice,
                            trigger=trig,
                            client=client,
                        )
                        _write_jsonl_log(logs_root / f"{experiment_id.value}_{domain}_{sys_name}.jsonl", logs)
                        all_metrics.append(m)
                        exp_diags.append({"domain": domain, "system": sys_name, **diag})
                finally:
                    _release_mlx_memory(client)
                self._last_diagnostics[experiment_id.value] = list(exp_diags)
                if _results_map is not None:
                    _results_map[experiment_id] = list(all_metrics)
                    self.save_summary(_results_map)
                continue

            if "cll" in self.config.systems:
                client = self._get_or_create_client()
                trigger = _build_trigger_for_profile(profile, smoke=self.config.smoke)
                cll_m, cll_logs, cll_diag = self._run_cll_condition(
                    experiment_id=experiment_id,
                    profile=profile,
                    domain=domain,
                    system_name="cll",
                    r1=r1,
                    r2=r2,
                    test_slice=test_slice,
                    trigger=trigger,
                    client=client,
                )
                _release_mlx_memory(client)
                _write_jsonl_log(logs_root / f"{experiment_id.value}_{domain}_cll.jsonl", cll_logs)
                all_metrics.append(cll_m)
                exp_diags.append({"domain": domain, "system": "cll", **cll_diag})

            if "lora_sft" in self.config.systems:
                lora_m, lora_logs = self._run_lora_condition(
                    experiment_id=experiment_id,
                    profile=profile,
                    domain=domain,
                    r1=r1,
                    r2=r2,
                    test_slice=test_slice,
                )
                _write_jsonl_log(logs_root / f"{experiment_id.value}_{domain}_lora_sft.jsonl", lora_logs)
                all_metrics.append(lora_m)

            self._last_diagnostics[experiment_id.value] = list(exp_diags)
            if _results_map is not None:
                _results_map[experiment_id] = list(all_metrics)
                self.save_summary(_results_map)

        self._last_diagnostics[experiment_id.value] = exp_diags
        return all_metrics

    def run_all(self) -> dict[ExperimentID, list[ExperimentMetrics]]:
        self._last_diagnostics = {}
        resume_state = self._load_resume_state()
        self._preserved_metrics = dict(resume_state.preserved_metrics)
        self._preserved_diags = dict(resume_state.preserved_diags)
        results: dict[ExperimentID, list[ExperimentMetrics]] = {}
        for exp_id in self.config.experiments:
            results[exp_id] = self.run_experiment(
                exp_id,
                _results_map=results,
                _resume_state=resume_state,
            )
        self.save_summary(results)
        return results

    def save_summary(
        self,
        results: dict[ExperimentID, list[ExperimentMetrics]],
    ) -> tuple[str, str]:
        results_root = Path(self.config.results_dir)
        results_root.mkdir(parents=True, exist_ok=True)

        merged_metrics: dict[tuple[ExperimentID, str, str], ExperimentMetrics] = {}
        if self.config.resume:
            for mlist in self._preserved_metrics.values():
                for m in mlist:
                    merged_metrics[(m.experiment_id, m.domain, m.system_name)] = m
        for mlist in results.values():
            for m in mlist:
                merged_metrics[(m.experiment_id, m.domain, m.system_name)] = m

        exp_order_map = {exp_id: idx for idx, exp_id in enumerate(ExperimentID)}
        domain_order_map = {dom: idx for idx, dom in enumerate(_ALL_DOMAINS)}

        def _metric_sort_key(m: ExperimentMetrics) -> tuple[int, int, int, str]:
            expected_sys = _expected_systems_for_experiment(m.experiment_id)
            sys_idx = (
                expected_sys.index(m.system_name)
                if m.system_name in expected_sys
                else len(expected_sys)
            )
            return (
                exp_order_map.get(m.experiment_id, len(exp_order_map)),
                domain_order_map.get(m.domain, len(domain_order_map)),
                sys_idx,
                m.system_name,
            )

        sorted_metrics = sorted(merged_metrics.values(), key=_metric_sort_key)
        flat_rows = [m.to_dict() for m in sorted_metrics]

        merged_details_map: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        if self.config.resume:
            for (exp_id, _dom), items in self._preserved_diags.items():
                exp_bucket = merged_details_map.setdefault(exp_id.value, {})
                for item in items:
                    d_key = (str(item.get("domain", "")), str(item.get("system", "")))
                    exp_bucket[d_key] = item
        for exp_val, items in self._last_diagnostics.items():
            if not isinstance(items, list):
                continue
            exp_bucket = merged_details_map.setdefault(exp_val, {})
            for item in items:
                if not isinstance(item, dict):
                    continue
                d_key = (str(item.get("domain", "")), str(item.get("system", "")))
                exp_bucket[d_key] = item

        merged_details: dict[str, list[dict[str, Any]]] = {}
        for exp_id in ExperimentID:
            exp_val = exp_id.value
            if exp_val not in merged_details_map:
                continue
            expected_sys = _expected_systems_for_experiment(exp_id)
            items = list(merged_details_map[exp_val].values())
            items.sort(
                key=lambda item: (
                    domain_order_map.get(str(item.get("domain", "")), len(domain_order_map)),
                    (
                        expected_sys.index(str(item.get("system", "")))
                        if str(item.get("system", "")) in expected_sys
                        else len(expected_sys)
                    ),
                    str(item.get("system", "")),
                )
            )
            merged_details[exp_val] = items

        for exp_val, bucket in merged_details_map.items():
            if exp_val not in merged_details:
                merged_details[exp_val] = list(bucket.values())

        eval_truncated = sum(int(row["truncated_thought_count"]) for row in flat_rows)
        wake_truncated = sum(
            int(item.get("wake_truncated_thoughts", 0))
            for items in merged_details.values()
            for item in items
        )
        sleep_truncated = sum(
            int(item.get("sleep_truncated_thoughts", 0))
            for items in merged_details.values()
            for item in items
        )

        config_domains = sorted(
            dict.fromkeys([*self.config.domains, *(m.domain for m in sorted_metrics)]),
            key=lambda d: (domain_order_map.get(d, len(domain_order_map)), d),
        )
        config_exps = sorted(
            dict.fromkeys([*(e.value for e in self.config.experiments), *(m.experiment_id.value for m in sorted_metrics)]),
            key=lambda ev: (
                exp_order_map.get(ExperimentID(ev), len(exp_order_map))
                if ev in {e.value for e in ExperimentID}
                else len(exp_order_map),
                ev,
            ),
        )

        summary_payload = {
            "config": {
                "domains": config_domains,
                "experiments": config_exps,
                "systems": list(self.config.systems),
                "smoke": self.config.smoke,
                "seed": self.config.seed,
                "cases_per_stratum": self.config.cases_per_stratum,
                "model_name": self.config.model_name,
                "llm_backend": self.config.llm_backend,
                "wake_max_tokens": self.config.wake_max_tokens,
                "sleep_max_tokens": self.config.sleep_max_tokens,
                "eval_max_tokens": self.config.eval_max_tokens,
                "lora_rank": self.config.lora_rank,
                "lora_alpha": self.config.lora_alpha,
                "lora_epochs": self.config.lora_epochs,
                "lora_lr": self.config.lora_lr,
                "lora_grad_accum": self.config.lora_grad_accum,
                "lora_dry_run": self.config.lora_dry_run,
            },
            "diagnostics": {
                "total_truncated_thoughts": eval_truncated + wake_truncated + sleep_truncated,
                "eval_truncated_thoughts": eval_truncated,
                "wake_truncated_thoughts": wake_truncated,
                "sleep_truncated_thoughts": sleep_truncated,
                "leakage_checks_passed": True,
                "details": merged_details,
            },
            "metrics": flat_rows,
        }
        json_path = results_root / "summary.json"
        json_tmp = results_root / "summary.json.tmp"
        json_tmp.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(json_tmp, json_path)

        csv_path = results_root / "summary.csv"
        csv_tmp = results_root / "summary.csv.tmp"
        fieldnames = [
            "experiment_id",
            "system_name",
            "domain",
            "round_index",
            "total_eval_samples",
            "accuracy",
            "literal_exact_match",
            "rule_chain_accuracy",
            "conflict_revision_accuracy",
            "retention_score",
            "hallucination_rate",
            "truncated_thought_count",
            "wall_time_sec",
        ]
        with csv_tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in flat_rows:
                writer.writerow({k: row[k] for k in fieldnames})
        os.replace(csv_tmp, csv_path)

        return str(json_path), str(csv_path)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="NOX Cognitive Learning Loop vs LoRA SFT Runner")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke slice")
    parser.add_argument("--domain", default="math", help="Comma-separated domains or 'all'")
    parser.add_argument("--exp", default="exp1,exp3", help="Comma-separated experiments (exp1..exp5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases-per-stratum", type=int, default=40)
    parser.add_argument("--backend", default="mlx", choices=["mlx", "ollama", "mock"])
    parser.add_argument("--model", default="lmstudio-community/gemma-4-E4B-it-MLX-4bit")
    parser.add_argument("--wake-max-tokens", type=int, default=1536)
    parser.add_argument("--sleep-max-tokens", type=int, default=4096)
    parser.add_argument("--eval-max-tokens", type=int, default=1536)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-epochs", type=int, default=10)
    parser.add_argument("--lora-lr", type=float, default=3e-4)
    parser.add_argument("--lora-grad-accum", type=int, default=1)
    parser.add_argument("--lora-dry-run", action="store_true")
    parser.add_argument(
        "--systems",
        default="all",
        help="Systems to run: 'all', 'cll', 'lora_sft', or comma-separated subset",
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--artifacts-dir", default="artifacts/experiments")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (experiment_id, domain) pairs already completed in results/summary.json when config matches",
    )
    args = parser.parse_args(argv)

    cfg = ExperimentRunConfig(
        domains=parse_domains(args.domain),
        experiments=parse_experiment_ids(args.exp),
        smoke=args.smoke,
        seed=args.seed,
        cases_per_stratum=args.cases_per_stratum,
        model_name=args.model,
        llm_backend=args.backend,
        wake_max_tokens=args.wake_max_tokens,
        sleep_max_tokens=args.sleep_max_tokens,
        eval_max_tokens=args.eval_max_tokens,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_epochs=args.lora_epochs,
        lora_lr=args.lora_lr,
        lora_grad_accum=args.lora_grad_accum,
        lora_dry_run=args.lora_dry_run,
        systems=parse_systems(args.systems),
        results_dir=args.results_dir,
        artifacts_dir=args.artifacts_dir,
        resume=args.resume,
    )
    runner = NOXExperimentRunner(config=cfg)
    results = runner.run_all()
    print(f"Summary saved to {cfg.results_dir}/summary.json and {cfg.results_dir}/summary.csv")
    for exp_id, mlist in results.items():
        for m in mlist:
            print(
                f"{exp_id.value} | {m.domain} | {m.system_name} | "
                f"acc={m.accuracy:.3f} | lit={m.literal_exact_match:.3f} | "
                f"rule={m.rule_chain_accuracy:.3f} | rev={m.conflict_revision_accuracy:.3f} | "
                f"ret={m.retention_score:.3f} | trunc={m.truncated_thought_count} | "
                f"time={m.wall_time_sec:.2f}s"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
