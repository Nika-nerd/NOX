# NOX — Cognitive Learning Loop (CLL)

**NOX** is a research framework and benchmark for **sequential knowledge updates on a local LLM**. It compares two ways of teaching a model new facts and rules in rounds, *without* giving it the original source documents at test time:

- **CLL (Cognitive Learning Loop)** — a non-parametric cycle of online inference, episode buffering and offline memory consolidation. Base weights are never changed.
- **LoRA SFT** — a parametric baseline that fine-tunes adapters on the same episodes.

Everything runs locally on Apple Silicon via [MLX](https://github.com/ml-explore/mlx), using `lmstudio-community/gemma-4-E4B-it-MLX-4bit`.

> The full write-up is in the technical report *"NOX (Cognitive Learning Loop): Comparing Non-Parametric Memory Consolidation and LoRA SFT for Sequential Knowledge Updates on a Local LLM"* (PDF in this repository).

---

## Why

On-device models receive new specifications, rules and factual updates over time (rounds `t = 0, 1, 2`), and are later queried **without the source text in the prompt**. NOX tests four requirements at once:

1. **Exact literal retention** — verbatim identifiers, constants, error codes, quotes.
2. **Conditional rule execution** — multi-step rules (`X AND Y ⇒ Z`) with exceptions.
3. **Belief revision** — later rounds must supersede earlier, conflicting statements.
4. **Noise resistance** — distractor episodes must be ignored.

---

## How CLL works

### Wake (online, no weight updates)
For each incoming episode the pipeline records the episode id, domain, round, retrieved memory references, the model's expectation, the ground-truth reference and a scalar **prediction error**. Episodes that pass the configured filter (`wake_filter_mode`: `all`, `threshold`, `top_50_percent`) are buffered for later consolidation.

### Consolidation triggers
| Trigger | Fires when |
|---|---|
| `max_episodes` | buffered episodes reach the configured cap |
| `error_threshold` | accumulated prediction error crosses a threshold |
| `round_boundary` | a sequential round ends |

### Sleep (offline consolidation)
Buffered episodes are turned into a graph of structured memory nodes:

- **`LITERAL`** nodes — exact values to be reproduced verbatim
- **`RULE`** nodes — conditional logic with exceptions

Each node has a lifecycle status (`VERIFIED`, `CONTESTED`, `SUPERSEDED`, `INVALIDATED`), source attribution, conflict links (`conflicts_with_id` / `supersedes_id`) and a `revision_reason`. When the model's structured JSON output is incomplete or malformed, a deterministic fallback keeps the store valid (`sleep_used_fallback: true`).

---

## Benchmark design

- **Experiments**

| ID | Purpose |
|---|---|
| `exp1_sequential_retention` | Retain Round 0/1 knowledge after later updates |
| `exp2_belief_revision` | Supersede outdated rules and facts |
| `exp3_literal_fidelity` | Literal-biased episode selection profile |
| `exp4_trigger_efficiency` | Compare the three consolidation triggers |
| `exp5_lora_vs_cll_compute` | Scale LoRA (rank 16, 20 epochs) against CLL |

- **Domains:** `literature`, `math`, `news`, `tech_rules`
- **Systems:** `cll`, `lora_sft`, `cll_trigger_max_episodes`, `cll_trigger_error_threshold`, `cll_trigger_round_boundary`
- **Evaluation:** 12 test queries per domain and experiment (`LITERAL` 3, `RULE_CHAIN` 2, `CONFLICT_REVISION` 4, `RETENTION` 3)

### Metrics
`accuracy`, `literal_exact_match`, `rule_chain_accuracy`, `conflict_revision_accuracy`, `retention_score`, `hallucination_rate`, `truncated_thought_count`, `wall_time_sec`.

---

## Headline results

Full run: 44 records, `cases_per_stratum=40`, `seed=42`, about 8.25 h on a MacBook Pro (M1 Pro).

| System group | Mean accuracy | Mean hallucination | Mean runtime / run |
|---|---|---|---|
| CLL family (28 rows) | **0.622** | 0.247 | ~894.5 s |
| Calibrated LoRA SFT (16 rows) | 0.167 | 0.833 | ~291.8 s |

- CLL reaches **0.917–1.000** accuracy in `math` and `tech_rules`, and `retention_score = 1.000` in most scenarios.
- LoRA SFT lowers training loss (e.g. 3.5768 → 0.2499 in `tech_rules`) but scores **0.000** on exact literal recall and multi-step rule chains.
- Scaling LoRA to rank 16 / 20 epochs doubles training time and lifts mean accuracy only to 0.229.
- **Costs and failure modes of CLL:** about 3.07× higher runtime; weak `news` domain; collapsed revision accuracy under literal-biased profiles (`exp3`); 3 truncated reasoning chains in `math`; 7 Sleep cycles that needed the JSON fallback.

See the report for the per-experiment tables and diagnostics.

---

## Requirements

- Apple Silicon Mac (developed on M1 Pro) with macOS
- Python 3.10+
- [MLX](https://github.com/ml-explore/mlx) and `mlx-lm`
- [soup-cli](https://github.com/) for LoRA SFT training (used by the `lora_sft` baseline)
- Access to the Hugging Face model `lmstudio-community/gemma-4-E4B-it-MLX-4bit`

```bash
git clone https://github.com/Nika-nerd/NOX.git
cd NOX
python -m venv .venv && source .venv/bin/activate
```

---

## Running the benchmark

Smoke test:

```bash
python <> --smoke
```

Full benchmark (the command used for the report):

```bash
caffeinate -i python <> \
  --domain all \
  --exp exp1,exp2,exp3,exp4,exp5 \
  --cases-per-stratum 40 \
  --resume
```

Run only the LoRA baseline on one experiment and domain:

```bash
python <> --exp exp1 --domain math --cases-per-stratum 40 --systems lora_sft
```

`--resume` continues from an existing `results/summary.json`; if none exists the run starts fresh.

### Default configuration

| Parameter | Value |
|---|---|
| Model | `lmstudio-community/gemma-4-E4B-it-MLX-4bit` |
| Seed | 42 |
| `wake_max_tokens` / `sleep_max_tokens` / `eval_max_tokens` | 1536 / 4096 / 1536 |
| LoRA baseline | rank 8, alpha 16, lr 3e-4, 10 epochs, batch size 2, grad. accumulation 1 |
| LoRA targets | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| LoRA scale-up (`exp5`) | rank 16, alpha 32, 20 epochs |

---

## Outputs

```
results/
├── summary.json      # aggregated metrics + CLL consolidation diagnostics
├── summary.csv       # 44 rows, one per experiment / system / domain
└── logs/*.jsonl      # per-run wake_step and lora_train events
```

`summary.csv` columns: `experiment_id`, `system_name`, `domain`, `round_index`, `total_eval_samples`, `accuracy`, `literal_exact_match`, `rule_chain_accuracy`, `conflict_revision_accuracy`, `retention_score`, `hallucination_rate`, `truncated_thought_count`, `wall_time_sec`.

The run records `leakage_checks_passed` to confirm that source text does not leak into evaluation prompts.

---

## Tests

```bash
pytest
```

The project has 58 unit tests.

---

## Known limitations

- A single 4-bit backbone on a single machine, with 12 evaluation samples per experiment / domain / system cell.
- In `exp2/news`, `SUPERSEDED` entries emitted by the model were not applied to the store (empty `conflict_resolutions`).
- All three trigger policies in `exp4` produced identical accuracy at this episode budget, so efficiency differences need tighter budgets to measure.
- LoRA loss increased in `exp5/literature` (4.2586 → 5.2923); other learning rates and schedules are untested.

