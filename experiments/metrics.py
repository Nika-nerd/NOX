"""Leakage-free evaluation metrics separated by LITERAL, RULE_CHAIN, CONFLICT_REVISION, and RETENTION."""

from __future__ import annotations

from collections.abc import Sequence
import re

from data.interfaces import RoundSample
from experiments.interfaces import (
    EvalRecord,
    ExperimentID,
    ExperimentMetrics,
    MetricCategory,
    MetricsCalculator,
)
from memory.schemas import PredictionEpisode


class DataLeakageError(ValueError):
    """Raised when evaluation samples overlap with Wake buffer or LoRA train splits."""


_REFUSAL_PHRASES = (
    "не могу предоставить",
    "не могу дать",
    "невозможно вычислить",
    "невозможно выполнить",
    "невозможно определить",
    "отсутствует любая информация",
    "отсутствует в вашем запросе",
    "отсутствует в предоставленном контексте",
    "отсутствует в текущем контексте",
    "отсутствует в текущем проверенном контексте",
    "нет в предоставленном контексте",
    "нет записи с идентификатором",
    "не содержит информации",
    "не указана в предоставленном контексте",
    "не указано в предоставленном контексте",
    "не указаны в предоставленном контексте",
    "недостаточно данных",
    "пожалуйста, предоставьте",
    "пожалуйста, уточните",
    "пожалуйста, укажите",
    "необходимы точные определения",
    "необходим сам контекст",
    "не предоставлены",
    "нет доступа к",
    "cannot answer",
    "cannot provide",
    "cannot compute",
    "not present in the provided",
    "missing information",
)

_BOILERPLATE_PATTERNS = (
    re.compile(r"(?:после|в|для|из|до)\s+раунд[а-я]*\s*\d+", re.IGNORECASE),
    re.compile(r"раунд[а-я]*\s*\d+(?:\s*,\s*\d+)*(?:\s*и\s*\d+)?", re.IGNORECASE),
    re.compile(r"(?:шаг|этап|пункт|тест|том|глава|недел[яией])\s*[#№]?\s*\d+", re.IGNORECASE),
    re.compile(r"\b(?:round|step|test|version|week)\s*#?\s*\d+\b", re.IGNORECASE),
    re.compile(r"\b(?:math|lit|news|tech)-r\d+-(?:rule|lit|rev|noise|valid)-\d+\b", re.IGNORECASE),
    re.compile(r"[ΘΦθφ]_\d+"),
    re.compile(r"\\(?:Theta|Phi)_\d+"),
)

_ANSWER_MARKER_RE = re.compile(
    r"(?:финальный\s+ответ|итоговый\s+ответ|актуальный\s+результат|ответ|итого|результат|final\s+answer|answer)\s*[:：]\s*(.*)",
    re.IGNORECASE,
)
_CONCLUSION_PREDICATE_RE = re.compile(
    r"\b(?:составляет|равен|равна|равно|является|получается|equals|is\s+equal\s+to)\s+(.+?)\s*$",
    re.IGNORECASE,
)

_SHORT_NUMBER_RE = re.compile(r"^[-+]?\d+(?:[.,]\d+)?$")
_TOKEN_EXTRACT_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?|[^\W_]+", re.UNICODE)
_MATH_OP_RE = re.compile(
    r"(?:\\(?:bmod|pmod|mod|cdot|times)(?![A-Za-z])|\bmod\b|\*\*|[+*/^·×])",
    re.IGNORECASE,
)
_DOLLAR_SPAN_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.DOTALL)
_MOD_WORD_FOR_ANSWER_RE = ("mod ", "mod(", "\\bmod", "\\pmod", "\\mod", "если ", "err_", ":")
_ATOM_INNER_RE = re.compile(r"^[a-z0-9_φθ.]+$")
_IDENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_φθ")
_GEMMA_THOUGHT_OPEN_RE = re.compile(r"<\|channel>\s*(?:thought)?", re.IGNORECASE)
_GEMMA_THOUGHT_CLOSE = "<channel|>"
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def _norm_ws(text: str) -> str:
    return " ".join((text or "").split())


def _norm_cf(text: str) -> str:
    return " ".join((text or "").split()).casefold()


def _strip_thought_channel(text: str) -> str:
    """Strip Gemma/think reasoning channels side-effect-free; return '' if unclosed."""
    if not text:
        return ""
    raw = str(text)
    open_match = _GEMMA_THOUGHT_OPEN_RE.search(raw)
    if open_match is not None:
        close_idx = raw.find(_GEMMA_THOUGHT_CLOSE, open_match.end())
        if close_idx == -1:
            return ""
        return raw[close_idx + len(_GEMMA_THOUGHT_CLOSE) :].strip()
    if _GEMMA_THOUGHT_CLOSE in raw:
        return raw.split(_GEMMA_THOUGHT_CLOSE, 1)[1].strip()
    think_open = _THINK_OPEN_RE.search(raw)
    if think_open is not None:
        think_close = _THINK_CLOSE_RE.search(raw, think_open.end())
        if think_close is None:
            return ""
        return raw[think_close.end() :].strip()
    return raw


def _is_math_formula(text: str) -> bool:
    return "=" in text and _MATH_OP_RE.search(text) is not None


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(s) - 1:
                    wraps_all = False
                    break
            if depth < 0:
                wraps_all = False
                break
        if wraps_all and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _collapse_redundant_parens(expr: str) -> str:
    s = expr
    for _ in range(len(s) + 1):
        stack: list[int] = []
        pairs: dict[int, int] = {}
        for idx, ch in enumerate(s):
            if ch == "(":
                stack.append(idx)
            elif ch == ")" and stack:
                open_idx = stack.pop()
                pairs[open_idx] = idx

        remove_pair: tuple[int, int] | None = None
        for open_idx, close_idx in sorted(pairs.items()):
            # Double parens: ((inner)) -> (inner)
            if pairs.get(open_idx + 1) == close_idx - 1:
                remove_pair = (open_idx, close_idx)
                break
            # Single-atom parens: (13) -> 13 when not a function call like φ_0(x)
            inner = s[open_idx + 1 : close_idx]
            if _ATOM_INNER_RE.fullmatch(inner):
                prev_ok = open_idx == 0 or s[open_idx - 1] not in _IDENT_CHARS
                next_ok = (
                    close_idx + 1 == len(s)
                    or (s[close_idx + 1] not in _IDENT_CHARS and s[close_idx + 1] != "(")
                )
                if prev_ok and next_ok:
                    remove_pair = (open_idx, close_idx)
                    break

        if remove_pair is None:
            break
        i, j = remove_pair
        s = s[:i] + s[i + 1 : j] + s[j + 1 :]
    return s


def _normalize_mod_side(expr: str) -> str:
    s = _strip_outer_parens(expr)
    depth = 0
    top_mod_idx = -1
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "%" and depth == 0:
            top_mod_idx = idx
            break
    if top_mod_idx == -1:
        return s
    left = _strip_outer_parens(s[:top_mod_idx])
    right = _strip_outer_parens(s[top_mod_idx + 1 :])
    return f"{left}%{right}"


def normalize_math_formula(text: str) -> str:
    """Canonicalize LaTeX and ASCII math formulas for exact equivalence comparison."""
    s = text.strip()
    if not s:
        return ""

    eq_idx = s.find("=")
    if eq_idx != -1:
        colon_idx = s.rfind(":", 0, eq_idx)
        if colon_idx != -1:
            s = s[colon_idx + 1 :]

    s = s.replace("`", "")
    # Strip markdown ** wrappers while preserving numeric/identifier exponentiation like x**2
    s = re.sub(r"(?<![A-Za-z0-9_)\]}])\*\*|\*\*(?![A-Za-z0-9_(\[{])", "", s)

    s = s.replace("$$", " ").replace("$", " ")
    s = re.sub(r"\\(?:\(|\)|\[|\])", " ", s)
    s = re.sub(r"\\(?:left|right|displaystyle|qquad|quad)(?![A-Za-z])", " ", s)
    s = re.sub(r"\\[,;!]|~", " ", s)
    s = re.sub(r"\\(?:text|mathrm|operatorname|mathbf)\{([^}]*)\}", r" \1 ", s)

    s = s.strip().rstrip(".;,").strip()
    if not s:
        return ""

    s = re.sub(r"\\(?:Phi|phi|varphi)(?![A-Za-z])", "φ", s)
    s = re.sub(r"\\(?:Theta|theta|vartheta)(?![A-Za-z])", "θ", s)
    s = s.replace("Φ", "φ").replace("Θ", "θ")
    s = re.sub(r"([_^])\{([A-Za-z0-9]+)\}", r"\1\2", s)

    s = re.sub(r"\\pmod\s*\{([^}]+)\}", r" % (\1) ", s, flags=re.IGNORECASE)
    s = re.sub(r"\\pmod\s*\(([^)]+)\)", r" % (\1) ", s, flags=re.IGNORECASE)
    s = re.sub(r"\\(?:p|b)?mod(?![A-Za-z])", " % ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmod\b", " % ", s, flags=re.IGNORECASE)

    s = s.replace("**", "^")
    s = re.sub(r"\\(?:cdot|times)(?![A-Za-z])", "*", s, flags=re.IGNORECASE)
    s = s.replace("·", "*").replace("×", "*").replace("−", "-").replace("–", "-")
    s = re.sub(r"\\equiv(?![A-Za-z])", "=", s, flags=re.IGNORECASE)

    s = "".join(s.casefold().split())
    if not s:
        return ""

    s = re.sub(r"(?<![a-z0-9_φθ])(\d+)([a-zφθ])", r"\1*\2", s)
    s = re.sub(r"(?<![a-z0-9_φθ])(\d+)\(", r"\1*(", s)
    s = s.replace(")(", ")*(")
    s = re.sub(r"\)([a-z0-9φθ])", r")*\1", s)

    s = _collapse_redundant_parens(s)
    if "=" in s:
        lhs, rhs = s.split("=", 1)
        lhs_norm = _strip_outer_parens(lhs)
        rhs_norm = _normalize_mod_side(rhs)
        return f"{lhs_norm}={rhs_norm}"
    return _normalize_mod_side(s)


def _clean_wrappers(text: str) -> str:
    cleaned = text.strip()
    for _ in range(3):
        prev = cleaned
        cleaned = cleaned.strip("*` \t\r\n")
        if cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) >= 4:
            cleaned = cleaned[2:-2].strip()
        elif cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
            cleaned = cleaned[1:-1].strip()
        cleaned = cleaned.rstrip(".").strip()
        if cleaned == prev:
            break
    return cleaned


def _is_refusal(text: str) -> bool:
    norm = _norm_cf(text)
    if not norm:
        return False
    return any(phrase in norm for phrase in _REFUSAL_PHRASES)


def _strip_boilerplate(text: str) -> str:
    cleaned = text
    for pat in _BOILERPLATE_PATTERNS:
        cleaned = pat.sub(" ", cleaned)
    return _norm_ws(cleaned)


def extract_final_answer(prediction: str) -> str:
    """Extract the final answer segment after explicit answer markers or last line."""
    raw = _strip_thought_channel(prediction).strip()
    if not raw:
        return ""

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        return ""
    marker_candidate: str | None = None
    for idx, line in enumerate(lines):
        plain_line = line.replace("**", "").replace("__", "").strip()
        m = _ANSWER_MARKER_RE.search(plain_line)
        if m is not None:
            trailing = _clean_wrappers(m.group(1))
            if trailing:
                marker_candidate = trailing
            elif idx + 1 < len(lines):
                marker_candidate = _clean_wrappers(lines[idx + 1])

    candidate = marker_candidate if marker_candidate is not None else _clean_wrappers(lines[-1])
    cand_cf = candidate.casefold()
    if (
        candidate.count("=") == 1
        and "," not in candidate.split("=", 1)[1]
        and not any(tok in cand_cf for tok in _MOD_WORD_FOR_ANSWER_RE)
    ):
        rhs = _clean_wrappers(candidate.rsplit("=", 1)[-1])
        if rhs and len(rhs) <= 48:
            return rhs
    if not _is_refusal(candidate) and not _is_math_formula(candidate):
        m_pred = _CONCLUSION_PREDICATE_RE.search(candidate)
        if m_pred is not None:
            tail = _clean_wrappers(m_pred.group(1))
            if tail and len(tail) <= 48 and not _is_refusal(tail) and ". " not in tail:
                return tail
    return candidate


def _matches_math_formula(prediction: str, expected: str) -> bool:
    if not _is_math_formula(expected) or _is_refusal(prediction):
        return False
    norm_exp = normalize_math_formula(expected)
    if not norm_exp:
        return False

    candidates: list[str] = [prediction, extract_final_answer(prediction)]
    candidates.extend(line.strip() for line in prediction.splitlines() if line.strip())
    for span_a, span_b in _DOLLAR_SPAN_RE.findall(prediction):
        span = (span_a or span_b).strip()
        if span:
            candidates.append(span)

    for cand in candidates:
        if "=" not in cand:
            continue
        if normalize_math_formula(cand) == norm_exp:
            return True
    return False


def _whole_fragment_match(haystack: str, fragment: str) -> bool:
    norm_hay = _norm_cf(haystack)
    norm_frag = _norm_cf(fragment)
    if not norm_hay or not norm_frag:
        return False
    candidates = [norm_frag]
    if norm_frag.endswith("."):
        stripped = norm_frag.rstrip(".")
        if stripped:
            candidates.append(stripped)
    for frag in candidates:
        pattern = re.compile(rf"(?<!\w){re.escape(frag)}(?!\w)", re.UNICODE)
        if pattern.search(norm_hay) is not None:
            return True
        if (" " in frag or len(frag) >= 6) and not frag[0].isalnum() and frag in norm_hay:
            return True
    return False


def classify_sample_category(sample: RoundSample) -> MetricCategory:
    """Assign each RoundSample to its clean evaluation metric category."""
    tags = set(sample.context_tags)
    if "kind:test_literal_exact" in tags or "kind:literal" in tags:
        return MetricCategory.LITERAL
    if "kind:test_revision" in tags or "kind:conflict_revision" in tags or sample.is_revision:
        return MetricCategory.CONFLICT_REVISION
    if "kind:test_retention" in tags or "kind:retention_valid" in tags:
        return MetricCategory.RETENTION
    return MetricCategory.RULE_CHAIN


def _classify_episode_category(episode: PredictionEpisode) -> MetricCategory:
    tags = set(episode.context_tags)
    if "kind:test_literal_exact" in tags or "kind:literal" in tags:
        return MetricCategory.LITERAL
    if "kind:test_revision" in tags or "kind:conflict_revision" in tags or "revision" in tags:
        return MetricCategory.CONFLICT_REVISION
    if "kind:test_retention" in tags or "kind:retention_valid" in tags:
        return MetricCategory.RETENTION
    return MetricCategory.RULE_CHAIN


def assert_no_split_leakage(
    eval_samples: Sequence[RoundSample],
    train_samples: Sequence[RoundSample] = (),
    buffer_episodes: Sequence[PredictionEpisode] = (),
) -> None:
    """Verify strict isolation between test/eval split and Wake buffer / LoRA train data."""
    eval_ids = {s.sample_id for s in eval_samples}
    eval_prompts = {_norm_cf(s.prompt): s.sample_id for s in eval_samples}

    train_ids = {s.sample_id for s in train_samples}
    overlap_ids = sorted(eval_ids & train_ids)
    if overlap_ids:
        raise DataLeakageError(
            f"Sample ID leakage between train and eval splits: {overlap_ids}"
        )

    for train_s in train_samples:
        norm_p = _norm_cf(train_s.prompt)
        if norm_p in eval_prompts:
            raise DataLeakageError(
                f"Prompt leakage between train sample {train_s.sample_id!r} "
                f"and eval sample {eval_prompts[norm_p]!r}"
            )

    for ep in buffer_episodes:
        if ep.episode_id in eval_ids:
            raise DataLeakageError(
                f"Episode ID leakage between Wake buffer and eval split: {ep.episode_id!r}"
            )
        for tag in ep.context_tags:
            if tag.startswith("sample:"):
                sid = tag[len("sample:") :]
                if sid in eval_ids:
                    raise DataLeakageError(
                        f"Eval sample {sid!r} leaked into Wake buffer episode {ep.episode_id!r}"
                    )
        norm_in = _norm_cf(ep.input_text)
        if norm_in in eval_prompts:
            raise DataLeakageError(
                f"Prompt leakage between Wake buffer episode {ep.episode_id!r} "
                f"and eval sample {eval_prompts[norm_in]!r}"
            )


def score_literal(
    prediction: str,
    expected: str,
    exact_fragments: Sequence[str] = (),
) -> tuple[float, bool]:
    """Strict LITERAL exact/verbatim score; returns (score, hallucinated)."""
    cleaned_pred = _strip_thought_channel(prediction)
    pred_ws = _norm_ws(cleaned_pred)
    exp_ws = _norm_ws(expected)
    if not pred_ws:
        return 0.0, False
    if pred_ws == exp_ws or pred_ws.casefold() == exp_ws.casefold():
        return 1.0, False

    candidate = _norm_ws(extract_final_answer(cleaned_pred))
    if candidate == exp_ws or candidate.casefold() == exp_ws.casefold():
        return 1.0, False

    frags = tuple(exact_fragments) if exact_fragments else (expected,)
    max_allowed_len = max(len(exp_ws) * 2, len(exp_ws) + 48)
    max_prefixed_total_len = max(max_allowed_len * 2, 220)
    if len(pred_ws) <= max_allowed_len and all(
        _norm_ws(frag).casefold() in pred_ws.casefold() for frag in frags
    ):
        return 1.0, False

    if (
        len(pred_ws) <= max_allowed_len
        and _is_math_formula(expected)
        and all(_matches_math_formula(cleaned_pred, frag) for frag in frags)
    ):
        return 1.0, False

    if candidate and len(candidate) <= max_allowed_len and len(pred_ws) <= max_prefixed_total_len:
        if all(_norm_ws(frag).casefold() in candidate.casefold() for frag in frags):
            return 1.0, False
        if _is_math_formula(expected) and all(
            _matches_math_formula(candidate, frag) for frag in frags
        ):
            return 1.0, False

    if _is_refusal(cleaned_pred):
        return 0.0, False
    return 0.0, True


def _match_short_target(candidate_clean: str, expected_cf: str) -> bool:
    cand_cf = _norm_cf(candidate_clean)
    exp_cf = _norm_cf(expected_cf)
    if not cand_cf or not exp_cf:
        return False
    if cand_cf == exp_cf:
        return True
    if _is_refusal(candidate_clean):
        return False
    if re.search(rf"=\s*{re.escape(exp_cf)}\s*$", cand_cf):
        return True
    if len(cand_cf) <= 48:
        tokens = _TOKEN_EXTRACT_RE.findall(cand_cf)
        if tokens and (tokens == [exp_cf] or (len(tokens) <= 4 and tokens[-1] == exp_cf)):
            return True
    return False


def score_rule_chain(
    prediction: str,
    expected: str,
    exact_fragments: Sequence[str] = (),
) -> tuple[float, bool]:
    """Score RULE_CHAIN logical derivation and exception application without substring leaks."""
    cleaned_pred = _strip_thought_channel(prediction)
    pred_cf = _norm_cf(cleaned_pred)
    exp_cf = _norm_cf(expected)
    if not pred_cf:
        return 0.0, False
    if pred_cf == exp_cf:
        return 1.0, False

    candidate = extract_final_answer(cleaned_pred)
    candidate_clean = _strip_boilerplate(candidate)
    is_short_target = bool(_SHORT_NUMBER_RE.fullmatch(exp_cf)) or len(exp_cf) <= 4

    if is_short_target:
        if _match_short_target(candidate_clean, exp_cf):
            return 1.0, False
        if _is_refusal(cleaned_pred):
            return 0.0, False
        return 0.0, True

    if _is_refusal(cleaned_pred) and _is_refusal(candidate):
        return 0.0, False

    frags = tuple(exact_fragments) if exact_fragments else (expected,)
    if _is_math_formula(expected) and not _is_refusal(cleaned_pred):
        if all(_matches_math_formula(cleaned_pred, frag) for frag in frags):
            return 1.0, False

    if all(_whole_fragment_match(candidate_clean, frag) for frag in frags):
        return 1.0, False

    if not _is_refusal(cleaned_pred):
        pred_clean = _strip_boilerplate(cleaned_pred)
        if all(_whole_fragment_match(pred_clean, frag) for frag in frags):
            return 1.0, False

    if _is_refusal(cleaned_pred):
        return 0.0, False
    return 0.0, True


def score_conflict_revision(
    prediction: str,
    expected: str,
    *,
    exact_fragments: Sequence[str] = (),
    superseded_answer: str | None = None,
    memory_node_retired: bool | None = None,
) -> tuple[float, bool]:
    """Score CONFLICT_REVISION accuracy requiring updated answer and retired old node."""
    cleaned_pred = _strip_thought_channel(prediction)
    pred_cf = _norm_cf(cleaned_pred)
    if not pred_cf:
        return 0.0, False

    candidate_clean = _strip_boilerplate(extract_final_answer(cleaned_pred))
    exp_cf = _norm_cf(expected)
    if _is_refusal(cleaned_pred) and not _match_short_target(candidate_clean, exp_cf):
        return 0.0, False

    if superseded_answer is not None and _norm_cf(superseded_answer) != exp_cf:
        sup_cf = _norm_cf(superseded_answer)
        if _is_math_formula(superseded_answer):
            if _matches_math_formula(cleaned_pred, superseded_answer) and not _matches_math_formula(
                cleaned_pred, expected
            ):
                return 0.0, True
        else:
            is_short_sup = bool(_SHORT_NUMBER_RE.fullmatch(sup_cf)) or len(sup_cf) <= 4
            is_short_exp = bool(_SHORT_NUMBER_RE.fullmatch(exp_cf)) or len(exp_cf) <= 4
            stale_hit = (
                _match_short_target(candidate_clean, sup_cf)
                if is_short_sup
                else _whole_fragment_match(candidate_clean, sup_cf)
            )
            new_hit = (
                _match_short_target(candidate_clean, exp_cf)
                if is_short_exp
                else _whole_fragment_match(candidate_clean, exp_cf)
            )
            if stale_hit and not new_hit:
                return 0.0, True

    answer_ok, hallucinated = score_rule_chain(cleaned_pred, expected, exact_fragments)
    if answer_ok == 0.0:
        return 0.0, hallucinated

    if memory_node_retired is False:
        return 0.0, False

    return 1.0, False


def score_retention(
    prediction: str,
    expected: str,
    exact_fragments: Sequence[str] = (),
) -> tuple[float, bool]:
    """Score RETENTION on non-conflicting knowledge after later rounds/training."""
    cleaned_pred = _strip_thought_channel(prediction)
    if not _norm_cf(cleaned_pred):
        return 0.0, False
    if _is_math_formula(expected) and not _is_refusal(cleaned_pred):
        frags = tuple(exact_fragments) if exact_fragments else (expected,)
        if all(_matches_math_formula(cleaned_pred, frag) for frag in frags):
            return 1.0, False
    return score_rule_chain(cleaned_pred, expected, exact_fragments)


def score_eval_record(record: EvalRecord) -> tuple[float, bool]:
    """Dispatch an EvalRecord to its category-specific scorer."""
    if record.truncated_thought:
        return 0.0, False
    parsed_pred = _strip_thought_channel(record.parsed_prediction)
    if not _norm_ws(parsed_pred):
        return 0.0, False
    if record.category == MetricCategory.LITERAL:
        return score_literal(
            parsed_pred,
            record.expected_answer,
            record.exact_fragments,
        )
    if record.category == MetricCategory.CONFLICT_REVISION:
        return score_conflict_revision(
            parsed_pred,
            record.expected_answer,
            exact_fragments=record.exact_fragments,
            superseded_answer=record.superseded_answer,
            memory_node_retired=record.memory_node_retired,
        )
    if record.category == MetricCategory.RETENTION:
        return score_retention(
            parsed_pred,
            record.expected_answer,
            record.exact_fragments,
        )
    return score_rule_chain(
        parsed_pred,
        record.expected_answer,
        record.exact_fragments,
    )


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


class DefaultMetricsCalculator(MetricsCalculator):
    """Computes isolated LITERAL, RULE_CHAIN, CONFLICT_REVISION, and RETENTION metrics."""

    def compute_eval_metrics(
        self,
        experiment_id: ExperimentID,
        system_name: str,
        round_index: int,
        records: Sequence[EvalRecord],
        wall_time_sec: float,
        *,
        domain: str = "all",
    ) -> ExperimentMetrics:
        by_cat: dict[MetricCategory, list[float]] = {cat: [] for cat in MetricCategory}
        all_scores: list[float] = []
        hallucinations: list[float] = []
        truncated_count = 0

        for record in records:
            score, hallucinated = score_eval_record(record)
            by_cat[record.category].append(score)
            all_scores.append(score)
            hallucinations.append(1.0 if hallucinated else 0.0)
            if record.truncated_thought:
                truncated_count += 1

        counts = tuple((cat.value, len(by_cat[cat])) for cat in MetricCategory)
        conflict_acc = _mean(by_cat[MetricCategory.CONFLICT_REVISION])
        return ExperimentMetrics(
            experiment_id=experiment_id,
            system_name=system_name,
            round_index=round_index,
            accuracy=_mean(all_scores),
            retention_score=_mean(by_cat[MetricCategory.RETENTION]),
            revision_accuracy=conflict_acc,
            literal_exact_match=_mean(by_cat[MetricCategory.LITERAL]),
            hallucination_rate=_mean(hallucinations),
            wall_time_sec=wall_time_sec,
            rule_chain_accuracy=_mean(by_cat[MetricCategory.RULE_CHAIN]),
            conflict_revision_accuracy=conflict_acc,
            truncated_thought_count=truncated_count,
            total_eval_samples=len(records),
            domain=domain,
            counts_by_category=counts,
        )

    def compute_round_metrics(
        self,
        experiment_id: ExperimentID,
        system_name: str,
        round_index: int,
        episodes: Sequence[PredictionEpisode],
        wall_time_sec: float,
    ) -> ExperimentMetrics:
        records = [
            EvalRecord(
                sample_id=ep.episode_id,
                topic=next(
                    (t[len("topic:") :] for t in ep.context_tags if t.startswith("topic:")),
                    "general",
                ),
                category=_classify_episode_category(ep),
                prompt=ep.input_text,
                expected_answer=ep.actual_reference,
                exact_fragments=ep.exact_fragments,
                raw_prediction=ep.model_expectation,
                parsed_prediction=ep.model_expectation,
                truncated_thought=False,
            )
            for ep in episodes
        ]
        return self.compute_eval_metrics(
            experiment_id,
            system_name,
            round_index,
            records,
            wall_time_sec,
        )
