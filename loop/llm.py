"""Local LLM adapters (Ollama / MLX) for gemma4:e4b plus deterministic MockLLMClient and thought-block parsing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import re
from typing import Any
import urllib.error
import urllib.request

from loop.interfaces import ModelInferenceClient

_LOGGER = logging.getLogger("nox.llm")

_GEMMA_THOUGHT_OPEN_RE = re.compile(r"<\|channel>\s*(?:thought)?", re.IGNORECASE)
_GEMMA_THOUGHT_CLOSE = "<channel|>"
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ParsedModelOutput:
    """Structured parse result separating Gemma 4 reasoning tokens from final answer."""

    raw_text: str
    final_answer: str
    thought_text: str | None
    truncated_thought: bool
    raw_length: int


def parse_gemma_output(
    raw_text: str,
    *,
    logger: logging.Logger | None = None,
    context_label: str = "",
) -> ParsedModelOutput:
    """Strip Gemma 4 `<|channel>thought ... <channel|>` blocks and warn on truncation."""
    active_logger = logger or _LOGGER
    raw = str(raw_text)
    raw_length = len(raw)

    open_match = _GEMMA_THOUGHT_OPEN_RE.search(raw)
    if open_match is not None:
        close_idx = raw.find(_GEMMA_THOUGHT_CLOSE, open_match.end())
        if close_idx == -1:
            thought_text = raw[open_match.end() :].strip()
            active_logger.warning(
                "TRUNCATED_THOUGHT | length=%d | context=%s | missing closing <channel|> token",
                raw_length,
                context_label or "unknown",
            )
            return ParsedModelOutput(
                raw_text=raw,
                final_answer="",
                thought_text=thought_text,
                truncated_thought=True,
                raw_length=raw_length,
            )

        thought_text = raw[open_match.end() : close_idx].strip()
        final_answer = raw[close_idx + len(_GEMMA_THOUGHT_CLOSE) :].strip()
        if final_answer == "":
            active_logger.warning(
                "TRUNCATED_THOUGHT | length=%d | context=%s | empty final answer after closing token",
                raw_length,
                context_label or "unknown",
            )
            return ParsedModelOutput(
                raw_text=raw,
                final_answer="",
                thought_text=thought_text,
                truncated_thought=True,
                raw_length=raw_length,
            )
        return ParsedModelOutput(
            raw_text=raw,
            final_answer=final_answer,
            thought_text=thought_text,
            truncated_thought=False,
            raw_length=raw_length,
        )

    if _GEMMA_THOUGHT_CLOSE in raw:
        thought_part, answer_part = raw.split(_GEMMA_THOUGHT_CLOSE, 1)
        final_answer = answer_part.strip()
        if final_answer == "":
            active_logger.warning(
                "TRUNCATED_THOUGHT | length=%d | context=%s | empty final answer after <channel|>",
                raw_length,
                context_label or "unknown",
            )
            return ParsedModelOutput(
                raw_text=raw,
                final_answer="",
                thought_text=thought_part.strip(),
                truncated_thought=True,
                raw_length=raw_length,
            )
        return ParsedModelOutput(
            raw_text=raw,
            final_answer=final_answer,
            thought_text=thought_part.strip(),
            truncated_thought=False,
            raw_length=raw_length,
        )

    think_open = _THINK_OPEN_RE.search(raw)
    if think_open is not None:
        think_close = _THINK_CLOSE_RE.search(raw, think_open.end())
        if think_close is None:
            thought_text = raw[think_open.end() :].strip()
            active_logger.warning(
                "TRUNCATED_THOUGHT | length=%d | context=%s | missing closing </think> token",
                raw_length,
                context_label or "unknown",
            )
            return ParsedModelOutput(
                raw_text=raw,
                final_answer="",
                thought_text=thought_text,
                truncated_thought=True,
                raw_length=raw_length,
            )
        thought_text = raw[think_open.end() : think_close.start()].strip()
        final_answer = raw[think_close.end() :].strip()
        if final_answer == "":
            active_logger.warning(
                "TRUNCATED_THOUGHT | length=%d | context=%s | empty final answer after </think>",
                raw_length,
                context_label or "unknown",
            )
            return ParsedModelOutput(
                raw_text=raw,
                final_answer="",
                thought_text=thought_text,
                truncated_thought=True,
                raw_length=raw_length,
            )
        return ParsedModelOutput(
            raw_text=raw,
            final_answer=final_answer,
            thought_text=thought_text,
            truncated_thought=False,
            raw_length=raw_length,
        )

    return ParsedModelOutput(
        raw_text=raw,
        final_answer=raw.strip(),
        thought_text=None,
        truncated_thought=False,
        raw_length=raw_length,
    )


def build_prompt_with_context(prompt: str, context: Sequence[str] = ()) -> str:
    """Format retrieved memory context lines ahead of the prompt when present."""
    if not context:
        return prompt
    context_block = "\n".join(f"- {item}" for item in context)
    return f"Verified memory context:\n{context_block}\n\nTask:\n{prompt}"


def _default_ollama_transport(
    url: str,
    payload: dict[str, Any],
    timeout_sec: float,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach Ollama endpoint {url}: {exc}") from exc
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected Ollama response type: {type(parsed).__name__}")
    return parsed


class OllamaClient(ModelInferenceClient):
    """Local Ollama HTTP client targeting gemma4:e4b by default."""

    def __init__(
        self,
        model_id: str = "gemma4:e4b",
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_sec: float = 60.0,
        temperature: float = 0.0,
        num_predict: int = 1024,
        transport: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.num_predict = num_predict
        self._transport = transport or _default_ollama_transport
        self.last_parsed_output: ParsedModelOutput | None = None
        self.truncated_thought_count = 0

    def predict(
        self,
        prompt: str,
        context: Sequence[str] = (),
        *,
        max_tokens: int | None = None,
        context_label: str = "",
    ) -> str:
        full_prompt = build_prompt_with_context(prompt, context)
        effective_max_tokens = max_tokens if max_tokens is not None else self.num_predict
        payload: dict[str, Any] = {
            "model": self.model_id,
            "prompt": full_prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": effective_max_tokens,
            },
        }
        data = self._transport(f"{self.base_url}/api/generate", payload, self.timeout_sec)
        parsed = parse_gemma_output(
            str(data.get("response", "")),
            context_label=context_label or self.model_id,
        )
        self.last_parsed_output = parsed
        if parsed.truncated_thought:
            self.truncated_thought_count += 1
        return parsed.final_answer


class MLXLocalClient(ModelInferenceClient):
    """Local Apple Silicon MLX inference client with lazy mlx_lm import and thought parsing."""

    def __init__(
        self,
        model_id: str = "gemma4:e4b",
        *,
        adapter_path: str | None = None,
        max_tokens: int = 1024,
        runner: Callable[[str, str, str | None, int], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self._runner = runner
        self._loaded_model: Any = None
        self._loaded_tokenizer: Any = None
        self.last_parsed_output: ParsedModelOutput | None = None
        self.truncated_thought_count = 0
        self.call_log: list[dict[str, Any]] = []

    def unload(self) -> None:
        """Release cached MLX model weights from unified memory."""
        self._loaded_model = None
        self._loaded_tokenizer = None

    def predict(
        self,
        prompt: str,
        context: Sequence[str] = (),
        *,
        max_tokens: int | None = None,
        context_label: str = "",
    ) -> str:
        full_prompt = build_prompt_with_context(prompt, context)
        effective_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        label = context_label or self.model_id

        if self._runner is not None:
            raw_text = str(
                self._runner(
                    self.model_id,
                    full_prompt,
                    self.adapter_path,
                    effective_max_tokens,
                )
            )
        else:
            try:
                from mlx_lm import generate, load  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "mlx_lm is not installed; install the 'mlx' extra or inject a custom runner/MockLLMClient"
                ) from exc

            if self._loaded_model is None or self._loaded_tokenizer is None:
                self._loaded_model, self._loaded_tokenizer = load(
                    self.model_id,
                    adapter_path=self.adapter_path,
                )
            prompt_text = full_prompt
            if (
                getattr(self._loaded_tokenizer, "chat_template", None)
                and hasattr(self._loaded_tokenizer, "apply_chat_template")
            ):
                prompt_text = self._loaded_tokenizer.apply_chat_template(
                    [{"role": "user", "content": full_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            raw_text = str(
                generate(
                    self._loaded_model,
                    self._loaded_tokenizer,
                    prompt=prompt_text,
                    max_tokens=effective_max_tokens,
                    verbose=False,
                )
            )

        parsed = parse_gemma_output(raw_text, context_label=label)
        self.last_parsed_output = parsed
        if parsed.truncated_thought:
            self.truncated_thought_count += 1
        self.call_log.append(
            {
                "prompt": prompt,
                "context": tuple(context),
                "max_tokens": effective_max_tokens,
                "context_label": label,
                "raw_text": parsed.raw_text,
                "final_answer": parsed.final_answer,
                "thought_text": parsed.thought_text,
                "truncated_thought": parsed.truncated_thought,
            }
        )
        return parsed.final_answer


class MockLLMClient(ModelInferenceClient):
    """Deterministic mock LLM client for fast offline unit and integration tests."""

    def __init__(
        self,
        responder: Callable[[str, tuple[str, ...]], str] | Mapping[str, str] | None = None,
        *,
        model_id: str = "gemma4:e4b-mock",
        default_response: str = "",
    ) -> None:
        self.model_id = model_id
        self._responder = responder
        self.default_response = default_response
        self.calls: list[dict[str, Any]] = []
        self.last_parsed_output: ParsedModelOutput | None = None
        self.truncated_thought_count = 0

    def predict(
        self,
        prompt: str,
        context: Sequence[str] = (),
        *,
        max_tokens: int | None = None,
        context_label: str = "",
    ) -> str:
        ctx = tuple(context)
        if callable(self._responder):
            raw_response = str(self._responder(prompt, ctx))
        elif isinstance(self._responder, Mapping):
            raw_response = self.default_response
            if prompt in self._responder:
                raw_response = self._responder[prompt]
            else:
                for key, val in self._responder.items():
                    if key in prompt:
                        raw_response = val
                        break
        else:
            raw_response = self.default_response

        parsed = parse_gemma_output(raw_response, context_label=context_label or self.model_id)
        self.last_parsed_output = parsed
        if parsed.truncated_thought:
            self.truncated_thought_count += 1
        self.calls.append(
            {
                "prompt": prompt,
                "context": ctx,
                "max_tokens": max_tokens,
                "raw_response": parsed.raw_text,
                "response": parsed.final_answer,
                "truncated_thought": parsed.truncated_thought,
            }
        )
        return parsed.final_answer


def create_local_client(
    backend: str = "ollama",
    *,
    model_id: str = "gemma4:e4b",
    **kwargs: Any,
) -> ModelInferenceClient:
    """Factory returning an Ollama, MLX, or Mock local model inference client."""
    normalized = backend.strip().casefold()
    if normalized == "ollama":
        return OllamaClient(model_id=model_id, **kwargs)
    if normalized == "mlx":
        return MLXLocalClient(model_id=model_id, **kwargs)
    if normalized == "mock":
        return MockLLMClient(model_id=model_id, **kwargs)
    raise ValueError(f"Unsupported local LLM backend: {backend!r}")
