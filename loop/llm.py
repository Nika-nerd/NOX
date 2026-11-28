"""Local LLM adapters (Ollama / MLX) for gemma4:e4b plus deterministic MockLLMClient."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
from typing import Any
import urllib.error
import urllib.request

from loop.interfaces import ModelInferenceClient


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
        transport: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self._transport = transport or _default_ollama_transport

    def predict(self, prompt: str, context: Sequence[str] = ()) -> str:
        full_prompt = build_prompt_with_context(prompt, context)
        payload: dict[str, Any] = {
            "model": self.model_id,
            "prompt": full_prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        data = self._transport(f"{self.base_url}/api/generate", payload, self.timeout_sec)
        return str(data.get("response", "")).strip()


class MLXLocalClient(ModelInferenceClient):
    """Local Apple Silicon MLX inference client with lazy mlx_lm import."""

    def __init__(
        self,
        model_id: str = "gemma4:e4b",
        *,
        adapter_path: str | None = None,
        max_tokens: int = 512,
        runner: Callable[[str, str, str | None, int], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        self._runner = runner
        self._loaded_model: Any = None
        self._loaded_tokenizer: Any = None

    def predict(self, prompt: str, context: Sequence[str] = ()) -> str:
        full_prompt = build_prompt_with_context(prompt, context)
        if self._runner is not None:
            return self._runner(
                self.model_id,
                full_prompt,
                self.adapter_path,
                self.max_tokens,
            ).strip()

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
        output = generate(
            self._loaded_model,
            self._loaded_tokenizer,
            prompt=prompt_text,
            max_tokens=self.max_tokens,
            verbose=False,
        )
        text = str(output).strip()
        if "<channel|>" in text:
            text = text.split("<channel|>", 1)[-1].strip()
        return text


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

    def predict(self, prompt: str, context: Sequence[str] = ()) -> str:
        ctx = tuple(context)
        if callable(self._responder):
            response = str(self._responder(prompt, ctx))
        elif isinstance(self._responder, Mapping):
            response = self.default_response
            if prompt in self._responder:
                response = self._responder[prompt]
            else:
                for key, val in self._responder.items():
                    if key in prompt:
                        response = val
                        break
        else:
            response = self.default_response

        self.calls.append({"prompt": prompt, "context": ctx, "response": response})
        return response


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
