"""Dependency-free local Ollama HTTP client with digest verification and proxy bypass."""

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


class LocalOllamaClient:
    """Client for local Ollama REST endpoints with proxy bypass and model digest checks."""

    DEFAULT_HOST: str = "http://127.0.0.1:11434"
    DEFAULT_MODEL: str = "qwen3-coder-devoxx:latest"
    DEFAULT_TIMEOUT: float = 300.0

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: float = DEFAULT_TIMEOUT,
        disable_thinking: bool = True,
    ) -> None:
        resolved_url = base_url or os.environ.get("OLLAMA_HOST") or self.DEFAULT_HOST
        if not resolved_url.startswith(("http://", "https://")):
            resolved_url = f"http://{resolved_url}"

        self.base_url: str = resolved_url.rstrip("/")
        self.timeout_seconds: float = timeout_seconds
        self.disable_thinking: bool = disable_thinking
        self._opener: urllib.request.OpenerDirector = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )

    def get_json(self, path: str) -> Dict[str, Any]:
        """Execute a GET request against Ollama and return parsed JSON."""
        request = urllib.request.Request(url=f"{self.base_url}{path}", method="GET")
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama GET failed on {path}: {exc}") from exc

    def post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a POST request against Ollama and validate completion."""
        encoded_body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url=f"{self.base_url}{path}",
            data=encoded_body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._opener.open(request, timeout=self.timeout_seconds) as response:
                data: Dict[str, Any] = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama POST failed on {path}: {exc}") from exc

        if data.get("error"):
            raise RuntimeError(f"Ollama returned error on {path}: {data['error']}")
        if "done" in data and not data.get("done", False):
            raise RuntimeError(f"Ollama stream terminated early on {path}: {data}")
        return data

    def list_models(self) -> List[Dict[str, Any]]:
        """Return raw model metadata entries from /api/tags."""
        return self.get_json("/api/tags").get("models", [])

    def get_model_digest(self, model_name: str) -> str:
        """Return the SHA-256 digest of an installed model or raise if missing."""
        tag_map: Dict[str, str] = {
            entry["name"]: entry.get("digest", "") for entry in self.list_models()
        }
        for candidate in (model_name, f"{model_name}:latest"):
            if candidate in tag_map:
                return tag_map[candidate]
        raise RuntimeError(f"Model '{model_name}' not found in {self.base_url}/api/tags")

    def generate(
        self,
        prompt: str,
        model: str = DEFAULT_MODEL,
        system: Optional[str] = None,
        response_format: Optional[Any] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run a non-streaming text generation call via /api/generate."""
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options or {"temperature": 0.1, "num_ctx": 24576},
        }
        if system:
            payload["system"] = system
        if response_format is not None:
            payload["format"] = response_format
        if self.disable_thinking:
            payload["think"] = False

        result = self.post_json("/api/generate", payload)
        return result.get("response", "")

    def chat(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Any] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a non-streaming multi-turn or tool-calling request via /api/chat."""
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": options or {"temperature": 0.1, "num_ctx": 24576},
        }
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["format"] = response_format
        if self.disable_thinking:
            payload["think"] = False

        result = self.post_json("/api/chat", payload)
        return result.get("message", {})


def main() -> None:
    """Verify local Ollama connectivity, model digest, and generation."""
    client = LocalOllamaClient()
    target_model = LocalOllamaClient.DEFAULT_MODEL

    digest = client.get_model_digest(target_model)
    print(f"Connected to {client.base_url}")
    print(f"Model: {target_model} | Digest: {digest[:16]}...")

    schema = {
        "type": "object",
        "properties": {"status": {"type": "string"}, "language": {"type": "string"}},
        "required": ["status", "language"],
        "additionalProperties": False,
    }
    reply = client.generate(
        prompt="Respond with status 'ready' and language 'python'.",
        model=target_model,
        response_format=schema,
    )
    print(f"Structured output: {reply}")


if __name__ == "__main__":
    main()
