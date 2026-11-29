"""Fast 15-second onboarding validator for local Ollama models.

Checks tag availability, GPU VRAM placement ratio via ``/api/ps``,
tool-calling behavior (native ``tool_calls`` vs. raw JSON fallback),
and generation latency before adding a new model to ``MODEL_PROFILES``.
"""

import argparse
import json
import sys
from time import perf_counter
from typing import Any, Dict, Optional
import urllib.error
import urllib.request


class ModelOnboardingValidator:
    """Validate candidate Ollama models for GPU fit, tool calling, and latency."""

    PROBE_TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a workspace file by relative path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"}
                    },
                    "required": ["path"],
                },
            },
        }
    ]

    def __init__(
        self,
        ollama_url: str = "http://127.0.0.1:11434",
        min_gpu_ratio: float = 0.90,
        timeout_seconds: int = 60,
    ) -> None:
        """Initialize endpoint, GPU threshold, and request timeout attributes."""
        self.ollama_url: str = ollama_url.rstrip("/")
        self.min_gpu_ratio: float = float(min_gpu_ratio)
        self.timeout_seconds: int = int(timeout_seconds)

    def _http_json(
        self, endpoint: str, payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Issue a GET or POST JSON request to the local Ollama REST API."""
        url = f"{self.ollama_url}{endpoint}"
        if payload is None:
            req = urllib.request.Request(url, method="GET")
        else:
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def check_tag_exists(self, model_tag: str) -> Optional[Dict[str, Any]]:
        """Return model metadata from /api/tags if model_tag is installed locally."""
        clean_tag = model_tag.removeprefix("ollama/")
        data = self._http_json("/api/tags")
        for entry in data.get("models", []):
            name = str(entry.get("name", ""))
            if name == clean_tag or (":" not in clean_tag and name == f"{clean_tag}:latest"):
                return entry
        return None

    def check_gpu_placement(self, model_tag: str) -> Dict[str, Any]:
        """Measure loaded size vs. VRAM size from /api/ps for model_tag."""
        clean_tag = model_tag.removeprefix("ollama/")
        ps_data = self._http_json("/api/ps")
        for entry in ps_data.get("models", []):
            name = str(entry.get("name", ""))
            if name == clean_tag or (":" not in clean_tag and name == f"{clean_tag}:latest"):
                total_size = int(entry.get("size", 0))
                vram_size = int(entry.get("size_vram", 0))
                gpu_ratio = (vram_size / total_size) if total_size > 0 else 0.0
                return {
                    "loaded": True,
                    "size_bytes": total_size,
                    "vram_bytes": vram_size,
                    "gpu_ratio": round(gpu_ratio, 4),
                    "gpu_percent": round(gpu_ratio * 100.0, 1),
                    "passes_gpu_gate": gpu_ratio >= self.min_gpu_ratio,
                }
        return {
            "loaded": False,
            "size_bytes": 0,
            "vram_bytes": 0,
            "gpu_ratio": 0.0,
            "gpu_percent": 0.0,
            "passes_gpu_gate": False,
        }

    @staticmethod
    def classify_tool_response(chat_response: Dict[str, Any]) -> str:
        """Classify Ollama /api/chat output into native_tool_calls, raw_json_fallback, or no_tool_call."""
        message = chat_response.get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if isinstance(tool_calls, list) and len(tool_calls) > 0:
            return "native_tool_calls"

        content = str(message.get("content", "")).strip()
        if not content:
            return "no_tool_call"

        stripped = content
        for open_tag, close_tag in (("<tools>", "</tools>"), ("<tool_call>", "</tool_call>")):
            if stripped.startswith(open_tag) and stripped.endswith(close_tag):
                stripped = stripped[len(open_tag) : -len(close_tag)].strip()

        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict) and "name" in parsed and (
                    "arguments" in parsed or "parameters" in parsed
                ):
                    return "raw_json_fallback"
            except (ValueError, TypeError):
                pass
        return "no_tool_call"

    def validate_model(
        self, model_tag: str, profile_key: str = "candidate"
    ) -> Dict[str, Any]:
        """Run end-to-end tag, tool-calling, GPU placement, and speed verification."""
        clean_tag = model_tag.removeprefix("ollama/")
        started = perf_counter()

        try:
            tag_info = self.check_tag_exists(clean_tag)
        except Exception as exc:
            return {
                "ok": False,
                "model": clean_tag,
                "error": f"Unable to reach Ollama at {self.ollama_url}: {exc}",
            }

        if tag_info is None:
            return {
                "ok": False,
                "model": clean_tag,
                "error": f"Model tag '{clean_tag}' not found on {self.ollama_url}.",
            }

        probe_payload = {
            "model": clean_tag,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": "Call the read_file tool on AI/config/agent_config.py.",
                }
            ],
            "tools": self.PROBE_TOOLS,
            "options": {"temperature": 0.0, "num_predict": 96},
        }

        try:
            chat_resp = self._http_json("/api/chat", payload=probe_payload)
        except Exception as exc:
            return {
                "ok": False,
                "model": clean_tag,
                "error": f"Tool probe failed for '{clean_tag}': {exc}",
            }

        elapsed_s = round(perf_counter() - started, 3)
        eval_count = int(chat_resp.get("eval_count", 0))
        eval_duration_ns = int(chat_resp.get("eval_duration", 0))
        tokens_per_sec = (
            round(eval_count / (eval_duration_ns / 1e9), 2)
            if eval_duration_ns > 0 and eval_count > 0
            else 0.0
        )

        tool_mode = self.classify_tool_response(chat_resp)
        gpu_stats = self.check_gpu_placement(clean_tag)
        requires_react_adapter = tool_mode == "raw_json_fallback"

        recommended_entry = {
            profile_key: {
                "label": f"{profile_key} — {clean_tag}",
                "architect_model": f"ollama/{clean_tag}",
                "research_model": "ollama/academic-worker",
            }
        }

        return {
            "ok": bool(gpu_stats["passes_gpu_gate"] and tool_mode != "no_tool_call"),
            "model": clean_tag,
            "ollama_url": self.ollama_url,
            "elapsed_seconds": elapsed_s,
            "tokens_per_sec": tokens_per_sec,
            "tool_mode": tool_mode,
            "requires_react_adapter": requires_react_adapter,
            "gpu_stats": gpu_stats,
            "recommended_profile": recommended_entry,
        }

    def format_report(self, report: Dict[str, Any]) -> str:
        """Render a concise, human-readable onboarding summary."""
        if "error" in report:
            return f"Onboarding FAILED for {report.get('model')}: {report['error']}"

        gpu = report["gpu_stats"]
        status = "PASS" if report["ok"] else "WARN"
        lines = [
            f"=== Model Onboarding Report [{status}]: {report['model']} ===",
            f"Endpoint: {report['ollama_url']} | Elapsed: {report['elapsed_seconds']}s | Speed: {report['tokens_per_sec']} tok/s",
            f"GPU Placement: {gpu['gpu_percent']}% GPU (gate >= {round(self.min_gpu_ratio * 100, 1)}%)",
            f"Tool Mode: {report['tool_mode']} (ReAct adapter needed: {report['requires_react_adapter']})",
            "Suggested MODEL_PROFILES entry:",
            json.dumps(report["recommended_profile"], indent=2),
        ]
        return "\n".join(lines)


def main() -> None:
    """CLI entry point for validating an Ollama model tag."""
    parser = argparse.ArgumentParser(
        description="Validate an Ollama model tag for GPU placement, tool calling, and latency."
    )
    parser.add_argument("model_tag", help="Ollama model tag (e.g., qwen3-coder-devoxx:latest)")
    parser.add_argument("--profile-key", default="candidate", help="Profile key name (e.g., v4)")
    parser.add_argument("--url", default="http://127.0.0.1:11434", help="Ollama base URL")
    parser.add_argument("--min-gpu-ratio", type=float, default=0.90, help="Minimum GPU ratio (0.0-1.0)")
    parser.add_argument("--timeout", type=int, default=60, help="HTTP request timeout in seconds")
    args = parser.parse_args()

    validator = ModelOnboardingValidator(
        ollama_url=args.url,
        min_gpu_ratio=args.min_gpu_ratio,
        timeout_seconds=args.timeout,
    )
    report = validator.validate_model(args.model_tag, profile_key=args.profile_key)
    print(validator.format_report(report))
    if not report.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
