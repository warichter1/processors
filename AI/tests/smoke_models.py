"""Warmup-separated smoke test and latency benchmark for local Ollama models."""

import ast
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Ensure AI/ is importable when executed directly or via pytest
AI_DIR: Path = Path(__file__).resolve().parents[1]
if str(AI_DIR) not in sys.path:
    sys.path.insert(0, str(AI_DIR))

from llm_local import LocalOllamaClient


@dataclass(frozen=True)
class SmokeFixture:
    """Definition for a single deterministic model smoke-test fixture."""

    name: str
    prompt: str
    validator: Callable[[str], bool]
    response_format: Optional[Dict[str, Any]] = None
    system: Optional[str] = None
    scored: bool = True


class ModelSmokeTester:
    """Runs warmup-separated functional and latency checks against local Ollama models."""

    DEFAULT_MODELS: List[str] = [
        "qwen25-coder-devoxx14b:latest",
        "qwen38-devoxx27b:latest",
        "qwen3-coder-devoxx:latest",
    ]
    DEFAULT_OPTIONS: Dict[str, Any] = {
        "temperature": 0.0,
        "num_ctx": 8192,
        "num_predict": 128,
    }
    STRICT_JSON_SCHEMA: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "count": {"type": "integer"},
        },
        "required": ["status", "count"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        client: Optional[LocalOllamaClient] = None,
        options: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ) -> None:
        self.client: LocalOllamaClient = client or LocalOllamaClient()
        self.options: Dict[str, Any] = options or dict(self.DEFAULT_OPTIONS)
        self.verbose: bool = verbose
        self.fixtures: List[SmokeFixture] = self._build_default_fixtures()

    @classmethod
    def _build_default_fixtures(cls) -> List[SmokeFixture]:
        """Construct the standard warmup and scored validation fixtures."""
        return [
            SmokeFixture(
                name="warmup",
                prompt="Reply with OK.",
                validator=lambda raw: bool(raw.strip()),
                scored=False,
            ),
            SmokeFixture(
                name="arithmetic",
                prompt="Compute 47 + 38. Reply with the integer only.",
                validator=lambda raw: bool(re.search(r"(?<!\d)85(?!\d)", raw.strip())),
            ),
            SmokeFixture(
                name="json_schema",
                prompt="Return status='ok' and count=3 in JSON.",
                response_format=cls.STRICT_JSON_SCHEMA,
                validator=cls._validate_strict_json,
            ),
            SmokeFixture(
                name="context_grounding",
                prompt=(
                    "Context: Target file is AI/multiAgent.py and default dir is AI.\n"
                    "Question: What is the target file? Reply with the exact path only."
                ),
                validator=lambda raw: "AI/multiAgent.py" in raw.strip(),
            ),
            SmokeFixture(
                name="python_syntax",
                prompt=(
                    "Write a single valid Python function `add(a: int, b: int) -> int` "
                    "returning `a + b`. Output raw Python code only with no markdown fences."
                ),
                system="Output raw Python code only. Never wrap code in markdown fences.",
                validator=cls._validate_python_ast,
            ),
        ]

    @staticmethod
    def _validate_strict_json(raw_output: str) -> bool:
        """Verify JSON output adheres strictly to STRICT_JSON_SCHEMA."""
        parsed = json.loads(raw_output)
        return (
            isinstance(parsed, dict)
            and set(parsed.keys()) == {"status", "count"}
            and parsed["status"] == "ok"
            and parsed["count"] == 3
        )

    @staticmethod
    def _validate_python_ast(raw_output: str) -> bool:
        """Verify generated Python code has no markdown fences and parses via ast.parse."""
        cleaned = raw_output.strip()
        if not cleaned or "```" in cleaned:
            return False
        tree = ast.parse(cleaned)
        return any(isinstance(node, ast.FunctionDef) for node in tree.body)

    def evaluate_model(self, model_name: str) -> Dict[str, Any]:
        """Run all fixtures against a single model and return structured metrics."""
        digest = self.client.get_model_digest(model_name)
        if self.verbose:
            print(
                f"\n>>> Testing model: {model_name} (digest: {digest[:16]})",
                flush=True,
            )
        fixture_results: List[Dict[str, Any]] = []
        scored_total: int = 0
        scored_passed: int = 0
        scored_elapsed: float = 0.0

        for fixture in self.fixtures:
            if self.verbose:
                print(f"    Running fixture: {fixture.name}...", end=" ", flush=True)
            start_time = time.perf_counter()
            error_msg: Optional[str] = None
            raw_response: str = ""
            passed: bool = False

            try:
                raw_response = self.client.generate(
                    prompt=fixture.prompt,
                    model=model_name,
                    system=fixture.system,
                    response_format=fixture.response_format,
                    options=self.options,
                )
                passed = bool(fixture.validator(raw_response))
            except Exception as exc:  # noqa: BLE001
                error_msg = str(exc)
                passed = False

            elapsed = round(time.perf_counter() - start_time, 3)
            if self.verbose:
                state = "WARMUP" if not fixture.scored else ("OK" if passed else "FAIL")
                print(f"[{state}] ({elapsed:.3f}s)", flush=True)

            if fixture.scored:
                scored_total += 1
                scored_elapsed += elapsed
                if passed:
                    scored_passed += 1

            fixture_results.append(
                {
                    "fixture": fixture.name,
                    "scored": fixture.scored,
                    "passed": passed,
                    "seconds": elapsed,
                    "output_preview": raw_response.strip().replace("\n", " ")[:60],
                    "error": error_msg,
                }
            )

        return {
            "model": model_name,
            "digest": digest[:16],
            "passed": scored_passed,
            "total": scored_total,
            "all_passed": scored_passed == scored_total,
            "scored_seconds": round(scored_elapsed, 3),
            "results": fixture_results,
        }

    def run_suite(self, models: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Evaluate a list of models and return their benchmark summaries."""
        target_models = models or list(self.DEFAULT_MODELS)
        return [self.evaluate_model(model_name) for model_name in target_models]


def main() -> None:
    """Execute the smoke-test suite from the CLI and print a summary table."""
    requested_models = sys.argv[1:] if len(sys.argv) > 1 else None
    tester = ModelSmokeTester(verbose=True)
    summaries = tester.run_suite(models=requested_models)

    for summary in summaries:
        status = "PASS" if summary["all_passed"] else "FAIL"
        print(
            f"\n[{status}] {summary['model']} (digest: {summary['digest']}) "
            f"- {summary['passed']}/{summary['total']} passed in {summary['scored_seconds']}s"
        )
        for item in summary["results"]:
            tag = "WARMUP" if not item["scored"] else ("OK" if item["passed"] else "ERR")
            print(
                f"  - {item['fixture']:<18} [{tag:<6}] {item['seconds']:>6.3f}s | "
                f"{item['output_preview']}"
            )
            if item["error"]:
                print(f"      Error: {item['error']}")


if __name__ == "__main__":
    main()
