"""Resumable, digest-keyed batch prompt runner backed by a JSONL checkpoint journal."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_local import LocalOllamaClient


class BatchPromptJournal:
    """Manages deterministic SHA-256 job keys and persistent JSONL checkpoint records."""

    DEFAULT_JOURNAL_PATH: str = ".agent_batch_journal.jsonl"

    def __init__(self, journal_path: str = DEFAULT_JOURNAL_PATH) -> None:
        self.journal_path: Path = Path(journal_path)
        self.completed_records: Dict[str, Dict[str, Any]] = {}
        self.load()

    @staticmethod
    def build_job_key(
        prompt: str,
        model_digest: str,
        options: Dict[str, Any],
        prompt_version: str = "v1",
        system: Optional[str] = None,
        response_format: Optional[Any] = None,
    ) -> str:
        """Compute a 16-char SHA-256 cache key tied to exact model weights and parameters."""
        material = json.dumps(
            {
                "prompt": prompt,
                "prompt_version": prompt_version,
                "model_digest": model_digest,
                "options": options,
                "system": system,
                "response_format": response_format,
            },
            sort_keys=True,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def load(self) -> None:
        """Load existing completed job records from the JSONL file if present."""
        self.completed_records.clear()
        if not self.journal_path.exists():
            return

        with self.journal_path.open("r", encoding="utf-8") as handle:
            for line_num, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    record: Dict[str, Any] = json.loads(stripped)
                    job_key = record.get("job_key")
                    if job_key:
                        self.completed_records[job_key] = record
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Corrupted JSONL at {self.journal_path}:{line_num}: {exc}"
                    ) from exc

    def has_record(self, job_key: str) -> bool:
        """Return True if a completed record already exists for job_key."""
        return job_key in self.completed_records

    def get_record(self, job_key: str) -> Optional[Dict[str, Any]]:
        """Return a cached record by job_key, or None if not completed."""
        return self.completed_records.get(job_key)

    def append_record(self, record: Dict[str, Any]) -> None:
        """Persist a newly completed job record immediately to disk."""
        job_key = record.get("job_key")
        if not job_key:
            raise ValueError("Cannot persist journal record without a 'job_key'.")

        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        with self.journal_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

        self.completed_records[job_key] = record


class BatchPromptRunner:
    """Executes a sequence of Ollama prompts with automatic checkpoint resume."""

    DEFAULT_OPTIONS: Dict[str, Any] = {"temperature": 0.1, "num_ctx": 24576}

    def __init__(
        self,
        client: Optional[LocalOllamaClient] = None,
        journal: Optional[BatchPromptJournal] = None,
        model: str = LocalOllamaClient.DEFAULT_MODEL,
        prompt_version: str = "v1",
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.client: LocalOllamaClient = client or LocalOllamaClient()
        self.journal: BatchPromptJournal = journal or BatchPromptJournal()
        self.model: str = model
        self.prompt_version: str = prompt_version
        self.options: Dict[str, Any] = options or dict(self.DEFAULT_OPTIONS)
        self.model_digest: str = self.client.get_model_digest(self.model)

    def run_task(
        self,
        task_id: str,
        prompt: str,
        system: Optional[str] = None,
        response_format: Optional[Any] = None,
        force_rerun: bool = False,
    ) -> Dict[str, Any]:
        """Run a single prompt or return its cached result if already journaled."""
        job_key = BatchPromptJournal.build_job_key(
            prompt=prompt,
            model_digest=self.model_digest,
            options=self.options,
            prompt_version=self.prompt_version,
            system=system,
            response_format=response_format,
        )

        if not force_rerun and self.journal.has_record(job_key):
            cached = self.journal.get_record(job_key)
            if cached is not None:
                cached["from_cache"] = True
                return cached

        response_text = self.client.generate(
            prompt=prompt,
            model=self.model,
            system=system,
            response_format=response_format,
            options=self.options,
        )

        record: Dict[str, Any] = {
            "job_key": job_key,
            "task_id": task_id,
            "model": self.model,
            "model_digest": self.model_digest,
            "prompt_version": self.prompt_version,
            "response": response_text,
            "from_cache": False,
        }
        self.journal.append_record(record)
        return record

    def run_batch(
        self,
        tasks: List[Dict[str, Any]],
        force_rerun: bool = False,
    ) -> List[Dict[str, Any]]:
        """Execute a list of task dicts containing 'task_id' and 'prompt'."""
        results: List[Dict[str, Any]] = []
        for task in tasks:
            task_id = task["task_id"]
            prompt = task["prompt"]
            system = task.get("system")
            response_format = task.get("response_format")

            result = self.run_task(
                task_id=task_id,
                prompt=prompt,
                system=system,
                response_format=response_format,
                force_rerun=force_rerun,
            )
            results.append(result)
        return results


def main() -> None:
    """Demonstrate resumable batch execution with automatic cache hits on rerun."""
    runner = BatchPromptRunner()
    sample_tasks: List[Dict[str, Any]] = [
        {
            "task_id": "step_1_architecture",
            "prompt": "List 3 key benefits of separating checkpoint state from LLM inference in one short sentence each.",
        },
        {
            "task_id": "step_2_validation",
            "prompt": "Why should a batch runner hash the Ollama model digest into its cache key? Answer in two concise sentences.",
        },
    ]

    print(f"Running batch against {runner.model} (digest: {runner.model_digest[:16]}...)")
    for item in runner.run_batch(sample_tasks):
        status = "CACHED" if item["from_cache"] else "EXECUTED"
        print(f"[{status}] {item['task_id']} ({item['job_key']}): {item['response'].strip()}")


if __name__ == "__main__":
    main()
