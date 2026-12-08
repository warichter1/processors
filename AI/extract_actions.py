"""Evidence-grounded code review and action extractor using strict JSON schemas."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .llm_local import LocalOllamaClient
else:
    from llm_local import LocalOllamaClient


class EvidenceActionExtractor:
    """Extracts structured review findings and verifies verbatim evidence against source text."""

    REVIEW_SCHEMA: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "line_hint": {"type": "integer"},
                        "severity": {
                            "type": "string",
                            "enum": ["critical", "warning", "suggestion"],
                        },
                        "summary": {"type": "string"},
                        "proposed_fix": {"type": "string"},
                        "evidence": {"type": "string"},
                    },
                    "required": [
                        "line_hint",
                        "severity",
                        "summary",
                        "proposed_fix",
                        "evidence",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["actions"],
        "additionalProperties": False,
    }

    DEFAULT_SYSTEM_PROMPT: str = (
        "You are a strict Python code reviewer. Analyze the provided source snippet and "
        "return only real, verifiable issues. For every issue, copy an exact, verbatim "
        "substring from the source code into the 'evidence' field. Never invent issues "
        "when attributes are initialized via default parameters."
    )

    def __init__(
        self,
        client: Optional[LocalOllamaClient] = None,
        model: str = LocalOllamaClient.DEFAULT_MODEL,
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.client: LocalOllamaClient = client or LocalOllamaClient()
        self.model: str = model
        self.options: Dict[str, Any] = options or {
            "temperature": 0.0,
            "num_ctx": 24576,
            "num_predict": 4096,
        }

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Collapse repeated whitespace for resilient substring verification."""
        return re.sub(r"\s+", " ", text).strip()

    @classmethod
    def verify_evidence(cls, record: Dict[str, Any], source_text: str) -> Tuple[bool, str]:
        """Validate that the record's verbatim evidence snippet exists in source_text."""
        evidence = str(record.get("evidence", "")).strip()
        if not evidence:
            return False, "Missing verbatim evidence snippet."

        if evidence in source_text:
            return True, "Exact substring match verified."

        normalized_evidence = cls._normalize_whitespace(evidence)
        normalized_source = cls._normalize_whitespace(source_text)
        if normalized_evidence and normalized_evidence in normalized_source:
            return True, "Whitespace-normalized match verified."

        return False, "Hallucinated or altered evidence snippet not found in source."

    def extract_from_text(
        self,
        source_text: str,
        context_label: str = "snippet.py",
        custom_instructions: Optional[str] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Run schema-enforced review on source_text and partition accepted vs. rejected items."""
        instruction = custom_instructions or (
            f"Review the following Python code from '{context_label}' for bugs, uninitialized "
            "attributes, resource leaks, or PEP 8 violations. Return an empty 'actions' list "
            "if the code is clean."
        )
        prompt = f"{instruction}\n\n```python\n{source_text}\n```"

        raw_response = self.client.generate(
            prompt=prompt,
            model=self.model,
            system=self.DEFAULT_SYSTEM_PROMPT,
            response_format=self.REVIEW_SCHEMA,
            options=self.options,
        )

        try:
            parsed: Dict[str, Any] = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Model returned invalid JSON despite schema: {exc}") from exc

        raw_actions: List[Dict[str, Any]] = parsed.get("actions", [])
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for item in raw_actions:
            is_valid, reason = self.verify_evidence(item, source_text)
            enriched_item = dict(item)
            enriched_item["verification_note"] = reason
            if is_valid:
                accepted.append(enriched_item)
            else:
                rejected.append(enriched_item)

        return {"accepted": accepted, "rejected": rejected}

    def extract_from_file_lines(
        self,
        file_path: str,
        start_line: int = 1,
        end_line: Optional[int] = None,
        custom_instructions: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Read a targeted line slice from disk and return verified review actions."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Target file not found: {file_path}")

        lines = path.read_text(encoding="utf-8").splitlines()
        total_lines = len(lines)
        safe_start = max(1, start_line)
        safe_end = min(total_lines, end_line) if end_line is not None else total_lines

        sliced_lines = lines[safe_start - 1 : safe_end]
        numbered_source = "\n".join(
            f"{line_num}: {line_text}"
            for line_num, line_text in enumerate(sliced_lines, start=safe_start)
        )
        raw_slice = "\n".join(sliced_lines)

        raw_result = self.extract_from_text(
            source_text=numbered_source,
            context_label=f"{path.name} (lines {safe_start}-{safe_end})",
            custom_instructions=custom_instructions,
        )

        # Re-verify evidence against un-numbered source as well so line prefixes never block valid quotes
        final_accepted: List[Dict[str, Any]] = []
        final_rejected: List[Dict[str, Any]] = []
        for item in raw_result["accepted"] + raw_result["rejected"]:
            ok_numbered, _ = self.verify_evidence(item, numbered_source)
            ok_raw, note_raw = self.verify_evidence(item, raw_slice)
            enriched = dict(item)
            if ok_numbered or ok_raw:
                enriched["verification_note"] = "Verified against file slice."
                final_accepted.append(enriched)
            else:
                enriched["verification_note"] = note_raw
                final_rejected.append(enriched)

        return {
            "file": str(path),
            "line_range": [safe_start, safe_end],
            "accepted": final_accepted,
            "rejected": final_rejected,
        }


def main() -> None:
    """Self-test evidence verification against an __init__ default-parameter snippet."""
    extractor = EvidenceActionExtractor()
    sample_code = (
        "class MultiAgent:\n"
        '    def __init__(self, targetDir: str = "/home/wrichter/Documents/Code/Projects/Python/processors/AI") -> None:\n'
        "        self.TARGET_DIR = targetDir\n"
    )

    result = extractor.extract_from_text(sample_code, context_label="multiAgent.py")
    print(f"Accepted findings: {len(result['accepted'])}")
    print(f"Rejected findings: {len(result['rejected'])}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
