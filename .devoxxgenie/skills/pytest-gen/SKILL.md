---
name: pytest-gen
description: Generates PEP 8 compliant pytest unit test suites with mocked Ollama, ChromaDB, and subprocess dependencies for the explicitly requested target file.
---

# Pytest Unit Test Generation Workflow

When asked to generate unit tests for a target Python module, execute these rules strictly:

## Step 1: Target Isolation (CRITICAL)
1. **Strict Target Lock:** Target ONLY the exact file path specified in the user's prompt (e.g., `AI/multiAgent.py`). Ignore other files in `tests/` or unrelated editor tabs unless explicitly asked to inspect them.
2. **Read First:** Call `read_file` on the target module before writing a single line of test code. Preserve the exact class names, `__init__` parameters, method names, and function signatures found in the source file.
3. **Output Path:** Write the new test suite directly to disk using `write_file` at `/home/wrichter/Documents/Code/Projects/Python/processors/tests/test_<target_stem>.py` (for example, `AI/multiAgent.py` -> `tests/test_multiAgent.py`). Ensure `tests/__init__.py` exists. Do NOT overwrite existing unrelated test files.

## Step 2: Offline Mocking & PEP 8 Standards
1. **Zero Live Hardware/Network Calls:** Never trigger real Ollama HTTP requests (`127.0.0.1:11434` or `11435`), live `nvidia-smi` calls, CrewAI `kickoff()` LLM calls, or persistent ChromaDB disk writes during unit tests. Mock external dependencies (`LLM`, `Chroma`, `OllamaEmbeddings`, `subprocess.run`) using `unittest.mock.patch`, `MagicMock`, and `tmp_path`.
2. **PEP 8 & Documentation:** Follow all repository `AGENTS.md` rules—`test_<function>_<scenario>` naming, type hints on fixtures/helpers, and concise Google-style docstrings on every test function.
3. **Coverage Checklist:**
   - `__init__` state verification (predefined attributes and custom arguments).
   - Core workflow/configuration assembly methods using mocked LLM/embedding objects.
   - Edge cases and error handling (missing files, non-zero subprocess exit codes, invalid regex/parser inputs).

## Step 3: Finish After Writing File
1. Do NOT attempt to call `run_tests`, `run_command`, or any terminal tool after saving the test file.
2. Once `write_file` succeeds for `tests/test_<target_stem>.py`, stop immediately and print the exact terminal command for the user to run:
   `/home/wrichter/Documents/Code/Projects/Python/CPU/.venv/bin/pytest tests/test_<target_stem>.py -v`
