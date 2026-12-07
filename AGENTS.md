# Repository Workspace & Python Design Standards

## Python Environment & Execution Rules
- **Always use the project virtual environment**: `/home/wrichter/Documents/Code/Projects/Python/processors/.venv/bin/python`
- **Never call bare `python`, `python3`, `pip`, or `pytest`**: Always prefix commands with `.venv/bin/` (e.g., `.venv/bin/python script.py`, `.venv/bin/pytest`, `.venv/bin/pip list`).
- Do not waste tool calls searching for virtual environments or checking system Python paths.

## Environment & Architecture
- **Repo Root:** `/home/wrichter/Documents/Code/Projects/Python/processors/`
- **Platform:** Native Ubuntu Linux (bare-metal). Never suggest Dockerfiles, containers, or external cloud API keys.
- **Modular Package Design:** Subfolders (such as `AI/`) are designed as importable Python modules called by root-level scripts. Keep `__init__.py` exports clean and avoid hardcoded relative paths that break when imported from the repo root.
- **File Tool Paths:** Always use paths relative to the PyCharm project root (e.g., `AI/multiAgent.py`). If a relative path fails, list files first to verify the exact path.

## Python Design & PEP 8 Standards
1. **PEP 8 Compliance:** Strictly follow PEP 8 (`snake_case` for functions/variables, `PascalCase` for classes, `UPPER_SNAKE_CASE` for constants, 4-space indentation, sorted imports).
2. **Classes & Members:** Encapsulate stateful components and pipelines inside cohesive classes with focused member methods.
3. **Predefined Instance Attributes:** Inside `__init__`, explicitly predefine every instance variable (`self.attribute = None` or a default value) before assigning dynamic state anywhere else.
4. **Stateless Functions:** Use standalone, pure functions instead of classes when no state needs to be maintained across calls.
5. **In-Code Documentation:** Include concise Google-style docstrings for modules, classes, and functions, explicit Python type hints, and brief inline comments for non-obvious logic.
6. **Code Usability:** Prioritize clear naming, sensible default parameters, explicit `try/except` error handling, and clean `if __name__ == "__main__":` blocks so every file can be both imported by root callers and run standalone.
7. **Symbol & Signature Preservation:** Always inspect the actual source file via your read/PSI tools before writing usage examples, tests, or refactors. Strictly preserve existing class names, method names, and function signatures (e.g., `MultiAgent`, `initializeAgents`)—never invent placeholder wrapper classes or fabricated method names unless explicitly asked to rename them.

## File Reading & RAG Routing (Large File Protection)
- **Size-Gated Routing (400-Line Threshold):** Never call `read_file` blindly on large modules (such as `AI/multiAgent.py` at 2,175 lines or `AI/AIServer.py`) for summaries, architecture questions, or symbol lookups.
- **When to Use `search_project_rag` First:**
  1. For any question, summary, or audit of files over **400 lines**, call `search_project_rag` from the `workstation-ai` MCP server first with targeted class, method, or concept keywords (`top_k=5`).
  2. Do NOT use `search_project_rag` alone to generate full-file replacements; if code edits are required on a large file, use `search_project_rag` or `search_files` to identify the exact target lines first, then read/edit only that specific function or class.
- **When to Use `read_file` Directly:** Use `read_file` directly only on compact files under **400 lines** (such as `AGENTS.md`, `SKILL.md`, `AI/mcp_workstation_server.py`, or unit test files in `AI/tests/`).

## Context & Tool Efficiency Rules (Prevent Timeouts)
- **Read Targeted Slices**: Use `read_file_lines` in chunks of **100 lines or fewer** (`start_line` / `end_line`) rather than reading entire files repeatedly.
- **Keep Terminal Output Concise**: When running tests or diagnostics, use quiet flags and short tracebacks (e.g., `.venv/bin/pytest -q --tb=short`) to avoid flooding the context window.
- **Incremental Edits**: Modify individual methods or functions rather than rewriting entire large files in a single tool call.

## Session Checkpoint Protocol (Backup & Recovery)
- Maintain a rolling state file at `.agent_session_state.md` in the project root.
- **After every completed file edit, review section, or test run**, update `.agent_session_state.md` with:
  1. **Current Objective**: The active task goal.
  2. **Completed Work**: Exact file paths, line ranges, and functions already reviewed or modified.
  3. **Findings & Decisions**: Confirmed issues, fixes applied, and verified false positives to skip.
  4. **Next Action**: The exact file path, line number, or command to execute next.
- Keep `.agent_session_state.md` concise (**under 80 lines**) by overwriting outdated progress rather than appending raw logs.

