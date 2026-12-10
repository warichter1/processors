# AI Agent System

This directory contains the core AI agent implementation for code generation and research tasks.

## Overview

The AI system implements a sophisticated multi-agent architecture using CrewAI that orchestrates AI agents for code generation and research tasks. The system includes:

1. **Research Agent**: Gathers external information using web search (DuckDuckGo integration)
2. **Architecture Agent**: Analyzes existing code structure and patterns
3. **Coder Agent**: Generates new Python code based on requirements

## Key Features

- **Flexible Model Configuration**: Supports different LLM profiles with GPU vs CPU model selection
- **Caching System**: SQLite-based caching (`multiAgent-cache.sqlite3`) and SHA-256 digest-keyed JSONL batch journaling to avoid redundant work
- **Proxy-Safe Local Ollama Client**: Dependency-free REST client with loopback proxy bypass and model SHA-256 digest verification
- **Evidence-Grounded Code Review**: Strict JSON-schema action extraction that validates verbatim source snippets to eliminate false-positive findings
- **Web Search Integration**: DuckDuckGo for external research when enabled
- **Benchmarking & Smoke Testing**: Warmup-separated functional smoke tests and model latency comparison capabilities
- **Error Handling**: Comprehensive error handling with logging throughout

## Usage

### Command Line
```bash
python AI/multiAgent.py
```

### Programmatic Usage
```python
from AI.multiAgent import MultiAgentWorkflow, WorkflowRunner

# Run full generation workflow
result = WorkflowRunner(no_cache=True, offline=True).run()

# Run an offline, evidence-verified code review on a file slice
workflow = MultiAgentWorkflow(debug=False)
review = workflow.review_code("AI/multiAgent.py", start_line=380, end_line=480)
print(review["markdown"])
```

### Local Ollama Utilities (`llm_local`, `batch_prompts`, `extract_actions`)

#### 1. Verify Local Ollama Connectivity & Model Digest (`AI/llm_local.py`)
```bash
python AI/llm_local.py
```
```python
from AI.llm_local import LocalOllamaClient

client = LocalOllamaClient()
digest = client.get_model_digest("qwen3-coder-devoxx:latest")
reply = client.generate(prompt="Summarize module structure.", model="qwen3-coder-devoxx:latest")
```

#### 2. Resumable Digest-Keyed Batch Prompts (`AI/batch_prompts.py`)
```bash
python AI/batch_prompts.py
```
```python
from AI.batch_prompts import BatchPromptRunner

runner = BatchPromptRunner(model="qwen3-coder-devoxx:latest", prompt_version="v1")
results = runner.run_batch(
    tasks=[
        {"task_id": "audit_init", "prompt": "Review __init__ parameter initialization."},
        {"task_id": "audit_io", "prompt": "Check file handling for unclosed resources."},
    ]
)
```
Completed steps are persisted to `.agent_batch_journal.jsonl` and automatically skipped on subsequent runs unless the prompt, options, or Ollama model SHA-256 digest changes.

#### 3. Evidence-Verified Code Review Extraction (`AI/extract_actions.py`)
```bash
python AI/extract_actions.py
```
```python
from AI.extract_actions import EvidenceActionExtractor

extractor = EvidenceActionExtractor(model="qwen3-coder-devoxx:latest")
review = extractor.extract_from_file_lines(
    file_path="AI/multiAgent.py",
    start_line=380,
    end_line=480,
)
# Only findings whose verbatim 'evidence' snippet exists in the slice are kept in review["accepted"]
```

## Web Interface

Start the Flask-hosted Dash and Plotly interface with:
```bash
python AI/AIServer.py
```

Open `http://127.0.0.1:8050` for the web chat interface.

### Web UI Options Menu Features

- **Options ➔ Generate Script**: Runs the multi-agent script-generation workflow and displays the generated code in a modal dialog.
- **Options ➔ Benchmark Models**: Runs multi-repetition throughput and generation benchmarks across candidate models and displays metrics in a modal dialog.
- **Options ➔ Smoke Test Models**: Executes warmup-separated deterministic checks (`arithmetic`, `json_schema`, `context_grounding`, and `python_syntax`) across all configured local Ollama profiles, displaying model digests, pass/fail scores, and warm latencies in a modal summary table.
- **Options ➔ Review Code Slice**: Opens a dedicated local code-review dialog box isolated from web search and chat history:
  1. Enter a repository-relative target file and optional line range (up to 250 lines, e.g. `AI/multiAgent.py:380-480`) in **Target file and line range**.
  2. Optionally add specific audit instructions in **Optional review focus**.
  3. Click **Run Local Code Review** to run an offline, schema-enforced review (`EvidenceActionExtractor`) that verifies every finding's verbatim `evidence` snippet against the source file and renders the report inside the modal results box.

## Cache System

The system caches successfully validated generated scripts in `AI/logs/multiAgent-cache.sqlite3`. The cache key includes:
- Workflow prompts
- Input directory listing
- Model names
- SHA-256 hashes of research and architect Modelfiles

Unchanged workflows reuse cached outputs and skip LLM calls, but still run the generated script's smoke test. For standalone batch workflows, `BatchPromptRunner` maintains a separate `.agent_batch_journal.jsonl` checkpoint keyed by prompt, options, and active model digest.

## Web Search

The Research agent can search public web pages through DuckDuckGo when current external best practices are relevant. Chat requests that explicitly ask for research or concern changing facts are searched before the response is generated. Local code slice reviews (`Options ➔ Review Code Slice`) never trigger web searches.

## Testing

Unit tests and model smoke benchmarks are located in the `AI/tests/` directory.

### Run Unit Tests
```bash
python -m pytest AI/tests/
```

### Run Model Smoke Tests & Latency Benchmarks (`AI/tests/smoke_models.py`)
Runs an unscored warmup pass followed by deterministic `arithmetic`, `json_schema`, `context_grounding`, and `python_syntax` checks across configured local Ollama models:
```bash
# Benchmark default profiles (14B, 27B, 30B)
python AI/tests/smoke_models.py

# Or test a single specific model after rebuilding a Modelfile
python AI/tests/smoke_models.py qwen3-coder-devoxx:latest
```

Programmatic usage:
```python
from AI.tests.smoke_models import ModelSmokeTester

summaries = ModelSmokeTester().run_suite(models=["qwen3-coder-devoxx:latest"])
```

## Directory Structure

- `AI/multiAgent.py` - Core multi-agent implementation and evidence-verified review runner
- `AI/AIServer.py` - Web server interface
- `AI/llm_local.py` - Dependency-free local Ollama REST client with proxy bypass and SHA-256 digest checks
- `AI/batch_prompts.py` - Digest-keyed resumable batch prompt runner backed by a JSONL journal
- `AI/extract_actions.py` - JSON-schema code review extractor with verbatim source evidence verification
- `AI/tests/smoke_models.py` - Warmup-separated functional and latency smoke tests for local Ollama models
- `AI/tests/` - Unit tests for the AI modules
- `AI/logs/` - Log files and cache storage