# AI Agent System

This directory contains the core AI agent implementation for code generation and research tasks.

## Overview

The AI system implements a sophisticated multi-agent architecture using CrewAI that orchestrates AI agents for code generation and research tasks. The system includes:

1. **Research Agent**: Gathers external information using web search (DuckDuckGo integration)
2. **Architecture Agent**: Analyzes existing code structure and patterns  
3. **Coder Agent**: Generates new Python code based on requirements

## Key Features

- **Flexible Model Configuration**: Supports different LLM profiles with GPU vs CPU model selection
- **Caching System**: SQLite-based caching to avoid redundant work
- **Web Search Integration**: DuckDuckGo for external research when enabled
- **Benchmarking**: Model comparison capabilities
- **Error Handling**: Comprehensive error handling with logging throughout

## Usage

### Command Line
```bash
python AI/multiAgent.py
```

### Programmatic Usage
```python
from AI.multiAgent import WorkflowRunner

result = WorkflowRunner(no_cache=True, offline=True).run()
```

## Web Interface

Start the Flask-hosted Dash and Plotly interface with:
```bash
python AI/AIServer.py
```

Open `http://127.0.0.1:8050` for the web chat interface.

## Cache System

The system caches successfully validated generated scripts in `AI/logs/multiAgent-cache.sqlite3`. The cache key includes:
- Workflow prompts
- Input directory listing  
- Model names
- SHA-256 hashes of research and architect Modelfiles

Unchanged workflows reuse cached outputs and skip LLM calls, but still run the generated script's smoke test.

## Web Search

The Research agent can search public web pages through DuckDuckGo when current external best practices are relevant. Chat requests that explicitly ask for research or concern changing facts are searched before the response is generated.

## Testing

Unit tests are located in `AI/tests/` directory. Run all tests with:
```bash
python -m pytest AI/tests/
```

## Directory Structure

- `AI/multiAgent.py` - Core multi-agent implementation
- `AI/AIServer.py` - Web server interface
- `AI/tests/` - Unit tests for the AI modules
- `AI/logs/` - Log files and cache storage