# AI Tests

This directory contains unit tests for the AI modules in the processors project.

## Test Files

- `test_AIServer.py` - Tests for AI server functionality including initialization, validation, routes, and exports
- `test_multiAgent.py` - Tests for multi-agent system covering agents, model profiles, and workflow execution
- `test_long_term_memory.py` - Tests for long-term memory functionality
- `test_model_onboarding.py` - Tests for model onboarding processes
- `test_research_sources.py` - Tests for research source integration
- `test_mcp_workstation_server.py` - Tests for MCP workstation server functionality

## Running Tests

To run all tests:
```bash
python -m pytest AI/tests/
```

To run a specific test file:
```bash
python -m pytest AI/tests/test_multiAgent.py
```

## Test Structure

Tests use pytest with mocking to ensure offline execution without requiring actual LLM calls or external services. The tests cover:
- Agent initialization and configuration
- Model profile switching
- Workflow execution
- Caching functionality
- Error handling scenarios
- Tool integration

## System Overview

The multi-agent system in `multiAgent.py` implements a sophisticated AI orchestration framework using CrewAI that includes:

1. **Research Agent**: Gathers external information using web search (DuckDuckGo integration)
2. **Architecture Agent**: Analyzes existing code structure and patterns  
3. **Coder Agent**: Generates new Python code based on requirements

## Key Features

- **Flexible Model Configuration**: Supports different LLM profiles with GPU vs CPU model selection
- **Caching System**: SQLite-based caching to avoid redundant work
- **Web Search Integration**: DuckDuckGo for external research when enabled
- **Benchmarking**: Model comparison capabilities
- **Error Handling**: Comprehensive error handling with logging throughout

## Usage Example

The system can be used by:
1. Creating a `MultiAgent` instance with a target directory
2. Setting up model profiles as needed
3. Running workflows that analyze code and generate new scripts
4. Leveraging the benchmarking features to compare different models

This is a production-ready multi-agent system designed for AI-assisted software development tasks.