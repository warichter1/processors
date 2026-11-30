# processors
Processor data for new and old

Intel: https://www.intel.com/content/www/us/en/resources-documentation/developer.html#gs.652v3s

## AI System Overview

This project includes a sophisticated AI agent system implemented in the `AI` directory:

### Key Components

- **AI/multiAgent.py**: Core multi-agent implementation that orchestrates AI agents for code generation and research tasks
  - Implements Research Agent, Architecture Agent, and Coder Agent
  - Supports flexible model configuration with GPU vs CPU model selection
  - Includes caching system to avoid redundant work
  - Integrates web search capabilities through DuckDuckGo
  - Provides benchmarking capabilities for model comparison

- **AI/AIServer.py**: Web server interface that provides a Flask-hosted Dash and Plotly interface
  - Offers web chat functionality with microphone input support
  - Provides browser-based interface for AI interactions
  - Includes features like conversation history, cache management, and model benchmarking
  - Supports export of results as formatted Word documents

### Features

- Multi-agent architecture for code analysis and generation
- Web search integration for external research
- Caching system to improve performance
- Benchmarking capabilities for comparing different models
- Comprehensive error handling and logging
- Web interface with conversation history management