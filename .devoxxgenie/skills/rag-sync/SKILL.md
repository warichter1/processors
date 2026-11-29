---
name: rag-sync
description: Automatically indexes and synchronizes newly created or modified Python, Markdown, and configuration files into the local CPU ChromaDB vector database via the workstation-ai MCP server.
---

# Local ChromaDB RAG Synchronization Workflow

Whenever you create, refactor, or update files in `/home/wrichter/Documents/Code/Projects/Python/processors/`, execute this synchronization workflow before finishing your task:

## Step 1: Identify Modified Files
1. Collect the relative file paths (relative to `/home/wrichter/Documents/Code/Projects/Python/processors/`) of every `.py`, `.md`, `.txt`, `.json`, `.yaml`, `.yml`, or `.modelfile` file created or edited during the current session.
2. Ignore temporary files, `__pycache__`, `.venv`, and ChromaDB storage folders.

## Step 2: Re-Index via MCP Tool
1. Call `ingest_code_to_rag` from the `workstation-ai` MCP server with `target_path` set to the relative path and `replace_existing: true`.

## Step 3: Verify & Report
1. Confirm `Ingestion complete:` is returned with non-zero chunk counts and list which files were synced in your final response.
