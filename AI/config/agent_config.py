"""Centralized Ollama endpoint and model configuration for the multi-agent system.

All hard-coded loopback addresses, ports, and model names used by
``AI/multiAgent.py`` and ``AI/AIServer.py`` live here so that deployment
topology changes or new model profiles only require editing this module.
"""

# --- Ollama instance endpoints -------------------------------------------
OLLAMA_HOST = "127.0.0.1"
OLLAMA_GPU_PORT = 11434   # Dual GPU instance profile
OLLAMA_CPU_PORT = 11435   # 16-thread Ryzen CPU profile

OLLAMA_GPU_URL = f"http://{OLLAMA_HOST}:{OLLAMA_GPU_PORT}"
OLLAMA_CPU_URL = f"http://{OLLAMA_HOST}:{OLLAMA_CPU_PORT}"

# --- Selectable Model Profiles (UI Menu & CLI) ----------------------------
# CrewAI LLM models carry the "ollama/" provider prefix.
DEFAULT_MODEL_PROFILE = "v3"

MODEL_PROFILES: dict[str, dict[str, str]] = {
    "v2.5": {
        "label": "v2.5 — Qwen 2.5 Coder 14B (100% GPU)",
        "architect_model": "ollama/qwen25-coder-devoxx14b",
        # "architect_model": "ollama/qwen25-chat14b",
        # "architect_model": "ollama/qwen2.5-coder:14b-instruct-q4_K_M",
        "research_model": "ollama/academic-worker",
    },
    "v3": {
        "label": "v3 — Qwen 3 Coder 30B",
        "architect_model": "ollama/qwen3-coder-devoxx:latest",
        "research_model": "ollama/academic-worker",
    },
    "v3.8": {
        "label": "v3.8 — Qwen 3.8 27B (Reasoning)",
        "architect_model": "ollama/qwen38-devoxx27b:latest",
        "research_model": "ollama/academic-worker",
    },
}

# Default active model constants preserved for backward compatibility
GPU_REASONER_MODEL = MODEL_PROFILES[DEFAULT_MODEL_PROFILE]["architect_model"]
ACADEMIC_WORKER_MODEL = MODEL_PROFILES[DEFAULT_MODEL_PROFILE]["research_model"]

# Embedding model served by the CPU Ollama instance (no provider prefix).
EMBEDDING_MODEL = "bge-large"
