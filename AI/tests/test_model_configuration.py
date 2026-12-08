import os
import sys
import pytest
from unittest.mock import patch, MagicMock

# Add the project root to Python path
sys.path.insert(0, '/home/wrichter/Documents/Code/Projects/Python/processors')

from AI.config.agent_config import GPU_REASONER_MODEL, ACADEMIC_WORKER_MODEL, MODEL_PROFILES, DEFAULT_MODEL_PROFILE

def test_model_configuration():
    """Test that model configurations are correctly set up"""
    
    # Verify the configuration values
    print(f"Default profile: {DEFAULT_MODEL_PROFILE}")
    print(f"GPU_REASONER_MODEL: {GPU_REASONER_MODEL}")
    print(f"ACADEMIC_WORKER_MODEL: {ACADEMIC_WORKER_MODEL}")
    
    # Check that the v3 profile has correct models
    v3_profile = MODEL_PROFILES["v3"]
    print(f"V3 architect model: {v3_profile['architect_model']}")
    print(f"V3 research model: {v3_profile['research_model']}")
    
    # Verify the expected model names
    assert GPU_REASONER_MODEL == "ollama/qwen3-coder-devoxx:latest"
    assert ACADEMIC_WORKER_MODEL == "ollama/academic-worker"
    
    # Verify v3 profile configuration
    assert v3_profile["architect_model"] == "ollama/qwen3-coder-devoxx:latest"
    assert v3_profile["research_model"] == "ollama/academic-worker"
    
    print("Model configuration test passed!")

if __name__ == "__main__":
    test_model_configuration()
    print("All model configuration tests passed!")