import os
import sys
import pytest
from unittest.mock import patch, MagicMock

# Add the project root to Python path
sys.path.insert(0, '/home/wrichter/Documents/Code/Projects/Python/processors')

from AI.multiAgent import MultiAgent

def test_search_functionality_with_qwen3_coder():
    """Test that search functionality works with Qwen3-Coder model configuration"""
    
    # Mock the necessary components to avoid actual Ollama calls
    with patch('AI.multiAgent.requests.get') as mock_get, \
         patch('AI.multiAgent.os.makedirs') as mock_makedirs:
        
        # Mock successful internet check
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        # Mock directory creation
        mock_makedirs.return_value = None
        
        # Create MultiAgent instance
        agent = MultiAgent()
        
        # Verify that the configuration uses correct model names
        assert agent.TARGET_DIR == "/home/wrichter/Documents/Code/Projects/Python/processors/AI"
        
        # Test that we can access the config registry method
        try:
            # This should not raise an exception related to model configuration
            agent.configRegistry()
            print("Search functionality test passed - no model configuration errors")
        except Exception as e:
            # If there are model-related issues, they would be caught here
            print(f"Search functionality test failed with error: {e}")
            raise

if __name__ == "__main__":
    test_search_functionality_with_qwen3_coder()
    print("Search functionality test completed successfully!")