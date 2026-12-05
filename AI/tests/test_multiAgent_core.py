#!/usr/bin/env python3
import sys
import os
import tempfile
from unittest.mock import patch, MagicMock

# Add current directory to path so we can import the module
sys.path.insert(0, '/home/wrichter/Documents/Code/Projects/Python/processors')

def test_multiagent_import():
    """Test that we can import the MultiAgent class without major issues."""
    try:
        # Import just the class definition without executing complex initialization
        from AI.multiAgent import MultiAgent
        print("✓ Successfully imported MultiAgent class")
        return True
    except Exception as e:
        print(f"✗ Failed to import MultiAgent: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_multiagent_init():
    """Test that MultiAgent can be initialized with default parameters."""
    try:
        from AI.multiAgent import MultiAgent
        
        # Mock the external dependencies to avoid installation issues during testing
        with patch('AI.multiAgent.os.makedirs') as mock_makedirs, \
             patch('AI.multiAgent.requests.get') as mock_get, \
             patch('AI.multiAgent.HuggingFaceEmbeddings') as mock_embeddings, \
             patch('AI.multiAgent.ChromaDB') as mock_chromadb:
            
            # Mock successful internet check
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_get.return_value = mock_response
            
            # Mock successful makedirs
            mock_makedirs.return_value = None
            
            # Mock embeddings initialization
            mock_embeddings_instance = MagicMock()
            mock_embeddings.return_value = mock_embeddings_instance
            
            # Mock ChromaDB initialization
            mock_chromadb_instance = MagicMock()
            mock_chromadb.return_value = mock_chromadb_instance
            
            # Initialize the agent
            agent = MultiAgent()
            
            print("✓ Successfully initialized MultiAgent")
            return True
            
    except Exception as e:
        print(f"✗ Failed to initialize MultiAgent: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_multiagent_init_with_custom_dir():
    """Test that MultiAgent can be initialized with a custom target directory."""
    try:
        from AI.multiAgent import MultiAgent
        
        # Mock the external dependencies to avoid installation issues during testing
        with patch('AI.multiAgent.os.makedirs') as mock_makedirs, \
             patch('AI.multiAgent.requests.get') as mock_get, \
             patch('AI.multiAgent.HuggingFaceEmbeddings') as mock_embeddings, \
             patch('AI.multiAgent.ChromaDB') as mock_chromadb:
            
            # Mock successful internet check
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_get.return_value = mock_response
            
            # Mock successful makedirs
            mock_makedirs.return_value = None
            
            # Mock embeddings initialization
            mock_embeddings_instance = MagicMock()
            mock_embeddings.return_value = mock_embeddings_instance
            
            # Mock ChromaDB initialization
            mock_chromadb_instance = MagicMock()
            mock_chromadb.return_value = mock_chromadb_instance
            
            # Initialize the agent with custom directory
            custom_dir = "/tmp/test_multiagent"
            agent = MultiAgent(targetDir=custom_dir)
            
            assert agent.TARGET_DIR == custom_dir
            print("✓ Successfully initialized MultiAgent with custom directory")
            return True
            
    except Exception as e:
        print(f"✗ Failed to initialize MultiAgent with custom directory: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Running core MultiAgent tests...")
    
    tests = [
        test_multiagent_import,
        test_multiagent_init,
        test_multiagent_init_with_custom_dir
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All core tests passed!")
        sys.exit(0)
    else:
        print("✗ Some core tests failed!")
        sys.exit(1)