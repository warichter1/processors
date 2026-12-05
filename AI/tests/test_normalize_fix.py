#!/usr/bin/env python3

import json
from AI.multiAgent import Qwen25ReActAdapter

def test_edge_cases():
    """Test edge cases that might cause the TypeError"""
    
    # Test case 1: Normal JSON response
    normal_json = '{"name": "internet_search", "arguments": {"query": "python dataclasses"}}'
    result = Qwen25ReActAdapter.normalize_raw_tool_json(normal_json)
    expected = 'Action: internet_search\nAction Input: {"query": "python dataclasses"}'
    assert result == expected, f"Expected {expected}, got {result}"
    
    # Test case 2: XML wrapped response
    xml_wrapped = '<tools>\n{"name": "read_file", "arguments": {"path": "AI/AIServer.py"}}\n</tools>'
    result = Qwen25ReActAdapter.normalize_raw_tool_json(xml_wrapped)
    expected = 'Action: read_file\nAction Input: {"path": "AI/AIServer.py"}'
    assert result == expected, f"Expected {expected}, got {result}"
    
    # Test case 3: Markdown code block response (the problematic one)
    markdown_code = '```json\n{"name": "test_tool", "arguments": {"param": "value"}}\n```'
    result = Qwen25ReActAdapter.normalize_raw_tool_json(markdown_code)
    expected = 'Action: test_tool\nAction Input: {"param": "value"}'
    assert result == expected, f"Expected {expected}, got {result}"
    
    # Test case 4: Plain text (should return as-is)
    plain_text = "Here is a clean explanation of Python dataclasses."
    result = Qwen25ReActAdapter.normalize_raw_tool_json(plain_text)
    assert result == plain_text, f"Expected {plain_text}, got {result}"
    
    # Test case 5: Edge case that might cause the TypeError
    # This simulates what could happen if splitlines() returns a string instead of list
    problematic_input = '```json\n{"name": "test", "arguments": {"a": 1}}\n```'
    result = Qwen25ReActAdapter.normalize_raw_tool_json(problematic_input)
    expected = 'Action: test\nAction Input: {"a": 1}'
    assert result == expected, f"Expected {expected}, got {result}"
    
    print("All tests passed!")

if __name__ == "__main__":
    test_edge_cases()