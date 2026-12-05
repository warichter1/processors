#!/usr/bin/env python3
import sys
import os

# Add the project root to Python path
sys.path.insert(0, '/home/wrichter/Documents/Code/Projects/Python/processors')

try:
    import AI.multiAgent
    print("SUCCESS: multiAgent module imported successfully")
    print(f"Module file: {AI.multiAgent.__file__}")
except Exception as e:
    print(f"ERROR: Failed to import multiAgent: {e}")
    import traceback
    traceback.print_exc()