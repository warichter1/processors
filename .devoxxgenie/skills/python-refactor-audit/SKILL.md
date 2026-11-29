---
name: python-refactor-audit
description: Refactors and audits Python files for PEP 8 compliance, predefined __init__ variables, Google-style docstrings, and usability while preserving existing public signatures.
---

# Python Refactor & Quality Verification Workflow

When asked to refactor, audit, or finalize Python code, execute these steps sequentially:

## Step 1: Structural & Design Audit
1. **Read First:** Call `read_file` on the exact target file and preserve existing public class names, method names, and signatures.
2. **State Check:** Convert stateless utility classes into standalone functions. Group stateful operations into cohesive classes.
3. **Attribute Predefinition:** Inspect every `__init__` method and ensure all `self.<attr>` variables used across the class are initialized upfront with default values or `None`.
4. **PEP 8 & Naming:** Normalize local identifiers to PEP 8 (`snake_case` / `PascalCase`) and group imports into standard library, third-party, and local blocks.

## Step 2: Documentation & Usability Upgrade
1. **Docstrings & Types:** Add type annotations to all function/method signatures and write clear Google-style docstrings (`Args:`, `Returns:`, `Raises:`).
2. **Standalone Safety:** Wrap executable driver code inside an `if __name__ == "__main__":` block with clean error handling and logging.
