# AI Subpackage Specific Rules

- **Local Inference Endpoints:** Route heavy reasoning/coding models to GPU Ollama (`http://127.0.0.1:11434`, Dual RTX 3060 24GB VRAM) and lightweight workers/embeddings to CPU Ollama (`http://127.0.0.1:11435`, Ryzen 5950X / 64GB RAM).
- **Caller Interface:** Expose clean public methods and structured return types (dicts, dataclasses, or strings) so scripts in the parent `processors/` directory can invoke AI workflows without parsing raw console output.
- **Resource Hygiene:** Always unload/stop temporary models or clear in-memory vector collections when tearing down long-running pipelines.
## Code Review Accuracy Rules
- **Verify `__init__` Signatures First**: Before flagging an uninitialized attribute (`self.*`), check the full `__init__` parameter signature and default values across all lines of the method.
- **No Unfinished Turns**: Never narrate a tool call in plain text; invoke the tool directly and wait for its output before concluding a review.

