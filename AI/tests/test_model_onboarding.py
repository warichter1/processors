"""Offline unit tests for AI/model_onboarding.py and its MCP bridge wrapper."""

from unittest.mock import patch

from AI.model_onboarding import ModelOnboardingValidator
import AI.mcp_workstation_server as srv


def test_classify_tool_response_variants() -> None:
    """Verify native tool_calls, raw JSON fallback, XML wrapper, and plain text detection."""
    native = {
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        }
    }
    assert ModelOnboardingValidator.classify_tool_response(native) == "native_tool_calls"

    raw_json = {
        "message": {
            "role": "assistant",
            "content": '{"name": "read_file", "arguments": {"path": "a.py"}}',
        }
    }
    assert ModelOnboardingValidator.classify_tool_response(raw_json) == "raw_json_fallback"

    xml_wrapped = {
        "message": {
            "role": "assistant",
            "content": '<tools>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tools>',
        }
    }
    assert ModelOnboardingValidator.classify_tool_response(xml_wrapped) == "raw_json_fallback"

    plain_text = {"message": {"role": "assistant", "content": "Hello there!"}}
    assert ModelOnboardingValidator.classify_tool_response(plain_text) == "no_tool_call"


def test_validate_model_passes_when_gpu_and_tools_ok() -> None:
    """Verify validate_model returns ok=True and formatted profile when checks pass."""
    validator = ModelOnboardingValidator(ollama_url="http://127.0.0.1:11434", min_gpu_ratio=0.90)

    def _fake_http_json(endpoint: str, payload=None):
        if endpoint == "/api/tags":
            return {"models": [{"name": "qwen3-coder-devoxx:latest"}]}
        if endpoint == "/api/chat":
            return {
                "eval_count": 40,
                "eval_duration": 1_000_000_000,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "x"}}}],
                },
            }
        if endpoint == "/api/ps":
            return {
                "models": [
                    {
                        "name": "qwen3-coder-devoxx:latest",
                        "size": 19_000_000_000,
                        "size_vram": 18_620_000_000,
                    }
                ]
            }
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    with patch.object(validator, "_http_json", side_effect=_fake_http_json):
        report = validator.validate_model("qwen3-coder-devoxx:latest", profile_key="v3")
        assert report["ok"] is True
        assert report["tool_mode"] == "native_tool_calls"
        assert report["gpu_stats"]["gpu_percent"] == 98.0
        assert report["tokens_per_sec"] == 40.0
        assert "v3" in report["recommended_profile"]

        formatted = validator.format_report(report)
        assert "[PASS]" in formatted
        assert "98.0% GPU" in formatted


def test_validate_model_fails_on_missing_tag_or_cpu_spill() -> None:
    """Verify validate_model catches missing tags and low GPU ratios cleanly."""
    validator = ModelOnboardingValidator(min_gpu_ratio=0.90)

    with patch.object(validator, "_http_json", return_value={"models": []}):
        missing = validator.validate_model("nonexistent:latest")
        assert missing["ok"] is False
        assert "not found" in missing["error"]

    def _cpu_spill_http(endpoint: str, payload=None):
        if endpoint == "/api/tags":
            return {"models": [{"name": "huge-model:latest"}]}
        if endpoint == "/api/chat":
            return {
                "eval_count": 10,
                "eval_duration": 2_000_000_000,
                "message": {"content": '{"name": "read_file", "arguments": {"path": "x"}}'},
            }
        if endpoint == "/api/ps":
            return {
                "models": [
                    {
                        "name": "huge-model:latest",
                        "size": 20_000_000_000,
                        "size_vram": 6_000_000_000,
                    }
                ]
            }
        return {}

    with patch.object(validator, "_http_json", side_effect=_cpu_spill_http):
        spill = validator.validate_model("huge-model:latest", profile_key="v4")
        assert spill["ok"] is False
        assert spill["requires_react_adapter"] is True
        assert spill["gpu_stats"]["passes_gpu_gate"] is False


def test_mcp_wrapper_delegates_to_validator() -> None:
    """Verify validate_ollama_model MCP tool delegates to WorkstationMCPBridge."""
    with patch.object(
        srv.bridge, "validate_model_tag", return_value="=== Model Onboarding Report [PASS] ==="
    ) as mock_method:
        output = srv.validate_ollama_model("qwen3-coder-devoxx:latest", profile_key="v3")
        assert "[PASS]" in output
        mock_method.assert_called_once_with(
            model_tag="qwen3-coder-devoxx:latest",
            profile_key="v3",
            ollama_url="http://127.0.0.1:11434",
        )
