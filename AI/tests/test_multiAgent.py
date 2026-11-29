"""Offline unit tests for AI/multiAgent.py covering agents, model profiles, and workflow."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from AI.config.agent_config import DEFAULT_MODEL_PROFILE, MODEL_PROFILES
import AI.multiAgent as multi_agent_module


def test_multi_agent_init_creates_workspace_and_default_profile(tmp_path: Path) -> None:
    """Verify MultiAgent.__init__ sets workspace, default v3 profile, and creates logs."""
    target_dir = tmp_path / "workspace"
    instance = multi_agent_module.MultiAgent(
        targetDir=str(target_dir), debug=False, web_search=False
    )

    assert instance.TARGET_DIR == str(target_dir)
    assert target_dir.exists()
    assert instance.model_profile == DEFAULT_MODEL_PROFILE
    assert instance.architect_model == MODEL_PROFILES[DEFAULT_MODEL_PROFILE]["architect_model"]


def test_multi_agent_initialize_agents_uses_selected_profile() -> None:
    """Verify initializeAgents passes the selected profile model to CrewAI LLM."""
    with (
        patch.object(multi_agent_module, "LLM", return_value=MagicMock()) as mock_llm,
        patch.object(multi_agent_module, "Agent", return_value=MagicMock()),
        patch.object(multi_agent_module, "Task", return_value=MagicMock()),
        patch.object(multi_agent_module, "Crew", return_value=MagicMock()),
    ):
        instance = multi_agent_module.MultiAgent(
            debug=False, web_search=False, model_profile="v3.8"
        )
        instance.initializeAgents()

        assert instance.agents is not None
        assert instance.my_local_crew is not None
        called_models = [call.kwargs.get("model") for call in mock_llm.call_args_list]
        assert MODEL_PROFILES["v3.8"]["architect_model"] in called_models


def test_multi_agent_workflow_set_model_profile(tmp_path: Path) -> None:
    """Verify MultiAgentWorkflow switches between v2.5, v3, and v3.8 and rejects unknown keys."""
    workflow = multi_agent_module.MultiAgentWorkflow(
        target_dir=str(tmp_path), debug=False, web_search=False
    )
    assert workflow.agent.model_profile == "v3"

    for profile_key in ("v2.5", "v3.8", "v3"):
        selected = workflow.set_model_profile(profile_key)
        assert selected == profile_key
        assert workflow.agent.model_profile == profile_key
        assert workflow.agent.architect_model == MODEL_PROFILES[profile_key]["architect_model"]

    with pytest.raises(ValueError, match="Unsupported model profile"):
        workflow.set_model_profile("v99-invalid")


def test_multi_agent_workflow_respond_offline_guard_and_kickoff(tmp_path: Path) -> None:
    """Verify respond() blocks unverified research offline and executes Crew when no search is needed."""
    with (
        patch.object(multi_agent_module, "LLM", return_value=MagicMock()),
        patch.object(multi_agent_module, "Agent", return_value=MagicMock()),
        patch.object(multi_agent_module, "Task", return_value=MagicMock()),
        patch.object(multi_agent_module, "Crew") as mock_crew_cls,
    ):
        mock_crew_cls.return_value.kickoff.return_value = "Mocked offline chat reply"
        workflow = multi_agent_module.MultiAgentWorkflow(
            target_dir=str(tmp_path), debug=False, web_search=False
        )

        # 1. Research-triggering prompt with offline=True refuses to guess
        blocked = workflow.respond("What is the latest Ollama release?", offline=True)
        assert "web search is disabled" in str(blocked).lower()

        # 2. Non-research prompt (_search_query -> None) executes Crew.kickoff() offline
        with patch.object(workflow, "_search_query", return_value=None):
            result = workflow.respond("Refactor this helper function", offline=True)
            assert "Mocked offline chat reply" in str(result)


def test_workflow_runner_offline_initialization(tmp_path: Path) -> None:
    """Verify WorkflowRunner initializes cleanly in offline, no-cache mode."""
    runner = multi_agent_module.WorkflowRunner(
        no_cache=True,
        offline=True,
        target_dir=str(tmp_path),
        debug=False,
    )
    assert runner.offline is True
    assert runner.no_cache is True
    assert runner.agent.TARGET_DIR == str(tmp_path)


def test_qwen25_react_llm_normalizes_raw_tool_json() -> None:
    """Verify _build_crew_llm disables native tool_calls on Qwen 2.5 and normalizes raw JSON."""
    llm_instance = multi_agent_module._build_crew_llm(
        model_name="ollama/qwen2.5-coder:32b-instruct-q4_K_M",
        base_url="http://127.0.0.1:11434",
        timeout=60,
    )
    assert llm_instance.supports_function_calling() is False

    raw_json = '{"name": "internet_search", "arguments": {"query": "python dataclasses"}}'
    normalized = multi_agent_module.Qwen25ReActAdapter.normalize_raw_tool_json(raw_json)
    assert normalized == 'Action: internet_search\nAction Input: {"query": "python dataclasses"}'

    wrapped_xml = '<tools>\n{"name": "read_file", "arguments": {"path": "AI/AIServer.py"}}\n</tools>'
    normalized_xml = multi_agent_module.Qwen25ReActAdapter.normalize_raw_tool_json(wrapped_xml)
    assert normalized_xml == 'Action: read_file\nAction Input: {"path": "AI/AIServer.py"}'

    plain_text = "Here is a clean explanation of Python dataclasses."
    assert multi_agent_module.Qwen25ReActAdapter.normalize_raw_tool_json(plain_text) == plain_text
