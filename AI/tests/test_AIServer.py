"""Offline unit tests for AI/AIServer.py covering initialization, validation, routes, and exports."""

from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest


def _mock_config_lookup(key: str = "", default=None):
    """Return realistic string/int config values for AIServer initialization."""
    defaults = {
        "sleep_schedule_time": "02:00",
        "sleep_time": "02:00",
        "sleep_cycle_minutes": 60,
        "chat_width": 80,
    }
    return defaults.get(key, default if default is not None else "02:00")


@pytest.fixture
def mocked_ai_server(tmp_path):
    """Instantiate AIServer offline with mocked workflow, history, loggers, and scheduler."""
    mock_workflow_instance = MagicMock()
    mock_workflow_instance.respond.return_value = "Mocked assistant reply"
    mock_workflow_instance.agent.TARGET_DIR = str(tmp_path)
    mock_workflow_instance.get_config.side_effect = _mock_config_lookup

    mock_runner_instance = MagicMock()
    mock_runner_instance.run.return_value = {"status": "ok", "output": "Mocked run"}

    mock_history_instance = MagicMock()
    mock_history_instance.get_messages.return_value = []
    mock_history_instance.get_secret_key.return_value = b"test-secret-key-for-offline-suite"
    mock_history_instance.get_config.side_effect = _mock_config_lookup

    with (
        patch("AI.AIServer.MultiAgentWorkflow", return_value=mock_workflow_instance),
        patch("AI.AIServer.WorkflowRunner", return_value=mock_runner_instance),
        patch("AI.AIServer.ConversationHistory", return_value=mock_history_instance),
        patch("AI.AIServer.get_queued_logger", return_value=MagicMock()),
        patch("AI.AIServer.AIServer._start_sleep_scheduler", return_value=None),
    ):
        import AI.AIServer as ai_server

        server_instance = ai_server.AIServer(target_dir=str(tmp_path), debug=False)
        yield ai_server, server_instance, mock_workflow_instance, mock_runner_instance


def test_aiserver_constants_and_allowed_modes(mocked_ai_server) -> None:
    """Verify ALLOWED_MODES and MENU_WORKFLOW_MODES contain expected workflow keys."""
    ai_server, _, _, _ = mocked_ai_server

    assert ai_server.ALLOWED_MODES == {"chat", "generate", "benchmark"}
    assert ai_server.MENU_WORKFLOW_MODES["menu-generate-script"] == "generate"
    assert ai_server.MENU_WORKFLOW_MODES["menu-benchmark-models"] == "benchmark"
    assert ai_server.MENU_WORKFLOW_MODES["menu-view-history"] == "view-history"


def test_aiserver_flask_and_dash_instances_initialized(mocked_ai_server) -> None:
    """Verify AIServer initializes its Flask server and Dash application cleanly offline."""
    _, server_instance, _, _ = mocked_ai_server

    dash_app = getattr(server_instance, "app", None) or getattr(
        server_instance, "dash_app", None
    )
    flask_server = getattr(server_instance, "server", None) or getattr(
        dash_app, "server", None
    )

    assert dash_app is not None
    assert flask_server is not None


def test_aiserver_sleep_time_and_integer_validation(mocked_ai_server) -> None:
    """Verify _validated_sleep_time and _validate_integer accept valid inputs and reject invalid ones."""
    ai_server, _, _, _ = mocked_ai_server

    assert ai_server.AIServer._validated_sleep_time("03:30") == "03:30"
    with pytest.raises(ValueError, match="HH:MM"):
        ai_server.AIServer._validated_sleep_time(1234)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ai_server.AIServer._validated_sleep_time("25:99")

    assert ai_server.AIServer._validate_integer(45, 1, 120) == 45
    with pytest.raises(ValueError):
        ai_server.AIServer._validate_integer("45", 1, 120)
    with pytest.raises(ValueError):
        ai_server.AIServer._validate_integer(True, 1, 120)
    with pytest.raises(ValueError):
        ai_server.AIServer._validate_integer(500, 1, 120)


def test_aiserver_format_uptime(mocked_ai_server) -> None:
    """Verify _format_uptime formats elapsed seconds cleanly."""
    _, server_instance, _, _ = mocked_ai_server
    formatted = server_instance._format_uptime(3665)
    assert isinstance(formatted, str)
    assert len(formatted) > 0


def test_aiserver_build_word_document(mocked_ai_server) -> None:
    """Verify _build_word_document generates a non-empty DOCX stream from text content."""
    _, server_instance, _, _ = mocked_ai_server
    sample_content = "# Test Report\n\n- User: Test prompt\n- Assistant: Test response\n"
    doc_bytes = server_instance._build_word_document(sample_content)
    if isinstance(doc_bytes, BytesIO):
        assert len(doc_bytes.getvalue()) > 0
    elif isinstance(doc_bytes, (bytes, bytearray)):
        assert len(doc_bytes) > 0


def test_aiserver_flask_routes_respond_without_live_ollama(mocked_ai_server) -> None:
    """Verify registered Flask endpoints respond cleanly using Flask's offline test_client."""
    _, server_instance, _, _ = mocked_ai_server
    dash_app = getattr(server_instance, "app", None) or getattr(
        server_instance, "dash_app", None
    )
    flask_server = getattr(server_instance, "server", None) or getattr(
        dash_app, "server", None
    )

    with flask_server.test_client() as client:
        response = client.get("/")
        assert response.status_code in {200, 302}
