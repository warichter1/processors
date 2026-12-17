"""Flask-hosted Dash interface for the multi-agent assistant."""

from datetime import datetime, time, timedelta, timezone
from io import BytesIO
from time import perf_counter
import json
import math
import os
import re
import threading
import uuid

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from flask import Flask, jsonify, session
import plotly.graph_objects as go
from werkzeug.exceptions import HTTPException

if __package__:
    from .config.agent_config import DEFAULT_MODEL_PROFILE, MODEL_PROFILES
    from .conversation_history import ConversationHistory
    from .logging_config import get_queued_logger
    from .multiAgent import MultiAgentWorkflow, RequestCancelledError, WorkflowRunner
    from .request_validation import (
        MAX_CONVERSATION_CHARS,
        trim_conversation,
        validate_chat_payload,
    )
    from .tests.smoke_models import ModelSmokeTester
else:
    from config.agent_config import DEFAULT_MODEL_PROFILE, MODEL_PROFILES
    from conversation_history import ConversationHistory
    from logging_config import get_queued_logger
    from multiAgent import MultiAgentWorkflow, RequestCancelledError, WorkflowRunner
    from request_validation import (
        MAX_CONVERSATION_CHARS,
        trim_conversation,
        validate_chat_payload,
    )
    from tests.smoke_models import ModelSmokeTester

ALLOWED_MODES = {"chat", "generate", "benchmark", "smoke-test", "review-code"}
MENU_WORKFLOW_MODES = {
    "menu-generate-script": "generate",
    "menu-benchmark-models": "benchmark",
    "menu-smoke-test-models": "smoke-test",
    "menu-view-history": "view-history",
    "menu-clear-history": "clear-history",
    "menu-view-memory": "view-memory",
    "menu-nap": "nap",
    "menu-wake": "wake",
}
ALLOWED_OPTIONS = {"no-cache", "clear-cache", "offline"}
MAX_BENCHMARK_REPETITIONS = 10
MAX_BENCHMARK_TOKENS = 8192
HISTORY_LATENCY_WARNING_CHARS = 12_000
SLOW_RESPONSE_WARNING_SECONDS = 30
REQUEST_LOCK_WAIT_SECONDS = 1
SLEEP_SOURCE_AGE_DAYS = 7
SLEEP_MAX_FINDINGS_PER_CYCLE = 25
DEFAULT_SLEEP_SCHEDULE_TIME = "04:00"
DEFAULT_SLEEP_MAX_CYCLE_MINUTES = 30
MAX_SLEEP_CYCLE_MINUTES = 24 * 60


class AIServer:
    """Create the Flask server and its Dash-based text and speech chat UI."""

    VERSION = datetime.fromtimestamp(
        os.path.getmtime(__file__),
        tz=timezone.utc,
    ).isoformat(timespec="seconds")

    def __init__(self, target_dir=None, debug=False, web_search=True):
        self.server = Flask(__name__)
        self.server.config["MAX_CONTENT_LENGTH"] = 1_048_576
        self._instance_id = uuid.uuid4().hex
        self.dash_app = Dash(
            __name__,
            server=self.server,
            title="Multi-Agent Assistant",
            update_title="Working...",
        )
        self.workflow = MultiAgentWorkflow(
            target_dir=target_dir,
            debug=debug,
            web_search=web_search,
        )
        log_directory = os.path.join(self.workflow.agent.TARGET_DIR, "logs")
        self.debug = bool(debug)
        self.logger = get_queued_logger(
            "AIServer",
            log_directory,
            "webserver.log",
            "%(asctime)s %(levelname)s %(message)s",
        )
        if self.debug:
            import logging as _py_logging
            self.logger.setLevel(_py_logging.DEBUG)
            self.workflow.logger.setLevel(_py_logging.DEBUG)
            if not any(isinstance(h, _py_logging.StreamHandler) for h in self.logger.handlers):
                _stream = _py_logging.StreamHandler()
                _stream.setLevel(_py_logging.DEBUG)
                _stream.setFormatter(_py_logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s"))
                self.logger.addHandler(_stream)
                self.workflow.logger.addHandler(_stream)
        self.workflow.logger = self.logger
        self.history = ConversationHistory(
            os.path.join(log_directory, "conversation-history.sqlite3")
        )
        self.sleep_schedule_time = self._validated_sleep_time(
            self.history.get_config("sleep_schedule_time", DEFAULT_SLEEP_SCHEDULE_TIME)
        )
        self.sleep_max_cycle_minutes = self._validated_sleep_cycle_minutes(
            self.history.get_config(
                "sleep_max_cycle_minutes",
                str(DEFAULT_SLEEP_MAX_CYCLE_MINUTES),
            )
        )
        self.history.set_config("sleep_schedule_time", self.sleep_schedule_time)
        self.history.set_config(
            "sleep_max_cycle_minutes", str(self.sleep_max_cycle_minutes)
        )
        self.server.secret_key = self.history.get_secret_key()
        self.server.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=365)
        self.started_at = datetime.now().astimezone()
        self._started_monotonic = perf_counter()
        self._request_lock = threading.Lock()
        self._sleep_state_lock = threading.Lock()
        self._sleep_wake_event = threading.Event()
        self._scheduler_stop_event = threading.Event()
        self._scheduler_wake_event = threading.Event()
        self._sleep_pending = False
        self._sleeping = False
        self._sleep_status = ""
        self._sleep_thread = None
        self._scheduler_thread = None
        self._configure_routes()
        self._configure_layout()
        self._configure_callbacks()

    def _configure_routes(self):
        @self.server.get("/healthz")
        def health_check():
            response = jsonify(
                {"status": "ok", "instance_id": self._instance_id}
            )
            response.headers["Cache-Control"] = "no-store"
            return response

        @self.server.errorhandler(Exception)
        def handle_unexpected_error(error):
            if isinstance(error, HTTPException):
                return jsonify({"error": "The request could not be completed."}), error.code
            self.logger.exception("Unhandled Flask request error")
            return jsonify({"error": "The request could not be completed."}), 500

    def _configure_layout(self):
        self.dash_app.layout = html.Main(
            [
                html.Header(
                    [
                        html.Img(
                            src="/assets/tsp-AIBot.png",
                            alt="AI Assistant",
                            className="header-bot-right",
                        ),
                        html.H1("Multi-Agent Assistant"),
                        html.P("Ask a question by typing or using speech input."),
                        html.Nav(
                            [
                                html.Img(
                                    src="/assets/tsp-AIblock.png",
                                    alt="AI Cube",
                                    className="menu-brand-icon menu-brand-left",
                                ),
                                self._menu_group(
                                    "File",
                                    [
                                        html.Button(
                                            "Export current Results",
                                            id="menu-export-button",
                                            n_clicks=0,
                                            type="button",
                                        )
                                    ],
                                ),
                                self._menu_group(
                                    "View",
                                    [
                                        html.Button(
                                            f"✓ {width} px"
                                            if width == 1600
                                            else f"{width} px",
                                            id=f"menu-chat-width-{width}",
                                            n_clicks=0,
                                            type="button",
                                        )
                                        for width in range(1200, 2401, 200)
                                    ],
                                    group_id="menu-group-view",
                                ),
                                self._menu_group(
                                    "Options",
                                    [
                                        html.Button(
                                            "Generate Script",
                                            id="menu-generate-script",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Benchmark Models",
                                            id="menu-benchmark-models",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Smoke Test Models",
                                            id="menu-smoke-test-models",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Review Code Slice",
                                            id="menu-review-code",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                    ],
                                ),
                                self._menu_group(
                                    "Model",
                                    [
                                        html.Button(
                                            f"✓ {cfg['label'].replace(' (Active)', '')}"
                                            if key == DEFAULT_MODEL_PROFILE
                                            else cfg["label"].replace(" (Active)", ""),
                                            id=f"menu-model-{key.replace('.', '_')}",
                                            n_clicks=0,
                                            type="button",
                                        )
                                        for key, cfg in MODEL_PROFILES.items()
                                    ],
                                    group_id="menu-group-model",
                                ),
                                self._menu_group(
                                    "Utilities",
                                    [
                                        html.Button(
                                            "View Saved History",
                                            id="menu-view-history",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Clear Saved History",
                                            id="menu-clear-history",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "View Ranked Research Memory",
                                            id="menu-view-memory",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                    ],
                                ),
                                self._menu_group(
                                    "Sleep",
                                    [
                                        html.Button(
                                            "Nap",
                                            id="menu-nap",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Wake",
                                            id="menu-wake",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Set Scheduled Sleep",
                                            id="menu-sleep-schedule",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                    ],
                                ),
                                self._menu_group(
                                    "Help",
                                    [
                                        html.Button(
                                            "Page Guide",
                                            id="menu-help",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "About",
                                            id="menu-about",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                    ],
                                ),
                            ],
                            className="top-menu",
                            **{"aria-label": "Main menu"},
                        ),
                        dcc.Store(id="workflow-mode", data="chat"),
                        dcc.Store(id="chat-width-store", data=1600),
                        dcc.Store(id="active-model-store", data=DEFAULT_MODEL_PROFILE),
                        html.Div(id="chat-width-cookie-status", style={"display": "none"}),
                        html.Div(
                            id="help-modal",
                            className="modal-overlay",
                            role="presentation",
                            style={"display": "none"},
                            children=html.Div(
                                [
                                    html.Button(
                                        "Close",
                                        id="menu-help-close",
                                        n_clicks=0,
                                        type="button",
                                        className="modal-close",
                                    ),
                                    html.Div(id="help-modal-content"),
                                    html.Div(
                                        [
                                            html.H2("Scheduled sleep"),
                                            html.P(
                                                "The server runs one memory-integration "
                                                "cycle each day at the selected local time."
                                            ),
                                            html.Label(
                                                "Scheduled start time",
                                                htmlFor="sleep-schedule-time",
                                            ),
                                            dcc.Input(
                                                id="sleep-schedule-time",
                                                type="time",
                                                value=self.sleep_schedule_time,
                                            ),
                                            html.Label(
                                                "Maximum sleep cycle (minutes)",
                                                htmlFor="sleep-max-cycle-minutes",
                                            ),
                                            dcc.Input(
                                                id="sleep-max-cycle-minutes",
                                                type="number",
                                                min=1,
                                                max=MAX_SLEEP_CYCLE_MINUTES,
                                                step=1,
                                                value=self.sleep_max_cycle_minutes,
                                            ),
                                            html.Button(
                                                "Save Schedule",
                                                id="menu-sleep-settings-save",
                                                n_clicks=0,
                                                type="button",
                                            ),
                                            html.Div(
                                                id="sleep-schedule-status",
                                                role="status",
                                            ),
                                        ],
                                        id="sleep-schedule-settings",
                                        className="dialog-section sleep-schedule-settings",
                                        style={"display": "none"},
                                    ),
                                    html.Div(
                                        [
                                            html.H2("Local Evidence-Verified Code Review"),
                                            html.P(
                                                "Run an offline, schema-enforced code review on a local "
                                                "repository file slice (up to 250 lines). No web search is performed."
                                            ),
                                            html.Label(
                                                "Target file path (e.g. AI/multiAgent.py:380-480) OR paste Python code directly",
                                                htmlFor="code-review-input",
                                            ),
                                            dcc.Textarea(
                                                id="code-review-input",
                                                spellCheck="false",
                                                placeholder="AI/multiAgent.py:380-480  —or paste a Python code snippet here...",
                                                rows=6,
                                                readOnly=False,
                                                className="prompt-input",
                                                style={"width": "100%", "fontFamily": "Consolas, monospace"},
                                            ),
                                            html.Label("Optional review focus", htmlFor="code-review-instructions"),
                                            dcc.Input(
                                                id="code-review-instructions",
                                                type="text",
                                                placeholder="Check error handling and attribute initialization",
                                                style={"width": "100%"},
                                            ),
                                            html.Button(
                                                "Run Local Code Review",
                                                id="code-review-submit",
                                                n_clicks=0,
                                                type="button",
                                            ),
                                            dcc.Loading(
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            id="code-review-status",
                                                            role="status",
                                                            style={"fontWeight": "600", "marginBottom": "0.5rem"},
                                                        ),
                                                        dcc.Markdown(
                                                            id="code-review-output",
                                                            children="*Review output will appear here after clicking Run Local Code Review.*",
                                                            className="workflow-result",
                                                            dangerously_allow_html=False,
                                                        ),
                                                    ],
                                                    id="code-review-results-box",
                                                    style={
                                                        "marginTop": "0.75rem",
                                                        "padding": "0.75rem",
                                                        "minHeight": "180px",
                                                        "maxHeight": "45vh",
                                                        "overflowY": "auto",
                                                        "border": "1px solid #cbd5e1",
                                                        "borderRadius": "6px",
                                                        "backgroundColor": "#f8fafc",
                                                    },
                                                ),
                                                custom_spinner=self._loading_indicator(
                                                    "Review in process... Analyzing code slice locally."
                                                ),
                                                delay_show=0,
                                                delay_hide=150,
                                            ),
                                        ],
                                        id="code-review-dialog-section",
                                        className="dialog-section code-review-settings",
                                        style={"display": "none"},
                                    ),
                                ],
                                className="modal-content",
                                role="dialog",
                                **{"aria-modal": "true"},
                            ),
                        ),
                        html.Div(
                            id="sleep-notice",
                            role="status",
                            **{"aria-live": "polite"},
                        ),
                        dcc.Interval(
                            id="sleep-state-check",
                            interval=3000,
                            n_intervals=0,
                            disabled=True,
                        ),
                    ],
                    className="page-header",
                ),
                html.Div(
                    [
                        self._loading_indicator(
                            "Please wait while the web app loads. Use Run settings "
                            "to disable cache, clear cache, or work offline."
                        ),
                        dcc.Interval(
                            id="startup-ready-check",
                            interval=500,
                            max_intervals=1,
                        ),
                    ],
                    id="startup-loading",
                    className="loading-notice",
                    role="status",
                    **{"aria-live": "polite"},
                ),
                html.Section(
                    [
                        html.Div(
                            id="conversation-view",
                            className="conversation-view",
                            children=html.P(
                                "Your conversation will appear here.",
                                className="empty-state",
                            ),
                        ),
                        html.Div(
                            [
                                html.Label("Run settings"),
                                dcc.Checklist(
                                    id="workflow-options",
                                    options=[
                                        {"label": "Disable cache", "value": "no-cache"},
                                        {"label": "Clear cache first", "value": "clear-cache"},
                                        {"label": "Offline (disable web search)", "value": "offline"},
                                    ],
                                    value=[],
                                    className="workflow-options",
                                ),
                                html.Div(
                                    [
                                        html.Label("Benchmark repetitions", htmlFor="benchmark-repetitions"),
                                        dcc.Input(
                                            id="benchmark-repetitions",
                                            type="number",
                                            min=1,
                                            step=1,
                                            value=1,
                                        ),
                                        html.Label("Maximum generated tokens", htmlFor="benchmark-max-tokens"),
                                        dcc.Input(
                                            id="benchmark-max-tokens",
                                            type="number",
                                            min=1,
                                            step=1,
                                            value=1024,
                                        ),
                                    ],
                                    className="benchmark-options",
                                ),
                            ],
                            className="workflow-settings",
                        ),
                        html.Div(
                            [
                                dcc.Textarea(
                                    id="prompt-input",
                                    placeholder="Write a message...",
                                    className="prompt-input",
                                    rows=4,
                                    readOnly=False,
                                ),
                                html.Div(
                                    [
                                        html.Button(
                                            "Use microphone",
                                            id="speech-button",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button(
                                            "Send",
                                            id="send-button",
                                            n_clicks=0,
                                            type="button",
                                        ),
                                        html.Button("Cancel", id="cancel-button", n_clicks=0, type="button", disabled=True),
                                    ],
                                    className="button-row",
                                ),
                                html.Div(id="speech-status", role="status"),
                                dcc.Download(id="response-download"),
                                html.Div(id="download-status", role="status"),
                                html.Div(id="cancel-alert", role="alert"),
                                dcc.Loading(
                                    html.Div(id="request-status", role="status"),
                                    custom_spinner=self._loading_indicator(
                                        "Searching public sources when needed and preparing your response..."
                                    ),
                                    delay_show=0,
                                    delay_hide=150,
                                    parent_className="request-loading",
                                ),
                            ],
                            className="composer",
                        ),
                    ],
                    className="chat-panel",
                ),
                html.Section(
                    [
                        html.H2("Response time by turn"),
                        dcc.Graph(
                            id="response-chart",
                            figure=self._response_figure([]),
                            config={"displayModeBar": False},
                        ),
                    ],
                    className="chart-panel",
                ),
            ],
            id="app-shell",
            className="app-shell",
        )

    @staticmethod
    def _menu_group(title, items, group_id=None):
        kw = {"className": "menu-group"}
        if group_id is not None:
            kw["id"] = group_id
        return html.Details([html.Summary(title), html.Div(items, className="menu-dropdown")], **kw)

    @staticmethod
    def _loading_indicator(message):
        return html.Div(
            [
                html.Span(className="loading-spinner", **{"aria-hidden": "true"}),
                html.Span(message),
            ],
            className="loading-indicator",
        )

    @staticmethod
    def _response_figure(conversation):
        responses = [
            item for item in conversation
            if item.get("role") == "assistant" and item.get("duration_s") is not None
        ]
        figure = go.Figure(
            data=[
                go.Bar(
                    x=[f"Turn {index}" for index in range(1, len(responses) + 1)],
                    y=[item["duration_s"] for item in responses],
                    marker={"color": "#4f46e5"},
                    hovertemplate="%{x}<br>%{y:.2f} seconds<extra></extra>",
                )
            ]
        )
        figure.update_layout(
            template="plotly_white",
            margin={"l": 40, "r": 20, "t": 15, "b": 40},
            xaxis_title="Conversation turn",
            yaxis_title="Seconds",
            yaxis={"rangemode": "tozero"},
        )
        return figure

    @staticmethod
    def _render_conversation(conversation):
        if not conversation:
            return html.P("Your conversation will appear here.", className="empty-state")

        return [
            html.Article(
                [
                    html.Div(
                        "You" if item["role"] == "user" else "Assistant",
                        className=f"message-label {item['role']}",
                    ),
                    html.Time(
                        item.get("created_at", ""),
                        className="message-time",
                    ),
                    dcc.Markdown(
                        item["content"],
                        className="message-content",
                        dangerously_allow_html=False,
                    ),
                ],
                className=f"message {item['role']}",
                key=f"{index}-{item['role']}",
            )
            for index, item in enumerate(conversation)
        ]

    def _configure_callbacks(self):
        @self.dash_app.callback(
            Output("startup-loading", "style"),
            Input("startup-ready-check", "n_intervals"),
        )
        def hide_startup_notice(_interval_count):
            return {"display": "none"}

        self.dash_app.clientside_callback(
            """
            function(clicks, currentValue) {
                const noUpdate = window.dash_clientside.no_update;
                if (!clicks) {
                    return [noUpdate, noUpdate];
                }
                const SpeechRecognition =
                    window.SpeechRecognition || window.webkitSpeechRecognition;
                if (!SpeechRecognition) {
                    return [noUpdate, "Speech recognition is not supported by this browser."];
                }

                return new Promise(function(resolve) {
                    const recognition = new SpeechRecognition();
                    let finished = false;
                    function finish(value, status) {
                        if (!finished) {
                            finished = true;
                            resolve([value, status]);
                        }
                    }
                    recognition.lang = navigator.language || "en-US";
                    recognition.interimResults = false;
                    recognition.maxAlternatives = 1;
                    recognition.onresult = function(event) {
                        const transcript = event.results[0][0].transcript;
                        const separator = currentValue && !/\\s$/.test(currentValue) ? " " : "";
                        finish((currentValue || "") + separator + transcript, "Speech captured.");
                    };
                    recognition.onerror = function(event) {
                        finish(noUpdate, "Speech input failed: " + event.error + ".");
                    };
                    recognition.onend = function() {
                        finish(noUpdate, "No speech was detected.");
                    };
                    try {
                        recognition.start();
                    } catch (error) {
                        finish(noUpdate, "Could not start speech recognition: " + error.message);
                    }
                });
            }
            """,
            Output("prompt-input", "value"),
            Output("speech-status", "children"),
            Input("speech-button", "n_clicks"),
            State("prompt-input", "value"),
            prevent_initial_call=True,
        )

        @self.dash_app.callback(
            Output("send-button", "disabled"),
            Output("speech-button", "disabled"),
            Output("cancel-button", "disabled"),
            Output("sleep-notice", "children"),
            Output("sleep-state-check", "disabled"),
            Input("sleep-state-check", "n_intervals"),
        )
        def update_sleep_status(_interval_count):
            return self._sleep_ui_state()


        @self.dash_app.callback(
            Output("cancel-alert", "children"),
            Output("cancel-button", "disabled", allow_duplicate=True),
            Input("cancel-button", "n_clicks"),
            Input("send-button", "n_clicks"),
            prevent_initial_call=True,
        )
        def handle_cancel_button(cancel_clicks, _send_clicks):
            if ctx.triggered_id == "send-button":
                return None, no_update
            if not isinstance(cancel_clicks, int) or cancel_clicks < 1:
                return no_update, no_update
            if self.workflow.cancel_active_request() or self._request_lock.locked():
                alert = html.Div(
                    "Cancel successful: active request stopped.",
                    style={"marginTop": "6px", "padding": "6px 10px", "borderRadius": "6px",
                           "backgroundColor": "#ecfdf5", "border": "1px solid #10b981", "color": "#065f46"},
                )
                return alert, True
            return no_update, True

        width_values = list(range(1200, 2401, 200))

        @self.dash_app.callback(
            Output("chat-width-store", "data"),
            Output("menu-group-view", "open"),
            *[Input(f"menu-chat-width-{w}", "n_clicks") for w in width_values],
            prevent_initial_call=True,
        )
        def handle_chat_width_menu(*_clicks):
            tid = ctx.triggered_id or ""
            if not tid.startswith("menu-chat-width-"):
                return no_update, no_update
            w = int(tid.removeprefix("menu-chat-width-"))
            return (w, False) if w in width_values else (no_update, no_update)

        @self.dash_app.callback(
            Output("app-shell", "style"),
            *[Output(f"menu-chat-width-{w}", "children") for w in width_values],
            Input("chat-width-store", "data"),
        )
        def set_chat_width(width):
            labels = [
                f"✓ {w} px" if w == width else f"{w} px"
                for w in width_values
            ]
            return self._chat_width_style(width), *labels

        self.dash_app.clientside_callback(
            r"""function(_i, cur) {
                const m = document.cookie.match(/(?:^|; )chat_window_width=(\d+)/);
                if (!m) return window.dash_clientside.no_update;
                const w = Number(m[1]);
                return w >= 1200 && w <= 2400 && w % 200 === 0 ? w : cur;
            }""",
            Output("chat-width-store", "data", allow_duplicate=True),
            Input("startup-ready-check", "n_intervals"),
            State("chat-width-store", "data"),
            prevent_initial_call=True,
        )

        self.dash_app.clientside_callback(
            """function(w) {
                if (w) document.cookie = "chat_window_width=" + w + "; max-age=31536000; path=/; samesite=lax";
                return window.dash_clientside.no_update;
            }""",
            Output("chat-width-cookie-status", "children"),
            Input("chat-width-store", "data"),
            prevent_initial_call=True,
        )

        model_keys = list(MODEL_PROFILES.keys())
        id_to_model_key = {f"menu-model-{k.replace('.', '_')}": k for k in model_keys}
        model_btn_ids = list(id_to_model_key.keys())

        @self.dash_app.callback(
            Output("active-model-store", "data"),
            Output("request-status", "children", allow_duplicate=True),
            Output("menu-group-model", "open"),
            *[Output(btn_id, "children") for btn_id in model_btn_ids],
            *[Input(btn_id, "n_clicks") for btn_id in model_btn_ids],
            State("active-model-store", "data"),
            prevent_initial_call=True,
        )
        def select_model_profile(*args):
            cur = args[-1]
            tid = ctx.triggered_id or ""
            if tid not in id_to_model_key:
                return (no_update,) * (3 + len(model_keys))
            key = id_to_model_key[tid]
            if key not in MODEL_PROFILES:
                return no_update, f"Unknown model profile: {key}", False, *([no_update] * len(model_keys))
            try:
                self.workflow.set_model_profile(key)
                clean_labels = {k: MODEL_PROFILES[k]["label"].replace(" (Active)", "") for k in model_keys}
                labels = [
                    f"✓ {clean_labels[k]}" if k == key else clean_labels[k]
                    for k in model_keys
                ]
                return key, f"Active model set to {clean_labels[key]}.", False, *labels
            except Exception as exc:
                self.logger.warning("Failed to switch model profile", extra={"profile": key, "error": str(exc)})
                return cur, "Unable to switch model profile while a request is running.", False, *([no_update] * len(model_keys))

        @self.dash_app.callback(
            Output("help-modal", "style"),
            Output("help-modal-content", "children"),
            Output("sleep-schedule-settings", "style"),
            Output("sleep-schedule-status", "children"),
            Output("code-review-dialog-section", "style"),
            Input("menu-help", "n_clicks"),
            Input("menu-about", "n_clicks"),
            Input("menu-help-close", "n_clicks"),
            Input("menu-view-memory", "n_clicks"),
            Input("menu-sleep-schedule", "n_clicks"),
            Input("menu-review-code", "n_clicks"),
            Input("menu-sleep-settings-save", "n_clicks"),
            Input("request-status", "children"),
            State("workflow-mode", "data"),
            State("sleep-schedule-time", "value"),
            State("sleep-max-cycle-minutes", "value"),
            prevent_initial_call=True,
        )
        def show_help_dialog(
                _help_clicks,
                _about_clicks,
                _close_clicks,
                _memory_clicks,
                _sleep_schedule_clicks,
                _review_code_menu_clicks,
                _sleep_schedule_save_clicks,
                request_status,
                workflow_mode,
                schedule_time,
                max_cycle_minutes,
        ):
            if ctx.triggered_id == "menu-help-close":
                return {"display": "none"}, no_update, {"display": "none"}, no_update, {"display": "none"}
            if ctx.triggered_id == "menu-review-code":
                return {"display": "flex"}, None, {"display": "none"}, no_update, {"display": "grid"}
            if ctx.triggered_id == "menu-sleep-schedule":
                return {"display": "flex"}, None, {"display": "grid"}, "", {"display": "none"}
            if ctx.triggered_id == "menu-sleep-settings-save":
                try:
                    schedule_time = self._validated_sleep_time(schedule_time)
                    max_cycle_minutes = self._validated_sleep_cycle_minutes(
                        max_cycle_minutes
                    )
                except ValueError as error:
                    return (
                        {"display": "flex"},
                        no_update,
                        {"display": "grid"},
                        str(error),
                        {"display": "none"},
                    )
                self.history.set_config("sleep_schedule_time", schedule_time)
                self.history.set_config(
                    "sleep_max_cycle_minutes",
                    str(max_cycle_minutes),
                )
                self.sleep_schedule_time = schedule_time
                self.sleep_max_cycle_minutes = max_cycle_minutes
                self._scheduler_wake_event.set()
                return (
                    {"display": "flex"},
                    no_update,
                    {"display": "grid"},
                    f"Saved: daily at {schedule_time}; maximum cycle "
                    f"{max_cycle_minutes} minutes.",
                    {"display": "none"},
                )
            if ctx.triggered_id == "menu-about":
                return (
                    {"display": "flex"},
                    self._render_about_dialog(),
                    {"display": "none"},
                    no_update,
                    {"display": "none"},
                )
            if ctx.triggered_id == "menu-view-memory":
                self.history.integrate_conversation_memories()
                self.history.rank_research_memory()
                memories = self.history.get_research_memory()
                return (
                    {"display": "flex"},
                    self._render_research_memory(memories),
                    {"display": "none"},
                    no_update,
                    {"display": "none"},
                )
            if (
                    ctx.triggered_id == "request-status"
                    and isinstance(request_status, str)
                    and (
                    request_status.startswith("Response received")
                    or request_status.startswith(
                "The assistant could not complete this request."
            )
            )
            ):
                messages = self.history.get_messages(self._get_conversation_id())
                latest_user_message = next(
                    (
                        item["content"]
                        for item in reversed(messages)
                        if item.get("role") == "user"
                    ),
                    "",
                )
                result_mode = workflow_mode
                if result_mode not in {"generate", "benchmark", "smoke-test"}:
                    result_mode = {
                        "Run script generation.": "generate",
                        "Run model benchmark.": "benchmark",
                        "Run model smoke tests.": "smoke-test",
                    }.get(latest_user_message)
                if result_mode in {"generate", "benchmark", "smoke-test", "review-code"}:
                    latest_answer = next(
                        (
                            item["content"]
                            for item in reversed(messages)
                            if item.get("role") == "assistant"
                               and isinstance(item.get("content"), str)
                        ),
                        "",
                    )
                    title = {
                        "generate": "Generated script",
                        "benchmark": "Benchmark results",
                        "smoke-test": "Model smoke test results",
                        "review-code": "Verified code review",
                    }[result_mode]
                    return (
                        {"display": "flex"},
                        self._render_workflow_result(
                            title,
                            latest_answer or "The workflow returned no output.",
                        ),
                        {"display": "none"},
                        no_update,
                        {"display": "none"},
                    )
            if ctx.triggered_id == "menu-help":
                return (
                    {"display": "flex"},
                    self._render_help_dialog(),
                    {"display": "none"},
                    no_update,
                    {"display": "none"},
                )
            return (no_update,) * 5

        @self.dash_app.callback(
            Output("code-review-output", "children"),
            Output("code-review-status", "children"),
            Input("code-review-submit", "n_clicks"),
            State("code-review-input", "value"),
            State("code-review-instructions", "value"),
            prevent_initial_call=True,
            running=[
                (Output("code-review-submit", "disabled"), True, False),
                (Output("code-review-input", "disabled"), True, False),
            ],
        )
        def run_local_code_review(n_clicks, target_spec, instructions):
            if not isinstance(n_clicks, int) or n_clicks < 1:
                return no_update, no_update
            try:
                clean_spec, _ = validate_chat_payload(target_spec or "", [])
                clean_notes, _ = validate_chat_payload(instructions or "", [])
                if not clean_spec:
                    return no_update, "Enter a target file path (e.g. AI/multiAgent.py:380-480)."
                combined = f"{clean_spec} {clean_notes}".strip()
                file_path, start_line, end_line, parsed_notes = self._parse_review_spec(combined)
            except ValueError as exc:
                return no_update, f"Validation error: {exc}"

            if self._is_sleeping():
                return no_update, "The agent is sleeping. Choose Wake before running a code review."
            if not self._request_lock.acquire(timeout=REQUEST_LOCK_WAIT_SECONDS):
                return no_update, "Another request is currently in process. Please wait for it to finish."

            started_at = perf_counter()
            try:
                review = self.workflow.review_code(
                    file_path=file_path,
                    start_line=start_line,
                    end_line=end_line,
                    custom_instructions=parsed_notes,
                )
                duration = round(perf_counter() - started_at, 2)
                return review["markdown"], f"Verified local review completed in {duration:.2f}s (no web search)."
            except Exception as exc:
                self.logger.exception("Local code review failed")
                return no_update, f"Code review failed: {exc}"
            finally:
                self._request_lock.release()

        @self.dash_app.callback(
            Output("sleep-state-check", "disabled", allow_duplicate=True),
            Input("send-button", "n_clicks"),
            Input("menu-nap", "n_clicks"),
            Input("menu-wake", "n_clicks"),
            prevent_initial_call=True,
        )
        def resume_sleep_status_polling(send_clicks, nap_clicks, wake_clicks):
            if (
                    (send_clicks or 0) > 0
                    or (nap_clicks or 0) > 0
                    or (wake_clicks or 0) > 0
            ):
                return False
            return no_update

        @self.dash_app.callback(
            Output("response-download", "data"),
            Output("download-status", "children"),
            Input("menu-export-button", "n_clicks"),
            prevent_initial_call=True,
        )
        def download_latest_response(clicks):
            if not isinstance(clicks, int) or clicks < 1:
                return no_update, no_update
            latest_response = next(
                (
                    item["content"]
                    for item in reversed(
                    self.history.get_messages(self._get_conversation_id())
                )
                    if item.get("role") == "assistant"
                       and isinstance(item.get("content"), str)
                       and item["content"].strip()
                ),
                None,
            )
            if latest_response is None:
                return no_update, "There is no assistant response to download yet."

            filename = (
                    "assistant-response-"
                    + datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
                    + ".docx"
            )
            return (
                dcc.send_bytes(
                    self._build_word_document(latest_response),
                    filename,
                    type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
                "Latest response downloaded as a Word document.",
            )

        @self.dash_app.callback(
            Output("conversation-view", "children"),
            Output("workflow-mode", "data"),
            Output("prompt-input", "value", allow_duplicate=True),
            Output("prompt-input", "placeholder"),
            Output("response-chart", "figure"),
            Output("request-status", "children"),
            Input("send-button", "n_clicks"),
            Input("startup-ready-check", "n_intervals"),
            Input("menu-generate-script", "n_clicks"),
            Input("menu-benchmark-models", "n_clicks"),
            Input("menu-smoke-test-models", "n_clicks"),
            Input("menu-view-history", "n_clicks"),
            Input("menu-clear-history", "n_clicks"),
            Input("menu-view-memory", "n_clicks"),
            Input("menu-nap", "n_clicks"),
            Input("menu-wake", "n_clicks"),
            State("prompt-input", "value"),
            State("workflow-options", "value"),
            State("benchmark-repetitions", "value"),
            State("benchmark-max-tokens", "value"),
            State("workflow-mode", "data"),
            prevent_initial_call=True,
            running=[
                (Output("prompt-input", "readOnly"), True, False),
                (Output("cancel-button", "disabled"), False, True),
            ],
        )
        def send_message(
                _clicks,
                _startup_intervals,
                _generate_clicks,
                _benchmark_clicks,
                _smoke_test_clicks,
                _view_history_clicks,
                _clear_history_clicks,
                _view_memory_clicks,
                _nap_clicks,
                _wake_clicks,
                prompt,
                options,
                benchmark_repetitions,
                benchmark_max_tokens,
                mode,
        ):
            session_id = self._get_conversation_id()
            triggered_properties = ctx.triggered_prop_ids
            triggered_id = ctx.triggered_id
            menu_workflow_mode = None
            if (
                    "send-button.n_clicks" in triggered_properties
                    and mode in ALLOWED_MODES
            ):
                triggered_id = "send-button"
            elif triggered_id in MENU_WORKFLOW_MODES:
                mode = MENU_WORKFLOW_MODES[triggered_id]
                if mode in {"generate", "benchmark", "smoke-test"}:
                    menu_workflow_mode = mode
                    triggered_id = "send-button"
                    prompt = ""
                else:
                    triggered_id = "workflow-mode"
            if triggered_id == "workflow-mode" and mode == "nap":
                started = self._start_sleep("manual nap")
                return (no_update, "chat", no_update, no_update, no_update, no_update
                    if started
                    else "The agent is already sleeping.")
            if triggered_id == "workflow-mode" and mode == "wake":
                woke = self._wake_sleep()
                return (no_update, "chat", no_update, no_update, no_update, no_update
                    if woke
                    else "There is no nap in progress.")
            if triggered_id == "send-button" and self._is_sleeping():
                return self._safe_callback_result(
                    self.history.get_messages(session_id),
                    "The agent is sleeping. Choose Wake before sending another message.",
                )
            if triggered_id == "workflow-mode" and mode == "clear-history":
                self.history.clear(session_id)
                return (self._render_conversation([]), "chat", no_update, "Write a message...", self._response_figure([]), "Saved conversation history cleared.")
            if triggered_id == "workflow-mode" and mode == "view-history":
                saved_history = self.history.get_messages(session_id)
                return (self._render_conversation(trim_conversation(saved_history)), "chat", no_update, "Write a message...", self._response_figure(trim_conversation(saved_history)), f"Loaded {len(saved_history)} saved messages.")
            if triggered_id == "workflow-mode" and mode == "view-memory":
                memories = self.history.get_research_memory()
                return (no_update, "chat", no_update, no_update, no_update, f"Loaded {len(memories)} ranked research memories.")
            if triggered_id == "workflow-mode":
                if mode in ALLOWED_MODES:
                    if mode == "review-code":
                        return (
                            no_update,
                            mode,
                            "",
                            "Enter file path and optional lines (e.g. AI/multiAgent.py:380-480) and click Send...",
                            no_update,
                            "Review Code Slice active: enter a repository file path and line range below, then click Send.",
                        )
                    mode_label = {
                        "chat": "Chat",
                        "generate": "Script generation",
                        "benchmark": "Model benchmarking",
                        "smoke-test": "Model smoke testing",
                    }.get(mode, mode)
                    return (
                        no_update,
                        mode,
                        no_update,
                        "Write a message...",
                        no_update,
                        f"{mode_label} selected. Enter instructions and click Send.",
                    )
                return (no_update,) * 6
            if triggered_id == "startup-ready-check":
                saved_history = self.history.get_messages(session_id)
                status = (
                    f"Restored {len(saved_history)} saved messages."
                    if saved_history
                    else "Conversation history is saved automatically."
                )
                return (
                    self._render_conversation(trim_conversation(saved_history)),
                    no_update,
                    no_update,
                    "Write a message...",
                    self._response_figure(trim_conversation(saved_history)),
                    status,
                )
            if triggered_id != "send-button":
                return (no_update,) * 6

            try:
                prompt, _ = validate_chat_payload(prompt, [])
                (
                    mode,
                    options,
                    benchmark_repetitions,
                    benchmark_max_tokens,
                ) = self._validate_workflow_inputs(
                    max(_clicks or 0, 1)
                    if menu_workflow_mode
                    else _clicks,
                    mode,
                    options,
                    benchmark_repetitions,
                    benchmark_max_tokens,
                )
                if mode == "chat" and not prompt:
                    return self._safe_callback_result(
                        [], "Enter or dictate a message before sending."
                    )

            except ValueError:
                self.logger.warning("Rejected invalid web request")
                return self._safe_callback_result(
                    [], "Check the request settings and try again."
                )
            except Exception:
                self.logger.exception("Failed while validating web request")
                return self._safe_callback_result(
                    [], "The assistant could not complete this request."
                )

            started_at = perf_counter()
            saved_history = self.history.get_messages(session_id)
            request_id = uuid.uuid4().hex
            self.logger.info(
                "Workflow request started",
                extra={"request_id": request_id, "mode": mode},
            )
            feedback_outcome = self._research_feedback_outcome(prompt)
            memory_topic = self._previous_research_topic(saved_history)
            memory_update_warning = False
            if feedback_outcome and memory_topic:
                prior_answer = next(
                    (
                        item["content"]
                        for item in reversed(saved_history)
                        if item.get("role") == "assistant"
                    ),
                    "",
                )
                lesson = (
                    f"User marked the previous answer {feedback_outcome}. "
                    f"User feedback: {prompt[:700]}"
                )
                if prior_answer:
                    lesson += (
                            "\nRejected/validated answer excerpt: "
                            + prior_answer[:500]
                    )
                try:
                    self.history.record_research_memory(
                        session_id,
                        memory_topic,
                        lesson,
                        feedback_outcome,
                        datetime.now().astimezone().isoformat(timespec="seconds"),
                    )
                except Exception:
                    self.logger.exception(
                        "Failed to update ranked research memory",
                        extra={"request_id": request_id},
                    )
                    memory_update_warning = True
            research_memories = (
                self.history.recall_research_memory(
                    session_id,
                    memory_topic if feedback_outcome and memory_topic else prompt,
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                )
                if mode == "chat"
                else []
            )
            factual_results = (
                self.history.recall_source_findings(prompt)
                if mode == "chat"
                   and MultiAgentWorkflow._should_search_prompt(prompt)
                else []
            )
            if mode == "chat":
                model_context = trim_conversation(
                    saved_history,
                    max_chars=MAX_CONVERSATION_CHARS - len(prompt),
                )[-12:]
                context_chars = sum(
                    len(item["content"]) for item in model_context
                )
                context_message_count = len(model_context)
                request_context_messages = context_message_count + int(bool(prompt))
                request_context_chars = context_chars + len(prompt)
            else:
                model_context = []
                context_chars = 0
                context_message_count = 0
                request_context_messages = 0
                request_context_chars = 0
            user_message = prompt or {
                "generate": "Run script generation.",
                "benchmark": "Run model benchmark.",
                "smoke-test": "Run model smoke tests.",
            }.get(mode, "Run workflow.")
            workflow_succeeded = False
            if not self._request_lock.acquire(timeout=REQUEST_LOCK_WAIT_SECONDS):
                self.logger.warning(
                    "Workflow request rejected because another request is still running",
                    extra={"request_id": request_id, "mode": mode},
                )
                return self._safe_callback_result(
                    saved_history,
                    "Another request is still running. Please wait for it to finish.",
                )
            try:
                if self._is_sleeping():
                    return self._safe_callback_result(
                        saved_history,
                        "The agent is ready to sleep. Choose Wake before sending another message.",
                    )
                if mode == "chat":
                    answer = self.workflow.respond(
                        prompt,
                        model_context,
                        offline="offline" in options,
                        research_memories=research_memories,
                        factual_results=factual_results,
                        source_finding_callback=self._record_source_findings,
                        use_cache="no-cache" not in (options or []),
                        clear_cache="clear-cache" in (options or []),
                    )
                elif mode == "smoke-test":
                    answer = self._run_model_smoke_tests()
                else:
                    active_profile = getattr(
                        getattr(self.workflow, "agent", None),
                        "model_profile",
                        DEFAULT_MODEL_PROFILE,
                    )
                    workflow_result = WorkflowRunner(
                        benchmark=mode == "benchmark",
                        benchmark_repetitions=benchmark_repetitions,
                        benchmark_max_tokens=benchmark_max_tokens,
                        no_cache="no-cache" in options,
                        clear_cache="clear-cache" in options,
                        model_profile=active_profile,
                        offline="offline" in options,
                        target_dir=self.workflow.agent.TARGET_DIR,
                        debug=self.workflow.agent.debug,
                    ).run()
                    answer = workflow_result["message"]
                _, validated_response = validate_chat_payload(
                    "", [{"role": "assistant", "content": answer}]
                )
                answer = validated_response[0]["content"]
                workflow_succeeded = True
            except RequestCancelledError:
                duration = round(perf_counter() - started_at, 3)
                m_name = str(getattr(self.workflow.agent, 'architect_model', DEFAULT_MODEL_PROFILE)).removeprefix('ollama/')
                return self._safe_callback_result(saved_history, f'Request cancelled after {duration:.2f}s (Model: {m_name}).')
            except Exception as exc:
                duration = round(perf_counter() - started_at, 3)
                self.logger.exception(
                    "Workflow request failed after %.2fs (%s: %s)",
                    duration,
                    type(exc).__name__,
                    exc,
                    extra={"request_id": request_id, "mode": mode},
                )
                detail = f" [{type(exc).__name__}: {exc}]" if self.debug else ""
                answer = f"The assistant could not complete this request.{detail}"
                status = f"Failed in {duration:.2f}s{detail}"
            else:
                duration = round(perf_counter() - started_at, 3)
                self.logger.info(
                    "Workflow request completed in %.3f seconds "
                    "(history: %d messages, %d characters; current prompt: %d characters)",
                    duration,
                    context_message_count,
                    context_chars,
                    len(prompt),
                    extra={
                        "request_id": request_id,
                        "mode": mode,
                        "history_context_messages": context_message_count,
                        "history_context_chars": context_chars,
                        "conversation_and_prompt_chars": request_context_chars,
                    },
                )
                m_name = str(getattr(self.workflow.agent, "architect_model", DEFAULT_MODEL_PROFILE)).removeprefix("ollama/")
                status = f"Response received in {duration:.2f} seconds (Model: {m_name})."
            finally:
                self._request_lock.release()

            created_at = datetime.now().astimezone().isoformat(timespec="seconds")
            try:
                if (
                        workflow_succeeded
                        and mode == "chat"
                        and self._is_research_review_request(prompt)
                ):
                    self.history.record_research_memory(
                        session_id,
                        memory_topic or prompt,
                        "A review was requested. Assistant review: " + answer[:1200],
                        "review",
                        created_at,
                    )
            except Exception:
                self.logger.exception(
                    "Failed to update ranked research memory",
                    extra={"request_id": request_id},
                )
                memory_update_warning = True
            if memory_update_warning:
                status += " Warning: ranked research memory could not be updated."

            conversation = list(saved_history)
            conversation.extend(
                [
                    {
                        "role": "user",
                        "content": user_message,
                        "created_at": created_at,
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                        "duration_s": duration,
                        "created_at": created_at,
                    },
                ]
            )
            try:
                self.history.append_turn(
                    session_id,
                    user_message,
                    answer,
                    duration,
                    request_context_messages,
                    request_context_chars,
                    created_at,
                    history_context_messages=context_message_count,
                    history_context_chars=context_chars,
                    prompt_chars=len(prompt),
                )
                conversation = self.history.get_messages(session_id)
            except Exception:
                self.logger.exception(
                    "Failed to save conversation history",
                    extra={"request_id": request_id},
                )
                status += " Warning: this turn could not be saved to history."
            if context_chars >= HISTORY_LATENCY_WARNING_CHARS:
                status += (
                    f" History context is large ({context_chars:,} characters) and may "
                    "increase latency; clear saved history to reduce it."
                )
            if (
                    duration >= SLOW_RESPONSE_WARNING_SECONDS
                    and context_chars >= HISTORY_LATENCY_WARNING_CHARS
            ):
                status += (
                    f" The {duration:.1f}-second response was slow; the large history "
                    "may have contributed."
                )
            active_conversation = trim_conversation(conversation)
            return (self._render_conversation(active_conversation), no_update, "", "Write a message...", self._response_figure(active_conversation), status)

    @staticmethod
    def _validate_workflow_inputs(
            clicks, mode, options, benchmark_repetitions, benchmark_max_tokens
    ):
        if isinstance(clicks, bool) or not isinstance(clicks, int) or clicks < 1:
            raise ValueError("Invalid request.")
        if not isinstance(mode, str) or mode not in ALLOWED_MODES:
            raise ValueError("Invalid request.")
        if (
                not isinstance(options, list)
                or any(not isinstance(option, str) for option in options)
                or not set(options).issubset(ALLOWED_OPTIONS)
        ):
            raise ValueError("Invalid request.")
        benchmark_repetitions = AIServer._validate_integer(
            benchmark_repetitions, 1, MAX_BENCHMARK_REPETITIONS
        )
        benchmark_max_tokens = AIServer._validate_integer(
            benchmark_max_tokens, 1, MAX_BENCHMARK_TOKENS
        )
        return mode, set(options), benchmark_repetitions, benchmark_max_tokens

    @staticmethod
    def _validate_integer(value, minimum, maximum):
        if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
        ):
            raise ValueError("Invalid request.")
        if isinstance(value, float) and (
                not math.isfinite(value) or not value.is_integer()
        ):
            raise ValueError("Invalid request.")
        if not minimum <= value <= maximum:
            raise ValueError("Invalid request.")
        return int(value)

    def _safe_callback_result(self, conversation, status):
        return (
            self._render_conversation(conversation),
            no_update,
            no_update,
            no_update,
            self._response_figure(conversation),
            status,
        )

    @staticmethod
    def _resolve_smoke_test_models():
        """Extract unique Ollama model names configured in MODEL_PROFILES."""
        models = []
        for cfg in MODEL_PROFILES.values():
            if isinstance(cfg, dict):
                for key in ("model", "coder_model", "architect_model", "research_model"):
                    candidate = cfg.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        clean_name = candidate.removeprefix("ollama/")
                        if clean_name not in models:
                            models.append(clean_name)
        return models or list(ModelSmokeTester.DEFAULT_MODELS)

    def _run_model_smoke_tests(self):
        """Execute warmup-separated smoke tests across configured models and format Markdown."""
        target_models = self._resolve_smoke_test_models()
        tester = ModelSmokeTester()
        summaries = tester.run_suite(models=target_models)

        lines = [
            "### Local Ollama Model Smoke Test Summary",
            "",
            "| Model | Digest | Status | Score | Scored Time (s) |",
            "| :--- | :--- | :--- | :--- | ---: |",
        ]
        for summary in summaries:
            status_label = "PASS" if summary["all_passed"] else "FAIL"
            lines.append(
                f"| `{summary['model']}` | `{summary['digest']}` | "
                f"**{status_label}** | {summary['passed']}/{summary['total']} | "
                f"{summary['scored_seconds']:.3f} |"
            )

        lines.extend(["", "### Fixture Breakdown", ""])
        for summary in summaries:
            lines.append(f"#### `{summary['model']}`")
            for item in summary["results"]:
                badge = (
                    "WARMUP"
                    if not item["scored"]
                    else ("OK" if item["passed"] else "FAIL")
                )
                detail = item["error"] if item["error"] else item["output_preview"]
                lines.append(
                    f"- **{item['fixture']}** (`{badge}`, {item['seconds']:.3f}s): `{detail}`"
                )
            lines.append("")

        return "\n".join(lines).strip()

    def _parse_review_spec(self, prompt):
        """Parse 'path[:start-end] [optional instructions]' safely inside repo root."""
        tokens = prompt.strip().split(maxsplit=1)
        target_spec = tokens[0]
        custom_instructions = tokens[1].strip() if len(tokens) > 1 else None

        match = re.fullmatch(r"([^:]+?)(?::(\d+)(?:-(\d+))?)?", target_spec)
        if not match:
            raise ValueError("Use format: path/to/file.py or path/to/file.py:start-end")

        raw_path, start_str, end_str = match.groups()
        repo_root = os.path.abspath(os.path.dirname(self.workflow.agent.TARGET_DIR))
        candidate_path = os.path.abspath(os.path.join(repo_root, raw_path))
        if os.path.commonpath([repo_root, candidate_path]) != repo_root:
            raise ValueError("Target file must reside inside the repository directory.")
        if not os.path.isfile(candidate_path):
            raise ValueError(f"Target file not found: {raw_path}")

        start_line = int(start_str) if start_str else 1
        end_line = int(end_str) if end_str else start_line + 99
        if start_line < 1 or end_line < start_line:
            raise ValueError("Invalid line range.")
        if (end_line - start_line) > 250:
            raise ValueError("Limit review slices to 250 lines or fewer per run.")

        return candidate_path, start_line, end_line, custom_instructions

    def _run_code_review(self, prompt):
        """Run evidence-verified code review on a file slice or pasted Python snippet."""
        stripped = prompt.strip()
        is_multiline_or_code = "\n" in stripped or any(
            stripped.startswith(kw) for kw in ("def ", "class ", "import ", "from ", "if ", "for ", "while ", "try:", "@")
        )
        if is_multiline_or_code:
            if __package__:
                from .extract_actions import EvidenceActionExtractor
            else:
                from extract_actions import EvidenceActionExtractor
            active_model = str(self.workflow.agent.architect_model).removeprefix("ollama/")
            extractor = EvidenceActionExtractor(model=active_model)
            res = extractor.extract_from_text(stripped, context_label="pasted_snippet.py")
            res["file"] = "pasted_snippet.py"
            res["line_range"] = [1, len(stripped.splitlines())]
            return self.workflow.agent.format_verified_review(res)

        try:
            file_path, start_line, end_line, instructions = self._parse_review_spec(stripped)
        except ValueError as exc:
            return f"Invalid code review specification: {exc}"

        review = self.workflow.review_code(
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            custom_instructions=instructions,
        )
        return review["markdown"]

    @staticmethod
    def _research_feedback_outcome(prompt):
        text = prompt.lower()
        if re.search(
                r"\b(?:that|this|your|the)\s+"
                r"(?:answers?|responses?|results?|conclusions?)"
                r"\s+(?:is|are|was|were|looks|seems)?\s*"
                r"(?:wrong|incorrect|false|inaccurate)\b"
                r"|\b(?:wrong|incorrect|false|inaccurate)\s+"
                r"(?:answers?|responses?|results?|conclusions?)\b"
                r"|\b(?:that|this)\s+(?:is|was)\s+"
                r"(?:wrong|incorrect|false|inaccurate)\b"
                r"|\b(?:answers?|responses?|results?|conclusions?)\b.{0,30}"
                r"\b(?:is|are|was|were)\s+not\s+(?:correct|accurate|true)\b"
                r"|\b(?:you are|you're)\s+(?:wrong|incorrect)\b"
                r"|\b(?:correction|that's incorrect|not quite right)\b"
                r"|^\s*(?:no[, ]+)?(?:wrong|incorrect|false|inaccurate)[.! ]*$",
                text,
        ):
            return "incorrect"
        if re.search(
                r"\b(?:that|this|your|the)\s+"
                r"(?:answers?|responses?|results?|conclusions?)"
                r"\s+(?:is|are|was|were|looks|seems)?\s*"
                r"(?:correct|accurate|right|verified)\b"
                r"|\b(?:that|this)\s+(?:is|was)\s+"
                r"(?:correct|right|accurate)\b"
                r"|\b(?:good|great|accurate|correct)\s+"
                r"(?:answer|response|result)\b"
                r"|\b(?:you're|you are)\s+right\b"
                r"|\bthat'?s\s+(?:exactly\s+)?(?:correct|right|accurate)\b"
                r"|^\s*(?:yes[, ]+)?(?:correct|right|accurate|verified)[.! ]*$",
                text,
        ):
            return "correct"
        return None

    def _record_source_findings(self, evidence):
        try:
            inserted = self.history.record_source_findings(
                evidence,
                datetime.now().astimezone().isoformat(timespec="seconds"),
            )
        except Exception:
            self.logger.exception("Failed to store sourced research findings")
            return
        if inserted:
            self.logger.info("Saved %d new sourced research findings", inserted)

    @staticmethod
    def _is_research_review_request(prompt):
        return bool(
            re.search(
                r"\b(?:review|check|fact[\s-]?check|validate|verify)\b"
                r".{0,80}\b(?:results?|answer|response|claims?|query|sources?)\b"
                r"|\b(?:results?|answer|response|claims?)\b"
                r".{0,80}\b(?:review|check|fact[\s-]?check|validate|verify)\b",
                prompt,
                flags=re.IGNORECASE,
            )
        )

    @classmethod
    def _previous_research_topic(cls, history):
        for item in reversed(history):
            if item.get("role") != "user":
                continue
            content = item.get("content", "")
            if (
                    not cls._research_feedback_outcome(content)
                    and not cls._is_research_review_request(content)
                    and isinstance(content, str)
                    and len(content.strip()) >= 12
            ):
                return content
        return ""

    def _is_sleeping(self):
        with self._sleep_state_lock:
            return self._sleep_pending or self._sleeping

    @staticmethod
    def _chat_width_style(width):
        if isinstance(width, bool) or not isinstance(width, int):
            raise ValueError("Invalid chat width.")
        if not 1200 <= width <= 2400 or width % 200:
            raise ValueError("Invalid chat width.")
        return {"maxWidth": f"{width}px"}

    def _sleep_ui_state(self):
        with self._sleep_state_lock:
            sleep_pending = self._sleep_pending
            sleeping = self._sleeping
            sleep_status = self._sleep_status
        workflow_busy = self._request_lock.locked()
        active = sleep_pending or sleeping or workflow_busy
        disabled = sleep_pending or sleeping or workflow_busy
        if sleep_pending or sleeping:
            notice = html.P(sleep_status, className="sleep-notice")
        elif workflow_busy:
            notice = html.P(
                "Request in process... Please wait while the agent completes the task.",
                className="sleep-notice",
            )
        else:
            notice = None
        return disabled, disabled, not workflow_busy, notice, not active

    def _start_sleep(self, reason):
        with self._sleep_state_lock:
            if self._sleep_pending or self._sleeping:
                return False
            self._sleep_pending = True
            self._sleep_status = (
                "The agent is ready to sleep and waiting for the current workflow "
                "to finish."
                if self._request_lock.locked()
                else "The agent is starting a nap."
            )
            self._sleep_wake_event.clear()
            self._sleep_thread = threading.Thread(
                target=self._run_sleep_cycle,
                args=(reason,),
                name="research-memory-sleep",
                daemon=True,
            )
            self._sleep_thread.start()
        self.logger.info("Research-memory sleep requested (%s)", reason)
        return True

    def _wake_sleep(self):
        with self._sleep_state_lock:
            if not self._sleep_pending and not self._sleeping:
                return False
            self._sleep_status = (
                "Canceling the pending sleep."
                if self._sleep_pending
                else "The agent is waking and will finish its current source check."
            )
            self._sleep_wake_event.set()
        self.logger.info("Research-memory sleep wake requested")
        return True

    def _run_sleep_cycle(self, reason):
        checked = 0
        updated = 0
        failed = 0
        integrated_memories = 0
        acquired = False
        try:
            while not self._sleep_wake_event.is_set():
                if self._request_lock.acquire(timeout=0.5):
                    acquired = True
                    break
            if not acquired or self._sleep_wake_event.is_set():
                return

            with self._sleep_state_lock:
                self._sleep_pending = False
                self._sleeping = True
                self._sleep_status = "The agent is starting a nap."
            max_cycle_seconds = (
                    getattr(
                        self,
                        "sleep_max_cycle_minutes",
                        DEFAULT_SLEEP_MAX_CYCLE_MINUTES,
                    )
                    * 60
            )
            cycle_deadline = perf_counter() + max_cycle_seconds
            self.logger.info("Research-memory sleep started (%s)", reason)
            if self._sleep_wake_event.wait(0.5):
                return
            with self._sleep_state_lock:
                self._sleep_status = (
                    "The agent is sleeping and reviewing older sourced memories. "
                    "Send and microphone are disabled; choose Wake to stop."
                )
            findings = self.history.get_source_findings_for_sleep(
                older_than_days=SLEEP_SOURCE_AGE_DAYS,
                limit=SLEEP_MAX_FINDINGS_PER_CYCLE,
            )
            total = len(findings)
            for index, finding in enumerate(findings, start=1):
                if (
                        self._sleep_wake_event.is_set()
                        or perf_counter() >= cycle_deadline
                ):
                    break
                try:
                    fetched_source, fetch_error = self.workflow.agent._fetch_public_page(
                        finding["source_url"]
                    )
                    if fetched_source is None:
                        failed += 1
                        self.logger.warning(
                            "Sleep could not refresh a source finding (%s)",
                            fetch_error,
                        )
                    else:
                        changed = self.history.refresh_source_finding(
                            finding,
                            fetched_source,
                            datetime.now().astimezone().isoformat(timespec="seconds"),
                        )
                        checked += 1
                        updated += int(changed)
                    with self._sleep_state_lock:
                        self._sleep_status = (
                            "The agent is sleeping and integrating sourced memories "
                            f"({index}/{total} checked, {updated} updated, {failed} unavailable). "
                            "Send and microphone are disabled; choose Wake to stop."
                        )
                except Exception:
                    failed += 1
                    self.logger.exception(
                        "Sleep failed while refreshing a source finding"
                    )
                if self._sleep_wake_event.wait(0.25):
                    break
            if not self._sleep_wake_event.is_set():
                with self._sleep_state_lock:
                    self._sleep_status = (
                        "The agent is sleeping and integrating conversation memories "
                        "and recalculating feedback ranks."
                    )
                integrated_memories = self.history.integrate_conversation_memories()
                ranked_memories = self.history.rank_research_memory()
                synced_vector_memories = 0
                ltm = getattr(self.workflow, "long_term_memory", None)
                if ltm is not None:
                    validated_rows = self.history.get_research_memory(limit=200)
                    synced_vector_memories = ltm.sync_validated_memories(validated_rows)
                self.logger.info(
                    "Integrated %d conversation memories, recalculated %d ranks, and synced %d ChromaDB memories",
                    integrated_memories,
                    ranked_memories,
                    synced_vector_memories,
                )
        except Exception:
            self.logger.exception("Research-memory sleep cycle failed")
            with self._sleep_state_lock:
                self._sleep_status = "The agent's sleep cycle ended with an error."
        finally:
            self.logger.info(
                "Research-memory sleep completed (%d checked, %d updated, "
                "%d unavailable, %d memories integrated)",
                checked,
                updated,
                failed,
                integrated_memories,
                extra={"reason": reason},
            )
            if acquired:
                self._request_lock.release()
            with self._sleep_state_lock:
                self._sleep_pending = False
                self._sleeping = False
                self._sleep_status = ""
                self._sleep_thread = None

    @staticmethod
    def _build_word_document(content):
        """Create a styled Word document from the latest Markdown response."""
        document = Document()
        document.core_properties.title = "Assistant response"
        document.core_properties.subject = "Latest assistant response"
        section = document.sections[0]
        has_markdown_table = any(
            line.strip().startswith("|") and line.strip().endswith("|")
            for line in content.splitlines()
        )
        if has_markdown_table:
            section.orientation = WD_ORIENT.LANDSCAPE
            section.page_width, section.page_height = (
                section.page_height,
                section.page_width,
            )
        section.top_margin = section.bottom_margin = Inches(0.7)
        section.left_margin = section.right_margin = Inches(0.8)
        document.add_heading("Assistant response", level=0)

        def add_text_runs(paragraph, text, code=False):
            if code:
                run = paragraph.add_run(text)
                run.font.name = "Consolas"
                return
            tokens = re.split(r"(\*\*.+?\*\*|__.+?__|`.+?`|\*.+?\*)", text)
            for token in tokens:
                if not token:
                    continue
                if token.startswith("**") and token.endswith("**"):
                    paragraph.add_run(token[2:-2]).bold = True
                elif token.startswith("__") and token.endswith("__"):
                    paragraph.add_run(token[2:-2]).bold = True
                elif token.startswith("`") and token.endswith("`"):
                    run = paragraph.add_run(token[1:-1])
                    run.font.name = "Consolas"
                elif token.startswith("*") and token.endswith("*"):
                    paragraph.add_run(token[1:-1]).italic = True
                else:
                    paragraph.add_run(token)

        lines = content.splitlines()
        index = 0
        in_code_block = False
        while index < len(lines):
            stripped = lines[index].strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                index += 1
                continue
            if in_code_block:
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.space_after = 0
                add_text_runs(paragraph, lines[index], code=True)
            elif not stripped:
                index += 1
                continue
            elif stripped.startswith("|") and stripped.endswith("|"):
                table_lines = []
                while (
                        index < len(lines)
                        and lines[index].strip().startswith("|")
                        and lines[index].strip().endswith("|")
                ):
                    table_lines.append(lines[index].strip())
                    index += 1
                rows = [
                    [cell.strip() for cell in row.strip("|").split("|")]
                    for row in table_lines
                ]
                if len(rows) > 1 and all(
                        re.fullmatch(r":?-{3,}:?", cell.replace(" ", ""))
                        for cell in rows[1]
                ):
                    rows.pop(1)
                column_count = max((len(row) for row in rows), default=0)
                if column_count:
                    table = document.add_table(rows=1, cols=column_count)
                    table.style = "Light Shading Accent 1"
                    table.autofit = False
                    available_width = (
                            section.page_width
                            - section.left_margin
                            - section.right_margin
                    )
                    header_weights = [
                        min(max(len(header), 8), 36)
                        for header in rows[0]
                    ]
                    weight_total = sum(header_weights)
                    column_widths = [
                        int(available_width * weight / weight_total)
                        for weight in header_weights
                    ]
                    for column, width in zip(table.columns, column_widths):
                        column.width = width
                    for row_index, cells in enumerate(rows):
                        target_cells = (
                            table.rows[0].cells
                            if row_index == 0
                            else table.add_row().cells
                        )
                        for cell_index, cell_text in enumerate(cells):
                            if cell_index < column_count:
                                target_cell = target_cells[cell_index]
                                target_cell.width = column_widths[cell_index]
                                target_cell.text = ""
                                add_text_runs(
                                    target_cell.paragraphs[0],
                                    cell_text,
                                )
                                if row_index == 0:
                                    target_cell._tc.get_or_add_tcPr().append(
                                        OxmlElement("w:noWrap")
                                    )
                                    for run in target_cell.paragraphs[0].runs:
                                        run.bold = True
                                        run.font.size = Pt(8)
                continue
            elif re.match(r"^#{1,6}\s+", stripped):
                heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
                paragraph = document.add_heading(
                    level=min(len(heading.group(1)), 4)
                )
                add_text_runs(paragraph, heading.group(2))
            elif re.match(r"^[-*+]\s+", stripped):
                paragraph = document.add_paragraph(style="List Bullet")
                add_text_runs(paragraph, re.sub(r"^[-*+]\s+", "", stripped))
            elif re.match(r"^\d+[.)]\s+", stripped):
                paragraph = document.add_paragraph(style="List Number")
                add_text_runs(paragraph, re.sub(r"^\d+[.)]\s+", "", stripped))
            else:
                paragraph = document.add_paragraph()
                add_text_runs(paragraph, stripped)
            index += 1

        output = BytesIO()
        document.save(output)
        return output.getvalue()

    def _start_sleep_scheduler(self):
        with self._sleep_state_lock:
            if self._scheduler_thread and self._scheduler_thread.is_alive():
                return
            self._scheduler_stop_event.clear()
            self._scheduler_wake_event.clear()
            self._scheduler_thread = threading.Thread(
                target=self._run_sleep_scheduler,
                name="research-memory-sleep-scheduler",
                daemon=True,
            )
            self._scheduler_thread.start()
        self.logger.info(
            "Research-memory sleep scheduled daily at %s (maximum cycle: %d minutes)",
            self.sleep_schedule_time,
            self.sleep_max_cycle_minutes,
        )

    def _run_sleep_scheduler(self):
        while not self._scheduler_stop_event.is_set():
            delay = self._seconds_until_next_sleep(self.sleep_schedule_time)
            self._scheduler_wake_event.wait(delay)
            if self._scheduler_stop_event.is_set():
                return
            if self._scheduler_wake_event.is_set():
                self._scheduler_wake_event.clear()
                continue
            self._start_sleep("scheduled")

    @staticmethod
    def _validated_sleep_time(value):
        if not isinstance(value, str):
            raise ValueError("Scheduled sleep time must use HH:MM format.")
        try:
            return time.fromisoformat(value).strftime("%H:%M")
        except ValueError as error:
            raise ValueError("Scheduled sleep time must use HH:MM format.") from error

    @staticmethod
    def _validated_sleep_cycle_minutes(value):
        if isinstance(value, bool):
            raise ValueError("Maximum sleep cycle must be between 1 and 1440 minutes.")
        try:
            minutes = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Maximum sleep cycle must be between 1 and 1440 minutes."
            ) from error
        if minutes < 1 or minutes > MAX_SLEEP_CYCLE_MINUTES:
            raise ValueError("Maximum sleep cycle must be between 1 and 1440 minutes.")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("Maximum sleep cycle must be a whole number of minutes.")
        return minutes

    @staticmethod
    def _seconds_until_next_sleep(schedule_time, now=None):
        schedule = time.fromisoformat(schedule_time)
        now = now or datetime.now().astimezone()
        next_sleep = datetime.combine(now.date(), schedule, tzinfo=now.tzinfo)
        if next_sleep <= now:
            next_sleep += timedelta(days=1)
        return (next_sleep - now).total_seconds()

    @staticmethod
    def _render_research_memory(memories):
        if not memories:
            return html.Div(
                [
                    html.H2("Ranked research memory"),
                    html.P(
                        "No saved conversation turns have been integrated into memory yet.",
                        className="empty-state",
                    ),
                    html.P(
                        "Opening this view or running Sleep integrates saved "
                        "conversation turns as unvalidated candidates. They start at "
                        "rank 0 and are not used to shape the Agent persona until "
                        "you validate or correct an answer."
                    ),
                    html.H3("How to contribute feedback"),
                    html.Ul(
                        [
                            html.Li(
                                "Check an answer against its cited sources or other "
                                "reliable evidence."
                            ),
                            html.Li(
                                'Reply "correct", "that is right", or "accurate" to '
                                "raise the matching memory's rank."
                            ),
                            html.Li(
                                'Reply "incorrect" or "wrong" and explain the correction '
                                "to lower its rank and record a lesson."
                            ),
                        ]
                    ),
                ],
                className="dialog-section",
            )
        rows = [
            html.Tr(
                [
                    html.Td(memory["category"]),
                    html.Td(AIServer._render_memory_markdown(memory["topic"])),
                    html.Td(f"{memory['rank']:+d}"),
                    html.Td(
                        f"{memory['correct_count']} correct / "
                        f"{memory['incorrect_count']} incorrect / "
                        f"{memory['review_count']} reviewed"
                    ),
                    html.Td(
                        html.Ul(
                            [
                                html.Li(
                                    [
                                        html.Strong(
                                            event["outcome"].capitalize() + ": "
                                        ),
                                        AIServer._render_memory_event_feedback(
                                            event["feedback"]
                                        ),
                                    ]
                                )
                                for event in memory["events"]
                            ]
                        )
                    ),
                    html.Td(AIServer._render_memory_markdown(memory["lesson"])),
                ]
            )
            for memory in memories
        ]
        return html.Div(
            [
                html.H2("Ranked research memory"),
                html.P(
                    "Ranks reflect explicit user feedback, not verified truth. "
                    "Each validation adds 2 and each correction subtracts 2, bounded "
                    "to -20..+20. Only feedback-backed lessons are recalled for the "
                    "Agent persona; unvalidated candidates remain neutral."
                ),
                html.Div(
                    html.Table(
                        [
                            html.Thead(
                                html.Tr(
                                    [
                                        html.Th("Category"),
                                        html.Th("Topic"),
                                        html.Th("Rank"),
                                        html.Th("Feedback / reviews"),
                                        html.Th("Recent memory events"),
                                        html.Th("Lesson"),
                                    ]
                                )
                            ),
                            html.Tbody(rows),
                        ],
                        className="research-memory-table wide-result-table",
                    ),
                    className="research-memory-table-wrapper",
                ),
            ]
        )

    @staticmethod
    def _render_memory_markdown(content):
        text = str(content or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        lines = []
        for line in text.split("\n"):
            heading = re.search(r"(?<!#)(#{1,6}\s+)(?=[A-Z0-9])", line)
            if heading and line[: heading.start()].strip():
                lines.append(line[: heading.start()].rstrip())
                lines.append("")
                line = line[heading.start():]
            if (
                    line.lstrip().startswith("|")
                    and lines
                    and lines[-1].strip()
            ):
                lines.append("")
            lines.append(line)
        return dcc.Markdown("\n".join(lines), className="memory-markdown")

    @staticmethod
    def _render_memory_event_feedback(feedback):
        text = str(feedback or "").strip()
        excerpt_marker = re.search(
            r"(?:^|\n)[ \t]*(?:[-*][ \t]*)?"
            r"(?:(?:rejected/validated)[ \t]+)?answer excerpt[ \t]*:[ \t]*",
            text,
            flags=re.IGNORECASE,
        )
        if not excerpt_marker:
            return AIServer._render_memory_markdown(text)

        feedback_text = text[: excerpt_marker.start()].strip()
        excerpt = text[excerpt_marker.end():].strip()
        parts = []
        if feedback_text:
            parts.append(AIServer._render_memory_markdown(feedback_text))
        parts.append(
            html.Div(
                [
                    html.Strong("Answer excerpt"),
                    AIServer._render_memory_markdown(excerpt),
                ],
                className="memory-answer-excerpt",
            )
        )
        return html.Div(parts, className="memory-event-feedback")

    @staticmethod
    def _render_workflow_result(title, answer):
        return html.Div(
            [
                html.H2(title),
                dcc.Markdown(answer, className="workflow-result"),
            ],
            className="dialog-section",
        )

    @staticmethod
    def _render_help_dialog():
        return html.Div(
            [
                html.H2("Page guide"),
                html.Section(
                    [
                        html.H3("Chat page"),
                        html.Ul(
                            [
                                html.Li(
                                    [
                                        html.Strong("Conversation: "),
                                        "Displays your prompts and assistant responses.",
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Message box: "),
                                        "Type a prompt, or choose Use microphone to dictate it; "
                                        "select Send to submit.",
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Run settings: "),
                                        "Disable cache or web search as needed. Benchmark "
                                        "repetitions and token limits configure benchmark runs.",
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Response-time chart: "),
                                        "Shows the duration of completed assistant turns.",
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Sleep notice: "),
                                        "Shows when the agent is waiting to sleep or "
                                        "reviewing saved sources. Send and microphone are "
                                        "disabled until it wakes.",
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Research memory: "),
                                        "Sleep and View Ranked Research Memory integrate saved "
                                        "turns as neutral candidates. Explicit validations and "
                                        "corrections rank lessons; ranked lessons are not verified "
                                        "truth. Saved source excerpts are discovery leads and must "
                                        "be checked against current sources.",
                                    ]
                                ),
                            ]
                        ),
                    ]
                ),
                html.Section(
                    [
                        html.H3("Menus"),
                        html.Ul(
                            [
                                html.Li(
                                    [
                                        html.Strong("File: "),
                                        html.Ul(
                                            [
                                                html.Li(
                                                    "Export current results as a formatted "
                                                    "Word document."
                                                )
                                            ]
                                        ),
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("View: "),
                                        html.Ul(
                                            [
                                                html.Li(
                                                    "Chat window width selects a width and "
                                                    "saves it in a browser cookie."
                                                )
                                            ]
                                        ),
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Options: "),
                                        html.Ul(
                                            [
                                                html.Li(
                                                    "Generate Script starts the script-generation "
                                                    "workflow and displays its result in a dialog."
                                                ),
                                                html.Li(
                                                    "Benchmark Models starts the benchmark and "
                                                    "displays results in a dialog."
                                                ),
                                                html.Li(
                                                    "Smoke Test Models runs warmup-separated "
                                                    "functional and latency checks across local "
                                                    "Ollama models and displays results in a dialog."
                                                ),
                                                html.Li(
                                                    "Review Code Slice runs an evidence-verified "
                                                    "code review on a file slice (e.g. AI/multiAgent.py:380-480)."
                                                ),
                                            ]
                                        ),
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Utilities: "),
                                        html.Ul(
                                            [
                                                html.Li(
                                                    "View Saved History loads the saved transcript "
                                                    "into the conversation."
                                                ),
                                                html.Li(
                                                    "Clear Saved History deletes the saved "
                                                    "transcript."
                                                ),
                                                html.Li(
                                                    "View Ranked Research Memory opens a dialog "
                                                    "with feedback-derived lessons."
                                                ),
                                            ]
                                        ),
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Sleep: "),
                                        html.Ul(
                                            [
                                                html.Li(
                                                    "Nap requests a memory-review sleep after any "
                                                    "active workflow finishes."
                                                ),
                                                html.Li(
                                                    "Set Scheduled Sleep stores the daily local "
                                                    "start time and maximum cycle duration."
                                                ),
                                                html.Li(
                                                    "Defaults are 4:00 AM and a maximum cycle "
                                                    "of 30 minutes."
                                                ),
                                                html.Li(
                                                    "Wake cancels a pending nap or stops sleep "
                                                    "after the current source check."
                                                ),
                                            ]
                                        ),
                                    ]
                                ),
                                html.Li(
                                    [
                                        html.Strong("Help: "),
                                        html.Ul(
                                            [
                                                html.Li(
                                                    "Page Guide explains the page and menu items."
                                                ),
                                                html.Li(
                                                    "About displays the code version, server "
                                                    "start time, and uptime."
                                                ),
                                            ]
                                        ),
                                    ]
                                ),
                            ]
                        ),
                    ]
                ),
            ]
        )

    def _render_about_dialog(self):
        return html.Div(
            [
                html.H2("About"),
                html.P(html.Strong("Multi-Agent Assistant")),
                html.P(
                    [
                        html.Strong("Version: "),
                        self.VERSION,
                    ]
                ),
                html.P(
                    [
                        html.Strong("Web server started: "),
                        self.started_at.isoformat(timespec="seconds"),
                    ]
                ),
                html.P(
                    [
                        html.Strong("Uptime: "),
                        self._format_uptime(
                            perf_counter() - self._started_monotonic
                        ),
                    ]
                ),
            ],
            className="dialog-section",
        )

    @staticmethod
    def _format_uptime(seconds):
        total_seconds = max(0, int(seconds))
        days, remainder = divmod(total_seconds, 86_400)
        hours, remainder = divmod(remainder, 3_600)
        minutes, seconds = divmod(remainder, 60)
        parts = []
        if days:
            parts.append(f"{days}d")
        if hours or days:
            parts.append(f"{hours}h")
        if minutes or hours or days:
            parts.append(f"{minutes}m")
        parts.append(f"{seconds}s")
        return " ".join(parts)

    @staticmethod
    def _get_conversation_id():
        conversation_id = session.get("conversation_id")
        if not isinstance(conversation_id, str) or len(conversation_id) != 32:
            conversation_id = uuid.uuid4().hex
            session["conversation_id"] = conversation_id
        session.permanent = True
        return conversation_id

    def get_sleep_settings(self):
        """
        Get the current sleep schedule settings.
        
        Returns:
            dict: A dictionary containing the sleep schedule time and maximum cycle minutes
        """
        return {
            "sleep_schedule_time": self.sleep_schedule_time,
            "sleep_max_cycle_minutes": self.sleep_max_cycle_minutes
        }

    def update_sleep_settings(self, sleep_schedule_time=None, sleep_max_cycle_minutes=None):
        """
        Update the sleep schedule settings.
        
        Args:
            sleep_schedule_time (str, optional): New sleep schedule time in HH:MM format
            sleep_max_cycle_minutes (int, optional): New maximum cycle minutes
            
        Returns:
            dict: A dictionary containing the updated sleep schedule time and maximum cycle minutes
        """
        if sleep_schedule_time is not None:
            self.sleep_schedule_time = self._validated_sleep_time(sleep_schedule_time)
            self.history.set_config("sleep_schedule_time", self.sleep_schedule_time)
            
        if sleep_max_cycle_minutes is not None:
            self.sleep_max_cycle_minutes = self._validated_sleep_cycle_minutes(str(sleep_max_cycle_minutes))
            self.history.set_config("sleep_max_cycle_minutes", str(self.sleep_max_cycle_minutes))
            
        return self.get_sleep_settings()

    def run(self, host="127.0.0.1", port=8050):
        """Start the Flask development server hosting the Dash application."""
        self._start_sleep_scheduler()
        self.server.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multi-Agent Assistant Web Server")
    parser.add_argument("-D", "--debug", action="store_true", help="Enable verbose debug logging to console and logs")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Bind port (default: 8050)")
    cli_args = parser.parse_args()
    AIServer(debug=cli_args.debug).run(host=cli_args.host, port=cli_args.port)
