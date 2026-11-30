"""Stdio & Streamable-HTTP JSON-RPC 2.0 MCP server for Outlook, Codex, Xiaohongshu, Browser, and Mac tools."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

import httpx
from aiohttp import web

from xiao_speaker_assistant.config import (
    AppConfig,
    persist_runtime_settings,
    read_env_secret,
    resolve_binary,
)
from xiao_speaker_assistant.connection_modes import (
    build_connection_setup_plan,
    validate_connection_fields,
)
from xiao_speaker_assistant.tools.browser import (
    async_fetch_webpage_summary,
    extract_html_summary,
    open_in_edge,
    truncate_text,
    validate_http_url,
)
from xiao_speaker_assistant.tools.confirmation import ConfirmationStore
from xiao_speaker_assistant.tools.history import (
    ConversationHistoryStore,
    TurnTraceStore,
    read_local_opencode_usage,
)
from xiao_speaker_assistant.tools.mac_local import (
    MacLocalAccessError,
    is_sensitive_path,
    list_recent_files,
    read_local_text_file,
    resolve_allowed_roots,
)
from xiao_speaker_assistant.tools.mcp_client import HttpMcpClient
from xiao_speaker_assistant.tools.memory import MemorySecurityError, MemoryStore
from xiao_speaker_assistant.tools.outlook import OutlookClient, PendingEmailDraft
from xiao_speaker_assistant.tools.reminders import ReminderStore
from xiao_speaker_assistant.voice.speaker_id import SpeakerMatch, SpeakerProfileStore
from xiao_speaker_assistant.voice.voice_catalog import (
    EDGE_ZH_VOICES,
    list_voice_profiles_dicts,
    normalize_edge_rate,
    resolve_edge_voice,
)
from xiao_speaker_assistant.web import (
    load_console_css,
    load_console_html,
    load_console_js,
    load_favicon_svg,
)
from xiao_speaker_assistant.web.auth import CONSOLE_COOKIE_NAME, ConsoleAuthGuard

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "xiao-speaker-assistant", "version": "0.1.0"}

AVAILABLE_MODELS: tuple[dict[str, str], ...] = (
    {"id": "raven/gemini-4-hydrogen#low", "label": "Gemini 4 Hydrogen · Low (默认低延迟 · ~2.5s)"},
    {"id": "raven/gemini-4-hydrogen#medium", "label": "Gemini 4 Hydrogen · Medium"},
    {"id": "raven/gpt-6.2-sol#low", "label": "GPT-6.2 Sol · Low (稳健推荐 · ~2.85s)"},
    {"id": "raven/gpt-6.2-sol#medium", "label": "GPT-6.2 Sol · Medium (~3.5s)"},
    {"id": "raven/gpt-6.1-sol#low", "label": "GPT-6.1 Sol · Low"},
    {"id": "raven/gpt-6.1-sol#medium", "label": "GPT-6.1 Sol · Medium"},
    {"id": "raven/gpt-5.6-sol-fast", "label": "GPT-5.6 Sol Fast (~2.4s)"},
    {"id": "raven/gpt-5.4-nano", "label": "GPT-5.4 Nano (极速 ~1.5s)"},
)
MODEL_ALIASES: dict[str, str] = {
    "hydrogen": "raven/gemini-4-hydrogen#low",
    "hydrogen low": "raven/gemini-4-hydrogen#low",
    "hydrogen低": "raven/gemini-4-hydrogen#low",
    "默认": "raven/gemini-4-hydrogen#low",
    "氢": "raven/gemini-4-hydrogen#low",
    "hydrogen medium": "raven/gemini-4-hydrogen#medium",
    "hydrogen中": "raven/gemini-4-hydrogen#medium",
    "gpt": "raven/gpt-6.2-sol#low",
    "sol": "raven/gpt-6.2-sol#low",
    "gpt6.2": "raven/gpt-6.2-sol#low",
    "gpt 6.2": "raven/gpt-6.2-sol#low",
    "6.2": "raven/gpt-6.2-sol#low",
    "gpt6.2 low": "raven/gpt-6.2-sol#low",
    "gpt6.2 medium": "raven/gpt-6.2-sol#medium",
    "gpt 6.2 medium": "raven/gpt-6.2-sol#medium",
    "gpt6.1": "raven/gpt-6.1-sol#low",
    "gpt 6.1": "raven/gpt-6.1-sol#low",
    "6.1": "raven/gpt-6.1-sol#low",
    "gpt6.1 medium": "raven/gpt-6.1-sol#medium",
    "sol fast": "raven/gpt-5.6-sol-fast",
    "fast": "raven/gpt-5.6-sol-fast",
    "nano": "raven/gpt-5.4-nano",
    "极速": "raven/gpt-5.4-nano",
}
_OPENCODE_MODEL_REF_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:#[A-Za-z0-9._-]+)?$")
_GENERIC_MODEL_REF_RE = re.compile(r"^[A-Za-z0-9._:/-]+(?:#[A-Za-z0-9._-]+)?$")

OPENAI_COMPAT_DEFAULT_MODELS: tuple[dict[str, str], ...] = (
    {"id": "gpt-4o-mini", "label": "GPT-4o Mini"},
    {"id": "gpt-4o", "label": "GPT-4o"},
    {"id": "deepseek-chat", "label": "DeepSeek Chat"},
    {"id": "qwen2.5:7b", "label": "Qwen 2.5 7B (Ollama)"},
)
GEMINI_API_DEFAULT_MODELS: tuple[dict[str, str], ...] = (
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash"},
    {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro"},
)


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "outlook_list_emails",
        "description": "List recent Outlook emails with subject, sender, timestamp, and preview.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                "unread_only": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "outlook_prepare_email",
        "description": (
            "Prepare an Outlook email draft for voice confirmation. "
            "Stores the draft in ConfirmationStore and asks the user to verbally confirm "
            "('确认发送' or '取消') before sending."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address"},
                "subject": {"type": "string", "description": "Email subject"},
                "body": {"type": "string", "description": "Plain-text email body"},
            },
            "required": ["to", "subject", "body"],
        },
    },
    {
        "name": "xiaohongshu_search",
        "description": "Search Xiaohongshu notes by keyword via Xiaohongshu MCP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "Search keyword"},
            },
            "required": ["keyword"],
        },
    },
    {
        "name": "xiaohongshu_detail",
        "description": "Fetch full detail of a Xiaohongshu note via Xiaohongshu MCP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "feed_id": {"type": "string", "description": "Xiaohongshu feed ID"},
                "xsec_token": {"type": "string", "description": "xsec_token from search results"},
            },
            "required": ["feed_id"],
        },
    },
    {
        "name": "browser_fetch_summary",
        "description": (
            "Fetch a web page summary: delegates to Browser MCP when enabled, "
            "otherwise fetches via HTTP and strips HTML tags into a clean text excerpt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch"},
                "max_chars": {"type": "integer", "minimum": 100, "maximum": 20000, "default": 2000},
            },
            "required": ["url"],
        },
    },
]

LOCAL_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "browser_open_edge",
        "description": "Validate an HTTP/HTTPS URL and open it in the host desktop browser (Microsoft Edge on macOS, default/Edge browser on Linux/Windows).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP/HTTPS URL to open in desktop browser"},
                "dry_run": {
                    "type": "boolean",
                    "default": False,
                    "description": "Validate and return command without launching browser",
                },
            },
            "required": ["url"],
        },
    },
    {
        "name": "mac_list_recent_files",
        "description": (
            "List recent non-sensitive files inside allowed macOS user directories "
            "(~/Desktop, ~/Downloads, ~/Documents)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "default": "~/Desktop",
                    "description": "Target directory inside allowed user roots",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
            },
        },
    },
    {
        "name": "mac_read_text_file",
        "description": (
            "Read a UTF-8 text file inside allowed macOS user directories, "
            "blocking traversal and sensitive files or keychains."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path inside allowed user roots"},
                "max_chars": {"type": "integer", "minimum": 1, "maximum": 20000, "default": 3000},
            },
            "required": ["path"],
        },
    },
    {
        "name": "mac_disk_usage",
        "description": "Check disk space (total, used, free GB and percentage) on this Mac.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "default": "/",
                    "description": "Filesystem path to inspect (default: /)",
                },
            },
        },
    },
    {
        "name": "codex_analyze",
        "description": (
            "Run local Codex CLI (`codex exec --ephemeral`) for code analysis, "
            "debugging, or technical reasoning on a repository or prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Analysis task or question for Codex"},
                "workdir": {
                    "type": "string",
                    "description": "Optional working directory for Codex analysis",
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "weather_query",
        "description": "Query real-time current weather and 2-day forecast for a city (fast, works in China).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name in Chinese or English, e.g. 北京, 上海, Beijing",
                },
            },
            "required": ["city"],
        },
    },
    {
        "name": "web_search",
        "description": "Search the web via the configured provider (Tavily API, SearXNG, or Bing fallback) for current facts, news, dates, or prices.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query keywords"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 8, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "xiaohongshu_check_login",
        "description": "Check whether the Xiaohongshu MCP server is logged in.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "browser_snapshot",
        "description": "Capture an accessibility snapshot of the active page via Playwright Edge MCP.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_save",
        "description": (
            "Save or update a persistent long-term user fact or preference "
            "(e.g. home city, frequent contact email, nickname). Never store secrets or passwords."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short topic key, e.g. 常住城市, 张三邮箱"},
                "value": {"type": "string", "description": "Fact or preference to remember"},
                "category": {"type": "string", "default": "fact"},
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "memory_search",
        "description": "Search saved long-term user memories and preferences.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": "", "description": "Optional search keyword"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
            },
        },
    },
    {
        "name": "memory_forget",
        "description": "Delete a saved long-term memory entry by key or id.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key_or_id": {"type": "string", "description": "Memory key or ID to remove"},
            },
            "required": ["key_or_id"],
        },
    },
    {
        "name": "speaker_list_voices",
        "description": "List available Edge-TTS Chinese voice profiles (name, ID, gender, style).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "speaker_set_voice",
        "description": (
            "Switch the speaker TTS voice and/or speech rate immediately (e.g. '晓伊', '云希', "
            "'男声', '东北话', '+15%'), optionally persisting to config.yaml."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "voice": {
                    "type": "string",
                    "description": "Voice ID or friendly Chinese name (e.g. 晓伊, 云希, 云扬, 东北话)",
                },
                "rate": {
                    "type": "string",
                    "description": "Optional speech rate percentage, e.g. '+10%' or '-10%'",
                },
                "persist": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "reminder_set",
        "description": (
            "Schedule a proactive voice reminder, countdown timer, or daily morning briefing on the speaker. "
            "Provide one of delay_seconds (e.g. 1200 for 20 min), trigger_at_iso (YYYY-MM-DDTHH:MM:SS), "
            "or daily_hhmm (e.g. '08:30')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "What to announce when due"},
                "delay_seconds": {"type": "integer", "minimum": 1, "description": "Countdown seconds"},
                "trigger_at_iso": {"type": "string", "description": "Local ISO-8601 timestamp"},
                "daily_hhmm": {"type": "string", "description": "Daily 24h HH:MM schedule"},
                "kind": {
                    "type": "string",
                    "enum": ["reminder", "morning_briefing"],
                    "default": "reminder",
                },
            },
            "required": ["message"],
        },
    },
    {
        "name": "reminder_list",
        "description": "List all active scheduled voice reminders, timers, and daily briefings.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "reminder_cancel",
        "description": "Cancel scheduled reminders matching an ID or keyword.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id_or_keyword": {"type": "string", "description": "Reminder ID or message keyword"},
            },
            "required": ["id_or_keyword"],
        },
    },
    {
        "name": "speaker_enroll_voiceprint",
        "description": (
            "Save or update a family member's voiceprint from recent speaker audio. "
            "Use target='previous' when the user says '刚才和你说话的是小明/XXX', or target='current' "
            "when the user says '我是XXX，记住我的声音'. Supports extensible role, style_hint, "
            "capabilities (e.g. ['storytelling', 'kid_safe_only']), notes, and preferred_voice."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Member name, e.g. 主人, 小明, 爱人, 爷爷"},
                "role": {
                    "type": "string",
                    "default": "family",
                    "description": "Member role: host | spouse | child | elder | guest | custom",
                },
                "style_hint": {"type": "string", "description": "Optional addressing/tone instruction"},
                "capabilities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Extensible capability or policy tags for this member",
                },
                "notes": {"type": "string", "description": "Extra preferences or restrictions"},
                "preferred_voice": {"type": "string", "description": "Optional Edge-TTS voice for this member"},
                "target": {
                    "type": "string",
                    "enum": ["previous", "current"],
                    "default": "previous",
                    "description": "'previous' for the previous speaker ('刚才说话的是...'), 'current' for current speaker ('我是...')",
                },
                "keyword": {"type": "string", "description": "Optional phrase snippet spoken by that member"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "speaker_list_voiceprints",
        "description": "List enrolled family member voiceprints, roles, capabilities, and recent utterance history.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "speaker_update_voiceprint",
        "description": "Update an enrolled member's role, style_hint, capabilities, notes, or preferred_voice.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name_or_id": {"type": "string", "description": "Enrolled member name or ID"},
                "role": {"type": "string"},
                "style_hint": {"type": "string"},
                "capabilities": {"type": "array", "items": {"type": "string"}},
                "notes": {"type": "string"},
                "preferred_voice": {"type": "string"},
            },
            "required": ["name_or_id"],
        },
    },
    {
        "name": "speaker_delete_voiceprint",
        "description": "Delete an enrolled family member voiceprint by name or ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name_or_id": {"type": "string", "description": "Member name or ID to delete"},
            },
            "required": ["name_or_id"],
        },
    },
    {
        "name": "speaker_list_models",
        "description": "List available LLM chat models (e.g. Gemini 4 Hydrogen, GPT-6.2 Sol, GPT-5.4 Nano) and the currently active model.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "speaker_set_model",
        "description": (
            "Switch the active LLM conversation model immediately by model ID or friendly alias "
            "(e.g. 'gpt', 'gpt 6.2', 'hydrogen', 'nano', 'raven/gpt-6.2-sol#low'), "
            "optionally persisting to config.yaml."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Model ID or alias such as 'gpt', 'gpt 6.2', 'hydrogen', 'nano', or 'raven/gpt-6.2-sol#low'",
                },
                "persist": {"type": "boolean", "default": True},
            },
            "required": ["model"],
        },
    },
]

ALL_TOOL_DEFINITIONS: list[dict[str, Any]] = [*TOOL_DEFINITIONS, *LOCAL_TOOL_DEFINITIONS]


class McpServer:
    """Stdio & Streamable-HTTP JSON-RPC 2.0 MCP server for Xiao Speaker Assistant tools."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        outlook_client: OutlookClient | None = None,
        xiaohongshu_client: HttpMcpClient | None = None,
        browser_client: HttpMcpClient | None = None,
        confirmation_store: ConfirmationStore | None = None,
        memory_store: MemoryStore | None = None,
        reminder_store: ReminderStore | None = None,
        speaker_store: SpeakerProfileStore | None = None,
        history_store: ConversationHistoryStore | None = None,
        trace_store: TurnTraceStore | None = None,
        console_password: str | None = None,
        on_memory_changed: Callable[[], None] | None = None,
        on_voice_changed: Callable[[str, str], None] | None = None,
        on_model_changed: Callable[[str], None] | None = None,
        on_wakewords_changed: Callable[[list[str], list[str], bool], None] | None = None,
        on_reminders_config_changed: Callable[[bool, str, str], None] | None = None,
        on_capabilities_changed: Callable[[], None] | None = None,
        on_debug_ask: Callable[[str], Awaitable[str]] | None = None,
        on_debug_tts: Callable[[str, str, str], Awaitable[bytes]] | None = None,
        on_push_speaker_target: Callable[[str, bool], Awaitable[dict[str, Any]]] | None = None,
        runtime_connection_mode: str | None = None,
        get_speaker_status: Callable[[], dict[str, Any]] | None = None,
        config_path: str | Path | None = None,
        speakers_path: str | Path | None = None,
        reminders_path: str | Path | None = None,
        http_client: httpx.AsyncClient | None = None,
        include_local_tools: bool = False,
        mac_allowed_roots: Sequence[str | Path] | None = None,
        edge_dry_run: bool = False,
    ) -> None:
        self._config = config or AppConfig()
        self._outlook = outlook_client or OutlookClient(self._config.tools.outlook)
        self._xiaohongshu = xiaohongshu_client or HttpMcpClient(
            self._config.tools.xiaohongshu.mcp_url
        )
        self._browser_injected = browser_client is not None
        self._browser = browser_client or HttpMcpClient(self._config.tools.browser.mcp_url)
        self.confirmation_store = confirmation_store or ConfirmationStore()
        self.memory_store = memory_store or MemoryStore(
            self._config.memory.file_path
        )
        self._reminders_path = Path(reminders_path).expanduser() if reminders_path is not None else None
        self.reminder_store = reminder_store or ReminderStore(
            self._reminders_path if self._reminders_path is not None else self._config.reminders.file_path
        )
        self.speaker_store = speaker_store or SpeakerProfileStore(
            self._config.speech.speaker_profiles_file
        )
        self.history_store = history_store or ConversationHistoryStore()
        self.trace_store = trace_store or TurnTraceStore()
        self._console_password = console_password
        self._on_memory_changed = on_memory_changed
        self._on_voice_changed = on_voice_changed
        self._on_model_changed = on_model_changed
        self._on_wakewords_changed = on_wakewords_changed
        self._on_reminders_config_changed = on_reminders_config_changed
        self._on_capabilities_changed = on_capabilities_changed
        self._on_debug_ask = on_debug_ask
        self._on_debug_tts = on_debug_tts
        self._on_push_speaker_target = on_push_speaker_target
        self._runtime_connection_mode = runtime_connection_mode or self._config.connection.mode
        self._get_speaker_status = get_speaker_status
        self._config_path = config_path
        self._speakers_path = Path(speakers_path).expanduser() if speakers_path is not None else None
        self._http_client = http_client
        self._include_local_tools = include_local_tools
        self._mac_allowed_roots = mac_allowed_roots
        self._edge_dry_run = edge_dry_run
        self._http_sessions: set[str] = set()
        # Track all concurrent in-flight voice/query turns by token -> (speaker, started_at).
        # Fail closed: sensitive tools are allowed ONLY when at least one active turn exists,
        # EVERY concurrent active turn is an authenticated host speaker, and none is expired.
        self._active_voice_turns: dict[str, tuple[SpeakerMatch | None, float]] = {}

    def set_debug_ask_handler(self, handler: Callable[[str], Awaitable[str]] | None) -> None:
        """Attach or replace the `/api/debug/ask` handler once the LLM router is initialized."""
        self._on_debug_ask = handler

    def set_push_speaker_target_handler(
        self,
        handler: Callable[[str, bool], Awaitable[dict[str, Any]]] | None,
    ) -> None:
        """Attach live WS speaker endpoint switch handler once SpeakerGateway is created."""
        self._on_push_speaker_target = handler

    def begin_voice_turn(self, speaker: SpeakerMatch | None) -> str:
        """Register an in-flight spoken/query turn and return a token for `end_voice_turn`."""
        turn_id = uuid.uuid4().hex
        self._active_voice_turns[turn_id] = (speaker, time.monotonic())
        return turn_id

    def end_voice_turn(self, turn_id: str) -> None:
        """Unregister a finished/cancelled turn without disturbing other active turns."""
        self._active_voice_turns.pop(turn_id, None)

    def set_active_voice_speaker(self, speaker: SpeakerMatch | None) -> None:
        """Convenience helper for single-turn callers/tests."""
        self._active_voice_turns.clear()
        if speaker is not None:
            self._active_voice_turns["__direct__"] = (speaker, time.monotonic())

    _HOST_ROLES: frozenset[str] = frozenset({"host", "主人", "owner"})
    _SENSITIVE_VOICEPRINT_TOOLS: frozenset[str] = frozenset(
        {
            "mac_read_text_file",
            "mac_list_recent_files",
            "codex_analyze",
            "outlook_list_emails",
            "outlook_prepare_email",
            "outlook_send_email",
            "speaker_enroll_voiceprint",
            "speaker_update_voiceprint",
            "speaker_delete_voiceprint",
        }
    )

    @classmethod
    def is_host_speaker(cls, speaker: SpeakerMatch | None) -> bool:
        return speaker is not None and speaker.role.strip().lower() in cls._HOST_ROLES

    def _has_enrolled_host_voiceprint(self) -> bool:
        return any(
            str(p.get("role") or "").strip().lower() in self._HOST_ROLES
            for p in self.speaker_store.list_profiles()
        )

    def _check_host_voiceprint_guard(self, tool_name: str) -> dict[str, Any] | None:
        if not self._config.tools.require_host_voiceprint_for_sensitive_tools:
            return None
        if tool_name not in self._SENSITIVE_VOICEPRINT_TOOLS:
            return None
        # Allow bootstrapping the very first host voiceprint when none is enrolled yet.
        if tool_name == "speaker_enroll_voiceprint" and not self._has_enrolled_host_voiceprint():
            return None

        now = time.monotonic()
        # Drop stale turns older than 120s so a leaked/abandoned turn can never keep privilege alive.
        stale_ids = [tid for tid, (_s, ts) in self._active_voice_turns.items() if (now - ts) > 120.0]
        for tid in stale_ids:
            self._active_voice_turns.pop(tid, None)

        if self._active_voice_turns and all(
            self.is_host_speaker(s) for s, _ts in self._active_voice_turns.values()
        ):
            return None

        non_host = next(
            (s for s, _ts in self._active_voice_turns.values() if not self.is_host_speaker(s)),
            None,
        )
        who = f"{non_host.name} ({non_host.role})" if non_host is not None else "未识别声纹"
        return self._tool_result(
            {
                "error": "host_voiceprint_required",
                "tool": tool_name,
                "speaker": who,
                "message": (
                    f"已开启敏感工具主人声纹鉴权，当前说话人（{who}）无权调用 {tool_name}。"
                    "请由已注册为 host 角色的主人亲自语音触发。"
                ),
            },
            is_error=True,
        )

    def reload_config(self, new_config: AppConfig) -> None:
        self._config = new_config
        self._outlook = OutlookClient(new_config.tools.outlook)
        self._xiaohongshu = HttpMcpClient(new_config.tools.xiaohongshu.mcp_url)
        self._browser = HttpMcpClient(new_config.tools.browser.mcp_url)

    @staticmethod
    def _ok(req_id: Any, result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    @staticmethod
    def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
        text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }

    async def handle_line(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped:
            return None
        try:
            message = json.loads(stripped)
        except json.JSONDecodeError:
            return json.dumps(self._error(None, -32700, "Parse error"), ensure_ascii=False)
        if not isinstance(message, dict):
            return json.dumps(self._error(None, -32600, "Invalid Request"), ensure_ascii=False)
        response = await self.handle_message(message)
        if response is None:
            return None
        return json.dumps(response, ensure_ascii=False)

    async def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        has_id = "id" in message
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params") or {}

        if not isinstance(method, str):
            return self._error(req_id, -32600, "Invalid Request") if has_id else None

        # JSON-RPC notifications omit `id` and must not receive a response.
        if not has_id:
            logger.debug("Received MCP notification: %s", method)
            return None

        if method == "initialize":
            return self._ok(
                req_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                },
            )
        if method == "ping":
            return self._ok(req_id, {})
        if method == "tools/list":
            tools = (
                ALL_TOOL_DEFINITIONS
                if (
                    self._include_local_tools
                    or self._config.tools.browser.enabled
                    or self._mac_allowed_roots is not None
                )
                else TOOL_DEFINITIONS
            )
            return self._ok(req_id, {"tools": tools})
        if method == "tools/call":
            if not isinstance(params, dict):
                return self._error(req_id, -32602, "Invalid params")
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(name, str) or not isinstance(arguments, dict):
                return self._error(req_id, -32602, "Invalid params: expected tool name and arguments")
            return await self._dispatch_tool_call(req_id, name, arguments)

        return self._error(req_id, -32601, f"Method not found: {method}")

    async def _dispatch_tool_call(
        self, req_id: Any, name: str, args: dict[str, Any]
    ) -> dict[str, Any]:
        vp_denied = self._check_host_voiceprint_guard(name)
        if vp_denied is not None:
            return self._ok(req_id, vp_denied)
        if name == "outlook_list_emails":
            return self._ok(req_id, await self._call_outlook_list_emails(args))
        if name in {"outlook_prepare_email", "outlook_send_email"}:
            return self._ok(req_id, await self._call_outlook_prepare_email(args))
        if name == "xiaohongshu_search":
            return self._ok(req_id, await self._call_xiaohongshu_search(args))
        if name == "xiaohongshu_detail":
            return self._ok(req_id, await self._call_xiaohongshu_detail(args))
        if name == "browser_fetch_summary":
            return self._ok(req_id, await self._call_browser_fetch_summary(args))
        if name == "browser_open_edge":
            return self._ok(req_id, await self._call_browser_open_edge(args))
        if name == "mac_list_recent_files":
            return self._ok(req_id, await self._call_mac_list_recent_files(args))
        if name == "mac_read_text_file":
            return self._ok(req_id, await self._call_mac_read_text_file(args))
        if name == "mac_disk_usage":
            return self._ok(req_id, await self._call_mac_disk_usage(args))
        if name == "codex_analyze":
            return self._ok(req_id, await self._call_codex_analyze(args))
        if name == "weather_query":
            return self._ok(req_id, await self._call_weather_query(args))
        if name == "web_search":
            return self._ok(req_id, await self._call_web_search(args))
        if name == "xiaohongshu_check_login":
            return self._ok(req_id, await self._call_xiaohongshu_check_login())
        if name == "browser_snapshot":
            return self._ok(req_id, await self._call_browser_snapshot())
        if name == "memory_save":
            return self._ok(req_id, await self._call_memory_save(args))
        if name == "memory_search":
            return self._ok(req_id, await self._call_memory_search(args))
        if name == "memory_forget":
            return self._ok(req_id, await self._call_memory_forget(args))
        if name == "speaker_list_voices":
            return self._ok(req_id, self._call_speaker_list_voices())
        if name == "speaker_set_voice":
            return self._ok(req_id, await self._call_speaker_set_voice(args))
        if name == "reminder_set":
            return self._ok(req_id, self._call_reminder_set(args))
        if name == "reminder_list":
            return self._ok(req_id, self._call_reminder_list())
        if name == "reminder_cancel":
            return self._ok(req_id, self._call_reminder_cancel(args))
        if name == "speaker_enroll_voiceprint":
            return self._ok(req_id, self._call_speaker_enroll_voiceprint(args))
        if name == "speaker_list_voiceprints":
            return self._ok(req_id, self._call_speaker_list_voiceprints())
        if name == "speaker_update_voiceprint":
            return self._ok(req_id, self._call_speaker_update_voiceprint(args))
        if name == "speaker_delete_voiceprint":
            return self._ok(req_id, self._call_speaker_delete_voiceprint(args))
        if name == "speaker_list_models":
            return self._ok(req_id, self._call_speaker_list_models())
        if name == "speaker_set_model":
            return self._ok(req_id, await self._call_speaker_set_model(args))
        return self._error(req_id, -32602, f"Unknown tool: {name}")

    async def _call_outlook_list_emails(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.tools.outlook.enabled:
            return self._tool_result(
                {
                    "error": "outlook_disabled",
                    "message": "Outlook tool is disabled. Set tools.outlook.enabled: true in config.yaml.",
                },
                is_error=True,
            )
        limit = max(1, min(50, int(args.get("limit", 5))))
        unread_only = bool(args.get("unread_only", False))
        try:
            emails = await self._outlook.list_recent_emails(limit=limit, unread_only=unread_only)
        except Exception as exc:
            return self._tool_result(
                {"error": "outlook_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result({"emails": emails, "count": len(emails)})

    async def _call_outlook_prepare_email(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.tools.outlook.enabled:
            return self._tool_result(
                {
                    "error": "outlook_disabled",
                    "message": "Outlook tool is disabled. Set tools.outlook.enabled: true in config.yaml.",
                },
                is_error=True,
            )
        to = str(args.get("to") or "").strip()
        subject = str(args.get("subject") or "").strip()
        body = str(args.get("body") or "").strip()
        if not to or not subject or not body:
            return self._tool_result(
                {
                    "error": "invalid_arguments",
                    "message": "Arguments 'to', 'subject', and 'body' are required.",
                },
                is_error=True,
            )

        # Never trust LLM-provided `confirmed` when voice confirmation is required;
        # only ConfirmationStore + explicit spoken confirmation can dispatch send_email.
        if self._config.tools.outlook.require_voice_confirmation_for_send:
            draft = PendingEmailDraft(to=to, subject=subject, body=body, confirmed=False)
            self.confirmation_store.set_pending(draft)
            result_json = await self._outlook.send_email(draft)
            return self._tool_result(result_json, is_error=False)

        draft = PendingEmailDraft(to=to, subject=subject, body=body, confirmed=True)
        try:
            result_json = await self._outlook.send_email(draft)
        except Exception as exc:
            return self._tool_result(
                {"error": "outlook_error", "message": str(exc)},
                is_error=True,
            )
        self.confirmation_store.clear()
        return self._tool_result(result_json, is_error=False)

    def _xiaohongshu_disabled_result(self) -> dict[str, Any]:
        mcp_url = self._config.tools.xiaohongshu.mcp_url
        return self._tool_result(
            {
                "error": "xiaohongshu_mcp_not_enabled",
                "message": (
                    "Xiaohongshu MCP is not enabled. Set tools.xiaohongshu.enabled: true "
                    f"in config.yaml and start the Xiaohongshu MCP server at {mcp_url}."
                ),
                "mcp_url": mcp_url,
            },
            is_error=True,
        )

    async def _call_xiaohongshu_search(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.tools.xiaohongshu.enabled:
            return self._xiaohongshu_disabled_result()
        keyword = str(args.get("keyword") or "").strip()
        if not keyword:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "Argument 'keyword' is required."},
                is_error=True,
            )
        try:
            res = await self._xiaohongshu.call_tool("search_feeds", {"keyword": keyword})
        except Exception as exc:
            return self._tool_result(
                {"error": "xiaohongshu_mcp_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result(res)

    async def _call_xiaohongshu_detail(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.tools.xiaohongshu.enabled:
            return self._xiaohongshu_disabled_result()
        feed_id = str(args.get("feed_id") or "").strip()
        if not feed_id:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "Argument 'feed_id' is required."},
                is_error=True,
            )
        payload: dict[str, Any] = {"feed_id": feed_id}
        xsec_token = str(args.get("xsec_token") or "").strip()
        if xsec_token:
            payload["xsec_token"] = xsec_token
        try:
            res = await self._xiaohongshu.call_tool("get_feed_detail", payload)
        except Exception as exc:
            return self._tool_result(
                {"error": "xiaohongshu_mcp_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result(res)

    async def _call_xiaohongshu_check_login(self) -> dict[str, Any]:
        if not self._config.tools.xiaohongshu.enabled:
            return self._xiaohongshu_disabled_result()
        try:
            res = await self._xiaohongshu.call_tool("check_login_status", {})
        except Exception as exc:
            return self._tool_result(
                {"error": "xiaohongshu_mcp_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result(res)

    async def _call_browser_snapshot(self) -> dict[str, Any]:
        if not self._config.tools.browser.enabled:
            return self._tool_result(
                {
                    "error": "browser_mcp_not_enabled",
                    "message": "Browser MCP is not enabled. Set tools.browser.enabled: true and run scripts/start_mcp_services.sh.",
                },
                is_error=True,
            )
        try:
            res = await self._browser.call_tool("browser_snapshot", {})
        except Exception as exc:
            return self._tool_result(
                {"error": "browser_mcp_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result(res)

    async def _call_browser_fetch_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_url = str(args.get("url") or "").strip()
        should_resolve_dns = self._http_client is None and not self._browser_injected
        try:
            url = await asyncio.to_thread(
                validate_http_url,
                raw_url,
                block_private_network=True,
                resolve_dns=should_resolve_dns,
            )
        except ValueError as exc:
            return self._tool_result(
                {"error": "invalid_url", "message": str(exc)},
                is_error=True,
            )
        max_chars = max(100, min(20000, int(args.get("max_chars", 2000))))

        if self._config.tools.browser.enabled:
            try:
                res = await self._browser.call_tool("browser_navigate", {"url": url})
            except Exception as exc:
                return self._tool_result(
                    {"error": "browser_mcp_error", "message": str(exc)},
                    is_error=True,
                )
            return self._tool_result({"source": "browser_mcp", "url": url, "result": res})

        try:
            summary = await async_fetch_webpage_summary(
                url,
                max_chars=max_chars,
                client=self._http_client,
                block_private_network=True,
            )
        except Exception as exc:
            return self._tool_result(
                {"error": "http_fetch_error", "message": str(exc), "url": url},
                is_error=True,
            )
        return self._tool_result(summary)

    async def _call_browser_open_edge(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_url = str(args.get("url") or "").strip()
        dry_run = bool(args.get("dry_run", self._edge_dry_run))
        try:
            validated_url = await asyncio.to_thread(
                validate_http_url,
                raw_url,
                block_private_network=True,
                resolve_dns=not dry_run,
            )
            result_json = await asyncio.to_thread(open_in_edge, validated_url, dry_run=dry_run)
        except ValueError as exc:
            return self._tool_result(
                {"error": "invalid_url", "message": str(exc)},
                is_error=True,
            )
        except (subprocess.SubprocessError, OSError) as exc:
            return self._tool_result(
                {"error": "edge_launch_error", "message": str(exc), "url": raw_url},
                is_error=True,
            )
        return self._tool_result(result_json)

    async def _call_mac_list_recent_files(self, args: dict[str, Any]) -> dict[str, Any]:
        directory = str(args.get("directory") or "~/Desktop").strip()
        limit = max(1, min(100, int(args.get("limit", 10))))
        try:
            files = await asyncio.to_thread(
                list_recent_files,
                directory,
                limit,
                allowed_roots=self._mac_allowed_roots,
            )
        except MacLocalAccessError as exc:
            return self._tool_result(
                {"error": "access_denied", "message": str(exc)},
                is_error=True,
            )
        except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
            return self._tool_result(
                {"error": "mac_local_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result({"directory": directory, "files": files, "count": len(files)})

    async def _call_mac_read_text_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = str(args.get("path") or "").strip()
        max_chars = max(1, min(20000, int(args.get("max_chars", 3000))))
        try:
            content = await asyncio.to_thread(
                read_local_text_file,
                path,
                max_chars,
                allowed_roots=self._mac_allowed_roots,
            )
        except MacLocalAccessError as exc:
            return self._tool_result(
                {"error": "access_denied", "message": str(exc)},
                is_error=True,
            )
        except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
            return self._tool_result(
                {"error": "mac_local_error", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result({"path": path, "content": content, "chars": len(content)})

    async def _call_mac_disk_usage(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("path") or "/").strip() or "/"
        try:
            resolved = str(Path(target).expanduser())
            usage = await asyncio.to_thread(shutil.disk_usage, resolved)
        except OSError as exc:
            return self._tool_result(
                {"error": "mac_disk_error", "message": str(exc)},
                is_error=True,
            )
        gib = 1024**3
        total_gb = round(usage.total / gib, 2)
        used_gb = round(usage.used / gib, 2)
        free_gb = round(usage.free / gib, 2)
        free_pct = round((usage.free / usage.total) * 100.0, 1) if usage.total else 0.0
        return self._tool_result(
            {
                "path": resolved,
                "total_gb": total_gb,
                "used_gb": used_gb,
                "free_gb": free_gb,
                "free_percent": free_pct,
            }
        )

    def _resolve_codex_workdir(self, raw_workdir: str) -> Path:
        if "\x00" in raw_workdir:
            raise MacLocalAccessError("Codex workdir contains NUL byte.")
        cleaned = raw_workdir.strip()
        if not cleaned:
            raise MacLocalAccessError("A non-empty Codex workdir is required.")

        codex_cfg = self._config.llm.providers.codex
        home_resolved = Path.home().resolve(strict=False)
        overly_broad_roots = {
            Path("/"),
            home_resolved,
            Path("/Users").resolve(strict=False),
            Path("/private").resolve(strict=False),
            Path("/etc").resolve(strict=False),
            Path("/var").resolve(strict=False),
            Path("/tmp").resolve(strict=False),
        }
        allowed_roots: list[Path] = list(resolve_allowed_roots(self._mac_allowed_roots))
        configured_root = Path(codex_cfg.workdir).expanduser().resolve(strict=False)
        if configured_root not in overly_broad_roots:
            allowed_roots.insert(0, configured_root)
        workspace_dir = Path("~/workspace").expanduser().resolve(strict=False)
        if workspace_dir.is_dir():
            allowed_roots.append(workspace_dir)

        expanded = Path(cleaned).expanduser()
        candidate = expanded.resolve(strict=False)
        matching_root = next((r for r in allowed_roots if candidate.is_relative_to(r)), None)
        if matching_root is None:
            raise MacLocalAccessError(
                f"Codex workdir is outside allowed directories: {raw_workdir}"
            )
        if is_sensitive_path(candidate, root=matching_root):
            raise MacLocalAccessError(
                f"Access to sensitive or hidden directory is blocked: {candidate.name}"
            )
        unfollowed_abs = expanded if expanded.is_absolute() else Path.cwd() / expanded
        for root in allowed_roots:
            if unfollowed_abs.is_relative_to(root) and is_sensitive_path(unfollowed_abs, root=root):
                raise MacLocalAccessError(
                    f"Access to sensitive or hidden directory is blocked: {unfollowed_abs.name}"
                )
        if not candidate.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {raw_workdir}")
        return candidate

    async def _call_codex_analyze(self, args: dict[str, Any]) -> dict[str, Any]:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "Argument 'prompt' is required."},
                is_error=True,
            )
        codex_cfg = self._config.llm.providers.codex
        raw_workdir = str(args.get("workdir") or "").strip() or codex_cfg.workdir
        try:
            workdir_path = self._resolve_codex_workdir(raw_workdir)
        except MacLocalAccessError as exc:
            return self._tool_result(
                {"error": "access_denied", "message": str(exc)},
                is_error=True,
            )
        except FileNotFoundError as exc:
            return self._tool_result(
                {"error": "invalid_workdir", "message": str(exc)},
                is_error=True,
            )
        try:
            binary = resolve_binary(codex_cfg.binary)
        except RuntimeError as exc:
            return self._tool_result({"error": "codex_missing", "message": str(exc)}, is_error=True)

        fd, out_file = tempfile.mkstemp(prefix="xsa-codex-mcp-", suffix=".txt")
        os.close(fd)
        try:
            cmd = [
                binary,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-s",
                "read-only",
                "-C",
                str(workdir_path),
                "-o",
                out_file,
            ]
            if codex_cfg.model:
                cmd.extend(["-m", codex_cfg.model])
            cmd.append(prompt)

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=codex_cfg.timeout_sec
                )
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return self._tool_result(
                    {"error": "codex_timeout", "message": "Codex analysis timed out."},
                    is_error=True,
                )
            if proc.returncode != 0:
                err = stderr_b.decode("utf-8", errors="replace").strip()
                out = stdout_b.decode("utf-8", errors="replace").strip()
                return self._tool_result(
                    {"error": "codex_failed", "message": err or out[-300:]},
                    is_error=True,
                )
            text = Path(out_file).read_text(encoding="utf-8", errors="replace").strip()
            return self._tool_result(
                {"status": "ok", "workdir": str(workdir_path), "analysis": text[:4000]}
            )
        finally:
            try:
                os.unlink(out_file)
            except OSError:
                pass

    async def _call_weather_query(self, args: dict[str, Any]) -> dict[str, Any]:
        from xiao_speaker_assistant.tools.weather import query_city_weather

        city = str(args.get("city") or "").strip()
        if not city:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "Argument 'city' is required."},
                is_error=True,
            )
        cache = getattr(self, "_weather_cache", None)
        if cache is None:
            cache = {}
            self._weather_cache = cache
        try:
            result = await query_city_weather(
                city,
                timezone=self._config.persona.timezone or "auto",
                client=self._http_client,
                cache=cache,
            )
            return self._tool_result(result)
        except Exception as exc:
            return self._tool_result(
                {"error": "weather_error", "message": str(exc), "city": city},
                is_error=True,
            )

    async def _call_web_search(self, args: dict[str, Any]) -> dict[str, Any]:
        from xiao_speaker_assistant.tools.web_search import run_web_search

        query = str(args.get("query") or "").strip()
        if not query:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "Argument 'query' is required."},
                is_error=True,
            )
        limit = max(1, min(8, int(args.get("limit", 5))))
        try:
            payload = await run_web_search(
                query,
                limit=limit,
                config=self._config.tools.search,
                client=self._http_client,
            )
            return self._tool_result(payload)
        except Exception as exc:
            return self._tool_result(
                {"error": "web_search_error", "message": str(exc), "query": query},
                is_error=True,
            )

    async def _call_memory_save(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.memory.enabled:
            return self._tool_result({"error": "memory_disabled", "message": "Long-term memory is disabled."}, is_error=True)
        key = str(args.get("key") or "").strip()
        value = str(args.get("value") or "").strip()
        category = str(args.get("category") or "fact").strip()
        try:
            entry = self.memory_store.save(key, value, category=category)
        except (ValueError, MemorySecurityError) as exc:
            return self._tool_result({"error": "memory_rejected", "message": str(exc)}, is_error=True)
        if self._on_memory_changed is not None:
            self._on_memory_changed()
        return self._tool_result({"status": "saved", "id": entry.id, "key": entry.key, "value": entry.value})

    async def _call_memory_search(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.memory.enabled:
            return self._tool_result({"memories": [], "count": 0})
        query = str(args.get("query") or "").strip()
        limit = max(1, min(50, int(args.get("limit", 10))))
        items = self.memory_store.search(query, limit=limit)
        return self._tool_result(
            {
                "memories": [
                    {"id": e.id, "key": e.key, "value": e.value, "category": e.category}
                    for e in items
                ],
                "count": len(items),
            }
        )

    async def _call_memory_forget(self, args: dict[str, Any]) -> dict[str, Any]:
        key_or_id = str(args.get("key_or_id") or "").strip()
        removed = self.memory_store.forget(key_or_id)
        if removed and self._on_memory_changed is not None:
            self._on_memory_changed()
        return self._tool_result({"removed": removed, "key_or_id": key_or_id})

    def _call_speaker_list_voices(self) -> dict[str, Any]:
        return self._tool_result(
            {
                "current_voice": self._config.speaker.edge_voice,
                "current_rate": self._config.speaker.edge_rate,
                "voices": list_voice_profiles_dicts(),
            }
        )

    async def _call_speaker_set_voice(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_voice = str(args.get("voice") or "").strip()
        raw_rate = str(args.get("rate") or "").strip()
        persist = bool(args.get("persist", True))
        if not raw_voice and not raw_rate:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "Provide 'voice' and/or 'rate'."},
                is_error=True,
            )
        new_voice = self._config.speaker.edge_voice
        new_rate = self._config.speaker.edge_rate
        voice_label = new_voice
        try:
            if raw_voice:
                profile = resolve_edge_voice(raw_voice)
                new_voice = profile.id
                voice_label = f"{profile.name} ({profile.style})"
            if raw_rate:
                new_rate = normalize_edge_rate(raw_rate)
        except ValueError as exc:
            return self._tool_result(
                {"error": "invalid_voice_or_rate", "message": str(exc)},
                is_error=True,
            )

        self._config.speaker.edge_voice = new_voice
        self._config.speaker.edge_rate = new_rate
        persisted = False
        if persist and self._config_path is not None:
            await asyncio.to_thread(
                persist_runtime_settings,
                self._config_path,
                edge_voice=new_voice,
                edge_rate=new_rate,
            )
            persisted = True
        if self._on_voice_changed is not None:
            self._on_voice_changed(new_voice, new_rate)
        return self._tool_result(
            {
                "status": "updated",
                "voice": new_voice,
                "voice_label": voice_label,
                "rate": new_rate,
                "persisted": persisted,
            }
        )

    def _call_reminder_set(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._config.reminders.enabled:
            return self._tool_result(
                {"error": "reminders_disabled", "message": "Reminders are disabled in config."},
                is_error=True,
            )
        message = str(args.get("message") or "").strip()
        delay_seconds = args.get("delay_seconds")
        trigger_at_iso = args.get("trigger_at_iso")
        daily_hhmm = args.get("daily_hhmm")
        kind = str(args.get("kind") or "reminder").strip()
        try:
            entry = self.reminder_store.add(
                message,
                delay_seconds=int(delay_seconds) if delay_seconds is not None else None,
                trigger_at_iso=str(trigger_at_iso) if trigger_at_iso else None,
                daily_hhmm=str(daily_hhmm) if daily_hhmm else None,
                kind=kind,
            )
        except ValueError as exc:
            return self._tool_result({"error": "invalid_reminder", "message": str(exc)}, is_error=True)
        return self._tool_result(
            {
                "status": "scheduled",
                "id": entry.id,
                "message": entry.message,
                "kind": entry.kind,
                "daily_hhmm": entry.daily_hhmm,
                "trigger_at": entry.trigger_at,
            }
        )

    def _call_reminder_list(self) -> dict[str, Any]:
        items = self.reminder_store.list_entries()
        return self._tool_result(
            {
                "reminders": [
                    {
                        "id": e.id,
                        "message": e.message,
                        "kind": e.kind,
                        "daily_hhmm": e.daily_hhmm,
                        "trigger_at": e.trigger_at,
                    }
                    for e in items
                ],
                "count": len(items),
            }
        )

    def _call_reminder_cancel(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("id_or_keyword") or "").strip()
        removed = self.reminder_store.cancel(target)
        return self._tool_result({"removed": removed, "id_or_keyword": target})

    def _call_speaker_enroll_voiceprint(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name") or "").strip()
        role = str(args.get("role") or "family").strip() or "family"
        style_hint = str(args.get("style_hint") or "").strip()
        notes = str(args.get("notes") or "").strip()
        target = str(args.get("target") or "previous").strip() or "previous"
        keyword = str(args.get("keyword") or "").strip()
        raw_caps = args.get("capabilities")
        capabilities = (
            [str(c).strip() for c in raw_caps if str(c).strip()]
            if isinstance(raw_caps, list)
            else None
        )
        raw_voice = args.get("preferred_voice")
        preferred_voice: str | None = None
        if isinstance(raw_voice, str) and raw_voice.strip():
            try:
                preferred_voice = resolve_edge_voice(raw_voice.strip()).id
            except ValueError as exc:
                return self._tool_result(
                    {"error": "invalid_voice", "message": str(exc)}, is_error=True
                )
        try:
            profile, rec = self.speaker_store.enroll_from_recent(
                name,
                role=role,
                style_hint=style_hint,
                capabilities=capabilities,
                notes=notes,
                preferred_voice=preferred_voice,
                target=target,
                keyword=keyword,
            )
        except ValueError as exc:
            return self._tool_result(
                {"error": "voiceprint_enroll_failed", "message": str(exc)},
                is_error=True,
            )
        return self._tool_result(
            {
                "status": "enrolled",
                "id": profile.id,
                "name": profile.name,
                "role": profile.role,
                "style_hint": profile.style_hint,
                "capabilities": profile.capabilities,
                "notes": profile.notes,
                "preferred_voice": profile.preferred_voice,
                "sample_count": profile.sample_count,
                "captured_utterance": rec.text,
            }
        )

    def _call_speaker_list_voiceprints(self) -> dict[str, Any]:
        profiles = self.speaker_store.list_profiles()
        recent = self.speaker_store.recent_utterances()
        return self._tool_result(
            {
                "profiles": profiles,
                "count": len(profiles),
                "recent_utterances": recent,
            }
        )

    def _call_speaker_update_voiceprint(self, args: dict[str, Any]) -> dict[str, Any]:
        name_or_id = str(args.get("name_or_id") or "").strip()
        if not name_or_id:
            return self._tool_result(
                {"error": "invalid_arguments", "message": "'name_or_id' is required."},
                is_error=True,
            )
        raw_caps = args.get("capabilities")
        capabilities = (
            [str(c).strip() for c in raw_caps if str(c).strip()]
            if isinstance(raw_caps, list)
            else None
        )
        raw_voice = args.get("preferred_voice")
        preferred_voice: str | None = None
        if isinstance(raw_voice, str):
            if raw_voice.strip():
                try:
                    preferred_voice = resolve_edge_voice(raw_voice.strip()).id
                except ValueError as exc:
                    return self._tool_result(
                        {"error": "invalid_voice", "message": str(exc)}, is_error=True
                    )
            else:
                preferred_voice = ""
        updated = self.speaker_store.update_profile(
            name_or_id,
            role=str(args["role"]) if "role" in args and args["role"] is not None else None,
            style_hint=str(args["style_hint"]) if "style_hint" in args and args["style_hint"] is not None else None,
            capabilities=capabilities,
            notes=str(args["notes"]) if "notes" in args and args["notes"] is not None else None,
            preferred_voice=preferred_voice,
        )
        if updated is None:
            return self._tool_result(
                {"error": "not_found", "message": f"No voiceprint found for {name_or_id!r}."},
                is_error=True,
            )
        return self._tool_result(
            {
                "status": "updated",
                "id": updated.id,
                "name": updated.name,
                "role": updated.role,
                "style_hint": updated.style_hint,
                "capabilities": updated.capabilities,
                "notes": updated.notes,
                "preferred_voice": updated.preferred_voice,
            }
        )

    def _call_speaker_delete_voiceprint(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("name_or_id") or "").strip()
        removed = self.speaker_store.delete_profile(target)
        return self._tool_result({"removed": removed, "name_or_id": target})

    @classmethod
    def _validate_model_ref(cls, raw_model: str, *, provider: str = "opencode") -> str:
        cleaned = raw_model.strip()
        if provider == "opencode":
            lowered = re.sub(r"\s+", " ", cleaned.lower())
            if lowered in MODEL_ALIASES:
                return MODEL_ALIASES[lowered]
            compact = lowered.replace(" ", "")
            if compact in MODEL_ALIASES:
                return MODEL_ALIASES[compact]
            if not cleaned or len(cleaned) > 120 or not _OPENCODE_MODEL_REF_RE.fullmatch(cleaned):
                raise ValueError(
                    f"Invalid model {raw_model!r}; expected 'provider/model[#variant]' or alias like 'gpt', 'gpt 6.2', 'hydrogen', 'nano'."
                )
            return cleaned
        if (
            not cleaned
            or len(cleaned) > 120
            or cleaned.startswith("/")
            or cleaned.endswith("/")
            or "//" in cleaned
            or not _GENERIC_MODEL_REF_RE.fullmatch(cleaned)
        ):
            raise ValueError(
                f"Invalid model {raw_model!r}; expected model identifier such as 'gpt-4o-mini', 'deepseek-chat', or 'qwen2.5:7b'."
            )
        return cleaned

    def _call_speaker_list_models(self) -> dict[str, Any]:
        return self._tool_result(
            {
                "current_model": self._active_model_for_provider(),
                "default_provider": self._config.llm.default_provider,
                "models": self._available_models_list(),
            }
        )

    async def _call_speaker_set_model(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_model = str(args.get("model") or "").strip()
        persist = bool(args.get("persist", True))
        try:
            new_model = self._validate_model_ref(raw_model, provider=self._config.llm.default_provider)
        except ValueError as exc:
            return self._tool_result(
                {"error": "invalid_model", "message": str(exc)},
                is_error=True,
            )

        self._set_active_model_for_provider(new_model)
        persisted = False
        if persist and self._config_path is not None:
            await asyncio.to_thread(
                persist_runtime_settings,
                self._config_path,
                model=new_model,
                model_provider=self._config.llm.default_provider,
            )
            persisted = True
        if self._on_model_changed is not None:
            self._on_model_changed(new_model)
        label = next((m["label"] for m in self._available_models_list() if m["id"] == new_model), new_model)
        return self._tool_result(
            {
                "status": "updated",
                "model": new_model,
                "label": label,
                "persisted": persisted,
            }
        )

    @staticmethod
    def _parse_memory_payload(body: dict[str, Any]) -> tuple[str, str, str]:
        category = str(body.get("category") or "fact").strip() or "fact"
        key = str(body.get("key") or "").strip()
        value = str(body.get("value") or "").strip()
        if key and value:
            return key, value, category
        fact = str(body.get("fact") or "").strip()
        if not fact:
            raise ValueError("Provide either 'fact' or both 'key' and 'value'.")
        for sep in ("：", ":"):
            if sep in fact:
                left, right = fact.split(sep, 1)
                if left.strip() and right.strip():
                    return left.strip()[:80], right.strip(), category
        derived_key = re.sub(r"\s+", " ", fact)[:24].strip() or "偏好"
        return derived_key, fact, category

    async def get_tool_definitions_for_llm(self) -> list[dict[str, Any]]:
        """Return enabled MCP tool schemas in-process for OpenAI-compatible / Gemini LLM backends."""
        resp = await self.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        if not isinstance(resp, dict):
            return []
        result = resp.get("result") or {}
        tools = result.get("tools") or []
        return [t for t in tools if isinstance(t, dict) and t.get("name")]

    async def execute_tool_in_process(self, name: str, args: dict[str, Any]) -> str:
        """Execute any registered MCP tool in-process with identical security guards as `/mcp`."""
        resp = await self.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": args},
            }
        )
        if not isinstance(resp, dict):
            return json.dumps({"error": "empty_response", "tool": name}, ensure_ascii=False)
        if "error" in resp:
            return json.dumps({"error": resp["error"], "tool": name}, ensure_ascii=False)
        content = (resp.get("result") or {}).get("content") or []
        texts = [str(c.get("text") or "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        return "\n".join(texts).strip() or json.dumps(resp.get("result") or {}, ensure_ascii=False)

    def _build_capabilities(self) -> list[dict[str, Any]]:
        cfg = self._config
        outlook_client_id_set = bool(read_env_secret(cfg.tools.outlook.client_id_env))
        outlook_cache_ok = Path(cfg.tools.outlook.token_cache_file).expanduser().is_file()
        edge_app_found = (
            Path("/Applications/Microsoft Edge.app").exists() or shutil.which("msedge") is not None
        )
        try:
            codex_bin = resolve_binary(cfg.llm.providers.codex.binary)
            codex_ready = True
        except RuntimeError:
            codex_bin = ""
            codex_ready = False
        mem_count = len(self.memory_store.search("", limit=100))

        return [
            {
                "id": "weather",
                "name": "Weather 天气查询",
                "enabled": True,
                "status_label": "已就绪",
                "description": "实时天气与未来7天预报（wttr.in + Open-Meteo）",
                "detail": "weather_query · 免密钥直连",
            },
            {
                "id": "web_search",
                "name": "Web Search 联网搜索",
                "enabled": True,
                "status_label": "已就绪",
                "description": "Bing 中文实时新闻、百科与价格检索",
                "detail": "web_search · zh-CN",
            },
            {
                "id": "memory",
                "name": "Memory 长期记忆",
                "enabled": bool(cfg.memory.enabled),
                "status_label": "已启用" if cfg.memory.enabled else "已禁用",
                "description": "持久化个人偏好与常用事实（0600 隔离存储）",
                "detail": f"已存 {mem_count} 条 · 上限注入 {cfg.memory.max_prompt_items} 条",
            },
            {
                "id": "voice_switching",
                "name": "Voice Switching 音色切换",
                "enabled": True,
                "status_label": "已就绪",
                "description": "支持对话与控制台实时切换 Edge-TTS 中文音色与语速",
                "detail": f"{len(EDGE_ZH_VOICES)} 个精选音色 · 当前 {cfg.speaker.edge_voice}",
            },
            {
                "id": "xiaohongshu",
                "name": "Xiaohongshu MCP 小红书",
                "enabled": bool(cfg.tools.xiaohongshu.enabled),
                "status_label": "已启用" if cfg.tools.xiaohongshu.enabled else "未启用",
                "description": "搜索小红书笔记与详情解析",
                "detail": cfg.tools.xiaohongshu.mcp_url,
            },
            {
                "id": "browser",
                "name": "Edge Browser MCP 浏览器",
                "enabled": bool(cfg.tools.browser.enabled or edge_app_found),
                "status_label": "MCP 已启用" if cfg.tools.browser.enabled else ("本地 Edge 就绪" if edge_app_found else "HTTP 摘要可用"),
                "description": "网页正文抓取与 Microsoft Edge 打开/页面快照",
                "detail": cfg.tools.browser.mcp_url if cfg.tools.browser.enabled else "browser_fetch_summary + browser_open_edge",
            },
            {
                "id": "outlook",
                "name": "Outlook 邮件助手",
                "enabled": bool(cfg.tools.outlook.enabled),
                "status_label": "已启用" if cfg.tools.outlook.enabled else "已禁用",
                "description": "读取最近邮件并在语音二次确认后发送邮件",
                "detail": f"client_id={'已配置' if outlook_client_id_set else '未配置'} · cache={'存在' if outlook_cache_ok else '未登录'}",
            },
            {
                "id": "codex",
                "name": "Codex 代码分析",
                "enabled": codex_ready,
                "status_label": "已就绪" if codex_ready else "未检测到 CLI",
                "description": "调用本地只读 Codex CLI 分析代码与技术问题",
                "detail": codex_bin or cfg.llm.providers.codex.binary,
            },
            {
                "id": "mac_local",
                "name": "Mac Disk / Files 本机访问",
                "enabled": True,
                "status_label": "已就绪",
                "description": "受限读取 ~/Desktop, ~/Downloads, ~/Documents 与磁盘空间",
                "detail": "mac_disk_usage · mac_list_recent_files · mac_read_text_file",
            },
        ]

    def _active_model_for_provider(self) -> str:
        cfg = self._config.llm
        p = cfg.default_provider
        if p == "opencode":
            return cfg.providers.opencode.model
        if p in {"codex_api", "openai_compatible"}:
            return cfg.providers.codex_api.model
        if p == "gemini_api":
            return cfg.providers.gemini_api.model
        return cfg.providers.codex.model or "codex"

    def _set_active_model_for_provider(self, new_model: str) -> None:
        cfg = self._config.llm
        p = cfg.default_provider
        if p == "opencode":
            cfg.providers.opencode.model = new_model
        elif p in {"codex_api", "openai_compatible"}:
            cfg.providers.codex_api.model = new_model
        elif p == "gemini_api":
            cfg.providers.gemini_api.model = new_model
        else:
            cfg.providers.codex.model = new_model

    def _available_models_list(self) -> list[dict[str, str]]:
        custom = self._config.llm.available_models
        if custom:
            return [
                {"id": str(m.get("id", "")).strip(), "label": str(m.get("label") or m.get("id") or "").strip()}
                for m in custom
                if isinstance(m, dict) and str(m.get("id", "")).strip()
            ]
        prov = self._config.llm.default_provider
        if prov == "opencode":
            return list(AVAILABLE_MODELS)
        if prov in {"openai_compatible", "codex_api"}:
            return list(OPENAI_COMPAT_DEFAULT_MODELS)
        if prov == "gemini_api":
            return list(GEMINI_API_DEFAULT_MODELS)
        cur = self._active_model_for_provider()
        return [{"id": cur, "label": cur}] if cur else []

    def _build_overview_payload(self) -> dict[str, Any]:
        cfg = self._config
        current_model = self._active_model_for_provider()
        models = self._available_models_list()
        if current_model and all(m["id"] != current_model for m in models):
            models.insert(0, {"id": current_model, "label": f"{current_model} (当前)"})
        voice_name = next(
            (v.name for v in EDGE_ZH_VOICES if v.id == cfg.speaker.edge_voice),
            cfg.speaker.edge_voice,
        )
        speaker_status = (
            self._get_speaker_status()
            if self._get_speaker_status is not None
            else {
                "speaker_connected": None,
                "active_connections": 0,
                "relay_connections": 0,
                "lan_connections": 0,
                "pipeline_awake": False,
            }
        )
        return {
            "assistant_name": cfg.persona.assistant_name,
            "model": current_model,
            "default_provider": cfg.llm.default_provider,
            "available_models": models,
            "voice": cfg.speaker.edge_voice,
            "voice_name": voice_name,
            "rate": cfg.speaker.edge_rate,
            "available_voices": list_voice_profiles_dicts(),
            "tts_provider": cfg.speaker.tts_provider,
            "speaker_model": cfg.speaker.model,
            "speaker_status": speaker_status,
            "connection": build_connection_setup_plan(
                cfg,
                runtime_mode=self._runtime_connection_mode,
            ),
            "asr_provider": cfg.speech.asr_provider,
            "asr_model": cfg.speech.asr_model,
            "asr_language": cfg.speech.asr_language,
            "aec_enabled": bool(cfg.speech.aec_enabled),
            "capture_channels": cfg.speech.capture_channels,
            "wakewords": {
                "local": list(cfg.speech.local_keywords),
                "english": list(cfg.speech.en_keywords),
                "en_kws_enabled": bool(cfg.speech.en_kws_enabled),
            },
            "reminders_config": {
                "enabled": bool(cfg.reminders.enabled),
                "quiet_start_hhmm": cfg.reminders.quiet_start_hhmm,
                "quiet_end_hhmm": cfg.reminders.quiet_end_hhmm,
            },
            "toggles": {
                "reminders": bool(cfg.reminders.enabled),
                "memory": bool(cfg.memory.enabled),
                "xiaohongshu": bool(cfg.tools.xiaohongshu.enabled),
                "browser": bool(cfg.tools.browser.enabled),
                "outlook": bool(cfg.tools.outlook.enabled),
                "require_host_voiceprint": bool(cfg.tools.require_host_voiceprint_for_sensitive_tools),
            },
            "config_path": str(self._config_path) if self._config_path else "config.yaml",
            "stats": self.history_store.stats(),
            "daily_turns": self.history_store.daily_turns(days=14),
            "recent_traces": [asdict(t) for t in self.trace_store.list(limit=10)],
            "usage": read_local_opencode_usage(cfg.llm.providers.opencode.agent_home, days=14),
            "capabilities": self._build_capabilities(),
        }

    @staticmethod
    def _sanitize_voiceprint(item: dict[str, Any], fallback_id: str = "") -> dict[str, Any]:
        vp_id = str(item.get("id") or fallback_id or item.get("name") or "").strip()
        embeddings = item.get("embeddings") or item.get("embedding")
        sample_count = item.get("sample_count")
        if sample_count is None and isinstance(embeddings, list):
            sample_count = len(embeddings) if embeddings and isinstance(embeddings[0], list) else (1 if embeddings else 0)
        return {
            "id": vp_id,
            "name": str(item.get("name") or vp_id or "未命名"),
            "role": str(item.get("role") or ""),
            "capabilities": list(item.get("capabilities") or []) if isinstance(item.get("capabilities"), list) else [],
            "notes": str(item.get("notes") or ""),
            "preferred_voice": item.get("preferred_voice"),
            "sample_count": int(sample_count or 0),
            "created_at": item.get("created_at"),
            "updated_at": item.get("updated_at"),
        }

    def _read_voiceprints(self) -> list[dict[str, Any]]:
        if self._speakers_path is None:
            return self.speaker_store.list_profiles()
        if not self._speakers_path.is_file():
            return []
        try:
            raw = json.loads(self._speakers_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if isinstance(raw, list):
            return [self._sanitize_voiceprint(x) for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict):
            nested = raw.get("speakers") or raw.get("voiceprints")
            if isinstance(nested, list):
                return [self._sanitize_voiceprint(x) for x in nested if isinstance(x, dict)]
            return [
                self._sanitize_voiceprint(val, fallback_id=str(k))
                for k, val in raw.items()
                if isinstance(val, dict)
            ]
        return []

    def _delete_voiceprint(self, vp_id: str) -> bool:
        target = vp_id.strip()
        if not target:
            return False
        if self._speakers_path is None:
            return self.speaker_store.delete_profile(target)
        if not self._speakers_path.is_file():
            return False
        try:
            raw = json.loads(self._speakers_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False

        removed = False
        updated: Any = raw
        if isinstance(raw, list):
            kept = [
                x
                for x in raw
                if not (isinstance(x, dict) and (str(x.get("id") or "") == target or str(x.get("name") or "") == target))
            ]
            removed = len(kept) < len(raw)
            updated = kept
        elif isinstance(raw, dict):
            for key in ("speakers", "voiceprints"):
                if isinstance(raw.get(key), list):
                    items = raw[key]
                    kept = [
                        x
                        for x in items
                        if not (isinstance(x, dict) and (str(x.get("id") or "") == target or str(x.get("name") or "") == target))
                    ]
                    if len(kept) < len(items):
                        removed = True
                        updated = {**raw, key: kept}
                    break
            else:
                if target in raw:
                    updated = {k: v for k, v in raw.items() if k != target}
                    removed = True
                else:
                    kept_map = {
                        k: v
                        for k, v in raw.items()
                        if not (isinstance(v, dict) and (str(v.get("id") or "") == target or str(v.get("name") or "") == target))
                    }
                    if len(kept_map) < len(raw):
                        removed = True
                        updated = kept_map

        if not removed:
            return False

        tmp_path = self._speakers_path.with_suffix(".tmp")
        payload = json.dumps(updated, ensure_ascii=False, indent=2) + "\n"
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, self._speakers_path)
        os.chmod(self._speakers_path, 0o600)
        return True

    def _read_reminders(self) -> list[dict[str, Any]]:
        if self._reminders_path is None:
            return [asdict(e) for e in self.reminder_store.list_entries()]
        if not self._reminders_path.is_file():
            return []
        try:
            raw = json.loads(self._reminders_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict):
            nested = raw.get("reminders")
            if isinstance(nested, list):
                return [x for x in nested if isinstance(x, dict)]
        return []

    async def start_http_server(
        self,
        host: str = "127.0.0.1",
        port: int = 4397,
        *,
        auth_token: str | None = None,
        console_password: str | None = None,
    ) -> tuple[web.AppRunner, int]:
        """Start an in-process Streamable-HTTP MCP endpoint on `/mcp` and Web Console on `/`."""
        effective_console_password = (
            console_password if console_password is not None else self._console_password
        )
        guard = ConsoleAuthGuard(
            console_password=effective_console_password,
            mcp_auth_token=auth_token,
        )
        _check_security = guard.check_mcp_security
        _check_console_read_security = guard.check_console_read_security
        _check_console_write_security = guard.check_console_write_security

        async def handle_mcp_post(request: web.Request) -> web.Response:
            denied = _check_security(request)
            if denied is not None:
                return denied
            try:
                raw_body = await request.text()
                message = json.loads(raw_body)
            except Exception:
                err = self._error(None, -32700, "Parse error")
                return web.json_response(err, status=400)

            if not isinstance(message, dict):
                return web.json_response(self._error(None, -32600, "Invalid Request"), status=400)

            session_id = request.headers.get("Mcp-Session-Id") or uuid.uuid4().hex
            self._http_sessions.add(session_id)
            headers = {"Mcp-Session-Id": session_id}

            response = await self.handle_message(message)
            if response is None:
                return web.Response(status=202, headers=headers)
            return web.json_response(response, status=200, headers=headers)

        async def handle_mcp_get(request: web.Request) -> web.Response:
            denied = _check_security(request)
            if denied is not None:
                return denied
            return web.Response(status=405, headers={"Allow": "POST, DELETE"})

        async def handle_mcp_delete(request: web.Request) -> web.Response:
            denied = _check_security(request)
            if denied is not None:
                return denied
            session_id = request.headers.get("Mcp-Session-Id")
            if session_id:
                self._http_sessions.discard(session_id)
            return web.json_response({"closed": True}, status=200)

        async def handle_health(_request: web.Request) -> web.Response:
            return web.json_response({"ok": True, "server": SERVER_INFO})

        async def handle_console_index(_request: web.Request) -> web.Response:
            return web.Response(
                text=load_console_html(),
                content_type="text/html",
                charset="utf-8",
                headers={"Cache-Control": "no-store"},
            )

        async def handle_console_css(_request: web.Request) -> web.Response:
            return web.Response(
                text=load_console_css(),
                content_type="text/css",
                charset="utf-8",
                headers={"Cache-Control": "no-store"},
            )

        async def handle_console_js(_request: web.Request) -> web.Response:
            return web.Response(
                text=load_console_js(),
                content_type="application/javascript",
                charset="utf-8",
                headers={"Cache-Control": "no-store"},
            )

        async def handle_favicon(_request: web.Request) -> web.Response:
            return web.Response(
                text=load_favicon_svg(),
                content_type="image/svg+xml",
                charset="utf-8",
                headers={"Cache-Control": "public, max-age=86400"},
            )

        async def handle_api_auth_status(request: web.Request) -> web.Response:
            is_local = guard.is_direct_local_request(request)
            authed = guard.has_valid_console_auth(request)
            return web.json_response(
                {
                    "authenticated": authed,
                    "auth_required": not is_local,
                    "is_local": is_local,
                }
            )

        async def handle_api_login(request: web.Request) -> web.Response:
            pre_err = guard.check_login_preconditions(request)
            if pre_err is not None:
                return pre_err
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            supplied = str(body.get("password") or "").strip() if isinstance(body, dict) else ""
            ok, err_resp = guard.verify_and_record_login(request, supplied)
            if not ok and err_resp is not None:
                return err_resp
            resp = web.json_response({"authenticated": True})
            is_https = (
                request.secure
                or request.headers.get("X-Forwarded-Proto", "").lower() == "https"
            )
            resp.set_cookie(
                CONSOLE_COOKIE_NAME,
                guard.make_session_cookie(),
                max_age=7 * 86400,
                path="/",
                httponly=True,
                samesite="Lax",
                secure=is_https,
            )
            return resp

        async def handle_api_logout(_request: web.Request) -> web.Response:
            resp = web.json_response({"authenticated": False})
            resp.del_cookie(CONSOLE_COOKIE_NAME, path="/")
            return resp

        async def handle_api_overview(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            return web.json_response(self._build_overview_payload())

        async def handle_api_history_get(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            raw_limit = request.query.get("limit", "50")
            try:
                limit = max(1, min(500, int(raw_limit)))
            except ValueError:
                return web.json_response({"error": "invalid_limit", "message": "Invalid limit parameter"}, status=400)
            speaker = request.query.get("speaker", "")
            entries = self.history_store.list(limit=limit, speaker=speaker)
            return web.json_response(
                {
                    "turns": [asdict(e) for e in entries],
                    "count": len(entries),
                    "stats": self.history_store.stats(),
                }
            )

        async def handle_api_history_delete(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            cleared = self.history_store.clear()
            return web.json_response({"cleared": cleared, "stats": self.history_store.stats()})

        async def handle_api_traces_get(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            raw_limit = request.query.get("limit", "10")
            try:
                limit = max(1, min(10, int(raw_limit)))
            except ValueError:
                return web.json_response({"error": "invalid_limit", "message": "Invalid limit parameter"}, status=400)
            items = self.trace_store.list(limit=limit)
            return web.json_response({"traces": [asdict(t) for t in items], "count": len(items), "max_traces": 10})

        async def handle_api_traces_delete(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            cleared = self.trace_store.clear()
            return web.json_response({"cleared": cleared, "count": 0})

        async def handle_api_memories_get(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            q = request.query.get("q", "")
            raw_limit = request.query.get("limit", "100")
            try:
                limit = max(1, min(200, int(raw_limit)))
            except ValueError:
                limit = 100
            items = self.memory_store.search(q, limit=limit) if self._config.memory.enabled else []
            return web.json_response(
                {
                    "memories": [asdict(e) for e in items],
                    "count": len(items),
                    "enabled": bool(self._config.memory.enabled),
                }
            )

        async def handle_api_memories_post(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            if not self._config.memory.enabled:
                return web.json_response(
                    {"error": "memory_disabled", "message": "Long-term memory is disabled."},
                    status=400,
                )
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)
            try:
                key, value, category = self._parse_memory_payload(body)
                entry = self.memory_store.save(key, value, category=category)
            except (ValueError, MemorySecurityError) as exc:
                return web.json_response({"error": "memory_rejected", "message": str(exc)}, status=400)
            if self._on_memory_changed is not None:
                self._on_memory_changed()
            return web.json_response({"memory": asdict(entry)}, status=201)

        async def handle_api_memories_delete(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            mem_id = request.match_info.get("id", "").strip()
            removed = self.memory_store.forget(mem_id)
            if not removed:
                return web.json_response({"error": "not_found", "removed": False, "id": mem_id}, status=404)
            if self._on_memory_changed is not None:
                self._on_memory_changed()
            return web.json_response({"removed": True, "id": mem_id})

        async def handle_api_settings_post(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)

            has_model = "model" in body and str(body.get("model") or "").strip() != ""
            has_voice = "edge_voice" in body and str(body.get("edge_voice") or "").strip() != ""
            has_rate = "edge_rate" in body and str(body.get("edge_rate") or "").strip() != ""
            has_local_kw = "local_keywords" in body and body.get("local_keywords") is not None
            has_en_kw = "en_keywords" in body and body.get("en_keywords") is not None
            has_en_enabled = "en_kws_enabled" in body and body.get("en_kws_enabled") is not None
            if not (has_model or has_voice or has_rate or has_local_kw or has_en_kw or has_en_enabled):
                return web.json_response(
                    {
                        "error": "invalid_arguments",
                        "message": "Provide at least one setting field (model, edge_voice, edge_rate, local_keywords, en_keywords, or en_kws_enabled).",
                    },
                    status=400,
                )

            new_model = self._active_model_for_provider()
            new_voice = self._config.speaker.edge_voice
            new_rate = self._config.speaker.edge_rate
            new_local_kw = list(self._config.speech.local_keywords)
            new_en_kw = list(self._config.speech.en_keywords)
            new_en_enabled = bool(self._config.speech.en_kws_enabled)

            def _clean_kw_list(raw_val: Any, *, uppercase: bool = False) -> list[str]:
                if isinstance(raw_val, str):
                    parts = re.split(r"[,，、;\n]+", raw_val)
                elif isinstance(raw_val, list):
                    parts = [str(item) for item in raw_val]
                else:
                    raise ValueError("Keywords must be a list of strings or comma-separated string.")
                cleaned: list[str] = []
                for p in parts:
                    s = re.sub(r"\s+", " ", p.strip())
                    if not s:
                        continue
                    if len(s) > 40:
                        raise ValueError("Each wake keyword must be at most 40 characters.")
                    if uppercase:
                        s = s.upper()
                    if s not in cleaned:
                        cleaned.append(s)
                if len(cleaned) > 20:
                    raise ValueError("At most 20 wake keywords are allowed per list.")
                return cleaned

            try:
                if has_model:
                    new_model = self._validate_model_ref(
                        str(body["model"]), provider=self._config.llm.default_provider
                    )
                if has_voice:
                    new_voice = resolve_edge_voice(str(body["edge_voice"])).id
                if has_rate:
                    new_rate = normalize_edge_rate(str(body["edge_rate"]))
                if has_local_kw:
                    new_local_kw = _clean_kw_list(body["local_keywords"], uppercase=False)
                    if not new_local_kw:
                        raise ValueError("At least one Chinese/local wake keyword is required.")
                if has_en_kw:
                    new_en_kw = _clean_kw_list(body["en_keywords"], uppercase=True)
                if has_en_enabled:
                    if not isinstance(body["en_kws_enabled"], bool):
                        raise ValueError("en_kws_enabled must be a boolean.")
                    new_en_enabled = body["en_kws_enabled"]
                if (has_en_kw or has_en_enabled) and new_en_enabled and not new_en_kw:
                    raise ValueError("At least one English wake keyword is required when English KWS is enabled.")
            except ValueError as exc:
                return web.json_response({"error": "invalid_settings", "message": str(exc)}, status=400)

            should_persist = self._config_path is not None
            persisted = False
            if should_persist:
                try:
                    await asyncio.to_thread(
                        persist_runtime_settings,
                        self._config_path,
                        model=new_model if has_model else None,
                        model_provider=self._config.llm.default_provider if has_model else None,
                        edge_voice=new_voice if has_voice else None,
                        edge_rate=new_rate if has_rate else None,
                        local_keywords=new_local_kw if has_local_kw else None,
                        en_keywords=new_en_kw if has_en_kw else None,
                        en_kws_enabled=new_en_enabled if has_en_enabled else None,
                    )
                    persisted = True
                except OSError as exc:
                    return web.json_response(
                        {"error": "persist_failed", "message": f"Failed saving config.yaml: {exc}"},
                        status=500,
                    )

            if has_model:
                self._set_active_model_for_provider(new_model)
            self._config.speaker.edge_voice = new_voice
            self._config.speaker.edge_rate = new_rate
            self._config.speech.local_keywords = new_local_kw
            self._config.speech.en_keywords = new_en_kw
            self._config.speech.en_kws_enabled = new_en_enabled

            if (has_voice or has_rate) and self._on_voice_changed is not None:
                self._on_voice_changed(new_voice, new_rate)
            if has_model and self._on_model_changed is not None:
                self._on_model_changed(new_model)
            if (has_local_kw or has_en_kw or has_en_enabled) and self._on_wakewords_changed is not None:
                self._on_wakewords_changed(new_local_kw, new_en_kw, new_en_enabled)

            return web.json_response(
                {
                    "status": "updated",
                    "model": new_model,
                    "edge_voice": new_voice,
                    "edge_rate": new_rate,
                    "wakewords": {
                        "local": new_local_kw,
                        "english": new_en_kw,
                        "en_kws_enabled": new_en_enabled,
                    },
                    "persisted": persisted,
                }
            )

        async def handle_api_voiceprints_get(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            items = self._read_voiceprints()
            return web.json_response({"voiceprints": items, "count": len(items)})

        async def handle_api_voiceprints_delete(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            vp_id = request.match_info.get("id", "").strip()
            removed = self._delete_voiceprint(vp_id)
            if not removed:
                return web.json_response({"error": "not_found", "removed": False, "id": vp_id}, status=404)
            return web.json_response({"removed": True, "id": vp_id})

        async def handle_api_reminders_get(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            items = self._read_reminders()
            return web.json_response(
                {
                    "reminders": items,
                    "count": len(items),
                    "enabled": bool(self._config.reminders.enabled),
                    "quiet_start_hhmm": self._config.reminders.quiet_start_hhmm,
                    "quiet_end_hhmm": self._config.reminders.quiet_end_hhmm,
                }
            )

        async def handle_api_reminders_post(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            if not self._config.reminders.enabled:
                return web.json_response(
                    {"error": "reminders_disabled", "message": "Proactive reminders are disabled."},
                    status=400,
                )
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)

            message = str(body.get("message") or "").strip()
            kind = str(body.get("kind") or "reminder").strip()
            delay_seconds = body.get("delay_seconds")
            trigger_at_iso = body.get("trigger_at_iso")
            daily_hhmm = body.get("daily_hhmm")

            if delay_seconds is not None and delay_seconds != "":
                if isinstance(delay_seconds, bool):
                    return web.json_response(
                        {"error": "invalid_reminder", "message": "delay_seconds must be an integer."},
                        status=400,
                    )
                try:
                    delay_seconds = int(delay_seconds)
                except (TypeError, ValueError):
                    return web.json_response(
                        {"error": "invalid_reminder", "message": "delay_seconds must be an integer."},
                        status=400,
                    )
            else:
                delay_seconds = None

            if trigger_at_iso is not None:
                if not isinstance(trigger_at_iso, str):
                    return web.json_response(
                        {"error": "invalid_reminder", "message": "trigger_at_iso must be an ISO string."},
                        status=400,
                    )
                trigger_at_iso = trigger_at_iso.strip() or None

            if daily_hhmm is not None:
                if not isinstance(daily_hhmm, str):
                    return web.json_response(
                        {"error": "invalid_reminder", "message": "daily_hhmm must be HH:MM string."},
                        status=400,
                    )
                daily_hhmm = daily_hhmm.strip() or None

            try:
                entry = self.reminder_store.add(
                    message,
                    delay_seconds=delay_seconds,
                    trigger_at_iso=trigger_at_iso,
                    daily_hhmm=daily_hhmm,
                    kind=kind,
                )
            except ValueError as exc:
                return web.json_response({"error": "invalid_reminder", "message": str(exc)}, status=400)
            return web.json_response({"reminder": asdict(entry)}, status=201)

        async def handle_api_reminders_delete(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            rem_id = request.match_info.get("id", "").strip()
            removed = self.reminder_store.cancel(rem_id, exact_id=True)
            if not removed:
                return web.json_response({"error": "not_found", "removed": False, "id": rem_id}, status=404)
            return web.json_response({"removed": True, "id": rem_id, "count": removed})

        async def handle_api_capabilities_post(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)

            hhmm_re = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
            updates: dict[str, Any] = {}
            for bool_field in (
                "reminders_enabled",
                "memory_enabled",
                "xiaohongshu_enabled",
                "browser_enabled",
                "outlook_enabled",
                "require_host_voiceprint",
            ):
                if bool_field in body and body[bool_field] is not None:
                    if not isinstance(body[bool_field], bool):
                        return web.json_response(
                            {"error": "invalid_settings", "message": f"{bool_field} must be a boolean."},
                            status=400,
                        )
                    updates[bool_field] = body[bool_field]

            for time_field in ("quiet_start_hhmm", "quiet_end_hhmm"):
                if time_field in body and body[time_field] is not None:
                    val = str(body[time_field]).strip()
                    if not hhmm_re.match(val):
                        return web.json_response(
                            {"error": "invalid_settings", "message": f"{time_field} must be HH:MM (24h)."},
                            status=400,
                        )
                    updates[time_field] = val

            if not updates:
                return web.json_response(
                    {"error": "invalid_arguments", "message": "Provide at least one capability or quiet-hours field."},
                    status=400,
                )

            persisted = False
            if self._config_path is not None:
                try:
                    await asyncio.to_thread(
                        persist_runtime_settings,
                        self._config_path,
                        **updates,
                    )
                    persisted = True
                except OSError as exc:
                    return web.json_response(
                        {"error": "persist_failed", "message": f"Failed saving config.yaml: {exc}"},
                        status=500,
                    )

            if "reminders_enabled" in updates:
                self._config.reminders.enabled = updates["reminders_enabled"]
            if "quiet_start_hhmm" in updates:
                self._config.reminders.quiet_start_hhmm = updates["quiet_start_hhmm"]
            if "quiet_end_hhmm" in updates:
                self._config.reminders.quiet_end_hhmm = updates["quiet_end_hhmm"]
            if "memory_enabled" in updates:
                self._config.memory.enabled = updates["memory_enabled"]
            if "xiaohongshu_enabled" in updates:
                self._config.tools.xiaohongshu.enabled = updates["xiaohongshu_enabled"]
            if "browser_enabled" in updates:
                self._config.tools.browser.enabled = updates["browser_enabled"]
            if "outlook_enabled" in updates:
                self._config.tools.outlook.enabled = updates["outlook_enabled"]
            if "require_host_voiceprint" in updates:
                self._config.tools.require_host_voiceprint_for_sensitive_tools = updates[
                    "require_host_voiceprint"
                ]

            if (
                any(k in updates for k in ("reminders_enabled", "quiet_start_hhmm", "quiet_end_hhmm"))
                and self._on_reminders_config_changed is not None
            ):
                self._on_reminders_config_changed(
                    self._config.reminders.enabled,
                    self._config.reminders.quiet_start_hhmm,
                    self._config.reminders.quiet_end_hhmm,
                )
            if self._on_capabilities_changed is not None:
                self._on_capabilities_changed()

            return web.json_response(
                {
                    "status": "updated",
                    "persisted": persisted,
                    "reminders_config": {
                        "enabled": bool(self._config.reminders.enabled),
                        "quiet_start_hhmm": self._config.reminders.quiet_start_hhmm,
                        "quiet_end_hhmm": self._config.reminders.quiet_end_hhmm,
                    },
                    "toggles": {
                        "reminders": bool(self._config.reminders.enabled),
                        "memory": bool(self._config.memory.enabled),
                        "xiaohongshu": bool(self._config.tools.xiaohongshu.enabled),
                        "browser": bool(self._config.tools.browser.enabled),
                        "outlook": bool(self._config.tools.outlook.enabled),
                        "require_host_voiceprint": bool(
                            self._config.tools.require_host_voiceprint_for_sensitive_tools
                        ),
                    },
                    "capabilities": self._build_capabilities(),
                }
            )

        debug_ask_sem = asyncio.Semaphore(1)
        debug_tts_sem = asyncio.Semaphore(2)

        async def handle_api_connection_get(request: web.Request) -> web.Response:
            denied = _check_console_read_security(request)
            if denied is not None:
                return denied
            return web.json_response(
                build_connection_setup_plan(
                    self._config,
                    runtime_mode=self._runtime_connection_mode,
                )
            )

        async def handle_api_connection_post(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)

            cur = self._config.connection
            def _parse_int_field(key: str, default_val: int) -> int:
                raw = body.get(key)
                if raw is None or raw == "":
                    return default_val
                if isinstance(raw, bool):
                    raise ValueError(f"{key} must be an integer.")
                try:
                    return int(raw)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{key} must be an integer.") from exc

            def _parse_str_field(key: str, default_val: str) -> str:
                if key not in body:
                    return default_val
                raw = body[key]
                if raw is None:
                    return ""
                if not isinstance(raw, str):
                    raise ValueError(f"{key} must be a string.")
                return raw

            try:
                also_local_raw = body.get("relay_also_serve_local", cur.relay_also_serve_local)
                if not isinstance(also_local_raw, bool):
                    raise ValueError("relay_also_serve_local must be a boolean.")
                mode_raw = _parse_str_field("mode", cur.mode) or cur.mode
                validated = validate_connection_fields(
                    mode=mode_raw,
                    lan_host=_parse_str_field("lan_host", cur.lan_host),
                    lan_port=_parse_int_field("lan_port", cur.lan_port),
                    nas_host=_parse_str_field("nas_host", cur.nas_host),
                    nas_port=_parse_int_field("nas_port", cur.nas_port),
                    nas_console_port=_parse_int_field("nas_console_port", cur.nas_console_port),
                    nas_data_dir=_parse_str_field("nas_data_dir", cur.nas_data_dir) or cur.nas_data_dir,
                    nas_models_dir=_parse_str_field("nas_models_dir", cur.nas_models_dir) or cur.nas_models_dir,
                    nas_network_mode=_parse_str_field("nas_network_mode", cur.nas_network_mode) or cur.nas_network_mode,
                    relay_url=_parse_str_field("relay_url", cur.relay_url),
                    relay_token_env=_parse_str_field("relay_token_env", cur.relay_token_env) or cur.relay_token_env,
                    relay_also_serve_local=also_local_raw,
                    speaker_host=_parse_str_field("speaker_host", cur.speaker_host),
                )
            except ValueError as exc:
                return web.json_response({"error": "invalid_connection", "message": str(exc)}, status=400)

            persisted = False
            if self._config_path is not None:
                try:
                    await asyncio.to_thread(
                        persist_runtime_settings,
                        self._config_path,
                        connection_updates=validated,
                    )
                    persisted = True
                except OSError as exc:
                    logger.warning("Failed persisting connection settings to config.yaml: %s", exc)
                    return web.json_response(
                        {"error": "persist_failed", "message": "保存 config.yaml 失败，请检查文件权限与磁盘空间"},
                        status=500,
                    )

            for field_name, field_val in validated.items():
                setattr(self._config.connection, field_name, field_val)
            if validated["mode"] == "lan_pc":
                self._config.speaker.ws_port = validated["lan_port"]
            elif validated["mode"] == "lan_nas":
                self._config.speaker.ws_port = validated["nas_port"]

            plan = build_connection_setup_plan(
                self._config,
                runtime_mode=self._runtime_connection_mode,
            )
            return web.json_response({"status": "updated", "persisted": persisted, "connection": plan})

        push_speaker_sem = asyncio.Semaphore(1)

        async def handle_api_connection_push_speaker(request: web.Request) -> web.Response:
            from xiao_speaker_assistant.connection_modes import derive_speaker_server_url
            from xiao_speaker_assistant.voice.speaker_deployer import validate_server_url

            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            if self._on_push_speaker_target is None:
                return web.json_response(
                    {"error": "speaker_push_unavailable", "message": "当前模式不支持在线推送音箱地址"},
                    status=503,
                )
            try:
                body = await request.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)

            raw_url = body.get("server_url")
            if raw_url is None or str(raw_url).strip() == "":
                if self._config.connection.mode == "wan_relay":
                    return web.json_response(
                        {
                            "error": "relay_requires_ssh",
                            "message": "切换到跨网中继模式需要配置音箱密钥与 SSH 隧道，请使用下方 SSH 命令完成部署。",
                        },
                        status=400,
                    )
                target_url = derive_speaker_server_url(self._config.connection)
            else:
                if not isinstance(raw_url, str):
                    return web.json_response(
                        {"error": "invalid_server_url", "message": "server_url must be a string."},
                        status=400,
                    )
                target_url = raw_url.strip()

            if "<" in target_url or ">" in target_url:
                return web.json_response(
                    {"error": "invalid_server_url", "message": "请先填写实际的主机/NAS 局域网 IP 并保存"},
                    status=400,
                )
            try:
                validated_url = validate_server_url(target_url)
            except ValueError as exc:
                return web.json_response(
                    {"error": "invalid_server_url", "message": str(exc)},
                    status=400,
                )

            clear_tunnel_raw = body.get("clear_tunnel")
            if clear_tunnel_raw is None:
                clear_tunnel = self._config.connection.mode in {"lan_pc", "lan_nas"}
            elif isinstance(clear_tunnel_raw, bool):
                clear_tunnel = clear_tunnel_raw
            else:
                return web.json_response(
                    {"error": "invalid_arguments", "message": "clear_tunnel must be a boolean."},
                    status=400,
                )

            if push_speaker_sem.locked():
                return web.json_response(
                    {"error": "busy", "message": "正在向音箱推送配置，请勿重复点击"},
                    status=429,
                )

            async with push_speaker_sem:
                try:
                    res = await asyncio.wait_for(
                        self._on_push_speaker_target(validated_url, clear_tunnel),
                        timeout=15.0,
                    )
                except asyncio.TimeoutError:
                    return web.json_response(
                        {"error": "timeout", "message": "推送到音箱超时，请确认音箱在线后重试"},
                        status=504,
                    )
                except RuntimeError as exc:
                    return web.json_response(
                        {"error": "speaker_offline", "message": str(exc)},
                        status=503,
                    )
                except Exception:
                    logger.exception("Failed pushing new target URL to speaker")
                    return web.json_response(
                        {"error": "push_failed", "message": "推送音箱配置失败，请检查后端日志"},
                        status=500,
                    )
            return web.json_response(res)

        async def handle_api_debug_ask(request: web.Request) -> web.Response:
            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            if self._on_debug_ask is None:
                return web.json_response(
                    {"error": "debug_unavailable", "message": "在线调试对话尚未就绪"},
                    status=503,
                )
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)
            query = str(body.get("query") or "").strip()
            if not query:
                return web.json_response(
                    {"error": "invalid_arguments", "message": "请输入测试问题"},
                    status=400,
                )
            if len(query) > 400:
                return web.json_response(
                    {"error": "invalid_arguments", "message": "测试问题长度不能超过 400 字"},
                    status=400,
                )
            if debug_ask_sem.locked():
                return web.json_response(
                    {"error": "busy", "message": "当前已有调试对话正在执行，请稍候再试"},
                    status=429,
                )
            async with debug_ask_sem:
                t0 = time.monotonic()
                try:
                    reply = await asyncio.wait_for(self._on_debug_ask(query), timeout=45.0)
                except asyncio.TimeoutError:
                    return web.json_response(
                        {"error": "timeout", "message": "模型响应超时，请稍后再试"},
                        status=504,
                    )
                except Exception:
                    logger.exception("Web Console debug ask failed")
                    return web.json_response(
                        {"error": "debug_ask_failed", "message": "模型调用失败，请检查后端日志或稍后再试"},
                        status=500,
                    )
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
            return web.json_response(
                {
                    "query": query,
                    "reply": reply,
                    "latency_ms": latency_ms,
                    "model": self._active_model_for_provider(),
                    "provider": self._config.llm.default_provider,
                }
            )

        async def handle_api_debug_tts(request: web.Request) -> web.Response:
            from xiao_speaker_assistant.voice.tts_stream import synthesize_edge_mp3_bytes

            denied = _check_console_write_security(request)
            if denied is not None:
                return denied
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "invalid_json", "message": "Invalid JSON body"}, status=400)
            if not isinstance(body, dict):
                return web.json_response({"error": "invalid_json", "message": "Expected JSON object"}, status=400)
            text = str(body.get("text") or "").strip()
            if not text:
                return web.json_response(
                    {"error": "invalid_arguments", "message": "请输入试听文本"},
                    status=400,
                )
            if len(text) > 120:
                return web.json_response(
                    {"error": "invalid_arguments", "message": "试听文本不能超过 120 字"},
                    status=400,
                )
            raw_voice = str(body.get("voice") or self._config.speaker.edge_voice).strip()
            raw_rate = str(body.get("rate") or self._config.speaker.edge_rate).strip()
            try:
                voice_id = resolve_edge_voice(raw_voice).id
                rate = normalize_edge_rate(raw_rate)
            except ValueError as exc:
                return web.json_response(
                    {"error": "invalid_voice_or_rate", "message": str(exc)},
                    status=400,
                )
            if debug_tts_sem.locked():
                return web.json_response(
                    {"error": "busy", "message": "试听合成请求较多，请稍候再试"},
                    status=429,
                )
            async with debug_tts_sem:
                try:
                    if self._on_debug_tts is not None:
                        mp3_bytes = await asyncio.wait_for(
                            self._on_debug_tts(text, voice_id, rate),
                            timeout=20.0,
                        )
                    else:
                        mp3_bytes = await asyncio.wait_for(
                            synthesize_edge_mp3_bytes(text, voice=voice_id, rate=rate),
                            timeout=20.0,
                        )
                except asyncio.TimeoutError:
                    return web.json_response(
                        {"error": "timeout", "message": "TTS 合成超时，请稍后再试"},
                        status=504,
                    )
                except Exception as exc:
                    logger.warning("Web Console debug TTS failed: %s", exc)
                    return web.json_response(
                        {"error": "tts_failed", "message": "音色合成失败，请检查网络或稍后再试"},
                        status=502,
                    )
            return web.Response(
                body=mp3_bytes,
                content_type="audio/mpeg",
                headers={"Cache-Control": "no-store"},
            )

        app = web.Application()
        app.router.add_post("/mcp", handle_mcp_post)
        app.router.add_get("/mcp", handle_mcp_get)
        app.router.add_delete("/mcp", handle_mcp_delete)
        app.router.add_get("/health", handle_health)

        app.router.add_get("/", handle_console_index)
        app.router.add_get("/favicon.svg", handle_favicon)
        app.router.add_get("/favicon.ico", handle_favicon)
        app.router.add_get("/assets/favicon.svg", handle_favicon)
        app.router.add_get("/assets/console.css", handle_console_css)
        app.router.add_get("/assets/console.js", handle_console_js)
        app.router.add_get("/api/auth/status", handle_api_auth_status)
        app.router.add_post("/api/login", handle_api_login)
        app.router.add_post("/api/logout", handle_api_logout)
        app.router.add_get("/api/overview", handle_api_overview)
        app.router.add_get("/api/history", handle_api_history_get)
        app.router.add_delete("/api/history", handle_api_history_delete)
        app.router.add_get("/api/traces", handle_api_traces_get)
        app.router.add_delete("/api/traces", handle_api_traces_delete)
        app.router.add_get("/api/memories", handle_api_memories_get)
        app.router.add_post("/api/memories", handle_api_memories_post)
        app.router.add_delete("/api/memories/{id}", handle_api_memories_delete)
        app.router.add_post("/api/settings", handle_api_settings_post)
        app.router.add_get("/api/connection", handle_api_connection_get)
        app.router.add_post("/api/connection", handle_api_connection_post)
        app.router.add_post("/api/connection/push-speaker", handle_api_connection_push_speaker)
        app.router.add_post("/api/capabilities", handle_api_capabilities_post)
        app.router.add_post("/api/debug/ask", handle_api_debug_ask)
        app.router.add_post("/api/debug/tts", handle_api_debug_tts)
        app.router.add_get("/api/voiceprints", handle_api_voiceprints_get)
        app.router.add_delete("/api/voiceprints/{id}", handle_api_voiceprints_delete)
        app.router.add_get("/api/reminders", handle_api_reminders_get)
        app.router.add_post("/api/reminders", handle_api_reminders_post)
        app.router.add_delete("/api/reminders/{id}", handle_api_reminders_delete)

        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()

        actual_port = port
        if site._server and site._server.sockets:  # type: ignore[attr-defined]
            actual_port = int(site._server.sockets[0].getsockname()[1])  # type: ignore[attr-defined]
        logger.info("Unified HTTP MCP & Web Console listening on http://%s:%d/ (MCP at /mcp)", host, actual_port)
        return runner, actual_port

    async def serve_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        while True:
            line = await asyncio.to_thread(in_stream.readline)
            if not line:
                break
            response = await self.handle_line(line)
            if response is not None:
                out_stream.write(response + "\n")
                out_stream.flush()
