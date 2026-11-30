"""CLI entrypoint for Xiao Speaker Assistant."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import secrets
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from xiao_speaker_assistant.config import AppConfig, load_config, read_env_secret
from xiao_speaker_assistant.config_watcher import ConfigWatcher
from xiao_speaker_assistant.llm import LLMRouter, ToolDefinition
from xiao_speaker_assistant.llm.openai_bridge import OpenAIBridgeServer
from xiao_speaker_assistant.llm.opencode_server import (
    load_or_create_console_password,
    load_or_create_mcp_token,
)
from xiao_speaker_assistant.llm.router import resolve_binary
from xiao_speaker_assistant.tools import (
    CURRENT_TURN_TRACE,
    ConfirmationStore,
    ConversationHistoryStore,
    HttpMcpClient,
    McpServer,
    MemoryStore,
    OutlookClient,
    PendingEmailDraft,
    ReminderEntry,
    ReminderScheduler,
    ReminderStore,
    TurnTraceStore,
    is_cancel_utterance,
    is_confirm_utterance,
)
from xiao_speaker_assistant.voice import (
    CURRENT_SPEAKER,
    SpeakerGateway,
    SpeakerProfileStore,
    run_with_relay,
)
from xiao_speaker_assistant.voice.models_setup import (
    download_models,
    find_english_kws_dir,
    find_paraformer_dir,
    find_sense_voice_dir,
)


def build_tool_registry(
    config: AppConfig,
    confirmation_store: ConfirmationStore | None = None,
) -> tuple[list[ToolDefinition], dict[str, Any]]:
    tools: list[ToolDefinition] = []
    clients: dict[str, Any] = {}
    if confirmation_store is not None:
        clients["confirmations"] = confirmation_store

    if config.tools.outlook.enabled and read_env_secret(config.tools.outlook.client_id_env):
        outlook = OutlookClient(config.tools.outlook)
        clients["outlook"] = outlook
        tools.extend(
            [
                ToolDefinition(
                    name="outlook_list_emails",
                    description="读取最近的 Outlook 邮件标题、发件人和摘要",
                    parameters={
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer", "default": 5},
                            "unread_only": {"type": "boolean", "default": False},
                        },
                    },
                ),
                ToolDefinition(
                    name="outlook_prepare_email",
                    description="准备 Outlook 邮件草稿并请求用户语音确认发送",
                    parameters={
                        "type": "object",
                        "properties": {
                            "to": {"type": "string"},
                            "subject": {"type": "string"},
                            "body": {"type": "string"},
                        },
                        "required": ["to", "subject", "body"],
                    },
                ),
            ]
        )

    if config.tools.xiaohongshu.enabled:
        clients["xiaohongshu"] = HttpMcpClient(config.tools.xiaohongshu.mcp_url)
        tools.append(
            ToolDefinition(
                name="xiaohongshu_search",
                description="在小红书搜索笔记并返回标题与摘要",
                parameters={
                    "type": "object",
                    "properties": {"keyword": {"type": "string"}},
                    "required": ["keyword"],
                },
            )
        )

    return tools, clients


async def execute_tool(
    clients: dict[str, Any],
    name: str,
    args: dict[str, Any],
    *,
    require_host_voiceprint: bool = False,
) -> str:
    if require_host_voiceprint and name in {
        "outlook_list_emails",
        "outlook_prepare_email",
        "outlook_send_email",
    }:
        spk = CURRENT_SPEAKER.get()
        if not McpServer.is_host_speaker(spk):
            who = f"{spk.name} ({spk.role})" if spk is not None else "未识别声纹"
            return json.dumps(
                {
                    "error": "host_voiceprint_required",
                    "tool": name,
                    "speaker": who,
                    "message": (
                        f"已开启敏感工具主人声纹鉴权，当前说话人（{who}）无权调用 {name}。"
                    ),
                },
                ensure_ascii=False,
            )
    if name == "outlook_list_emails":
        outlook: OutlookClient = clients["outlook"]
        items = await outlook.list_recent_emails(
            limit=int(args.get("limit", 5)),
            unread_only=bool(args.get("unread_only", False)),
        )
        return json.dumps(items, ensure_ascii=False)
    if name in {"outlook_prepare_email", "outlook_send_email"}:
        outlook = clients["outlook"]
        store: ConfirmationStore | None = clients.get("confirmations")
        draft = PendingEmailDraft(
            to=args["to"],
            subject=args["subject"],
            body=args["body"],
            confirmed=False,
        )
        if store is not None and outlook._config.require_voice_confirmation_for_send:
            store.set_pending(draft)
        elif not outlook._config.require_voice_confirmation_for_send:
            draft = PendingEmailDraft(
                to=args["to"],
                subject=args["subject"],
                body=args["body"],
                confirmed=True,
            )
        return await outlook.send_email(draft)
    if name == "xiaohongshu_search":
        mcp: HttpMcpClient = clients["xiaohongshu"]
        res = await mcp.call_tool("search_feeds", {"keyword": args["keyword"]})
        return json.dumps(res, ensure_ascii=False)
    raise ValueError(f"Unknown tool: {name}")


def _check_http_reachable(url: str) -> tuple[bool, str]:
    try:
        resp = httpx.get(url, timeout=1.5)
        return True, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def cmd_init(config_path: str | Path | None = None, *, force: bool = False) -> int:
    """Create a ready-to-edit config.yaml from config.example.yaml if missing."""
    target = Path(config_path) if config_path else Path("config.yaml")
    if target.exists() and not force:
        print(f"Config already exists: {target.resolve()} (pass --force to overwrite)")
        return 0
    example = Path(__file__).resolve().parent.parent.parent / "config.example.yaml"
    if example.is_file():
        payload = example.read_text(encoding="utf-8")
    else:
        import yaml

        payload = yaml.safe_dump(AppConfig().model_dump(mode="json"), allow_unicode=True, sort_keys=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload, encoding="utf-8")
    print(f"Created {target.resolve()}")
    print("Next steps:")
    print("  1. Edit config.yaml (choose `openai_compatible`, `gemini_api`, or `opencode` under `llm.default_provider`).")
    print("  2. Export your API key if using cloud LLM (e.g. `export OPENAI_API_KEY=...` or `GEMINI_API_KEY=...`).")
    print("  3. Run `uv run xsa download-models && uv run xsa doctor`.")
    print("  4. Start gateway + Web Console: `uv run xsa serve` (open http://127.0.0.1:4397/).")
    return 0


def cmd_doctor(config: AppConfig) -> int:
    print("Xiao Speaker Assistant configuration check:")
    print(
        f"  Connection mode:  {config.connection.mode} "
        f"(lan={config.connection.lan_host or 'auto'}:{config.connection.lan_port}, "
        f"nas={config.connection.nas_host or 'unset'}:{config.connection.nas_port}, "
        f"relay={config.connection.relay_url or 'unset'})"
    )
    print(f"  Speaker model:    {config.speaker.model} (ws://{config.speaker.ws_host}:{config.speaker.ws_port})")
    print(f"  TTS provider:     {config.speaker.tts_provider} ({config.speaker.tts_sample_rate} Hz)")
    print(
        f"  Speech pipeline:  {config.speech.asr_provider} / {config.speech.asr_model} "
        f"(pcm={config.speech.capture_pcm}, ch={config.speech.capture_channels}, aec={config.speech.aec_enabled})"
    )
    print(f"  Default provider: {config.llm.default_provider}")

    active_provider = config.llm.default_provider
    if active_provider == "opencode":
        cli_checks = [
            ("opencode CLI", config.llm.providers.opencode.binary),
            ("ffmpeg (edge-tts PCM)", "ffmpeg"),
        ]
    elif active_provider == "codex":
        cli_checks = [
            ("codex CLI", config.llm.providers.codex.binary),
            ("ffmpeg (edge-tts PCM)", "ffmpeg"),
        ]
    else:
        cli_checks = [("ffmpeg (edge-tts PCM)", "ffmpeg")]

    for label, binary in cli_checks:
        try:
            path = resolve_binary(binary)
            extra = ""
            if binary == config.llm.providers.opencode.binary:
                ver = subprocess.run(
                    [path, "--version"], capture_output=True, text=True, timeout=5, check=False
                )
                if ver.returncode == 0 and ver.stdout.strip():
                    extra = f" ({ver.stdout.strip()})"
            print(f"  [OK] {label}: {path}{extra}")
        except RuntimeError:
            print(f"  [MISSING] {label}: {binary}")

    if active_provider in {"codex_api", "openai_compatible"}:
        oai_cfg = config.llm.providers.codex_api
        key_ok = bool(read_env_secret(oai_cfg.api_key_env))
        tag = "OK" if key_ok else "MISSING"
        print(
            f"  [{tag}] OpenAI-compatible API: base_url={oai_cfg.base_url}, "
            f"model={oai_cfg.model}, env={oai_cfg.api_key_env}"
        )
    elif active_provider == "gemini_api":
        gem_cfg = config.llm.providers.gemini_api
        key_ok = bool(read_env_secret(gem_cfg.api_key_env))
        tag = "OK" if key_ok else "MISSING"
        print(f"  [{tag}] Gemini API: model={gem_cfg.model}, env={gem_cfg.api_key_env}")

    if config.speech.asr_provider == "sense_voice":
        models_dir = Path(config.speech.models_dir).expanduser()
        required_files = ["silero_vad.onnx", "tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx"]
        missing_models = [f for f in required_files if not (models_dir / f).is_file()]
        if config.speech.asr_model == "paraformer":
            try:
                find_paraformer_dir(models_dir)
            except FileNotFoundError:
                missing_models.append("paraformer/model.int8.onnx")
        elif config.speech.asr_model == "sense_voice":
            try:
                find_sense_voice_dir(models_dir)
            except FileNotFoundError:
                missing_models.append("sense-voice/model.int8.onnx")
        elif config.speech.asr_model == "doubao_flash":
            db_ok = bool(read_env_secret("DOUBAO_ASR_APP_KEY") and read_env_secret("DOUBAO_ASR_ACCESS_KEY"))
            print(f"  [{'OK' if db_ok else 'MISSING'}] Doubao Flash ASR env (DOUBAO_ASR_APP_KEY / DOUBAO_ASR_ACCESS_KEY)")
        elif config.speech.asr_model == "openai_whisper":
            w_env = config.speech.whisper_api_key_env or "OPENAI_API_KEY"
            w_ok = bool(read_env_secret(w_env))
            print(f"  [{'OK' if w_ok else 'MISSING'}] Whisper ASR env ({w_env})")
        if missing_models:
            print(f"  [MISSING] Speech models in {models_dir}: {', '.join(missing_models)}")
        else:
            en_dir = find_english_kws_dir(models_dir) if config.speech.en_kws_enabled else None
            en_status = f"enabled ({en_dir.name})" if en_dir else "not installed (ASR fallback)"
            print(f"  [OK] Speech models ready in {models_dir} (en_kws={en_status}, lang={config.speech.asr_language})")
    else:
        print("  [OK] Speech models: not required for asr_provider=xiaoai_asr")

    print(f"  Active model:     {_resolve_active_model(config)}")
    if active_provider == "opencode":
        print(f"  OpenCode V2 URL:  {config.llm.providers.opencode.server_url}")
        print(f"  OpenCode home:    {config.llm.providers.opencode.agent_home}")
    print(f"  Unified MCP HTTP: http://127.0.0.1:{config.tools.mcp_http_port}/mcp")

    client_id_present = bool(read_env_secret(config.tools.outlook.client_id_env))
    cache_path = Path(config.tools.outlook.token_cache_file).expanduser()
    cache_status = "missing"
    if cache_path.exists():
        mode = stat.S_IMODE(cache_path.stat().st_mode)
        cache_status = f"present (mode={oct(mode)})"
    print(
        f"  Outlook tool:     {'enabled' if config.tools.outlook.enabled else 'disabled'} "
        f"(client_id={'set' if client_id_present else 'unset'}, cache={cache_path} [{cache_status}])"
    )

    xhs_bin = shutil.which("xiaohongshu-mcp") is not None or Path(
        "~/.local/bin/xiaohongshu-mcp-darwin-arm64"
    ).expanduser().is_file()
    if config.tools.xiaohongshu.enabled:
        ok, detail = _check_http_reachable(config.tools.xiaohongshu.mcp_url)
        tag = "OK" if ok else "UNREACHABLE"
        print(f"  Xiaohongshu MCP:  [{tag}] {config.tools.xiaohongshu.mcp_url} ({detail}, bin={'found' if xhs_bin else 'missing'})")
    else:
        print(f"  Xiaohongshu MCP:  disabled ({config.tools.xiaohongshu.mcp_url}, bin={'found' if xhs_bin else 'missing'})")

    edge_exists = Path("/Applications/Microsoft Edge.app").exists() or shutil.which("msedge") is not None
    npx_found = shutil.which("npx") is not None
    print(
        f"  Browser / Edge:   mcp={'enabled' if config.tools.browser.enabled else 'disabled'}, "
        f"edge_app={'found' if edge_exists else 'not found'}, npx={'found' if npx_found else 'missing'}"
    )
    agent_home = Path(config.llm.providers.opencode.agent_home).expanduser().resolve()
    console_pw_file = agent_home / "console.token"
    print(
        f"  Web Console:      http://127.0.0.1:{config.tools.mcp_http_port}/ "
        f"(remote password: XSA_CONSOLE_PASSWORD or {console_pw_file})"
    )
    return 0


def _resolve_active_model(config: AppConfig, provider_override: str | None = None) -> str:
    chosen = provider_override or config.llm.default_provider
    if chosen == "opencode":
        return config.llm.providers.opencode.model
    if chosen == "codex":
        return config.llm.providers.codex.model or "codex"
    if chosen in {"codex_api", "openai_compatible"}:
        return config.llm.providers.codex_api.model
    if chosen == "gemini_api":
        return config.llm.providers.gemini_api.model
    return chosen


async def _serve_async(config: AppConfig, args: argparse.Namespace) -> None:
    if getattr(args, "provider", None):
        config.llm.default_provider = args.provider
    active_config = config
    confirmations = ConfirmationStore()
    memory_store = MemoryStore(active_config.memory.file_path)
    reminder_store = ReminderStore(active_config.reminders.file_path)
    speaker_store = SpeakerProfileStore(active_config.speech.speaker_profiles_file)
    history_store = ConversationHistoryStore()
    trace_store = TurnTraceStore()
    agent_home = Path(active_config.llm.providers.opencode.agent_home).expanduser().resolve()
    mcp_token = load_or_create_mcp_token(agent_home)
    console_password = load_or_create_console_password(agent_home)

    router: LLMRouter | None = None
    gateway: SpeakerGateway | None = None
    bridge: OpenAIBridgeServer | None = None
    scheduler: ReminderScheduler | None = None

    def on_voice_changed(voice: str, rate: str) -> None:
        active_config.speaker.edge_voice = voice
        active_config.speaker.edge_rate = rate
        if gateway is not None:
            gateway.apply_voice_change(voice, rate)
        if bridge is not None:
            bridge._speaker_config.edge_voice = voice
            bridge._speaker_config.edge_rate = rate

    def on_model_changed(new_model: str) -> None:
        prov = active_config.llm.default_provider
        if prov == "opencode":
            active_config.llm.providers.opencode.model = new_model
        elif prov in {"codex_api", "openai_compatible"}:
            active_config.llm.providers.codex_api.model = new_model
        elif prov == "gemini_api":
            active_config.llm.providers.gemini_api.model = new_model
        elif prov == "codex":
            active_config.llm.providers.codex.model = new_model
        if router is not None:
            router.reload_runtime_config(active_config)
            router.opencode_session_id = None

    def on_wakewords_changed(
        local_kw: list[str], en_kw: list[str], en_enabled: bool
    ) -> None:
        active_config.speech.local_keywords = list(local_kw)
        active_config.speech.en_keywords = list(en_kw)
        active_config.speech.en_kws_enabled = bool(en_enabled)
        if gateway is not None:
            snapshot = active_config.model_copy(deep=True)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                gateway.reload_config(snapshot)
            else:
                loop.create_task(asyncio.to_thread(gateway.reload_config, snapshot))

    def on_reminders_config_changed(enabled: bool, quiet_start: str, quiet_end: str) -> None:
        nonlocal scheduler
        active_config.reminders.enabled = enabled
        active_config.reminders.quiet_start_hhmm = quiet_start
        active_config.reminders.quiet_end_hhmm = quiet_end
        if scheduler is not None:
            scheduler.enabled = enabled
            scheduler.quiet_start_hhmm = quiet_start
            scheduler.quiet_end_hhmm = quiet_end
        elif enabled and args.command != "openai-bridge":
            scheduler = ReminderScheduler(
                reminder_store,
                deliver_proactive_reminder,
                quiet_start_hhmm=quiet_start,
                quiet_end_hhmm=quiet_end,
                enabled=enabled,
            )
            scheduler.start()

    def on_capabilities_changed() -> None:
        nonlocal tools, clients, outlook_client
        # Keep active_config synced with mcp_server._config even if reloaded from separate snapshots.
        active_config.reminders.enabled = mcp_server._config.reminders.enabled
        active_config.reminders.quiet_start_hhmm = mcp_server._config.reminders.quiet_start_hhmm
        active_config.reminders.quiet_end_hhmm = mcp_server._config.reminders.quiet_end_hhmm
        active_config.memory.enabled = mcp_server._config.memory.enabled
        active_config.tools.xiaohongshu.enabled = mcp_server._config.tools.xiaohongshu.enabled
        active_config.tools.browser.enabled = mcp_server._config.tools.browser.enabled
        active_config.tools.outlook.enabled = mcp_server._config.tools.outlook.enabled
        active_config.tools.require_host_voiceprint_for_sensitive_tools = (
            mcp_server._config.tools.require_host_voiceprint_for_sensitive_tools
        )
        mcp_server.reload_config(active_config)
        tools, clients = build_tool_registry(active_config, confirmation_store=confirmations)
        outlook_client = clients.get("outlook") or OutlookClient(active_config.tools.outlook)
        if router is not None:
            router.reload_runtime_config(active_config)

    effective_config_path: str | Path | None = getattr(args, "config", None)
    if effective_config_path is None and Path("config.yaml").is_file():
        effective_config_path = Path("config.yaml").resolve()

    cli_mode = getattr(args, "mode", None)
    cli_relay = getattr(args, "relay", None)
    is_serve_cmd = getattr(args, "command", None) == "serve"
    if is_serve_cmd:
        if cli_mode:
            active_config.connection.mode = cli_mode
        elif cli_relay:
            active_config.connection.mode = "wan_relay"
        if cli_relay:
            active_config.connection.relay_url = cli_relay
    effective_mode = active_config.connection.mode
    effective_relay_url = cli_relay or (
        active_config.connection.relay_url.strip() if (is_serve_cmd and effective_mode == "wan_relay") else ""
    )
    effective_relay_token_env = (
        getattr(args, "relay_token_env", None)
        or active_config.connection.relay_token_env
        or "XSA_RELAY_TOKEN"
    )
    if is_serve_cmd and effective_mode == "wan_relay" and not effective_relay_url:
        raise ValueError(
            "Connection mode is 'wan_relay' but no relay URL was configured. "
            "Set `connection.relay_url` in config.yaml or pass `--relay wss://...`."
        )
    # Preserve legacy `speaker.ws_port` overrides when `connection.lan_port`/`nas_port` wasn't explicitly set.
    if is_serve_cmd and not getattr(args, "port", None):
        has_custom_ws_port = "ws_port" in active_config.speaker.model_fields_set
        if effective_mode == "lan_pc" and (
            "lan_port" in active_config.connection.model_fields_set or not has_custom_ws_port
        ):
            active_config.speaker.ws_port = active_config.connection.lan_port
        elif effective_mode == "lan_nas" and (
            "nas_port" in active_config.connection.model_fields_set or not has_custom_ws_port
        ):
            active_config.speaker.ws_port = active_config.connection.nas_port

    mcp_server = McpServer(
        active_config,
        confirmation_store=confirmations,
        memory_store=memory_store,
        reminder_store=reminder_store,
        speaker_store=speaker_store,
        history_store=history_store,
        trace_store=trace_store,
        console_password=console_password,
        on_memory_changed=lambda: router.sync_agent_home() if router is not None else None,
        on_voice_changed=on_voice_changed,
        on_model_changed=on_model_changed,
        on_wakewords_changed=on_wakewords_changed,
        on_reminders_config_changed=on_reminders_config_changed,
        on_capabilities_changed=on_capabilities_changed,
        runtime_connection_mode=effective_mode,
        get_speaker_status=lambda: gateway.get_runtime_status() if gateway is not None else {
            "speaker_connected": False,
            "active_connections": 0,
            "relay_connections": 0,
            "lan_connections": 0,
            "pipeline_awake": False,
        },
        config_path=effective_config_path,
        include_local_tools=True,
    )
    default_mcp_host = "0.0.0.0" if (is_serve_cmd and effective_mode == "lan_nas") else "127.0.0.1"
    mcp_bind_host = getattr(args, "mcp_host", None) or read_env_secret("XSA_MCP_HOST") or default_mcp_host
    mcp_bind_port = getattr(args, "mcp_port", None) or active_config.tools.mcp_http_port
    mcp_runner, mcp_port = await mcp_server.start_http_server(
        host=mcp_bind_host,
        port=mcp_bind_port,
        auth_token=mcp_token,
    )
    mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"

    router = LLMRouter(
        active_config.llm,
        mcp_url=mcp_url,
        mcp_auth_token=mcp_token,
        persona=active_config.persona,
        memory_store=memory_store,
        memory_enabled=active_config.memory.enabled,
        memory_max_items=active_config.memory.max_prompt_items,
    )
    effective_provider = args.provider or active_config.llm.default_provider
    if effective_provider == "opencode":
        await router.start(mcp_url=mcp_url, mcp_auth_token=mcp_token)

    async def _build_in_process_mcp_tools() -> list[ToolDefinition]:
        raw_tools = await mcp_server.get_tool_definitions_for_llm()
        return [
            ToolDefinition(
                name=str(t["name"]),
                description=str(t.get("description") or ""),
                parameters=t.get("inputSchema") if isinstance(t.get("inputSchema"), dict) else {"type": "object", "properties": {}},
            )
            for t in raw_tools
        ]

    tools, clients = build_tool_registry(active_config, confirmation_store=confirmations)
    outlook_client = clients.get("outlook") or OutlookClient(active_config.tools.outlook)

    async def apply_hot_reload(new_cfg: AppConfig) -> None:
        nonlocal active_config, tools, clients, outlook_client, scheduler
        prev_model = active_config.llm.providers.opencode.model
        if getattr(args, "host", None):
            new_cfg.speaker.ws_host = args.host
        if getattr(args, "port", None):
            new_cfg.speaker.ws_port = args.port
        if getattr(args, "asr", None):
            new_cfg.speech.asr_provider = args.asr
        if getattr(args, "asr_model", None):
            new_cfg.speech.asr_model = args.asr_model
        if getattr(args, "provider", None):
            new_cfg.llm.default_provider = args.provider
        active_config = new_cfg
        mcp_server.reload_config(new_cfg)
        await asyncio.to_thread(router.reload_runtime_config, new_cfg)
        if new_cfg.llm.providers.opencode.model != prev_model:
            router.opencode_session_id = None
        if gateway is not None:
            await asyncio.to_thread(gateway.reload_config, new_cfg)
        if scheduler is not None:
            scheduler.enabled = new_cfg.reminders.enabled
            scheduler.quiet_start_hhmm = new_cfg.reminders.quiet_start_hhmm
            scheduler.quiet_end_hhmm = new_cfg.reminders.quiet_end_hhmm
        elif new_cfg.reminders.enabled and args.command != "openai-bridge":
            scheduler = ReminderScheduler(
                reminder_store,
                deliver_proactive_reminder,
                quiet_start_hhmm=new_cfg.reminders.quiet_start_hhmm,
                quiet_end_hhmm=new_cfg.reminders.quiet_end_hhmm,
                enabled=True,
            )
            scheduler.start()
        if bridge is not None:
            bridge._speaker_config = new_cfg.speaker
        tools, clients = build_tool_registry(new_cfg, confirmation_store=confirmations)
        outlook_client = clients.get("outlook") or OutlookClient(new_cfg.tools.outlook)

    watcher = ConfigWatcher(getattr(args, "config", None), apply_hot_reload)
    watcher.start()

    history_source = "bridge" if args.command == "openai-bridge" else "voice"

    def _record_turn(
        query: str,
        reply: str,
        started_at: float,
        *,
        source_override: str | None = None,
    ) -> None:
        latency_ms = round((time.monotonic() - started_at) * 1000.0, 1)
        spk = CURRENT_SPEAKER.get()
        active_model = _resolve_active_model(active_config, args.provider)
        turn_source = source_override or history_source
        history_store.record(
            query=query,
            reply=reply,
            latency_ms=latency_ms,
            model=active_model,
            voice=active_config.speaker.edge_voice,
            speaker_name=spk.name if spk is not None else ("控制台调试" if source_override == "console_debug" else "未知"),
            speaker_role=spk.role if spk is not None else "",
            source=turn_source,
        )
        # If invoked outside SpeakerGateway (e.g. openai-bridge / console_debug), still persist a bounded trace.
        if CURRENT_TURN_TRACE.get() is None:
            trace_store.record(
                query=query,
                reply=reply,
                breakdown_ms={"llm_total_ms": latency_ms, "total_ms": latency_ms},
                model=active_model,
                voice=active_config.speaker.edge_voice,
                speaker_name=spk.name if spk is not None else ("控制台调试" if source_override == "console_debug" else "未知"),
                speaker_role=spk.role if spk is not None else "",
                transport=turn_source,
                sample_rate=active_config.speaker.tts_sample_rate,
                sentence_count=1 if reply.strip() else 0,
                status="ok",
            )
        else:
            CURRENT_TURN_TRACE.get().model = active_model  # type: ignore[union-attr]

    async def handle_query(query: str) -> str:
        t0 = time.monotonic()
        spk = CURRENT_SPEAKER.get()
        if confirmations.peek() is not None:
            if is_confirm_utterance(query):
                if active_config.tools.require_host_voiceprint_for_sensitive_tools and not McpServer.is_host_speaker(
                    spk
                ):
                    reply = "已开启主人声纹鉴权，需要主人本人语音确认才能发送邮件。"
                    _record_turn(query, reply, t0)
                    return reply
                draft = confirmations.confirm_and_pop()
                if draft is not None:
                    await outlook_client.send_email(draft)
                    reply = f"好的，已发送邮件给 {draft.to}。"
                    _record_turn(query, reply, t0)
                    return reply
            elif is_cancel_utterance(query):
                confirmations.clear()
                reply = "好的，已取消发送邮件。"
                _record_turn(query, reply, t0)
                return reply

        turn_id = mcp_server.begin_voice_turn(spk)
        try:
            chosen_prov = args.provider or active_config.llm.default_provider
            llm_tools = (
                await _build_in_process_mcp_tools()
                if chosen_prov in {"codex_api", "openai_compatible", "gemini_api"}
                else tools
            )
            llm_executor = (
                mcp_server.execute_tool_in_process
                if chosen_prov in {"codex_api", "openai_compatible", "gemini_api"}
                else (
                    lambda name, t_args: execute_tool(
                        clients,
                        name,
                        t_args,
                        require_host_voiceprint=active_config.tools.require_host_voiceprint_for_sensitive_tools,
                    )
                )
            )
            reply = await router.ask(
                query,
                provider=args.provider,
                tools=llm_tools,
                executor=llm_executor,
                speaker_context=spk.format_context_prefix() if spk is not None else None,
            )
        finally:
            mcp_server.end_voice_turn(turn_id)
        _record_turn(query, reply, t0)
        return reply

    async def handle_debug_ask(query: str) -> str:
        """Isolated Web Console test bench query: skips voice email confirmations & tags source=`console_debug`."""
        t0 = time.monotonic()
        chosen_prov = args.provider or active_config.llm.default_provider
        llm_tools = (
            await _build_in_process_mcp_tools()
            if chosen_prov in {"codex_api", "openai_compatible", "gemini_api"}
            else tools
        )
        llm_executor = (
            mcp_server.execute_tool_in_process
            if chosen_prov in {"codex_api", "openai_compatible", "gemini_api"}
            else (
                lambda name, t_args: execute_tool(
                    clients,
                    name,
                    t_args,
                    require_host_voiceprint=active_config.tools.require_host_voiceprint_for_sensitive_tools,
                )
            )
        )
        reply = await router.ask(
            query,
            provider=args.provider,
            tools=llm_tools,
            executor=llm_executor,
        )
        _record_turn(query, reply, t0, source_override="console_debug")
        return reply

    mcp_server.set_debug_ask_handler(handle_debug_ask)

    async def stream_query(query: str):
        t0 = time.monotonic()
        spk = CURRENT_SPEAKER.get()
        if confirmations.peek() is not None:
            if is_confirm_utterance(query):
                if active_config.tools.require_host_voiceprint_for_sensitive_tools and not McpServer.is_host_speaker(
                    spk
                ):
                    reply = "已开启主人声纹鉴权，需要主人本人语音确认才能发送邮件。"
                    _record_turn(query, reply, t0)
                    yield reply
                    return
                draft = confirmations.confirm_and_pop()
                if draft is not None:
                    await outlook_client.send_email(draft)
                    reply = f"好的，已发送邮件给 {draft.to}。"
                    _record_turn(query, reply, t0)
                    yield reply
                    return
            elif is_cancel_utterance(query):
                confirmations.clear()
                reply = "好的，已取消发送邮件。"
                _record_turn(query, reply, t0)
                yield reply
                return

        chunks: list[str] = []
        completed = False
        turn_id = mcp_server.begin_voice_turn(spk)
        try:
            chosen_prov = args.provider or active_config.llm.default_provider
            llm_tools = (
                await _build_in_process_mcp_tools()
                if chosen_prov in {"codex_api", "openai_compatible", "gemini_api"}
                else tools
            )
            llm_executor = (
                mcp_server.execute_tool_in_process
                if chosen_prov in {"codex_api", "openai_compatible", "gemini_api"}
                else (
                    lambda name, t_args: execute_tool(
                        clients,
                        name,
                        t_args,
                        require_host_voiceprint=active_config.tools.require_host_voiceprint_for_sensitive_tools,
                    )
                )
            )
            async for sentence in router.stream_ask(
                query,
                provider=args.provider,
                tools=llm_tools,
                executor=llm_executor,
                speaker_context=spk.format_context_prefix() if spk is not None else None,
            ):
                chunks.append(sentence)
                yield sentence
            completed = True
        finally:
            mcp_server.end_voice_turn(turn_id)
            if completed and chunks:
                _record_turn(query, "".join(chunks), t0)

    def reset_all() -> None:
        router.reset_session()
        confirmations.clear()

    async def deliver_proactive_reminder(entry: ReminderEntry) -> bool:
        if not mcp_server._config.reminders.enabled:
            return False
        if gateway is None or not gateway.has_idle_speaker():
            return False
        if entry.kind == "morning_briefing":
            default_city = active_config.persona.default_city.strip() or "北京"
            briefing_prompt = (
                f"现在到了每日早报时间，主题是“{entry.message}”。"
                f"请先查一下用户常住城市（若记忆里没有则查{default_city}）今天的天气，"
                "再列出今天已设置的待办提醒；如果配置了 Outlook 则顺便简要汇报未读重要邮件。"
                "整理成一段不超过150字的口语早报。"
            )
            text = await handle_query(briefing_prompt)
        else:
            text = f"提醒时间到：{entry.message}"
        return await gateway.proactive_speak(text)

    if config.reminders.enabled and args.command != "openai-bridge":
        scheduler = ReminderScheduler(
            reminder_store,
            deliver_proactive_reminder,
            quiet_start_hhmm=config.reminders.quiet_start_hhmm,
            quiet_end_hhmm=config.reminders.quiet_end_hhmm,
        )
        scheduler.start()

    try:
        if args.command == "openai-bridge":
            bridge = OpenAIBridgeServer(
                ask_fn=handle_query,
                speaker_config=config.speaker,
                stream_fn=stream_query,
                on_reset=reset_all,
                auth_token=read_env_secret(args.token_env) if getattr(args, "token_env", None) else None,
            )
            bridge_runner, _ = await bridge.start(host=args.host, port=args.port)
            try:
                await asyncio.Future()
            finally:
                await bridge_runner.cleanup()
            return
        gateway = SpeakerGateway(
            active_config,
            on_query=handle_query,
            on_stream_query=stream_query,
            on_session_reset=reset_all,
            speaker_store=speaker_store,
            trace_store=trace_store,
        )
        mcp_server.set_push_speaker_target_handler(
            lambda url, clear_tunnel: gateway.switch_speaker_endpoint(url, clear_tunnel=clear_tunnel)
        )
        if effective_mode == "wan_relay" and effective_relay_url:
            await run_with_relay(
                active_config,
                on_query=handle_query,
                relay_url=effective_relay_url,
                gateway=gateway,
                on_stream_query=stream_query,
                on_session_reset=reset_all,
                token_env=effective_relay_token_env,
                also_serve_local=bool(active_config.connection.relay_also_serve_local),
                console_local_url=f"http://127.0.0.1:{mcp_port}",
            )
        else:
            await gateway.serve_forever()
    finally:
        if scheduler is not None:
            await scheduler.stop()
        await watcher.stop()
        await router.close()
        await mcp_runner.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="xsa", description="Xiao Speaker Assistant CLI")
    parser.add_argument("--config", help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    init_p = sub.add_parser("init", help="Generate starter config.yaml from config.example.yaml")
    init_p.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    init_p.add_argument("--force", action="store_true", help="Overwrite existing config.yaml")
    doctor_p = sub.add_parser("doctor", help="Check config and local CLI backends")
    doctor_p.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    sub.add_parser("outlook-login", help="Sign in to Outlook using device code + private file cache")
    dl_p = sub.add_parser("download-models", help="Download VAD + KWS + SenseVoice models for `Hi Nomi` wakeup")
    dl_p.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    sub.add_parser(
        "mcp-server",
        help="Run stdio JSON-RPC 2.0 MCP server for Outlook, Codex, Xiaohongshu, Browser, and Mac tools",
    )

    ask_p = sub.add_parser("ask", help="Test a single question via configured LLM provider")
    ask_p.add_argument("prompt", help="Question text")
    ask_p.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    ask_p.add_argument("--provider", choices=["opencode", "codex", "codex_api", "openai_compatible", "gemini_api"])

    serve_p = sub.add_parser("serve", help="Run the speaker WebSocket gateway")
    serve_p.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    serve_p.add_argument(
        "--mode",
        choices=["lan_pc", "lan_nas", "wan_relay"],
        help="Override connection mode (`lan_pc`, `lan_nas`, or `wan_relay`)",
    )
    serve_p.add_argument("--host", help="Override WebSocket listen host")
    serve_p.add_argument("--port", type=int, help="Override WebSocket listen port")
    serve_p.add_argument(
        "--mcp-host",
        help="Bind address for HTTP Web Console / MCP server (default: 127.0.0.1; 0.0.0.0 for lan_nas/Docker)",
    )
    serve_p.add_argument(
        "--mcp-port",
        type=int,
        help="Override HTTP Web Console / MCP server port (default: tools.mcp_http_port)",
    )
    serve_p.add_argument(
        "--asr",
        choices=["sense_voice", "xiaoai_asr"],
        help="Override speech recognition backend (`sense_voice` enables `Hi Nomi` local wakeup)",
    )
    serve_p.add_argument(
        "--asr-model",
        choices=["sense_voice", "paraformer", "doubao_flash", "openai_whisper"],
        help="Select ASR engine when `--asr sense_voice` is active",
    )
    serve_p.add_argument(
        "--relay",
        help="Connect outbound to an Azure/remote WebSocket relay (e.g. wss://relay.example.com)",
    )
    serve_p.add_argument(
        "--relay-token-env",
        default=None,
        help="Environment variable holding the relay Bearer token (default: connection.relay_token_env or XSA_RELAY_TOKEN)",
    )
    serve_p.add_argument(
        "--provider",
        choices=["opencode", "codex", "codex_api", "openai_compatible", "gemini_api"],
        help="Override default LLM provider",
    )

    up_p = sub.add_parser(
        "up",
        help="One-step interactive launcher: auto-init config, download missing models, pick mode (PC/NAS/Relay), switch speaker, and start",
    )
    up_p.add_argument("--config", default=argparse.SUPPRESS, help="Path to config.yaml")
    up_p.add_argument(
        "--mode",
        choices=["lan_pc", "lan_nas", "wan_relay"],
        help="Directly select connection mode without prompting",
    )
    up_p.add_argument(
        "--speaker-host",
        help="Optional speaker LAN IP to push server.txt & restart automatically via SSH",
    )
    up_p.add_argument(
        "--provider",
        choices=["opencode", "codex", "codex_api", "openai_compatible", "gemini_api"],
        help="Override default LLM provider",
    )
    up_p.add_argument(
        "--asr",
        choices=["sense_voice", "xiaoai_asr"],
        help="Override speech recognition backend",
    )
    up_p.add_argument(
        "--asr-model",
        choices=["sense_voice", "paraformer", "doubao_flash", "openai_whisper"],
        help="Select ASR engine when `--asr sense_voice` is active",
    )
    up_p.add_argument(
        "--install-service",
        action="store_true",
        help="Install & start background auto-start service (macOS LaunchAgent / Linux systemd --user) automatically",
    )
    up_p.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip automatic local model check/download",
    )
    up_p.add_argument(
        "--yes",
        action="store_true",
        help="Non-interactive mode using existing/default settings",
    )

    bridge_p = sub.add_parser(
        "openai-bridge",
        help="Run local OpenAI-compatible HTTP bridge (/v1/chat/completions & /v1/audio/speech) for open-xiaoai-bridge",
    )
    bridge_p.add_argument("--host", default="127.0.0.1")
    bridge_p.add_argument("--port", type=int, default=4395)
    bridge_p.add_argument(
        "--provider",
        choices=["opencode", "codex", "codex_api", "openai_compatible", "gemini_api"],
        help="Override default LLM provider",
    )
    bridge_p.add_argument(
        "--token-env",
        default="XSA_BRIDGE_TOKEN",
        help="Optional env var for Bearer authentication (default: XSA_BRIDGE_TOKEN)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.command == "init":
        return cmd_init(args.config, force=args.force)
    if args.command == "up":
        from xiao_speaker_assistant.launcher import (
            ensure_config_and_models,
            run_interactive_up_wizard,
            speech_models_ready,
        )

        cfg_path = Path(args.config) if args.config else Path("config.yaml")
        # Step 1: ensure config.yaml exists first (defer model download until after mode/asr overrides
        # so `lan_nas` compose-only or `--asr xiaoai_asr` never downloads 515 MB unnecessarily).
        cfg = ensure_config_and_models(cfg_path, skip_models=True)
        if args.provider:
            cfg.llm.default_provider = args.provider
        if args.asr:
            cfg.speech.asr_provider = args.asr
        if args.asr_model:
            cfg.speech.asr_model = args.asr_model
        def _ensure_models_if_needed(active_cfg: AppConfig) -> None:
            if not args.skip_models and not speech_models_ready(active_cfg):
                models_dir = Path(active_cfg.speech.models_dir).expanduser()
                print(f"→ 检测到本地唤醒/语音模型未就绪，自动下载到 {models_dir} ...")
                download_models(models_dir, list(active_cfg.speech.local_keywords))

        try:
            res = run_interactive_up_wizard(
                cfg,
                cfg_path,
                mode_override=args.mode,
                speaker_host_override=args.speaker_host,
                install_service_flag=bool(args.install_service),
                non_interactive=bool(args.yes),
                ensure_models_fn=_ensure_models_if_needed,
            )
        except (ValueError, EOFError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        except KeyboardInterrupt:
            print("\n已取消启动。")
            return 130
        if not res["should_serve"]:
            return 0
        cfg = res["config"]  # type: ignore[assignment]
        _ensure_models_if_needed(cfg)
        if res["mode"] in {"lan_pc", "lan_nas"}:
            cfg.speaker.ws_host = "0.0.0.0"
        if sys.platform == "darwin" and res["mode"] == "lan_pc":
            print(
                "→ 提示：macOS 如开启了防火墙拦截局域网直连，建议改用 `./scripts/start_mac_gateway.sh --mode lan_pc` "
                "或运行 `uv run xsa up --mode lan_pc --install-service`（内置系统 python3 桥接 + 防休眠）。"
            )
        serve_args = argparse.Namespace(
            command="serve",
            config=str(cfg_path),
            mode=res["mode"],
            host=cfg.speaker.ws_host,
            port=cfg.speaker.ws_port if res["mode"] in {"lan_pc", "lan_nas"} else None,
            mcp_host="0.0.0.0" if res["mode"] == "lan_nas" else None,
            mcp_port=cfg.connection.nas_console_port if res["mode"] == "lan_nas" else None,
            asr=args.asr,
            asr_model=args.asr_model,
            relay=cfg.connection.relay_url if res["mode"] == "wan_relay" else None,
            relay_token_env=cfg.connection.relay_token_env,
            provider=args.provider,
        )
        asyncio.run(_serve_async(cfg, serve_args))
        return 0
    config = load_config(args.config)

    if args.command == "doctor":
        return cmd_doctor(config)
    if args.command == "outlook-login":
        OutlookClient(config.tools.outlook).login_device_flow()
        print("OK: Outlook token saved to private file cache.")
        return 0
    if args.command == "download-models":
        download_models(Path(config.speech.models_dir).expanduser(), config.speech.local_keywords)
        return 0
    if args.command == "mcp-server":
        asyncio.run(McpServer(config, include_local_tools=True).serve_stdio())
        return 0
    if args.command == "ask":
        async def _ask_once() -> str:
            effective = args.provider or config.llm.default_provider
            router = LLMRouter(config.llm)
            mcp_runner = None
            try:
                if (
                    effective == "opencode"
                    and config.llm.providers.opencode.server_url.strip()
                    and not await router.is_opencode_server_healthy()
                ):
                    mcp_token = secrets.token_urlsafe(24)
                    mcp_srv = McpServer(config, include_local_tools=True)
                    mcp_runner, mcp_port = await mcp_srv.start_http_server(
                        host="127.0.0.1",
                        port=0,
                        auth_token=mcp_token,
                    )
                    await router.start(
                        mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
                        mcp_auth_token=mcp_token,
                    )
                return await router.ask(args.prompt, provider=args.provider)
            finally:
                await router.close()
                if mcp_runner is not None:
                    await mcp_runner.cleanup()

        print(asyncio.run(_ask_once()))
        return 0
    if args.command == "openai-bridge":
        asyncio.run(_serve_async(config, args))
        return 0
    if args.command == "serve":
        if args.host:
            config.speaker.ws_host = args.host
        if args.port:
            config.speaker.ws_port = args.port
        if args.asr:
            config.speech.asr_provider = args.asr
        if args.asr_model:
            config.speech.asr_model = args.asr_model
        asyncio.run(_serve_async(config, args))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
