"""Tests for multi-mode speaker connections (`lan_pc`, `lan_nas`, `wan_relay`), Web Console API, and deployer."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml

from xiao_speaker_assistant.config import AppConfig, load_config, persist_runtime_settings
from xiao_speaker_assistant.connection_modes import (
    build_connection_setup_plan,
    derive_speaker_server_url,
    render_nas_docker_compose,
    validate_connection_fields,
)
from xiao_speaker_assistant.tools.history import ConversationHistoryStore, TurnTraceStore
from xiao_speaker_assistant.tools.mcp_server import McpServer
from xiao_speaker_assistant.tools.memory import MemoryStore
from xiao_speaker_assistant.voice.speaker_deployer import (
    SpeakerDeployer,
    build_clear_tunnel_config_command,
)


def _load_deploy_cli():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "deploy_speaker_client.py"
    spec = importlib.util.spec_from_file_location("xsa_deploy_cli_modes", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_connection_modes_validation_and_plan_generation() -> None:
    # 1. LAN PC mode
    cfg = AppConfig()
    cfg.connection.mode = "lan_pc"
    cfg.connection.lan_host = "192.168.1.10"
    cfg.connection.lan_port = 4399
    cfg.connection.speaker_host = "192.168.1.50"

    plan_pc = build_connection_setup_plan(cfg, detected_lan_ip="192.168.1.10")
    assert plan_pc["mode"] == "lan_pc"
    assert plan_pc["restart_required"] is False
    assert plan_pc["computed"]["speaker_server_url"] == "ws://192.168.1.10:4399"
    assert "--clear-tunnel" in plan_pc["computed"]["speaker_deploy_cmd"]
    assert "ws://192.168.1.10:4399" in plan_pc["computed"]["speaker_deploy_cmd"]
    assert "--mode lan_pc" in plan_pc["computed"]["host_start_cmd"]

    # Auto-detect fallback when lan_host is empty
    cfg.connection.lan_host = ""
    assert derive_speaker_server_url(cfg.connection, detected_lan_ip="192.168.50.8") == "ws://192.168.50.8:4399"

    # 2. LAN NAS Docker mode (bridge & host network)
    cfg.connection.mode = "lan_nas"
    cfg.connection.nas_host = "192.168.1.20"
    cfg.connection.nas_port = 4401
    cfg.connection.nas_console_port = 4497
    cfg.connection.nas_data_dir = "/volume1/docker/nomi/data"
    cfg.connection.nas_models_dir = "/volume1/docker/nomi/models"
    cfg.connection.nas_network_mode = "bridge"

    plan_nas = build_connection_setup_plan(cfg, runtime_mode="wan_relay", detected_lan_ip="192.168.1.10")
    assert plan_nas["mode"] == "lan_nas"
    assert plan_nas["runtime_mode"] == "wan_relay"
    assert plan_nas["restart_required"] is True
    assert plan_nas["computed"]["speaker_server_url"] == "ws://192.168.1.20:4401"
    assert "--clear-tunnel" in plan_nas["computed"]["speaker_deploy_cmd"]
    compose_bridge = yaml.safe_load(plan_nas["computed"]["nas_docker_compose"])
    svc_bridge = compose_bridge["services"]["xiao-speaker-assistant"]
    assert "/volume1/docker/nomi/data:/data" in svc_bridge["volumes"]
    assert "4497:4397" in svc_bridge["ports"]
    assert "4401:4401" in svc_bridge["ports"]
    assert "--mode" in svc_bridge["command"] and "lan_nas" in svc_bridge["command"]

    cfg.connection.nas_network_mode = "host"
    compose_host = yaml.safe_load(render_nas_docker_compose(cfg))
    svc_host = compose_host["services"]["xiao-speaker-assistant"]
    assert svc_host["network_mode"] == "host"
    assert "ports" not in svc_host
    # Host network mode passes custom nas_console_port via --mcp-port so container binds the expected port!
    assert "--mcp-port" in svc_host["command"]
    assert svc_host["command"][svc_host["command"].index("--mcp-port") + 1] == "4497"

    # 3. WAN Relay mode
    cfg.connection.mode = "wan_relay"
    cfg.connection.relay_url = "wss://relay.example.com/xsa"
    plan_relay = build_connection_setup_plan(cfg, detected_lan_ip="192.168.1.10")
    assert plan_relay["computed"]["speaker_server_url"] == "wss://relay.example.com/xsa/ws/speaker"
    assert "--clear-tunnel" not in plan_relay["computed"]["speaker_deploy_cmd"]
    assert "--mode wan_relay" in plan_relay["computed"]["host_start_cmd"]

    # 4. Validation rejects invalid inputs (docker volume colon/var injection, host:port, relay query secrets)
    assert validate_connection_fields(mode="lan_pc", lan_host="[fd00::1]")["lan_host"] == "fd00::1"
    with pytest.raises(ValueError, match="Unsupported connection mode"):
        validate_connection_fields(mode="bluetooth")
    with pytest.raises(ValueError, match="Relay URL"):
        validate_connection_fields(mode="wan_relay", relay_url="")
    with pytest.raises(ValueError, match="ws:// or wss://"):
        validate_connection_fields(mode="wan_relay", relay_url="https://relay.example.com")
    with pytest.raises(ValueError, match="query parameters"):
        validate_connection_fields(mode="wan_relay", relay_url="wss://relay.example.com/ws?token=secret")
    with pytest.raises(ValueError, match="credentials"):
        validate_connection_fields(mode="wan_relay", relay_url="wss://user:pass@relay.example.com/ws")
    with pytest.raises(ValueError, match="Invalid lan_host"):
        validate_connection_fields(mode="lan_pc", lan_host="192.168.1.1; rm -rf /")
    with pytest.raises(ValueError, match="Invalid lan_host"):
        validate_connection_fields(mode="lan_pc", lan_host="192.168.1.1:8080")
    with pytest.raises(ValueError, match="Invalid nas_data_dir"):
        validate_connection_fields(mode="lan_nas", nas_data_dir="/tmp:/etc:rw")
    with pytest.raises(ValueError, match="Invalid nas_models_dir"):
        validate_connection_fields(mode="lan_nas", nas_models_dir="${HOME}/models")
    with pytest.raises(ValueError, match="Invalid lan_port"):
        validate_connection_fields(mode="lan_pc", lan_port=70000)


def test_web_console_connection_api_persists_all_three_modes_and_enforces_security(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg = AppConfig()
    cfg.connection.mode = "wan_relay"
    cfg.connection.relay_url = "wss://relay.example.com/xsa"
    persist_runtime_settings(cfg_path, connection_updates=cfg.connection.model_dump(mode="json"))

    srv = McpServer(
        cfg,
        memory_store=MemoryStore(tmp_path / "mem.json"),
        history_store=ConversationHistoryStore(tmp_path / "hist.json"),
        trace_store=TurnTraceStore(tmp_path / "traces.json"),
        config_path=cfg_path,
        runtime_connection_mode="wan_relay",
        console_password="secret-console-password",
        include_local_tools=True,
    )

    async def scenario() -> None:
        runner, port = await srv.start_http_server(
            host="127.0.0.1",
            port=0,
            console_password="secret-console-password",
        )
        base = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient() as client:
                # 1. HTML includes the unified connection mode selector
                idx = await client.get(f"{base}/")
                assert idx.status_code == 200
                assert "connectionForm" in idx.text
                assert 'data-conn-mode="lan_pc"' in idx.text
                assert 'data-conn-mode="lan_nas"' in idx.text
                assert 'data-conn-mode="wan_relay"' in idx.text

                # 2. Overview & GET /api/connection expose current mode
                ov = (await client.get(f"{base}/api/overview")).json()
                assert ov["connection"]["mode"] == "wan_relay"
                assert ov["connection"]["runtime_mode"] == "wan_relay"

                conn_get = await client.get(f"{base}/api/connection")
                assert conn_get.status_code == 200
                assert conn_get.json()["mode"] == "wan_relay"

                # 3. Remote unauth & CSRF Origin are blocked on /api/connection
                unauth = await client.get(
                    f"{base}/api/connection",
                    headers={"X-Forwarded-For": "203.0.113.10"},
                )
                assert unauth.status_code == 401
                csrf = await client.post(
                    f"{base}/api/connection",
                    headers={"Origin": "https://evil.example"},
                    json={"mode": "lan_pc"},
                )
                assert csrf.status_code == 403

                # 4. Switch to LAN PC direct mode -> persisted & sets restart_required=True
                r_pc = await client.post(
                    f"{base}/api/connection",
                    json={
                        "mode": "lan_pc",
                        "lan_host": "192.168.1.88",
                        "lan_port": 4399,
                        "speaker_host": "192.168.1.50",
                    },
                )
                assert r_pc.status_code == 200
                pc_data = r_pc.json()
                assert pc_data["persisted"] is True
                assert pc_data["connection"]["mode"] == "lan_pc"
                assert pc_data["connection"]["restart_required"] is True
                assert pc_data["connection"]["computed"]["speaker_server_url"] == "ws://192.168.1.88:4399"
                reloaded = load_config(cfg_path)
                assert reloaded.connection.mode == "lan_pc"
                assert reloaded.connection.lan_host == "192.168.1.88"
                assert reloaded.speaker.ws_port == 4399

                # 5. Switch to LAN NAS Docker mode -> persisted & generates NAS compose
                r_nas = await client.post(
                    f"{base}/api/connection",
                    json={
                        "mode": "lan_nas",
                        "nas_host": "192.168.1.99",
                        "nas_port": 4499,
                        "nas_console_port": 4497,
                        "nas_network_mode": "bridge",
                        "nas_data_dir": "/volume1/docker/nomi/data",
                        "nas_models_dir": "/volume1/docker/nomi/models",
                    },
                )
                assert r_nas.status_code == 200
                nas_data = r_nas.json()
                assert nas_data["connection"]["mode"] == "lan_nas"
                assert nas_data["connection"]["computed"]["speaker_server_url"] == "ws://192.168.1.99:4499"
                assert "/volume1/docker/nomi/data:/data" in nas_data["connection"]["computed"]["nas_docker_compose"]
                reloaded_nas = load_config(cfg_path)
                assert reloaded_nas.connection.mode == "lan_nas"
                assert reloaded_nas.connection.nas_host == "192.168.1.99"
                assert reloaded_nas.speaker.ws_port == 4499

                # 6. Null string fields are normalized to empty (never literal "None"), and validation errors return 400
                r_null = await client.post(
                    f"{base}/api/connection",
                    json={"mode": "lan_pc", "lan_host": None, "speaker_host": None},
                )
                assert r_null.status_code == 200
                assert r_null.json()["connection"]["config"]["lan_host"] == ""
                assert r_null.json()["connection"]["config"]["speaker_host"] == ""

                r_bad = await client.post(
                    f"{base}/api/connection",
                    json={"mode": "wan_relay", "relay_url": ""},
                )
                assert r_bad.status_code == 400
        finally:
            await runner.cleanup()

    asyncio.run(scenario())


def test_speaker_deployer_clear_tunnel_flag() -> None:
    cmd = build_clear_tunnel_config_command()
    assert cmd == "rm -f /data/xiaoai-agent/tunnel.conf"

    ran_cmds: list[list[str]] = []

    def fake_runner(argv: list[str], **_kwargs: Any) -> SimpleNamespace:
        ran_cmds.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    deployer = SpeakerDeployer("192.168.1.50", runner=fake_runner)
    res = deployer.clear_tunnel_config()
    assert res.returncode == 0
    assert ran_cmds[-1][-1] == "rm -f /data/xiaoai-agent/tunnel.conf"

    cli_mod = _load_deploy_cli()
    ran_cmds.clear()
    rc = cli_mod.main(
        [
            "--host",
            "192.168.1.50",
            "--clear-tunnel",
            "--server-url",
            "ws://192.168.1.10:4399",
            "--restart",
        ],
        runner=fake_runner,
    )
    assert rc == 0
    remote_cmds = [argv[-1] for argv in ran_cmds]
    assert any("rm -f /data/xiaoai-agent/tunnel.conf" in c for c in remote_cmds)
    assert any("ws://192.168.1.10:4399" in c for c in remote_cmds)


def test_one_step_up_launcher_auto_init_models_mode_switch_and_nas_compose(tmp_path: Path) -> None:
    from xiao_speaker_assistant.launcher import ensure_config_and_models, run_interactive_up_wizard

    cfg_path = tmp_path / "config.yaml"
    models_downloaded: list[tuple[Path, list[str]]] = []

    def fake_init(p: Path) -> int:
        p.write_text(
            yaml.safe_dump(
                {
                    "connection": {"mode": "lan_pc", "lan_port": 4399},
                    "speech": {"models_dir": str(tmp_path / "empty_models")},
                },
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        return 0

    def fake_download(models_dir: Path, keywords: list[str]) -> None:
        models_downloaded.append((models_dir, keywords))

    cfg = ensure_config_and_models(
        cfg_path,
        init_fn=fake_init,
        download_fn=fake_download,
    )
    assert cfg_path.is_file()
    assert len(models_downloaded) == 1

    # 1. Interactive choice: LAN PC + auto SSH speaker switch + decline autostart
    switched_calls: list[tuple[str, str, bool]] = []
    answers = iter(["1", "192.168.1.88", "4399", "192.168.1.50", "y", "n"])

    def fake_ssh_switch(host: str, url: str, clear_tunnel: bool) -> tuple[bool, str]:
        switched_calls.append((host, url, clear_tunnel))
        return True, "ok"

    # Simulate interactive TTY
    import sys as _sys

    orig_isatty = _sys.stdin.isatty
    _sys.stdin.isatty = lambda: True  # type: ignore[method-assign]
    try:
        res_pc = run_interactive_up_wizard(
            cfg,
            cfg_path,
            input_fn=lambda _p: next(answers),
            out=lambda _s: None,
            ssh_switch_fn=fake_ssh_switch,
        )
    finally:
        _sys.stdin.isatty = orig_isatty  # type: ignore[method-assign]

    assert res_pc["mode"] == "lan_pc"
    assert res_pc["should_serve"] is True
    assert res_pc["service_installed"] is False
    assert res_pc["speaker_switched"] is True
    assert switched_calls == [("192.168.1.50", "ws://192.168.1.88:4399", True)]
    assert load_config(cfg_path).connection.lan_host == "192.168.1.88"

    # 1b. Non-TTY mode never calls input_fn even when mode_override is None
    _sys.stdin.isatty = lambda: False  # type: ignore[method-assign]
    try:
        res_nontty = run_interactive_up_wizard(
            load_config(cfg_path),
            cfg_path,
            input_fn=lambda _p: (_ for _ in ()).throw(AssertionError("should not prompt without TTY")),
            out=lambda _s: None,
        )
    finally:
        _sys.stdin.isatty = orig_isatty  # type: ignore[method-assign]
    assert res_nontty["mode"] == "lan_pc"
    assert res_nontty["should_serve"] is True

    # 1c. Auto-start service installation (--install-service) ensures models first and skips foreground serve
    service_calls: list[tuple[str, Path]] = []
    ensured_models: list[str] = []

    res_svc = run_interactive_up_wizard(
        load_config(cfg_path),
        cfg_path,
        mode_override="lan_pc",
        install_service_flag=True,
        non_interactive=True,
        out=lambda _s: None,
        ensure_models_fn=lambda c: ensured_models.append(c.connection.mode),
        service_install_fn=lambda c, p: (service_calls.append((c.connection.mode, p)) or (True, "installed")),
    )
    assert res_svc["service_installed"] is True
    assert res_svc["should_serve"] is False
    assert ensured_models == ["lan_pc"]
    assert service_calls == [("lan_pc", cfg_path)]

    # 2. Non-interactive NAS mode generates docker-compose.nas.yml and does not block serving locally
    cfg2 = load_config(cfg_path)
    cfg2.connection.nas_host = "192.168.1.20"
    res_nas = run_interactive_up_wizard(
        cfg2,
        cfg_path,
        mode_override="lan_nas",
        non_interactive=True,
        out=lambda _s: None,
    )
    assert res_nas["mode"] == "lan_nas"
    assert res_nas["should_serve"] is False
    compose_file = res_nas["compose_path"]
    assert isinstance(compose_file, Path) and compose_file.is_file()
    compose_data = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    assert "xiao-speaker-assistant" in compose_data["services"]

    # 3. `xsa up --mode wan_relay --yes` without relay_url returns exit code 2 cleanly (no traceback)
    from xiao_speaker_assistant.cli import main as cli_main

    rc_bad = cli_main(["--config", str(cfg_path), "up", "--mode", "wan_relay", "--yes", "--skip-models"])
    assert rc_bad == 2


def test_install_autostart_service_macos_and_linux(tmp_path: Path) -> None:
    from xiao_speaker_assistant.launcher import (
        SYSTEMD_SERVICE_NAME,
        install_autostart_service,
        render_systemd_user_unit,
    )

    cfg_path = tmp_path / "config.yaml"
    cfg = AppConfig()
    cfg.connection.mode = "lan_pc"
    cfg.speech.asr_provider = "sense_voice"
    cfg.speech.asr_model = "sense_voice"

    # macOS LaunchAgent installer invocation
    mac_cmds: list[list[str]] = []

    def fake_runner(argv: list[str], **_kwargs: Any) -> SimpleNamespace:
        mac_cmds.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    ok_mac, msg_mac = install_autostart_service(
        cfg,
        cfg_path,
        platform="darwin",
        runner=fake_runner,
    )
    assert ok_mac is True
    assert "LaunchAgents" in msg_mac
    assert any("install_launchagent.py" in " ".join(c) and "--mode" in c and "lan_pc" in c and "--keep-awake" in c for c in mac_cmds)
    assert any(c[:2] == ["launchctl", "bootstrap"] for c in mac_cmds)

    # Linux systemd --user installer writes unit file in tmp_path & invokes systemctl
    linux_cmds: list[list[str]] = []

    def fake_linux_runner(argv: list[str], **_kwargs: Any) -> SimpleNamespace:
        linux_cmds.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    unit_dir = tmp_path / "systemd-user"
    ok_lin, msg_lin = install_autostart_service(
        cfg,
        cfg_path,
        repo_root=tmp_path,
        platform="linux",
        unit_dir=unit_dir,
        runner=fake_linux_runner,
    )
    assert ok_lin is True
    assert SYSTEMD_SERVICE_NAME in msg_lin
    unit_file = unit_dir / SYSTEMD_SERVICE_NAME
    assert unit_file.is_file()
    unit_text = unit_file.read_text(encoding="utf-8")
    assert "serve --mode lan_pc" in unit_text
    assert ["systemctl", "--user", "enable", "--now", SYSTEMD_SERVICE_NAME] in linux_cmds

    # render_systemd_user_unit includes --relay for wan_relay
    relay_unit = render_systemd_user_unit(
        repo_root=tmp_path,
        config_path=cfg_path,
        mode="wan_relay",
        asr="sense_voice",
        asr_model="sense_voice",
        relay_url="wss://relay.example.com/xsa",
    )
    assert "--mode wan_relay" in relay_unit
    assert "--relay wss://relay.example.com/xsa" in relay_unit


def test_live_ws_push_speaker_target_endpoint_and_security(tmp_path: Path) -> None:
    from xiao_speaker_assistant.voice.ws_server import SpeakerGateway

    sent_payloads: list[str] = []

    class FakeConn:
        async def send(self, data: Any) -> None:
            if isinstance(data, str):
                sent_payloads.append(data)

    async def scenario() -> None:
        cfg = AppConfig()
        cfg.connection.mode = "lan_pc"
        cfg.connection.lan_host = "192.168.1.88"
        cfg.connection.lan_port = 4399

        gw = SpeakerGateway(cfg, on_query=lambda q: asyncio.sleep(0, result=q))
        fake_conn = FakeConn()
        gw._connections.add(fake_conn)

        # Auto-reply to RPC immediately in background so wait_response=True resolves fast
        orig_send = fake_conn.send

        async def auto_ack_send(data: Any) -> None:
            await orig_send(data)
            if isinstance(data, str):
                import json as _json

                obj = _json.loads(data)
                req = obj.get("Request") or {}
                req_id = req.get("id")
                if req_id:
                    fut = gw._pending_rpc.get(fake_conn, {}).get(req_id)
                    if fut is not None and not fut.done():
                        fut.set_result({"id": req_id, "code": 0})

        fake_conn.send = auto_ack_send  # type: ignore[method-assign]

        srv = McpServer(
            cfg,
            memory_store=MemoryStore(tmp_path / "m.json"),
            history_store=ConversationHistoryStore(tmp_path / "h.json"),
            trace_store=TurnTraceStore(tmp_path / "t.json"),
            console_password="pw",
            on_push_speaker_target=lambda url, clear: gw.switch_speaker_endpoint(url, clear_tunnel=clear),
            include_local_tools=True,
        )
        runner, port = await srv.start_http_server(host="127.0.0.1", port=0, console_password="pw")
        base = f"http://127.0.0.1:{port}"
        try:
            async with httpx.AsyncClient() as client:
                # Remote unauth & CSRF rejected
                r_unauth = await client.post(
                    f"{base}/api/connection/push-speaker",
                    headers={"X-Forwarded-For": "203.0.113.1"},
                    json={"server_url": "ws://192.168.1.88:4399"},
                )
                assert r_unauth.status_code == 401
                r_csrf = await client.post(
                    f"{base}/api/connection/push-speaker",
                    headers={"Origin": "https://evil.example"},
                    json={"server_url": "ws://192.168.1.88:4399"},
                )
                assert r_csrf.status_code == 403

                # Reject placeholder or invalid URL
                r_bad = await client.post(
                    f"{base}/api/connection/push-speaker",
                    json={"server_url": "ws://<电脑IP>:4399"},
                )
                assert r_bad.status_code == 400

                # Valid push sends run_shell with server.txt update, tunnel.conf removal, and detached start-stop-daemon restart
                r_ok = await client.post(
                    f"{base}/api/connection/push-speaker",
                    json={"server_url": "ws://192.168.1.88:4399", "clear_tunnel": True},
                )
                assert r_ok.status_code == 200
                data = r_ok.json()
                assert data["status"] == "switched"
                assert data["acked"] is True
                assert any(
                    "ws://192.168.1.88:4399" in s
                    and "rm -f /data/xiaoai-agent/tunnel.conf" in s
                    and "start-stop-daemon -S -b -x /bin/sh" in s
                    for s in sent_payloads
                )

                # Query token is redacted in response URL, and control chars are rejected
                r_tok = await client.post(
                    f"{base}/api/connection/push-speaker",
                    json={"server_url": "wss://relay.example.com/ws/speaker?token=supersecret", "clear_tunnel": False},
                )
                assert r_tok.status_code == 200
                assert "supersecret" not in r_tok.text
                assert "REDACTED" in r_tok.json()["server_url"]

                r_ctrl = await client.post(
                    f"{base}/api/connection/push-speaker",
                    json={"server_url": "ws://192.168.1.88:4399/\nrm -rf /"},
                )
                assert r_ctrl.status_code == 400

                # Default wan_relay push without explicit server_url is blocked (400) so speaker is not stranded
                cfg.connection.mode = "wan_relay"
                cfg.connection.relay_url = "wss://relay.example.com/xsa"
                r_wan = await client.post(f"{base}/api/connection/push-speaker", json={})
                assert r_wan.status_code == 400
                cfg.connection.mode = "lan_pc"

                # Relay-only connection without recent speaker audio (when pipeline active) returns 503
                gw._pipeline = SimpleNamespace(awake=False)  # type: ignore[assignment]
                gw._relay_connections.add(fake_conn)
                r_off = await client.post(
                    f"{base}/api/connection/push-speaker",
                    json={"server_url": "ws://192.168.1.88:4399"},
                )
                assert r_off.status_code == 503
                gw._relay_connections.discard(fake_conn)
                gw._pipeline = None

                # RPC timeout raises TimeoutError (mapped to HTTP 504, never false HTTP 200)
                async def drop_send(data: Any) -> None:
                    return None

                fake_conn.send = drop_send  # type: ignore[method-assign]
                with pytest.raises(asyncio.TimeoutError):
                    await gw.switch_speaker_endpoint("ws://192.168.1.88:4399", timeout=0.05)
        finally:
            await runner.cleanup()

    asyncio.run(scenario())
