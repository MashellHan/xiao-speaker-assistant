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
