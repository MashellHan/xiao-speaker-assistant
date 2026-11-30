"""Connection mode profiles (`lan_pc`, `lan_nas`, `wan_relay`) and config/command generators."""

from __future__ import annotations

import ipaddress
import re
import shlex
import socket
from typing import Any
from urllib.parse import urlsplit

import yaml

from xiao_speaker_assistant.config import AppConfig, ConnectionConfig, ConnectionMode

CONNECTION_MODE_META: dict[str, dict[str, Any]] = {
    "lan_pc": {
        "id": "lan_pc",
        "name": "局域网电脑直连",
        "badge": "推荐 · 极低延迟",
        "latency_hint": "首音 ~0.8–1.8s · 24kHz 高清直连",
        "summary": "家里常开电脑（macOS / Windows / Linux）与音箱同局域网直连 ws://<电脑IP>:4399，无中继跳数，支持硬件 AEC 与完整本机工具。",
        "transport": "lan",
        "sample_rate_hz": 24000,
    },
    "lan_nas": {
        "id": "lan_nas",
        "name": "局域网 NAS Docker",
        "badge": "24×7 低功耗",
        "latency_hint": "首音 ~1.0–2.0s · 24kHz 局域网直连",
        "summary": "群晖 / 飞牛 / 极空间 / 威联通 / Linux NAS 运行 Docker 容器，音箱直连 ws://<NAS_IP>:4399，全天候待命且省电。",
        "transport": "lan",
        "sample_rate_hz": 24000,
    },
    "wan_relay": {
        "id": "wan_relay",
        "name": "跨网中继模式",
        "badge": "异地远程",
        "latency_hint": "首音 ~1.8–3.0s · 16kHz 抗抖动",
        "summary": "音箱与主机不在同一局域网时，通过加密中继（wss://... + Dropbear SSH 隧道）跨网互通，并支持远端控制台访问。",
        "transport": "wan_relay",
        "sample_rate_hz": 16000,
    },
}

_HOSTNAME_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$"
)
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SAFE_DOCKER_PATH_RE = re.compile(r"^(?:\./|/|~/)[A-Za-z0-9._/@+-]*(?:/[A-Za-z0-9._@+-]+)*$|^[A-Za-z0-9._@+-]+(?:/[A-Za-z0-9._@+-]+)*$")


def detect_lan_ip() -> str:
    """Best-effort detection of the current host's primary LAN IPv4 address (no packets sent)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()
    return ""


def validate_host_or_ip(value: str, *, field_name: str = "host") -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    # Support bare IPv4, bare IPv6 (`::1`, `fd00::1`), or bracketed IPv6 (`[fd00::1]`).
    unbracketed = cleaned[1:-1] if (cleaned.startswith("[") and cleaned.endswith("]")) else cleaned
    try:
        ip_obj = ipaddress.ip_address(unbracketed)
        return str(ip_obj)
    except ValueError:
        pass
    if ":" in cleaned or len(cleaned) > 253 or not _HOSTNAME_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: must be a valid IPv4/IPv6 address or hostname without port.")
    return cleaned


def validate_relay_url(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("Relay URL must not contain whitespace.")
    parts = urlsplit(cleaned)
    if parts.scheme not in {"ws", "wss"} or not parts.netloc:
        raise ValueError("Relay URL must start with ws:// or wss:// and include a host.")
    if parts.username or parts.password or "@" in parts.netloc:
        raise ValueError("Relay URL must not embed credentials; use the relay token environment variable instead.")
    if parts.query or parts.fragment:
        raise ValueError("Relay URL must not include query parameters or fragments; keep tokens in env vars.")
    return cleaned


def validate_port(port: int, *, field_name: str = "port") -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"Invalid {field_name}: must be an integer between 1 and 65535.")
    return port


def validate_docker_volume_source(path_val: str, *, field_name: str) -> str:
    cleaned = path_val.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if len(cleaned) > 200:
        raise ValueError(f"{field_name} is too long (max 200 chars).")
    if any(ch in cleaned for ch in (":", "$", "`", "\n", "\r", "\x00", "\\", "\"", "'")) or any(
        ch.isspace() for ch in cleaned
    ):
        raise ValueError(
            f"Invalid {field_name}: must be a clean POSIX path without ':', '$', quotes, or whitespace."
        )
    if ".." in cleaned.split("/"):
        raise ValueError(f"Invalid {field_name}: parent traversal '..' is not allowed.")
    if not _SAFE_DOCKER_PATH_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: {path_val!r}")
    return cleaned


def validate_connection_fields(
    *,
    mode: str,
    lan_host: str = "",
    lan_port: int = 4399,
    nas_host: str = "",
    nas_port: int = 4399,
    nas_console_port: int = 4397,
    nas_data_dir: str = "./data",
    nas_models_dir: str = "./models",
    nas_network_mode: str = "bridge",
    relay_url: str = "",
    relay_token_env: str = "XSA_RELAY_TOKEN",
    relay_also_serve_local: bool = True,
    speaker_host: str = "",
) -> dict[str, Any]:
    """Validate and normalize connection mode settings before persisting."""
    norm_mode = mode.strip().lower()
    if norm_mode not in CONNECTION_MODE_META:
        raise ValueError(f"Unsupported connection mode: {mode!r} (choose lan_pc, lan_nas, or wan_relay)")

    clean_lan_host = validate_host_or_ip(lan_host, field_name="lan_host")
    clean_nas_host = validate_host_or_ip(nas_host, field_name="nas_host")
    clean_speaker_host = validate_host_or_ip(speaker_host, field_name="speaker_host")
    clean_relay_url = validate_relay_url(relay_url)
    clean_lan_port = validate_port(lan_port, field_name="lan_port")
    clean_nas_port = validate_port(nas_port, field_name="nas_port")
    clean_nas_console_port = validate_port(nas_console_port, field_name="nas_console_port")

    clean_env = relay_token_env.strip() or "XSA_RELAY_TOKEN"
    if not _ENV_NAME_RE.match(clean_env):
        raise ValueError(f"Invalid relay_token_env: {relay_token_env!r}")

    clean_net_mode = nas_network_mode.strip().lower() or "bridge"
    if clean_net_mode not in {"bridge", "host"}:
        raise ValueError("nas_network_mode must be 'bridge' or 'host'.")

    clean_data_dir = validate_docker_volume_source(nas_data_dir or "./data", field_name="nas_data_dir")
    clean_models_dir = validate_docker_volume_source(nas_models_dir or "./models", field_name="nas_models_dir")

    if norm_mode == "wan_relay" and not clean_relay_url:
        raise ValueError("Relay URL (wss://...) is required when mode is wan_relay.")

    return {
        "mode": norm_mode,
        "lan_host": clean_lan_host,
        "lan_port": clean_lan_port,
        "nas_host": clean_nas_host,
        "nas_port": clean_nas_port,
        "nas_console_port": clean_nas_console_port,
        "nas_data_dir": clean_data_dir,
        "nas_models_dir": clean_models_dir,
        "nas_network_mode": clean_net_mode,
        "relay_url": clean_relay_url,
        "relay_token_env": clean_env,
        "relay_also_serve_local": bool(relay_also_serve_local),
        "speaker_host": clean_speaker_host,
    }


def _format_ws_host_for_url(host: str) -> str:
    try:
        ip_obj = ipaddress.ip_address(host)
        if isinstance(ip_obj, ipaddress.IPv6Address):
            return f"[{host}]"
    except ValueError:
        pass
    return host


def _strip_relay_secrets(raw_url: str) -> str:
    parts = urlsplit(raw_url.strip())
    if parts.scheme not in {"ws", "wss"} or not parts.netloc:
        return ""
    host_part = parts.netloc.rsplit("@", 1)[-1]
    return f"{parts.scheme}://{host_part}{parts.path}"


def derive_speaker_server_url(conn: ConnectionConfig, *, detected_lan_ip: str = "") -> str:
    """Compute the WebSocket URL that the OH2P speaker `/data/xiaoai-agent/server.txt` should point to."""
    if conn.mode == "lan_pc":
        host = conn.lan_host.strip() or detected_lan_ip or "<电脑局域网IP>"
        return f"ws://{_format_ws_host_for_url(host)}:{conn.lan_port}"
    if conn.mode == "lan_nas":
        host = conn.nas_host.strip() or "<NAS局域网IP>"
        return f"ws://{_format_ws_host_for_url(host)}:{conn.nas_port}"
    # wan_relay
    safe_raw = _strip_relay_secrets(conn.relay_url)
    if not safe_raw:
        return "wss://<你的中继域名>/ws/speaker"
    parts = urlsplit(safe_raw)
    path = parts.path.rstrip("/")
    if path.endswith("/ws/host"):
        path = path[: -len("/ws/host")] + "/ws/speaker"
    elif path.endswith("/ws/speaker"):
        pass
    elif not path:
        path = "/ws/speaker"
    else:
        path = f"{path}/ws/speaker"
    return f"{parts.scheme}://{parts.netloc}{path}"


def render_nas_docker_compose(config: AppConfig) -> str:
    """Generate a ready-to-paste `docker-compose.yml` tailored for NAS deployment."""
    conn = config.connection
    ws_port = int(conn.nas_port or config.speaker.ws_port or 4399)
    console_port = int(conn.nas_console_port or config.tools.mcp_http_port or 4397)
    data_dir = conn.nas_data_dir.strip() or "./data"
    models_dir = conn.nas_models_dir.strip() or "./models"
    use_host_net = conn.nas_network_mode == "host"

    cmd = [
        "--config",
        "/data/config.yaml",
        "serve",
        "--mode",
        "lan_nas",
        "--host",
        "0.0.0.0",
        "--port",
        str(ws_port),
        "--mcp-host",
        "0.0.0.0",
        "--mcp-port",
        str(console_port if use_host_net else config.tools.mcp_http_port),
        "--asr",
        config.speech.asr_provider,
        "--asr-model",
        config.speech.asr_model,
    ]
    service: dict[str, Any] = {
        "build": ".",
        "image": "xiao-speaker-assistant:latest",
        "container_name": "xiao-speaker-assistant",
        "restart": "unless-stopped",
        "environment": [
            "HOME=/data",
            "TZ=${TZ:-Asia/Shanghai}",
            "OPENAI_API_KEY=${OPENAI_API_KEY:-}",
            "GEMINI_API_KEY=${GEMINI_API_KEY:-}",
            "TAVILY_API_KEY=${TAVILY_API_KEY:-}",
            "SEARXNG_URL=${SEARXNG_URL:-}",
            "DOUBAO_ASR_APP_KEY=${DOUBAO_ASR_APP_KEY:-}",
            "DOUBAO_ASR_ACCESS_KEY=${DOUBAO_ASR_ACCESS_KEY:-}",
            "XSA_SPEAKER_TOKEN=${XSA_SPEAKER_TOKEN:-}",
            "XSA_RELAY_TOKEN=${XSA_RELAY_TOKEN:-}",
            "XSA_RELAY_HOST_TOKEN=${XSA_RELAY_HOST_TOKEN:-}",
            "XSA_CONSOLE_PASSWORD=${XSA_CONSOLE_PASSWORD:-}",
        ],
        "volumes": [
            f"{data_dir}:/data",
            f"{models_dir}:/app/models",
        ],
        "command": cmd,
    }
    if use_host_net:
        service["network_mode"] = "host"
    else:
        service["ports"] = [
            f"{console_port}:{config.tools.mcp_http_port}",
            f"{ws_port}:{ws_port}",
        ]
    return yaml.safe_dump({"services": {"xiao-speaker-assistant": service}}, allow_unicode=True, sort_keys=False)


def build_connection_setup_plan(
    config: AppConfig,
    *,
    runtime_mode: str | None = None,
    detected_lan_ip: str | None = None,
) -> dict[str, Any]:
    """Build full connection mode status, speaker URL, host startup commands, and NAS compose preview."""
    conn = config.connection
    lan_ip = detected_lan_ip if detected_lan_ip is not None else detect_lan_ip()
    speaker_url = derive_speaker_server_url(conn, detected_lan_ip=lan_ip)
    speaker_host = conn.speaker_host.strip() or "<音箱局域网IP>"
    safe_relay_url = _strip_relay_secrets(conn.relay_url)

    if conn.mode == "lan_pc":
        host_start_cmd = (
            f"uv run --no-sync xsa serve --mode lan_pc "
            f"--host 0.0.0.0 --port {conn.lan_port} "
            f"--asr {config.speech.asr_provider} --asr-model {config.speech.asr_model}"
        )
        mac_gateway_cmd = (
            f"./scripts/start_mac_gateway.sh --mode lan_pc "
            f"--asr {config.speech.asr_provider} --asr-model {config.speech.asr_model}"
        )
        speaker_deploy_cmd = (
            f"python3 scripts/deploy_speaker_client.py --host {shlex.quote(speaker_host)} "
            f"--clear-tunnel --server-url {shlex.quote(speaker_url)} --restart --status"
        )
        console_url = f"http://127.0.0.1:{config.tools.mcp_http_port}/"
    elif conn.mode == "lan_nas":
        nas_ip_display = conn.nas_host.strip() or "<NAS局域网IP>"
        host_start_cmd = (
            "docker compose run --rm xiao-speaker-assistant --config /data/config.yaml download-models "
            "&& docker compose up -d"
        )
        mac_gateway_cmd = (
            f"xsa --config /data/config.yaml serve --mode lan_nas "
            f"--host 0.0.0.0 --port {conn.nas_port} --mcp-host 0.0.0.0 --mcp-port {conn.nas_console_port}"
        )
        speaker_deploy_cmd = (
            f"python3 scripts/deploy_speaker_client.py --host {shlex.quote(speaker_host)} "
            f"--clear-tunnel --server-url {shlex.quote(speaker_url)} --restart --status"
        )
        console_url = f"http://{_format_ws_host_for_url(nas_ip_display)}:{conn.nas_console_port}/"
    else:
        relay_display = safe_relay_url or "wss://<你的中继域名>"
        host_start_cmd = (
            f"uv run --no-sync xsa serve --mode wan_relay "
            f"--relay {shlex.quote(relay_display)} "
            f"--relay-token-env {shlex.quote(conn.relay_token_env)} "
            f"--asr {config.speech.asr_provider} --asr-model {config.speech.asr_model}"
        )
        mac_gateway_cmd = (
            f"./scripts/start_mac_gateway.sh --mode wan_relay "
            f"--relay {shlex.quote(relay_display)} --asr {config.speech.asr_provider}"
        )
        # Note: stock OH2P client connects over Dropbear SSH tunnel (`--tunnel-host`) or with `?token=<SPEAKER_TOKEN>`.
        speaker_deploy_cmd = (
            f"python3 scripts/deploy_speaker_client.py --host {shlex.quote(speaker_host)} "
            f"--server-url {shlex.quote(speaker_url)} --restart --status"
        )
        console_url = f"http://127.0.0.1:{config.tools.mcp_http_port}/"

    effective_runtime_mode = runtime_mode or conn.mode
    return {
        "mode": conn.mode,
        "runtime_mode": effective_runtime_mode,
        "restart_required": effective_runtime_mode != conn.mode,
        "detected_lan_ip": lan_ip,
        "modes": list(CONNECTION_MODE_META.values()),
        "config": {
            "mode": conn.mode,
            "lan_host": conn.lan_host,
            "lan_port": conn.lan_port,
            "nas_host": conn.nas_host,
            "nas_port": conn.nas_port,
            "nas_console_port": conn.nas_console_port,
            "nas_data_dir": conn.nas_data_dir,
            "nas_models_dir": conn.nas_models_dir,
            "nas_network_mode": conn.nas_network_mode,
            "relay_url": safe_relay_url,
            "relay_token_env": conn.relay_token_env,
            "relay_also_serve_local": bool(conn.relay_also_serve_local),
            "speaker_host": conn.speaker_host,
        },
        "computed": {
            "speaker_server_url": speaker_url,
            "console_url": console_url,
            "host_start_cmd": host_start_cmd,
            "mac_gateway_cmd": mac_gateway_cmd,
            "speaker_deploy_cmd": speaker_deploy_cmd,
            "nas_docker_compose": render_nas_docker_compose(config),
        },
    }
