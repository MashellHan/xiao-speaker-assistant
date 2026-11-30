"""Interactive one-step launcher (`xsa up`) combining init, model download, mode selection, speaker switch, and serve."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable

from xiao_speaker_assistant.config import (
    AppConfig,
    load_config,
    persist_runtime_settings,
    read_env_secret,
)
from xiao_speaker_assistant.connection_modes import (
    build_connection_setup_plan,
    derive_speaker_server_url,
    detect_lan_ip,
    render_nas_docker_compose,
    validate_connection_fields,
)
from xiao_speaker_assistant.voice.models_setup import (
    download_models,
    find_paraformer_dir,
    find_sense_voice_dir,
)
from xiao_speaker_assistant.voice.speaker_deployer import SpeakerDeployer

logger = logging.getLogger(__name__)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


def speech_models_ready(config: AppConfig) -> bool:
    """Return True if all required local KWS + VAD + ASR model files exist on disk."""
    if config.speech.asr_provider != "sense_voice":
        return True
    models_dir = Path(config.speech.models_dir).expanduser()
    required = ("silero_vad.onnx", "tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx")
    if any(not (models_dir / f).is_file() for f in required):
        return False
    if config.speech.asr_model == "sense_voice":
        try:
            find_sense_voice_dir(models_dir)
        except FileNotFoundError:
            return False
    elif config.speech.asr_model == "paraformer":
        try:
            find_paraformer_dir(models_dir)
        except FileNotFoundError:
            return False
    return True


def _prompt_with_default(
    prompt: str,
    default: str,
    *,
    input_fn: InputFn,
) -> str:
    suffix = f" [{default}]" if default else ""
    raw = input_fn(f"{prompt}{suffix}: ").strip()
    return raw if raw else default


def _prompt_yes_no(prompt: str, *, default: bool, input_fn: InputFn) -> bool:
    hint = "Y/n" if default else "y/N"
    raw = input_fn(f"{prompt} [{hint}]: ").strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes", "1", "true", "是"}


def ensure_config_and_models(
    config_path: Path,
    *,
    skip_models: bool = False,
    out: OutputFn = print,
    init_fn: Callable[[Path], int] | None = None,
    download_fn: Callable[[Path, list[str]], None] | None = None,
) -> AppConfig:
    """Auto-create `config.yaml` and download missing speech models so first run needs zero manual prep."""
    if not config_path.exists():
        out(f"→ 未检测到 {config_path}，自动生成默认配置...")
        if init_fn is not None:
            init_fn(config_path)
        else:
            from xiao_speaker_assistant.cli import cmd_init

            cmd_init(config_path, force=False)
    config = load_config(config_path)

    if not skip_models and not speech_models_ready(config):
        models_dir = Path(config.speech.models_dir).expanduser()
        out(f"→ 检测到本地唤醒/语音模型未就绪，自动下载到 {models_dir} ...")
        if download_fn is not None:
            download_fn(models_dir, list(config.speech.local_keywords))
        else:
            download_models(models_dir, list(config.speech.local_keywords))
    return config


def run_interactive_up_wizard(
    config: AppConfig,
    config_path: Path,
    *,
    mode_override: str | None = None,
    speaker_host_override: str | None = None,
    non_interactive: bool = False,
    input_fn: InputFn = input,
    out: OutputFn = print,
    ssh_switch_fn: Callable[[str, str, bool], tuple[bool, str]] | None = None,
) -> dict[str, object]:
    """Guide mode choice, persist config, optionally push speaker target / generate NAS compose.

    Returns a dict with:
      - `config`: updated `AppConfig`
      - `mode`: chosen connection mode (`lan_pc` | `lan_nas` | `wan_relay`)
      - `should_serve`: True for `lan_pc` / `wan_relay`, False if NAS compose-only
      - `compose_path`: Path | None (written when mode == `lan_nas`)
      - `speaker_switched`: bool
      - `speaker_url`: str
    """
    detected_ip = detect_lan_ip()
    cur = config.connection

    if mode_override:
        chosen_mode = mode_override
    elif non_interactive or not sys.stdin.isatty():
        chosen_mode = cur.mode
    else:
        out("")
        out("=== 糯米糯米 · 一键启动向导 ===")
        out(f"  1. 局域网电脑直连 (lan_pc)   — 推荐，24kHz 极低延迟（本机 IP: {detected_ip or '自动探测'}）")
        out("  2. 局域网 NAS Docker (lan_nas) — 24×7 低功耗，自动生成 NAS docker-compose.yml")
        out("  3. 跨网中继模式 (wan_relay)  — 异地远程连接")
        default_idx = {"lan_pc": "1", "lan_nas": "2", "wan_relay": "3"}.get(cur.mode, "1")
        choice = _prompt_with_default("请选择运行模式 (1/2/3)", default_idx, input_fn=input_fn)
        chosen_mode = {
            "1": "lan_pc",
            "lan_pc": "lan_pc",
            "2": "lan_nas",
            "lan_nas": "lan_nas",
            "3": "wan_relay",
            "wan_relay": "wan_relay",
        }.get(choice.lower(), cur.mode)

    lan_host = cur.lan_host
    lan_port = cur.lan_port
    nas_host = cur.nas_host
    nas_port = cur.nas_port
    nas_console_port = cur.nas_console_port
    nas_data_dir = cur.nas_data_dir
    nas_models_dir = cur.nas_models_dir
    nas_network_mode = cur.nas_network_mode
    relay_url = cur.relay_url
    speaker_host = (speaker_host_override or "").strip() or cur.speaker_host

    interactive = (not non_interactive) and (mode_override is None or sys.stdin.isatty())
    if not non_interactive and sys.stdin.isatty():
        if chosen_mode == "lan_pc":
            lan_host = _prompt_with_default(
                "本机局域网 IP（直接回车使用自动探测）",
                lan_host or detected_ip,
                input_fn=input_fn,
            )
            port_raw = _prompt_with_default("本机语音监听端口", str(lan_port), input_fn=input_fn)
            if port_raw.isdigit():
                lan_port = int(port_raw)
        elif chosen_mode == "lan_nas":
            nas_host = _prompt_with_default(
                "NAS 局域网 IP 或域名",
                nas_host or detected_ip,
                input_fn=input_fn,
            )
            port_raw = _prompt_with_default("NAS 语音端口 (WS)", str(nas_port), input_fn=input_fn)
            if port_raw.isdigit():
                nas_port = int(port_raw)
            cport_raw = _prompt_with_default("NAS 控制台端口 (HTTP)", str(nas_console_port), input_fn=input_fn)
            if cport_raw.isdigit():
                nas_console_port = int(cport_raw)
            nas_data_dir = _prompt_with_default("NAS 数据目录", nas_data_dir, input_fn=input_fn)
            nas_models_dir = _prompt_with_default("NAS 模型目录", nas_models_dir, input_fn=input_fn)
        else:
            relay_url = _prompt_with_default(
                "中继服务器地址 (wss://...)",
                relay_url,
                input_fn=input_fn,
            )

        if not speaker_host_override:
            speaker_host = _prompt_with_default(
                "小爱音箱局域网 IP（可选：填写后自动把音箱切过来；如果已在 Web 控制台点一键切换可直接回车跳过）",
                speaker_host,
                input_fn=input_fn,
            )

    validated = validate_connection_fields(
        mode=chosen_mode,
        lan_host=lan_host,
        lan_port=lan_port,
        nas_host=nas_host,
        nas_port=nas_port,
        nas_console_port=nas_console_port,
        nas_data_dir=nas_data_dir,
        nas_models_dir=nas_models_dir,
        nas_network_mode=nas_network_mode,
        relay_url=relay_url,
        relay_token_env=cur.relay_token_env,
        relay_also_serve_local=cur.relay_also_serve_local,
        speaker_host=speaker_host,
    )
    persist_runtime_settings(config_path, connection_updates=validated)
    for k, v in validated.items():
        setattr(config.connection, k, v)
    if chosen_mode == "lan_pc":
        config.speaker.ws_port = validated["lan_port"]
    elif chosen_mode == "lan_nas":
        config.speaker.ws_port = validated["nas_port"]

    speaker_url = derive_speaker_server_url(config.connection, detected_lan_ip=detected_ip)
    speaker_switched = False
    clear_tunnel = chosen_mode in {"lan_pc", "lan_nas"}

    # If user provided a speaker LAN IP and has SSH key available, push & restart automatically!
    if speaker_host and "<" not in speaker_url and ">" not in speaker_url:
        should_push = True
        if interactive and not speaker_host_override:
            should_push = _prompt_yes_no(
                f"是否立即通过局域网 SSH 将音箱 ({speaker_host}) 切换到 {speaker_url}？",
                default=True,
                input_fn=input_fn,
            )
        if should_push:
            if ssh_switch_fn is not None:
                ok, detail = ssh_switch_fn(speaker_host, speaker_url, clear_tunnel)
            else:
                ok, detail = _default_ssh_switch_speaker(speaker_host, speaker_url, clear_tunnel=clear_tunnel)
            if ok:
                speaker_switched = True
                out(f"✓ 音箱已自动切换到 {speaker_url} 并重启完成！")
            else:
                out(f"! 自动 SSH 切换未完成（{detail}）")
                out("  提示：如果音箱当前连着旧电脑/中继，直接打开旧电脑或 https://nomi.mxhan.com 控制台点「一键推送到在线音箱」即可，无需拷贝 SSH 密钥！")

    compose_path: Path | None = None
    should_serve = True
    if chosen_mode == "lan_nas":
        compose_path = config_path.parent / "docker-compose.nas.yml"
        compose_path.write_text(render_nas_docker_compose(config), encoding="utf-8")
        out(f"✓ 已生成 NAS 专用编排文件：{compose_path.resolve()}")
        out(f"  在 NAS 上运行：docker compose -f {compose_path.name} up -d")
        if interactive and not os.environ.get("XSA_IN_DOCKER"):
            should_serve = _prompt_yes_no(
                "是否在当前机器直接启动服务（选 N 仅生成 NAS 配置退出）？",
                default=False,
                input_fn=input_fn,
            )
        else:
            should_serve = False

    # Helpful LLM key reminder without blocking startup
    prov = config.llm.default_provider
    if prov in {"openai_compatible", "codex_api"} and not read_env_secret(config.llm.providers.codex_api.api_key_env):
        out(f"! 提示：尚未检测到环境变量 {config.llm.providers.codex_api.api_key_env}，请先 export 后再对话。")
    elif prov == "gemini_api" and not read_env_secret(config.llm.providers.gemini_api.api_key_env):
        out(f"! 提示：尚未检测到环境变量 {config.llm.providers.gemini_api.api_key_env}，请先 export 后再对话。")

    plan = build_connection_setup_plan(config, detected_lan_ip=detected_ip)
    out(f"→ 目标音箱连接地址：{plan['computed']['speaker_server_url']}")
    out(f"→ Web 控制台地址：{plan['computed']['console_url']}")

    return {
        "config": config,
        "mode": chosen_mode,
        "should_serve": should_serve,
        "compose_path": compose_path,
        "speaker_switched": speaker_switched,
        "speaker_url": speaker_url,
    }


def _default_ssh_switch_speaker(
    speaker_host: str,
    server_url: str,
    *,
    clear_tunnel: bool,
) -> tuple[bool, str]:
    deployer = SpeakerDeployer(speaker_host)
    if not deployer.key_path.expanduser().is_file():
        return False, f"未找到 SSH 私钥 {deployer.key_path}"
    if clear_tunnel:
        r_clear = deployer.clear_tunnel_config()
        if r_clear.returncode != 0:
            return False, r_clear.stderr.strip() or f"clear_tunnel exit {r_clear.returncode}"
    r_url = deployer.update_server_url(server_url)
    if r_url.returncode != 0:
        return False, r_url.stderr.strip() or f"update_server_url exit {r_url.returncode}"
    r_rst = deployer.restart()
    if r_rst.returncode != 0:
        return False, r_rst.stderr.strip() or f"restart exit {r_rst.returncode}"
    return True, "ok"
