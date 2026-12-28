# Xiao Speaker Assistant

English | [简体中文](./README.md)

Connect a **Xiaomi Smart Speaker Pro (`OH2P`, Type-C)** to an **always-on AI voice hub**, featuring **local `Hi Nomi` / `糯米糯米` wake-word detection**, **full-duplex hardware AEC echo cancellation with barge-in**, **household voiceprint recognition**, **multi-turn conversational context**, **LLM + pre-warmed Edge-TTS + cross-network streaming playback**, **a Web console with latency trace breakdown**, and a built-in standard MCP toolset (weather, web search, long-term memory, scheduled reminders, Outlook email, browser, Xiaohongshu MCP, and local files).

## Architecture

```text
[OH2P Xiaomi Smart Speaker Pro]
  ├─ Stock XiaoAI (preserved intact for smart-home controls and alarms)
  └─ Minimal SSH patch + /data/xiaoai-agent/boot.sh + client
         │
         ├── Direct LAN ws://<Host_IP>:4399
         └── Or cross-network via Dropbear SSH + Relay wss://<Relay>/xsa/ws/speaker ↔ /xsa/ws/host
         ▼
[Host (macOS / Linux)]
  ├─ Audio front-end: 2ch hardware loopback FDAF AEC + 80Hz high-pass filter + optional dynamic AGC
  ├─ Wake & barge-in: CN/EN KWS + Silero VAD + 3D-Speaker voiceprint recognition
  ├─ Speech recognition (4 options): sense_voice / paraformer (local offline) | doubao_flash / openai_whisper | xiaoai_asr
  ├─ Dialogue & low-latency TTS: OpenAI-Compatible / Gemini API / OpenCode V2 / Codex → pre-warmed Edge-TTS WSS + streaming PCM
  ├─ Web console (`http://127.0.0.1:4397/`, optional remote password gate):
  │    ├─ Live speaker online status, 14-day usage/cost/latency trends, last 10 trace stage breakdowns
  │    └─ Hot-reload model/voice/speed/wake-word, capability toggles, memory/voiceprint/reminder management
  └─ Unified MCP Server (`xsa mcp-server` / `/mcp`): 25+ tools shared by OpenAI-Compatible and OpenCode providers
```

## Quick Start

### 1. One-Command Setup Wizard (Recommended: auto-init config, download models, choose mode, switch speaker)

```bash
# macOS base tools (Linux only needs ffmpeg)
brew install uv ffmpeg

# Install Python dependencies (in Mainland China, optionally append --default-index https://mirrors.aliyun.com/pypi/simple)
uv sync --extra dev

# Generates config.yaml, downloads missing speech models, and walks through LAN PC / NAS Docker / WAN Relay setup
# Optionally configures background auto-start + keep-awake (or pass --install-service directly)
uv run xsa up
```

> **Migrating an online speaker to a new home PC/NAS (without copying SSH keys)**: After running `uv run xsa up` on the new machine, open the current console (e.g. `https://nomi.mxhan.com/` or `http://127.0.0.1:4397/`), enter the new PC/NAS IP under "Connection Mode & Deployment Config", save, and click **"Push to Online Speaker"** — the speaker switches to the new host and reconnects automatically.

### 2. Configure an LLM Manually (Pick Any One) and Self-Check

- **Simplest option: any OpenAI-compatible endpoint (OpenAI / DeepSeek / SiliconFlow / Ollama)**
  ```bash
  export OPENAI_API_KEY="sk-..."
  # Set llm.default_provider: openai_compatible in config.yaml (configured in the default template)
  uv run xsa doctor
  ```
- **Google Gemini API**: Set `llm.default_provider: gemini_api` and `export GEMINI_API_KEY="..."`
- **Local OpenCode V2 / Codex CLI**: Set `llm.default_provider: opencode` or `codex`

### 3. Start the Gateway and Open the Web Console

```bash
# Start locally (launches both voice gateway :4399 and Web console http://127.0.0.1:4397/)
./scripts/start_mac_gateway.sh --asr sense_voice

# Or run the CLI directly
uv run xsa serve --asr sense_voice
```

Open **`http://127.0.0.1:4397/`** in your browser to inspect live speaker status, 14-day latency and usage trends, and stage-by-stage trace timings for the last 10 turns, and hot-update models, voices, wake words, and capability switches.

## Three Connection Modes (Switchable from the Same Console Page)

Switch between modes in the Web console at **`http://127.0.0.1:4397/` → Connection Mode & Deployment Config** or via `connection.mode` in `config.yaml`:

| Mode (`connection.mode`) | Best For | Link & Audio | One-Command Speaker Switch |
| --- | --- | --- | --- |
| **`lan_pc` (Recommended · Direct LAN PC)** | Always-on Mac / Windows / Linux host on the same LAN as the speaker | `ws://<PC_IP>:4399` · 24kHz direct link, zero relay hops | `python3 scripts/deploy_speaker_client.py --host <SPEAKER_IP> --clear-tunnel --server-url ws://<PC_IP>:4399 --restart --status` |
| **`lan_nas` (LAN NAS Docker)** | Synology / fnOS / ZSpace / QNAP / Linux NAS running 24×7 | `ws://<NAS_IP>:4399` · 24kHz direct LAN; console generates `docker-compose.yml` | `python3 scripts/deploy_speaker_client.py --host <SPEAKER_IP> --clear-tunnel --server-url ws://<NAS_IP>:4399 --restart --status` |
| **`wan_relay` (Cross-Network Relay)** | Host at work and speaker at home across networks | `wss://<RELAY_DOMAIN>/ws/speaker` + Dropbear SSH tunnel · 16kHz jitter-resilient | `python3 scripts/deploy_speaker_client.py --host <SPEAKER_IP> --server-url wss://<RELAY_DOMAIN>/ws/speaker --restart --status` |

### 4. Safe OH2P SSH Flashing & Cross-Network Relay Deployment

- **Enable SSH on OH2P for the first time (dual-read verification)**: See [`flash/README.md`](flash/README.md).
- **Deploy the cross-network relay (no public IP required, with secure remote console tunnel)**: See [`relay/README.md`](relay/README.md).
- **Push configuration to the speaker**:
  ```bash
  python3 scripts/deploy_speaker_client.py --host <SPEAKER_IP> --server-url wss://<YOUR_RELAY_DOMAIN>/ws/speaker --restart --status
  ```
- **Auto-start & keep-awake on boot (macOS LaunchAgent)**:
  ```bash
  python3 scripts/install_launchagent.py --asr sense_voice --relay wss://<YOUR_RELAY_DOMAIN> --keep-awake --install
  ```

### 5. Docker Deployment (Linux / NAS / Server)

```bash
mkdir -p data models
cp config.example.yaml data/config.yaml
# Note: on Linux hosts where your user is not UID 1000, ensure data/ and models/ are writable by UID 1000 in the container
# Configure llm.default_provider in data/config.yaml (openai_compatible by default)
# Set XSA_CONSOLE_PASSWORD to enable password login for bridged Web console access (/mcp stays local-only)
docker compose run --rm xiao-speaker-assistant --config /data/config.yaml download-models
OPENAI_API_KEY="sk-..." XSA_CONSOLE_PASSWORD="your-strong-password" docker compose up -d
```

### 6. Optional Capabilities (Outlook / MCP Server / Search Providers)

```bash
# Optional: enable higher-quality web search (falls back to Bing by default)
export TAVILY_API_KEY="tvly-..."
# Or self-hosted SearXNG: export SEARXNG_URL="http://127.0.0.1:8080"

# Outlook device-code login (credentials stored in a 0600 private file, without touching login Keychain)
export OUTLOOK_CLIENT_ID="YOUR_AZURE_APP_CLIENT_ID"
uv run xsa outlook-login

# Run as a stdio MCP Server for external clients
uv run xsa mcp-server
```

## Tests

```bash
uv run pytest
```
