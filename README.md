# Xiao Speaker Assistant

[English](./README.en.md) | 简体中文

将 **Xiaomi 智能音箱 Pro (`OH2P`, Type-C)** 接入 **常驻 AI 语音中枢**，支持 **`Hi Nomi` / `糯米糯米` 本地唤醒**、**全双工硬件 AEC 回声消除与随时插话打断**、**家庭声纹识别**、**多轮上下文对话**、**LLM + 预热 Edge-TTS + 跨网流式播报**、**可视化 Web 控制台与延迟 Trace 拆解**，并内置标准 MCP 工具集（天气、联网搜索、长期记忆、定时提醒、Outlook 邮件、浏览器、小红书 MCP 与本地文件）。

## 整体架构

```text
[OH2P 小米智能音箱 Pro]
  ├─ 原厂超级小爱（完整保留，日常控家电/闹钟互不干扰）
  └─ 最小化 SSH 补丁 + /data/xiaoai-agent/boot.sh + client
         │
         ├── 局域网直连 ws://<Host_IP>:4399
         └── 或跨网经 Dropbear SSH + 中继 wss://<Relay>/xsa/ws/speaker ↔ /xsa/ws/host
         ▼
[主机端 (macOS / Linux)]
  ├─ 音频前端：2ch 硬件回采 FDAF AEC + 80Hz 高通滤波 + 可选动态 AGC
  ├─ 唤醒与打断：中英文 KWS + Silero VAD + 3D-Speaker 声纹识别
  ├─ 语音识别 (4 选 1)：sense_voice / paraformer（本地离线）| doubao_flash / openai_whisper | xiaoai_asr
  ├─ 对话与低延迟播报：OpenAI-Compatible / Gemini API / OpenCode V2 / Codex → 预热 Edge-TTS WSS + 流式 PCM
  ├─ Web 控制台 (`http://127.0.0.1:4397/`，支持远端安全口令门禁)：
  │    ├─ 音箱实时在线状态、14 日用量/花费/延迟趋势、最近 10 次 Trace 阶段耗时拆解
  │    └─ 模型/音色/语速/唤醒词热更新、能力开关、记忆/声纹/定时提醒管理
  └─ 统一 MCP Server (`xsa mcp-server` / `/mcp`)：25+ 工具，OpenAI-Compatible 与 OpenCode 共享全量能力
```

## 快速开始

### 1. 一键向导启动（推荐，自动初始化配置 + 下载模型 + 选择模式 + 切换音箱）

```bash
# macOS 安装基础工具（Linux 安装 ffmpeg 即可）
brew install uv ffmpeg

# 安装 Python 依赖（中国大陆用户可追加 --default-index https://mirrors.aliyun.com/pypi/simple）
uv sync --extra dev

# 一条命令搞定：自动生成 config.yaml、自动下载缺失语音模型、交互选择「局域网电脑 / NAS Docker / 跨网中继」
# 可选顺手配置后台开机自启+防休眠（或直接追加 --install-service）
uv run xsa up
```

> **已有在线音箱迁到家里新电脑/NAS（无需拷贝 SSH 密钥）**：在新电脑上跑完 `uv run xsa up` 后，打开当前控制台（如 `https://nomi.mxhan.com/` 或 `http://127.0.0.1:4397/`），在「连接模式与部署配置」里填入新电脑/NAS IP → 保存 → 点击 **「一键推送到在线音箱」**，音箱就会自动切到新主机并重启连接。

### 2. 手动配置大模型（任选其一）并自检

- **最简单（推荐外人上手）：任意 OpenAI 兼容接口（OpenAI / DeepSeek / SiliconFlow / Ollama）**
  ```bash
  export OPENAI_API_KEY="sk-..."
  # 在 config.yaml 中设置 llm.default_provider: openai_compatible（默认模板已配置）
  uv run xsa doctor
  ```
- **Google Gemini API**：设置 `llm.default_provider: gemini_api` 并 `export GEMINI_API_KEY="..."`
- **本机 OpenCode V2 / Codex CLI**：设置 `llm.default_provider: opencode` 或 `codex`

### 3. 启动网关与打开 Web 控制台

```bash
# 本地启动（同时启动语音网关 :4399 与 Web 控制台 http://127.0.0.1:4397/）
./scripts/start_mac_gateway.sh --asr sense_voice

# 或直接运行 CLI
uv run xsa serve --asr sense_voice
```

打开浏览器访问 **`http://127.0.0.1:4397/`** 即可查看实时音箱在线状态、近 14 日延迟与用量趋势、最近 10 次对话 Trace 耗时拆解，并热更新模型、音色、唤醒词与能力开关。

## 三种连接模式（同一控制台页面切换）

在 Web 控制台 **`http://127.0.0.1:4397/` → 连接模式与部署配置** 或 `config.yaml` 的 `connection.mode` 中可自由切换：

| 模式 (`connection.mode`) | 适用场景 | 链路与音频 | 一键切换音箱命令 |
| --- | --- | --- | --- |
| **`lan_pc`（推荐 · 局域网电脑直连）** | 家里常开 Mac / Windows / Linux 电脑与音箱同局域网 | `ws://<电脑IP>:4399` · 24kHz 高清直连，无中继跳数 | `python3 scripts/deploy_speaker_client.py --host <音箱IP> --clear-tunnel --server-url ws://<电脑IP>:4399 --restart --status` |
| **`lan_nas`（局域网 NAS Docker）** | 群晖 / 飞牛 / 极空间 / 威联通 / Linux NAS 24×7 运行 | `ws://<NAS_IP>:4399` · 24kHz 局域网直连，控制台自动生成 `docker-compose.yml` | `python3 scripts/deploy_speaker_client.py --host <音箱IP> --clear-tunnel --server-url ws://<NAS_IP>:4399 --restart --status` |
| **`wan_relay`（跨网中继模式）** | 主机在公司、音箱在家里等跨网环境 | `wss://<中继域名>/ws/speaker` + Dropbear SSH 隧道 · 16kHz 抗抖动 | `python3 scripts/deploy_speaker_client.py --host <音箱IP> --server-url wss://<中继域名>/ws/speaker --restart --status` |

### 4. OH2P 音箱安全刷机与跨网中继部署

- **首次给 OH2P 开 SSH（安全双读校验）**：见 [`flash/README.md`](flash/README.md)。
- **部署跨网中继（免公网 IP，含远端控制台安全隧道）**：见 [`relay/README.md`](relay/README.md)。
- **音箱端推送配置**：
  ```bash
  python3 scripts/deploy_speaker_client.py --host <音箱IP> --server-url wss://<你的中继域名>/ws/speaker --restart --status
  ```
- **开机自启防休眠（macOS LaunchAgent）**：
  ```bash
  python3 scripts/install_launchagent.py --asr sense_voice --relay wss://<你的中继域名> --keep-awake --install
  ```

### 5. Docker 一键部署（Linux / NAS / 服务器）

```bash
mkdir -p data models
cp config.example.yaml data/config.yaml
# 注意：在 Linux 宿主机如非 UID 1000，确保 data/ 与 models/ 对容器内 UID 1000 可写
# 在 data/config.yaml 中配置 llm.default_provider（默认模板已配置 openai_compatible）
# 并设置 XSA_CONSOLE_PASSWORD（Docker 桥接访问 Web 控制台时启用口令登录；/mcp 保持本地隔离）
docker compose run --rm xiao-speaker-assistant --config /data/config.yaml download-models
OPENAI_API_KEY="sk-..." XSA_CONSOLE_PASSWORD="your-strong-password" docker compose up -d
```

### 6. 可选能力（Outlook / MCP Server / 搜索源）

```bash
# 可选：启用高质量联网搜索（默认自动回退 Bing）
export TAVILY_API_KEY="tvly-..."
# 或自建 SearXNG：export SEARXNG_URL="http://127.0.0.1:8080"

# Outlook 设备码登录（凭据 0600 私有文件存储，不碰登录钥匙串）
export OUTLOOK_CLIENT_ID="你的Azure应用ClientID"
uv run xsa outlook-login

# 作为 stdio MCP Server 供外部客户端调用
uv run xsa mcp-server
```

## 测试

```bash
uv run pytest
```
