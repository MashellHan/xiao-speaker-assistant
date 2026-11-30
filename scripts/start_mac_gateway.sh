#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ENV_FILE="${XSA_ENV_FILE:-$HOME/.config/xiao-speaker-assistant/env}"
if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
fi

WITH_MCP="false"
HAS_RELAY="false"
EXPLICIT_LAN_MODE="false"
CONFIG_FILE="config.yaml"
EXPLICIT_PORT=""
PASS_ARGS=()
BRIDGE_PASS_ARGS=()

NEXT_KIND=""
for arg in "$@"; do
  if [ -n "$NEXT_KIND" ]; then
    case "$NEXT_KIND" in
      mode)
        if [ "$arg" = "wan_relay" ]; then
          HAS_RELAY="true"
        else
          EXPLICIT_LAN_MODE="true"
        fi
        PASS_ARGS+=("--mode" "$arg")
        BRIDGE_PASS_ARGS+=("--mode" "$arg")
        ;;
      config)
        CONFIG_FILE="$arg"
        PASS_ARGS+=("--config" "$arg")
        BRIDGE_PASS_ARGS+=("--config" "$arg")
        ;;
      port)
        EXPLICIT_PORT="$arg"
        PASS_ARGS+=("--port" "$arg")
        ;;
    esac
    NEXT_KIND=""
    continue
  fi

  case "$arg" in
    --with-mcp)
      WITH_MCP="true"
      ;;
    --mode)
      NEXT_KIND="mode"
      ;;
    --mode=wan_relay)
      HAS_RELAY="true"
      PASS_ARGS+=("$arg")
      BRIDGE_PASS_ARGS+=("$arg")
      ;;
    --mode=lan_pc|--mode=lan_nas)
      EXPLICIT_LAN_MODE="true"
      PASS_ARGS+=("$arg")
      BRIDGE_PASS_ARGS+=("$arg")
      ;;
    --config)
      NEXT_KIND="config"
      ;;
    --config=*)
      CONFIG_FILE="${arg#--config=}"
      PASS_ARGS+=("$arg")
      BRIDGE_PASS_ARGS+=("$arg")
      ;;
    --port)
      NEXT_KIND="port"
      ;;
    --port=*)
      EXPLICIT_PORT="${arg#--port=}"
      PASS_ARGS+=("$arg")
      ;;
    --relay|--relay=*)
      HAS_RELAY="true"
      PASS_ARGS+=("$arg")
      BRIDGE_PASS_ARGS+=("$arg")
      ;;
    *)
      PASS_ARGS+=("$arg")
      BRIDGE_PASS_ARGS+=("$arg")
      ;;
  esac
done

# Inspect config.yaml `connection.mode` & `connection.lan_port` when not overridden on CLI.
CFG_MODE=""
CFG_LAN_PORT=""
if [ -f "$CONFIG_FILE" ] && [ -x ".venv/bin/python" ]; then
  read -r CFG_MODE CFG_LAN_PORT < <(.venv/bin/python - "$CONFIG_FILE" <<'PY' 2>/dev/null || echo "" ""
import sys, yaml
try:
    data = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
    conn = data.get("connection") or {}
    spk = data.get("speaker") or {}
    mode = str(conn.get("mode") or "")
    port = conn.get("lan_port") or spk.get("ws_port") or 4399
    print(mode, int(port))
except Exception:
    print("", "")
PY
  )
fi

if [ "$HAS_RELAY" = "false" ] && [ "$EXPLICIT_LAN_MODE" = "false" ] && [ "$CFG_MODE" = "wan_relay" ]; then
  HAS_RELAY="true"
fi

LISTEN_PORT="${EXPLICIT_PORT:-${CFG_LAN_PORT:-4399}}"
INTERNAL_PORT="4398"
if [ "$LISTEN_PORT" = "4398" ]; then
  INTERNAL_PORT="4394"
fi

MCP_PID=""
if [ "$WITH_MCP" = "true" ]; then
  ./scripts/start_mcp_services.sh &
  MCP_PID=$!
fi

# When using an outbound relay, do not expose an unauthenticated LAN port (0.0.0.0:4399)
# unless explicitly opted in with XSA_LOCAL_LAN_BRIDGE=1.
LOCAL_BRIDGE="${XSA_LOCAL_LAN_BRIDGE:-}"
if [ -z "$LOCAL_BRIDGE" ]; then
  if [ "$HAS_RELAY" = "true" ]; then
    LOCAL_BRIDGE="0"
  else
    LOCAL_BRIDGE="1"
  fi
fi

if [ "$LOCAL_BRIDGE" = "1" ]; then
  uv run --no-sync xsa serve --host 127.0.0.1 --port "$INTERNAL_PORT" ${BRIDGE_PASS_ARGS[@]+"${BRIDGE_PASS_ARGS[@]}"} &
  SRV_PID=$!
  cleanup() {
    kill "$SRV_PID" ${MCP_PID:+"$MCP_PID"} >/dev/null 2>&1 || true
  }
  trap cleanup EXIT INT TERM
  if [ "$(uname -s)" = "Darwin" ] && [ -x /usr/bin/python3 ]; then
    /usr/bin/python3 scripts/tcp_bridge.py --listen-port "$LISTEN_PORT" --target-port "$INTERNAL_PORT"
  else
    python3 scripts/tcp_bridge.py --listen-port "$LISTEN_PORT" --target-port "$INTERNAL_PORT"
  fi
else
  uv run --no-sync xsa serve --host 127.0.0.1 --port "$INTERNAL_PORT" ${PASS_ARGS[@]+"${PASS_ARGS[@]}"} &
  SRV_PID=$!
  cleanup() {
    kill "$SRV_PID" ${MCP_PID:+"$MCP_PID"} >/dev/null 2>&1 || true
  }
  trap cleanup EXIT INT TERM
  wait "$SRV_PID"
fi
