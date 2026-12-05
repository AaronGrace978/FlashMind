#!/usr/bin/env bash
# Start the FlashMind Godot server on a machine without a display.
#   scripts/godot_server.sh [PORT] [extra godot args...]
# GODOT=/path/to/godot to pick the binary; HOST=0.0.0.0 to accept remote clients.
set -euo pipefail
PORT="${1:-7777}"; shift || true
GODOT="${GODOT:-godot}"
HOST="${HOST:-127.0.0.1}"
DIR="$(cd "$(dirname "$0")/.." && pwd)/godot"
if ! command -v "$GODOT" >/dev/null 2>&1; then
  echo "Godot not found: install Godot 4.3+ or set GODOT=/path/to/godot" >&2
  exit 1
fi
if [ -z "${DISPLAY:-}" ] && command -v xvfb-run >/dev/null 2>&1; then
  exec xvfb-run -a -s "-screen 0 1280x720x24" "$GODOT" --path "$DIR" "$@" -- --server --port "$PORT" --host "$HOST"
fi
exec "$GODOT" --path "$DIR" "$@" -- --server --port "$PORT" --host "$HOST"
