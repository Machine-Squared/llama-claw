#!/usr/bin/env bash
# E2E for cross-copy error bridging (src/error-bridge.ts):
# the mock answers a chat request with HTTP 200 whose SSE body carries only a
# provider error frame (llama-swap/llama.cpp shutdown shape). OpenCode's
# session must surface "server is shutting down" — NOT the generic
# "Failed to parse llama-claw/interactions event" that core emits when the
# error fails its `instanceof AIError` gate (llama-claw carries its own copy
# of @opencode/ai, so raw errors from the stock protocol never pass it).
#
#   ./scripts/e2e-error.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PORT=${PORT:-19931}
KEY=${KEY:-topsecret}
SERVE_PORT=${SERVE_PORT:-19231}

cleanup() {
  [ -n "${MOCK_PID:-}" ] && kill "$MOCK_PID" 2>/dev/null || true
  [ -n "${SERVE_PID:-}" ] && kill "$SERVE_PID" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p /tmp/opencode/llama-claw-e2e-error
CHAT_ERROR=sse KEY="$KEY" PORT="$PORT" node "$REPO/scripts/mock-swap.mjs" >/tmp/opencode/llama-claw-e2e-error/mock.log 2>&1 &
MOCK_PID=$!
sleep 0.5

echo "=== booting opencode serve against error mock ==="
SERVE_OUT=/tmp/opencode/llama-claw-e2e-error/serve.out
KEEP=1 SERVE_PORT="$SERVE_PORT" SWAP_URL="http://127.0.0.1:$PORT/v1" SWAP_KEY="$KEY" \
  LLAMA_CLAW_DEBUG=/tmp/opencode/llama-claw-e2e-error/plugin.log \
  CFG=/tmp/opencode/llama-claw-e2e-error/config LOG=/tmp/opencode/llama-claw-e2e-error/serve.log \
  "$REPO/scripts/e2e-serve.sh" >"$SERVE_OUT" 2>&1 || { cat "$SERVE_OUT"; exit 1; }
PW=$(grep -oE 'server password [A-Za-z0-9_-]+' /tmp/opencode/llama-claw-e2e-error/serve.log | head -1 | awk '{print $3}')
SERVE_PID=$(grep -oE 'pid: +[0-9]+' "$SERVE_OUT" | grep -oE '[0-9]+' | head -1)
[ -n "$PW" ] || { echo "no server password — serve log:"; tail -40 /tmp/opencode/llama-claw-e2e-error/serve.log; exit 1; }
AUTH="opencode:$PW"
BASE="http://127.0.0.1:$SERVE_PORT"

echo "=== sending prompt to model 'plain' ==="
SRESP=$(curl -sS -u "$AUTH" -X POST "$BASE/api/session" -H 'content-type: application/json' \
  -d '{"title":"llama-claw e2e error","model":{"id":"plain","providerID":"llama-swap"}}')
SID=$(echo "$SRESP" | jq -r '.data.id // empty')
[ -n "$SID" ] || { echo "session create failed: $SRESP"; exit 1; }
# NB: prompt `id` (when present) must be a msg_* id; omit it and let core mint one.
curl -fsS -u "$AUTH" -X POST "$BASE/api/session/$SID/prompt" -H 'content-type: application/json' \
  -d '{"text":"ping"}' >/dev/null

ERR=""
for i in $(seq 1 90); do
  ERR=$(curl -fsS -u "$AUTH" "$BASE/api/session/$SID/message" 2>/dev/null \
    | jq -r '[.data[] | select(.type=="idle" and .error != null) | .error.message] | first // empty' || true)
  [ -n "$ERR" ] && break
  sleep 2
done

echo "=== session error: ${ERR:-<none within 90s>} ==="
if echo "$ERR" | grep -q "server is shutting down"; then
  echo "PASS: real provider error surfaced through the cross-copy bridge"
elif echo "$ERR" | grep -q "Failed to parse"; then
  echo "FAIL: error still masked by core's generic parse failure"
  exit 1
else
  echo "FAIL: unexpected error (or no error) — inspect /tmp/opencode/llama-claw-e2e-error/"
  exit 1
fi
