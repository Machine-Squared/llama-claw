#!/usr/bin/env bash
# E2E for the reason-tag remapping (src/error-bridge.ts): the mock answers
# with HTTP 200 SSE carrying a MALFORMED frame, so OUR pinned @opencode/ai
# copy raises InvalidProviderOutputError mid-stream — a tag OpenCode >= 2.6
# core renamed to InvalidOutput. Pre-fix, core's withReason crashed on the
# foreign tag:
#   TypeError: undefined is not an object (evaluating 'Pe.cases[i._tag].fields')
# and the session never settled (or died as an unclassifiable "unknown").
# The bridge must remap the reason onto core's taxonomy so the session settles
# with a real error instead.
#
#   ./scripts/e2e-malformed.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PORT=${PORT:-19932}
KEY=${KEY:-topsecret}
SERVE_PORT=${SERVE_PORT:-19232}
DIR=/tmp/opencode/llama-claw-e2e-malformed

cleanup() {
  [ -n "${MOCK_PID:-}" ] && kill "$MOCK_PID" 2>/dev/null || true
  [ -n "${SERVE_PID:-}" ] && kill "$SERVE_PID" 2>/dev/null || true
}
trap cleanup EXIT

mkdir -p "$DIR"
CHAT_MALFORMED=1 KEY="$KEY" PORT="$PORT" node "$REPO/scripts/mock-swap.mjs" >"$DIR/mock.log" 2>&1 &
MOCK_PID=$!
sleep 0.5

echo "=== booting opencode serve against malformed-frame mock ==="
SERVE_OUT="$DIR/serve.out"
KEEP=1 SERVE_PORT="$SERVE_PORT" SWAP_URL="http://127.0.0.1:$PORT/v1" SWAP_KEY="$KEY" \
  CFG="$DIR/config" LOG="$DIR/serve.log" \
  "$REPO/scripts/e2e-serve.sh" >"$SERVE_OUT" 2>&1 || { cat "$SERVE_OUT"; exit 1; }
PW=$(grep -oE 'server password [A-Za-z0-9_-]+' "$DIR/serve.log" | head -1 | awk '{print $3}')
SERVE_PID=$(grep -oE 'pid: +[0-9]+' "$SERVE_OUT" | grep -oE '[0-9]+' | head -1)
[ -n "$PW" ] || { echo "no server password — serve log:"; tail -40 "$DIR/serve.log"; exit 1; }
AUTH="opencode:$PW"
BASE="http://127.0.0.1:$SERVE_PORT"

echo "=== sending prompt to model 'plain' ==="
SRESP=$(curl -sS -u "$AUTH" -X POST "$BASE/api/session" -H 'content-type: application/json' \
  -d '{"title":"llama-claw e2e malformed","model":{"id":"plain","providerID":"llama-swap"}}')
SID=$(echo "$SRESP" | jq -r '.data.id // empty')
[ -n "$SID" ] || { echo "session create failed: $SRESP"; exit 1; }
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
if echo "$ERR" | grep -qE "Pe\.cases|_tag\].fields"; then
  echo "FAIL: core crashed on the foreign reason tag"
  exit 1
elif [ -z "$ERR" ]; then
  echo "FAIL: session never settled — inspect $DIR/"
  exit 1
elif echo "$ERR" | grep -q "server is shutting down"; then
  echo "FAIL: unexpected error shape — inspect $DIR/"
  exit 1
else
  echo "PASS: malformed-frame error settled the session cleanly (remapped reason: ${ERR})"
fi
