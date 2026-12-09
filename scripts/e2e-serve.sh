#!/usr/bin/env bash
# Live E2E: boot `opencode serve` with llama-claw wired in and verify the
# llama-swap catalog reaches OpenCode's model API.
#
#   ./scripts/e2e-serve.sh                 # default: live llama-swap at :9930
#   PORT=0 ...                             # (serve picks a port if busy — not supported; edit below)
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CFG=${CFG:-/tmp/opencode/llama-claw-e2e/config}
LOG=${LOG:-/tmp/opencode/llama-claw-e2e/serve.log}
SERVE_PORT=${SERVE_PORT:-19230}
SWAP_URL=${SWAP_URL:-http://127.0.0.1:9930/v1}
PROVIDER=${PROVIDER:-llama-swap}
# LC_DIR: package directory to load (store path for the Nix-deployed layout);
# default: the dev repo. When set, requests also route through it (the bare
# "llama-claw" name would resolve to the dev repo via cwd otherwise).
LC_DIR=${LC_DIR:-$REPO}
LC_LANG=""
[ "$LC_DIR" = "$REPO" ] || LC_LANG=', "languagePackage": "file://'"$LC_DIR"'/src/index.ts"'

mkdir -p "$CFG/opencode"
rm -f "$CFG/opencode/opencode.json"
cat > "$CFG/opencode/opencode.json" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "plugins": [
    { "package": "file://$LC_DIR", "options": { "refreshMs": 5000$LC_LANG, "servers": { "$PROVIDER": { "baseURL": "$SWAP_URL", "extraModels": [ { "id": "e2e-ghost", "name": "E2E Ghost", "context": 32768, "input": 30000, "output": 4096, "efforts": ["low", "high"], "settings": { "reasoningEffort": "medium" } } ] } } } }
  ],
  "providers": {
    "$PROVIDER": {
      "name": "llama-swap",
      "package": "llama-claw",
      "settings": { "baseURL": "$SWAP_URL" }
    }
  }
}
EOF
echo "config: $CFG/opencode/opencode.json"

mkdir -p "$(dirname "$LOG")"
rm -f "$LOG"
setsid env XDG_CONFIG_HOME="$CFG" HOME="${HOME:-/home/melody}" LLAMA_CLAW_DEBUG="${LLAMA_CLAW_DEBUG:-/tmp/opencode/llama-claw-e2e/plugin.log}" \
  opencode serve --port "$SERVE_PORT" --log-level info >"$LOG" 2>&1 < /dev/null &
SERVE_PID=$!
trap 'kill "$SERVE_PID" 2>/dev/null || true' EXIT

echo "waiting for server + plugin catalog..."
PW=""
for i in $(seq 1 60); do
  PW=$(grep -oE 'server password [A-Za-z0-9_-]+' "$LOG" | head -1 | awk '{print $3}' || true)
  [ -n "$PW" ] && break
  sleep 0.5
done
[ -n "$PW" ] || { echo "no server password in $LOG"; tail -50 "$LOG"; exit 1; }

AUTH="opencode:$PW"
CATA=""
for i in $(seq 1 60); do
  CATA=$(curl -fsS -u "$AUTH" "http://127.0.0.1:$SERVE_PORT/api/model" 2>/dev/null | jq --arg p "$PROVIDER" '[.data[] | select(.providerID==$p)]' || true)
  [ -n "$CATA" ] && [ "$(echo "$CATA" | jq 'length' 2>/dev/null || echo 0)" -gt 0 ] && break
  sleep 1
done

echo "--- plugin status (external) ---"
curl -fsS -u "$AUTH" "http://127.0.0.1:$SERVE_PORT/api/plugin" | jq -r '.data[] | select(.source.type != "builtin") | "\(.id) \(.state.status // "?") \(.source | tostring)"' || true
echo "--- catalog (provider=$PROVIDER) ---"
if [ -n "$CATA" ]; then
  echo "$CATA" | jq 'length'
  echo "$CATA" | jq -r '.[:5][] | "\(.id)  ctx=\(.limit.context) out=\(.limit.output) in=\(.capabilities.input|join("+")) tools=\(.capabilities.tools)"'
  echo "$CATA" | jq -r '.[] | select(.id | test("Omni")) | .id' | head -5
  echo "--- extraModels applied? ---"
  echo "$CATA" | jq -c '.[] | select(.id=="e2e-ghost") | {id, name, limit, variants: (.variants // [] | map(.id)), settings}'
  echo "--- package rewritten? ---"
  curl -fsS -u "$AUTH" "http://127.0.0.1:$SERVE_PORT/api/provider" | jq -r --arg p "$PROVIDER" '.data[] | select(.id==$p) | .package // .id' || true
else
  echo "CATALOG EMPTY — server log tail:"
  tail -80 "$LOG"
  [ "${KEEP:-0}" = "1" ] || exit 1
fi

if [ "${KEEP:-0}" = "1" ]; then
  trap - EXIT
  echo "=== server kept alive (detached) ==="
  echo "url:  http://127.0.0.1:$SERVE_PORT"
  echo "auth: opencode:$PW"
  echo "pid:  $SERVE_PID"
else
  kill "$SERVE_PID" 2>/dev/null || true
fi
