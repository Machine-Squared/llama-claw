#!/usr/bin/env bash
# E2E for the Read-tool audio interception (src/read-audio.ts):
# the scripted mock answers the first chat request with a `read` tool_call on
# an MP4 (video+audio). The plugin's execute.before hook must transcode the
# clip's audio track to 16 kHz mono WAV and re-target the read, so the second
# chat request carries a lowered OpenAI `input_audio` item — proving the whole
# chain: hook -> ffmpeg -> scratch WAV -> Read media attach -> core gate ->
# llama-claw input_audio lowering.
#
#   ./scripts/e2e-read-audio.sh
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PORT=${PORT:-19933}
KEY=${KEY:-e2eaudio}
SERVE_PORT=${SERVE_PORT:-19233}
WORK=/tmp/opencode/llama-claw-e2e-read
CFG=$WORK/config
DUMP=$WORK/req2.json
CLIP=$WORK/clip.mp4
SCRATCH=$CFG/data/opencode/tool-output/llama-claw-listen

FFMPEG_BIN=${LLAMA_CLAW_FFMPEG:-${FFMPEG:-ffmpeg}}
command -v "$FFMPEG_BIN" >/dev/null || { echo "SKIP: ffmpeg not found ($FFMPEG_BIN)"; exit 0; }

cleanup() {
  [ -n "${MOCK_PID:-}" ] && kill "$MOCK_PID" 2>/dev/null || true
  [ -n "${SERVE_PID:-}" ] && kill "$SERVE_PID" 2>/dev/null || true
}
trap cleanup EXIT

rm -rf "$WORK"
mkdir -p "$WORK"

echo "=== making test clip (aac audio + mpeg4 video) ==="
"$FFMPEG_BIN" -hide_banner -loglevel error -y \
  -f lavfi -i "sine=frequency=440:duration=2" \
  -f lavfi -i "color=c=red:s=64x64:d=2:r=5" \
  -map 0:a:0 -map 1:v:0 -c:a aac -c:v mpeg4 -shortest "$CLIP"

echo "=== booting tool-call mock on :$PORT ==="
CHAT_TOOLCALL="$CLIP" CHAT_DUMP="$DUMP" KEY="$KEY" PORT="$PORT" \
  node "$REPO/scripts/mock-swap.mjs" >"$WORK/mock.log" 2>&1 &
MOCK_PID=$!
sleep 0.5

echo "=== booting opencode serve (audioInput:true, mock at :$PORT) ==="
SERVE_OUT="$WORK/serve.out"
KEEP=1 SERVE_PORT="$SERVE_PORT" SWAP_URL="http://127.0.0.1:$PORT/v1" SWAP_KEY="$KEY" \
  CFG="$CFG" LOG="$WORK/serve.log" SERVER_OPTS=', "audioInput": true' \
  "$REPO/scripts/e2e-serve.sh" >"$SERVE_OUT" 2>&1 || { cat "$SERVE_OUT"; exit 1; }
PW=$(grep -oE 'server password [A-Za-z0-9_-]+' "$WORK/serve.log" | head -1 | awk '{print $3}')
SERVE_PID=$(grep -oE 'pid: +[0-9]+' "$SERVE_OUT" | grep -oE '[0-9]+' | head -1)
[ -n "$PW" ] || { echo "no server password — serve log:"; tail -40 "$WORK/serve.log"; exit 1; }
AUTH="opencode:$PW"
BASE="http://127.0.0.1:$SERVE_PORT"

# The mock's listener model declares audio input; audioInput:true must have
# mapped it through to capabilities.input (otherwise core drops the part).
CATA=$(curl -fsS -u "$AUTH" "$BASE/api/model" | jq -r --arg p llama-swap \
  '.data[] | select(.providerID==$p and .id=="listener") | .capabilities.input | join("+")')
echo "listener input modalities: ${CATA:-<missing>}"
[ "$CATA" = "text+audio" ] || { echo "FAIL: listener lacks audio in catalog"; exit 1; }

echo "=== sending prompt (mock will tool-call read on $CLIP) ==="
SRESP=$(curl -sS -u "$AUTH" -X POST "$BASE/api/session" -H 'content-type: application/json' \
  -d '{"title":"read-audio e2e","model":{"id":"listener","providerID":"llama-swap"}}')
SID=$(echo "$SRESP" | jq -r '.data.id // empty')
[ -n "$SID" ] || { echo "session create failed: $SRESP"; exit 1; }
curl -fsS -u "$AUTH" -X POST "$BASE/api/session/$SID/prompt" -H 'content-type: application/json' \
  -d '{"text":"what do you hear?"}' >/dev/null

ERR=""
DONE=0
for i in $(seq 1 60); do
  MSGS=$(curl -fsS -u "$AUTH" "$BASE/api/session/$SID/message" 2>/dev/null || true)
  ERR=$(echo "$MSGS" | jq -r '[.data[] | select(.type=="idle" and .error != null) | .error.message] | first // empty' 2>/dev/null || true)
  DONE=$(echo "$MSGS" | jq -r '[.data[] | select(.type=="idle")] | length' 2>/dev/null || echo 0)
  [ -n "$ERR" ] && break
  [ "$DONE" != "0" ] && break
  sleep 2
done
[ "$DONE" != "0" ] || { echo "FAIL: session never went idle"; tail -40 "$WORK/serve.log"; exit 1; }

echo "=== session messages: tool + idle ==="
echo "$MSGS" | jq -r '.data[] | select(.type=="agent") | .items[]? | select(.type=="tool") | "\(.name) \(.state.status // "?")"' 2>/dev/null || true
[ -z "$ERR" ] || { echo "FAIL: session errored: $ERR"; tail -40 "$WORK/serve.log"; exit 1; }

echo "=== assertions ==="
[ -s "$DUMP" ] || { echo "FAIL: mock never received the 2nd (post-tool) request"; tail -20 "$WORK/mock.log"; exit 1; }
grep -q '"input_audio"' "$DUMP" || { echo "FAIL: no input_audio in lowered request body"; head -c 2000 "$DUMP"; exit 1; }
grep -q '"format":"wav"' "$DUMP" || { echo "FAIL: input_audio.format is not wav"; grep -o '"format":"[^"]*"' "$DUMP" | head -3; exit 1; }
ls "$SCRATCH"/*.wav >/dev/null 2>&1 || { echo "FAIL: no scratch WAV under $SCRATCH"; exit 1; }
echo "scratch WAV: $(ls -la "$SCRATCH"/*.wav | awk '{print $5, $NF}')"
echo "input_audio item: $(grep -o '"input_audio"' "$DUMP" | wc -l) occurrence(s), format=wav"

echo "PASS: read-on-video was intercepted, transcoded, and lowered to input_audio"
