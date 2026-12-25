# llama-claw

OpenCode provider + discovery plugin for **llama-swap** (and plain llama.cpp servers later).
One npm/bun-loadable package with two roles:

- `plugins`: entrypoint — live model discovery, catalog injection, refresh polling.
- `providers.<id>.package`: entrypoints — request routing, incl. llama.cpp-specific
  multimodal lowering (audio `input_audio` in chat completions).

Target: OpenCode ≥ 2.4.6 (native audio/video attachments), llama-swap ≥ build ~280.

## Ground rules

- OpenCode reference: `/home/melody/.local/share/opencode/repos/github.com/anomalyco/opencode@v2`
  — **`git fetch && git checkout <tag>` before reading**; it is otherwise stale.
  v2.4.6 internals documented in DESIGN.md; re-verify against the tag before relying.
- llama-swap reference: `/home/melody/.local/share/opencode/repos/github.com/mostlygeek/llama-swap@main`.
- **Live llama-swap** for testing: `http://127.0.0.1:9930` (system service, build 280,
  56 models incl. omni/audio + selector virtual models). `GET /v1/models` is safe (no swaps).
  NEVER `GET /props` blindly — it autoloads the active model. Only call it when
  `/running` shows a ready model.
- `opencode serve` for plugin E2E: prints `server password <pw>`; API uses Basic auth
  `opencode:<pw>`; catalog check: `GET /api/model?providerID=llama-swap`.
- Old sibling project `~/Projects/opencode-llama` = v1 (plugin-only, llama.cpp focus).
  Reference only; do not edit. llama-claw supersedes it.
- NixOS deployment target: `~/Projects/NIXOS` `modules/llm/opencode/` (generated
  opencode.json is read-only; edit the Nix module).
- No `@opencode/ai` symbol usage without verifying it is exported from the package's
  `exports` map (`@opencode/ai`, `@opencode/ai/apis`, `@opencode/ai/internal`,
  `@opencode/ai/internal/protocols`, `@opencode/ai/effect`, `@opencode/plugin`).

## Layout

    src/plugin.ts      plugin entrypoint (discovery loop, transforms, polling)
    src/discover.ts    llama-swap HTTP client (safe endpoints only)
    src/mapping.ts     llama-swap model JSON -> Model.Info specs (pure, unit-tested)
    src/provider.ts    language package entrypoint (audio-aware chat protocol)
    src/audio.ts       sentinel-rewrite: input_audio lowering on OpenAIChat
    src/error-bridge.ts transplant our AIError onto core's prototype (cross-copy instanceof gate)
    src/kinds.ts       decision/embedding/images entrypoints (re-export built-ins)
    src/audio-core.ts  Read-hook logic (pure, unit-tested): sniff magic bytes,
                       wav/mp3 passthrough, else transcode audio track to
                       16k mono WAV (ffmpeg, deps injected)
    src/read-audio.ts  tool.execute.before hook: rewrite `read` calls on
                       video/exotic audio to the transcoded WAV + append a
                       sentence to read's description (no MCP, no tool)
src/compaction-align.ts http.request hook: rewrite the compaction request's
                       tools+system head back to the last primary request's,
                       undoing per-hook plugin drift so llama.cpp's prompt
                       cache survives compaction (LLAMA_CLAW_ALIGN_COMPACTION=0 off)
    test/              fixtures from the live server + mapping/read-audio tests (bun test)

## Verify loop

    bun test                  # mapping/discovery against fixtures
    bun run check             # tsc --noEmit
    # live E2E (spins opencode serve with llama-claw wired, checks catalog):
    ./scripts/e2e-serve.sh
    # live E2E for the cross-copy error bridge (mock answers 200 + error frame;
    # asserts the real "server is shutting down" surfaces, not "Failed to parse"):
    ./scripts/e2e-error.sh
    # live E2E for the read-audio hook (scripted read tool_call on an mp4;
    # asserts the 2nd request carries input_audio format=wav):
    ./scripts/e2e-read-audio.sh
