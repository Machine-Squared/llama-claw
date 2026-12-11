# llama-claw — design

OpenCode provider package + discovery plugin for llama-swap. Verified against
**OpenCode v2.4.6** (`packages/ai`, `packages/core`, `packages/plugin`) and
**llama-swap build 280** (live at `:9930`). All claims below were checked in the
v2.4.6 source or against the live server on 2026-12-08.

## Goal

Fill OpenCode's provider surface with everything llama-swap offers: plug-and-play
model discovery (context/limits/capabilities/modalities/status per model), every
request kind llama-swap can serve, and full multimodal chat (image, video, audio)
**without patching OpenCode core**.

## Hard constraints found in core (why the shape is what it is)

1. **A provider package cannot inject a model catalog.**
   `core/src/provider.ts` (`importPackage`) only requires `module.model(modelID, settings)`;
   `core/src/model-resolver.ts` uses it solely to build the *request route*. Names,
   limits, capabilities (`Model.Info`) never come from provider packages.
   ⇒ **Plug-and-play discovery requires the plugin hook** `ctx.provider.transform`
   (public promise API, `packages/plugin/src/promise/provider.ts` — `transform`,
   `reload`, `models.update`). This is exactly how OpenCode's own Ollama/LMStudio/VLLM
   and every cloud provider plugin works (`core/src/plugin/provider/local.ts`).
   ⇒ llama-claw is **one package, two entrypoints**: plugin (catalog) + provider
   packages (requests). Users wire both; the plugin can also self-wire `Provider.Info.package/settings`.

2. **Audio/video attachments are API-name gated in the session layer.**
   `core/src/session/model-request.ts:156`:
   `const AUDIO_VIDEO_APIS = new Set(["generate-content", "interactions"])` —
   audio/video media parts are replaced with `ERROR: Cannot read …` text unless the
   model's route **`api.name`** (a string our provider package sets) is in that set.
   The set is only consulted there; no other behavior is tied to those names.
   ⇒ llama-claw's language API is named `"interactions"` by default (option `apiName`)
   to pass the gate on stock OpenCode. Documented loudly; switch to an honest name
   if/when core gates by capability instead.

3. **The stock OpenAI-Chat protocol rejects audio** (v2.4.6 `protocols/openai-chat.ts`
   ~line 426: lowers image→`image_url`, video→`video_url`, PDF→`file`, everything else→
   `invalidRequest`). Only llama.cpp's `system-one` (decision kind) lowers `input_audio`.
   `openai-compatible/responses` doesn't handle audio either.
   ⇒ llama-claw ships an **audio-aware language protocol** wrapping `OpenAIChat`
   (see "sentinel lowering" below). Video + PDF work natively.

4. **2.4.6 native attachment support**: `core/src/tool/read-filesystem.ts:135` accepts
   `MIME_MIMES ∪ Mime.audioVideo` as media parts (audio/{wav,mpeg,aac,ogg,flac,aiff,mp4},
   video/{mp4,mpeg,quicktime,avi,flv,webm,wmv,3gpp}) — `Mime.audioVideo` in `core/src/mime.ts`.
   Tool-result file parts (the read-audio hook's `read` on media, etc.) reach
   `lowerToolMessages` as attachments.
   The old fork patches (MEDIA_MIMES / openai-chat input_audio in
   `NIXOS modules/llm/opencode/default.nix`) become obsolete for this purpose.

5. **`@opencode/ai` public surface usable from our provider package**
   (verified via package.json `exports`): `.` (client), `./apis` (`ChatCompletions`,
   `Responses`, `OpenResponses`, `Messages`, `Gemini`, `Interactions`, `Converse`,
   `CohereChat`, `MistralChat`, `OpenAIImages`, `OpenAIEmbeddings`, `SystemOne`),
   `./internal` (`Api`, `Auth`, `Endpoint`, `ProviderPackage`, `ProviderShared`
   incl. `flattenRequest`/`requireInlineMedia`, `mergeTransport`, …),
   `./internal/protocols` (`OpenAIChat`, `AnthropicMessages`, `OpenAIResponses`).
   **Not exported**: `Provider.make`, `Protocol`, `Framing`, transcription/speech
   protocols, `SystemOne.api` path is via `./apis` only. So:
   - language/images/embeddings/decision entrypoints can reuse exported pieces;
   - `Provider.make`-style composition: our entrypoints return a `LanguageModel`
     (what `model-resolver` expects from `module.model`) — build via `Api` + protocol
     objects from `./internal` (+ vendoring small bits where needed, version-pinned).

6. **Core gates every provider-error path on `instanceof AIError` — and only
   recognizes its OWN copy's class.** The compiled binary embeds `@opencode/ai`;
   our package bundles its own copy (bare specifiers don't resolve into the
   binary's module graph, see constraint 1's loader), so errors raised by the
   stock protocol mid-request (provider error frames on a 200, malformed SSE,
   finish_reason failures) fail that check in `route/client.ts streamError`,
   `to-session-error.ts`, `runner/step.ts`, `isRetryable` — and get replaced by
   a generic `Failed to parse <provider>/<api> event`, masking both the real
   message and the retry classification (observed live: llama.cpp shutdown —
   HTTP 200 + SSE-only `{"error":{"code":503,"message":"server is shutting
   down",…}}` body — surfaced as the generic parse error). Every post-check
   read is *structural* (`cause.reason._tag` switch, `.message`, `.status`),
   and the reason classes carry stable `_tag` strings across copies.
   ⇒ `src/error-bridge.ts` transplants our AIError instances onto core's
   `AIError.prototype` (captured from core-class errors flowing through our
   transport, seeded once per process via one failed request through the core
   executor `runtime.http` hands us). `instanceof` walks the prototype chain,
   so core accepts the error and its own getters run over the fields our
   constructor left behind. Inert when nothing captured — never worse.
   Verified E2E: `./scripts/e2e-error.sh` → `provider.internal` / "server is
   shutting down" (retry-eligible) instead of `provider.invalid-output` /
   "Failed to parse llama-claw/interactions event".

## llama-swap API (verified, build 280)

Discovery (never starts models):
- `GET /v1/models` — OpenRouter-standard catalog: `id`, `name`,
  `architecture.{input_modalities,output_modalities,modality}`, `capabilities`
  (`function_calling`, `vision`, `audio_transcriptions`), `supported_parameters`,
  `context_length`, `meta.llamaswap.{max_input_tokens,max_output_tokens,input_limit,quant,type,
  upstream,reasoning}`, `meta.n_ctx`, `status.value` (`loaded`|`unloaded`).
  `meta.llamaswap.reasoning` (NixOS declares it from the model spec: config
  `metadata.reasoning` = `{supported, efforts[], default}`) is the effort
  ladder: one `#<id>` variant per level the chat template accepts, plus the
  `#noreasoning` escape; `supported: false` or empty `efforts` = no variants.
  `meta.llamaswap.type: "selector"` = virtual model with `targets[]`, `strategy`
  (warm/fallback); null architecture/capabilities → inherit from targets (conservative).
  NixOS also gives selectors a `metadata` block (`max_input_tokens` is their
  only context-window channel — llama-swap v280 renders no capabilities for
  selectors), so they discover with real limits and ladders without extraModels.
- `GET /running` — `[{model, state, proxy, ttl, name, description}]`.
- `GET /health`, `GET /api/version` `{version, commit, build_date}`.
- `GET /props` — **autoloads** unless `?autoload=false` when a local model is not
  ready (409 then). Only call for the ready active model → live `n_ctx`,
  `tokenizer.ggml.*`, `add_bos_token`, etc.
- `GET /logs/stream[...]` (SSE) — available, not used in v1.

Inference (kind → path; llama-swap proxies to the active model):
| OpenCode kind | path | protocol used |
|---|---|---|
| language (chat) | `/v1/chat/completions` | llama-claw audio-aware OpenAIChat |
| language (alt) | `/v1/responses` | stock `openai-compatible/responses` (opt-in per model) |
| decision | `/v1/systemone` | stock `SystemOne` w/ `mediaInput: "root"` (root `images`/`audio`/`videos`; `input_audio` w/ base64+format) |
| embedding | `/v1/embeddings` | stock `openai-compatible/embeddings` |
| image gen | `/v1/images/generations` (+`/edits`) | stock `openai-compatible/images` (ComfyUI upstream; needs live test) |
| transcription | `/v1/audio/transcriptions` (+`/v1/audio/voices`) | llama-claw entrypoint (vendored multipart) |
| speech/TTS | `/v1/audio/speech` | llama-claw entrypoint (vendored) |
| realtime | `/v1/realtime` | not representable in provider API; skip |
| video gen | — | no OpenAI-ish endpoint (ComfyUI workflows only); skip |

## Architecture

```
opencode.json
  plugins: [{ package: "<llama-claw>", options: {...} }]
  providers.llama-swap: { name, package: "<llama-claw>/provider", settings: { baseURL } }

plugin (src/plugin.ts)                     provider pkgs (src/provider.ts, src/kinds.ts)
  ├─ discover (src/discover.ts)             ├─ model(id, settings) -> LanguageModel
  │    /v1/models + /running (+ /props      │    Api.http{ name: apiName ("interactions"),
  │    only when one is ready)              │      kind: language, protocol: audioChat,
  ├─ map (src/mapping.ts, pure)             │      path: "/chat/completions" }
  │    -> Model.Info specs (limits, caps,   ├─ ./transcription  (multipart, vendored)
  │       modalities, type, package,        └─ ./speech         (TTS, vendored)
  │       status, variants)
  └─ ctx.provider.transform + reload
       (poll every refreshMs; hash-diff;
        keep last-good catalog through outages)
```

- The plugin reads `providers.<id>` entries (settings.baseURL, apiKey, env) like
  `core/src/plugin/provider/local.ts` does, **plus** plugin `options.servers[]`
  for explicit endpoints. Provider `package` may be omitted — the plugin sets it
  on `Provider.Info` (and per-model `Model.Info.package` for non-language kinds).
- Multiple llama-swap instances = multiple provider IDs; discovery locks per endpoint.

### Model.Info mapping (llama-swap → OpenCode)

| source | Model.Info field |
|---|---|
| `id` / `name` | `modelID`/`id`, `name` (default id) |
| `context_length` (or live `/props n_ctx` for active model; `meta.llamaswap.max_input_tokens`) | `limit.context`, `limit.input` |
| `meta.llamaswap.input_limit` (prompt room: tiered servers reserve thinking + answer headroom) | `limit.input` (wins over the context fallback) |
| `meta.llamaswap.reasoning.{supported,efforts,default}` | `variants` (+ `#noreasoning` escape), `settings.reasoningEffort`; `extraModels` may override again |
| `meta.llamaswap.max_output_tokens` (fallback 8192, clamp < context) | `limit.output` |
| `capabilities.function_calling` (or selector-target min) | `capabilities.tools` |
| `architecture.input_modalities` → `["text","image","audio","video"]` | `capabilities.input` |
| `architecture.output_modalities` (default `["text"]`) | `capabilities.output` |
| `capabilities.audio_transcriptions` → also offer `type: "transcription"` duplicate? no: keep chat, expose transcription via same model (ref routing) |
| `meta.llamaswap.type == "selector"` | chat model; caps = intersection of targets; `(selector)` suffix in name |
| systemone-capable (probe or config flag) | `type: "decision"`, `output: ["decision"]`, package `openai-compatible/decisions` |
| embedding modality (`text->embedding`) | `type: "embedding"`, package `openai-compatible/embeddings` |
| TTS models (`capabilities`/modality `text->audio`) | `type: "speech"`, package `llama-claw/speech` |
| `status.value` / `/running state` | informational: expose via provider update events; Model.Info has no load-state field (`status` field = alpha/beta/deprecated/active — always "active") |

Model IDs keep llama-swap IDs verbatim (stable; matches /v1/models so users can
mix plugin-discovered and hand-written config entries — transform merges per-model,
never clobbers user-set fields it didn't discover... actually: user config wins on
fields explicitly set; plugin only fills what it knows — implement as: apply
defaults, then overlay user values last. Simpler v1: transform sets fields; config
models are merged by core later — verify).

### Audio-aware chat protocol (src/audio.ts) — "sentinel lowering"

`OpenAIChat.protocol` is re-exported from `@opencode/ai/internal/protocols`; its
`stream` half (parser, tool accumulation, usage, reasoning) is fully reused. We
replace only the body half:

1. Scan the `LLMRequest` (messages + tool-result content parts) for media parts with
   audio mime in `Mime.audioVideo`-compatible set.
2. Extract inline base64 via `ProviderShared.requireInlineMedia` (handles data-url/
   url by download — verify behavior; llama.cpp `input_audio` wants base64 + format).
3. Replace each part with a `TextPart` sentinel `\u0000lc-audio-<n>\u0000`.
4. Call `OpenAIChat.protocol.body.from(flattenRequest(request))` (already-flattened
   from `Protocol.make` wrapper — call the protocol's wrapped from; sentinel text
   survives text lowering untouched).
5. Post-process the returned body: for each message, split string/array content at
   sentinels and splice `{type:"input_audio", input_audio:{data, format}}` (llama.cpp
   format, proven in the ruby-fork voice pipeline: `format` = mime subtype, wav/mp3/mpeg).
   Audio found inside `role: "tool"` messages (tool-result attachments) is moved into
   a synthesized following `role: "user"` message's content array (OpenAI tool messages
   are text-only on the wire).
6. Strip any sentinel remnants (defensive).

Sentinel char is NUL-delimited so it can't collide with real content; per-request
counter. Fallback option `audioMode: "off" | "error"` for hosts without audio support.

Why not vendor the whole lowering? 1358 lines, ~10 unexported helpers; version
pinning hell. Sentinel trick is ~120 lines, depends only on "text parts pass through
as text" — the most stable invariant in the codebase.

### The `apiName` gate hack

Default `apiName: "interactions"` passes `AUDIO_VIDEO_APIS`. Option `apiName` to
override (e.g. patch core and use `"llama-swap-chat"`). The name also appears in
error strings ("route"). `openai-compatible` built-in keeps `"chat-completions"`
(no audio/video attachments) — that's fine for plain text/vision-only setups.

## Provider package resolution (how opencode loads us)

`core/provider.ts loadPackage`: builtin map (`@opencode/ai/*` only) →
`import.meta.resolve(specifier)` → `Npm.add(root)` from registry.
For local/NixOS: **`file://` specifier passes through** (`startsWith("file://")`) and
is dynamically imported — same path plugins take (bun runtime executes `.ts`
directly from the store, like opencode-llama today). NixOS module will emit
`"package": "file:///nix/store/<llama-claw>"` for provider packages + plugin.
AISDKNative.packageName normalization must be re-verified with a file:// URL
(`core/src/aisdk-native.ts`) during E2E.

## Config example (target UX)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "plugins": [{ "package": "file:///path/to/llama-claw", "options": { "refreshMs": 30000 } }],
  "providers": {
    "llama-swap": {
      "name": "llama-swap",
      "settings": { "baseURL": "http://127.0.0.1:9930/v1" }
    }
  }
}
```
(package auto-set by plugin; `package: "file:///path/to/llama-claw/provider"` also works explicitly)

## Phases

- **P0** scaffold, fixtures from live server, mapping unit tests ✅
- **P1** discovery + plugin transform (catalog injection, polling, package rewrite
  to self-route) → ✅ verified live: 56 models via `GET /api/model`, package +
  baseURL rewrite committed, stable catalog hash.
- **P2** provider package language entrypoint (cross-copy bridge, lazy preload,
  auth sanitize) + sentinel audio lowering → ✅ verified live end-to-end: text
  chat with reasoning/tokens streams through our `model()`, and a WAV attachment
  reached llama-swap as `{"type":"input_audio"}` (proven via request captures).
- **P3** endpoint audit → **closed by scope reduction.** OpenCode 2.4.6 core has
  no runtime callers for embeddings, STT (`/v1/audio/transcriptions`), TTS
  (`/v1/audio/speech`), or rerank: the provider contract exposes exactly one
  entrypoint, `model(modelID, settings)`, routed through the chat/decision/image
  model kinds. Chat is therefore the only endpoint with a caller, and it is
  fully wired — including image input (native `image_url` path) and audio input
  (our `input_audio` lowering). What P3 did instead: the catalog now skips
  whisper/TTS entries llama-swap lists but never serves over chat (no text input
  or no text output). Video input stays off by default: llama.cpp chat
  completions accept neither `video_url` nor video parts.
- **P4** NixOS module integration → ✅ built and verified: `buildNpmPackage`
  store package (`llama-claw.nix` in `~/Projects/NIXOS/modules/llm/opencode/`),
  plugin loaded from the store dir, requests routed via
  `file://<store>/lib/node_modules/llama-claw/src/index.ts`, `listen` MCP from
  the store `src/`, flake input `opencode-llama` → `llama-claw`. Store-path E2E:
  catalog 56+ghost, chat (`STORE-OK`), audio transcription via Qwen3-Omni with
  `input_audio` confirmed in the llama-swap capture. Note the one gotcha this
  phase caught: the plugin loader and the provider loader can import
  llama-claw as TWO module instances of the same file (sandbox wrap vs direct
  `import(file://…)`), so the preloaded `@opencode/ai` is shared via
  `globalThis` (`src/ai-load.ts`). `nixos-rebuild switch` pending (root).
- **P5** polish: reasoning variants from /props, temperature detection,
  `supported_parameters` mapping, peer/group hosts, load-state surfacing, docs.
  Note: live decode progress (tokens/sec from `GET /api/metrics`) has no
  OpenCode surface — the provider API exposes no progress hook; streaming
  tokens are the only progress channel, which llama-swap already provides.

## Non-goals

Realtime voice (WS `/v1/realtime` — no OpenCode provider concept), video
generation (ComfyUI workflows), per-key auth beyond bearer keys, gallery/download
management (llama-swap UI's job).
