# llama-claw

OpenCode provider + live model discovery for **llama-swap** (and plain
llama.cpp `llama-server` hosts). One package, three roles in OpenCode ≥ 2.4.6:

| Role | Where it plugs in | What it does |
|---|---|---|
| Discovery plugin | `plugins[]` | registers the provider, discovers `/v1/models` + `/running` live, polls, injects caps/limits/variants; merges Nix-authoritative `extraModels` over whatever the server reports |
| Language package | `providers.<id>.package` | routes chat requests through its own `model()` with **audio-aware lowering** (`input_audio`) — the stock OpenAI-compatible package hard-rejects audio |
| Read-tool audio hook | built into the plugin | `read` on a video/exotic-audio file is transparently transcoded (ffmpeg) to 16 kHz mono WAV and re-targeted, so Read attaches it as native audio for audio-capable models — no separate tool or MCP server |

## Why not just `@opencode/ai/providers/openai-compatible`?

- **Audio never reaches the request.** OpenAI Chat lowering rejects audio media
  parts; only llama.cpp's System One endpoint speaks `input_audio` natively.
  llama-claw bridges the gap: it keeps the well-tested OpenAI Chat protocol and
  splices `input_audio` items in at body-construction time.
- **No discovery.** The stock package ships a static catalog; llama-claw keeps
  the catalog live (models added to llama-swap appear without a config change)
  and can be overlaid from Nix for the truth (limits, effort ladders,
  `#noreasoning` variants, `reasoningEffort` defaults).
- **The compiled `opencode` binary gives external packages no access to its
  module graph** — llama-claw ships its own `@opencode/ai` copy and bridges
  the two copies' private API branding at the protocol boundary (see
  `src/index.ts` header). This is the mechanism that makes any third-party
  OpenCode provider package work in the shipped binary.

## Install (plain OpenCode)

```bash
git clone https://github.com/machineonamission/llama-claw
cd llama-claw && bun install
```

```jsonc
// opencode.json
{
  "plugins": [
    {
      "package": "file:///path/to/llama-claw",
      "options": {
        "refreshMs": 60000,
        "servers": {
          "llama-swap": {
            "baseURL": "http://127.0.0.1:9930/v1",
            "apiKey": "{file:/home/me/.config/opencode/secrets/llama-swap-key}",
            "audioInput": true,          // default true when routing through llama-claw
            "extraModels": [             // optional: authoritative overrides / offline catalog
              { "id": "my-model", "context": 131072, "output": 8192, "efforts": ["low", "high"] }
            ]
          }
        }
      }
    }
  ],
  "providers": {
    "llama-swap": {
      "package": "@machine-squared/llama-claw",
      "settings": { "baseURL": "http://127.0.0.1:9930/v1", "apiKey": "…" }
    }
  }
}
```

The plugin rewrites the provider record's `package` to its own language
entrypoint (`languagePackage` option — default `@machine-squared/llama-claw`;
for a dev checkout use `file:///path/to/llama-claw/src/index.ts`) and its
`baseURL`. Note: core re-applies the package declared in config *after* all
plugin transforms, so declare the real entry in `providers.<id>.package` —
a bare marker there gets npm-installed verbatim and fails.

### Auth (llama-swap `apiKeys`)

Set `apiKey` to the raw key or the `"{file:/absolute/path}"` indirection —
on the provider `settings` and/or the plugin `servers.<id>` option (provider
settings win). It goes out as `Authorization: Bearer <key>` on every request,
discovery included; `false` (or absent) means keyless. Placeholder junk a
printed key leaves (`"."`, `"<redacted>"`) is treated as no key.

The key deliberately does *not* go through OpenCode's stock apiKey auth:
core drives requests with its own bundled copy of `@opencode/ai`, and the
`Secret` class our build creates is a different class over there — core's
guard rejects it as the printed placeholder before any I/O. So at request
time the key is rewritten into a plain `authorization` header with
`apiKey: false` (auth source `none`); plain strings are the only credential
shape that survives the copy boundary.

Plugin options: see `src/types.ts` (`PluginOptions` / `ServerOptions`).
Set `tokenCount: true` per server to ask a ready upstream for exact prompt
counts and cap outgoing `max_tokens` when its estimate is too large. This is
opt-in because it adds HTTP requests; unsupported endpoints are cached for a
minute and leave the request unchanged. OpenCode's internal compaction
estimate is not replaced without an upstream core API change.
NixOS deployment: `~/Projects/NIXOS` `modules/llm/opencode/llama-claw.nix`.

## Listening to audio/video (no tools, no MCP)

The plugin hooks OpenCode's **Read** tool: `read` on a video file or exotic
audio (ogg/aac/flac/aiff/webm/avi…) is transparently intercepted — the first
audio track is transcoded with ffmpeg to 16 kHz mono WAV under OpenCode's
tool-output dir and the call is re-targeted there. Read then attaches the WAV
as native media, core's gate passes it for audio-capable models, and the
language package lowers it to `input_audio`. Plain `.wav`/`.mp3` run through
untouched; non-media files are never touched. Options: `readAudio` (default
true), `ffmpeg` (absolute path recommended under NixOS), `audioScratchDir`;
env `LLAMA_CLAW_FFMPEG`/`FFMPEG`, `LLAMA_CLAW_AUDIO_MAX_BYTES`.
`audioInput` (per server) gates whether declared audio modalities map into
the model's input capabilities — it defaults to true when routing through
llama-claw's own language package, so usually nothing to set.

## Endpoints supported (what OpenCode can actually consume)

- **Chat completions** — text, **images** (native `image_url`), **audio**
  (`input_audio`, llama.cpp sniffs the bytes), tool calling, reasoning
  streams, `#variant` effort ladders via `reasoningEffort` +
  `chat_template_kwargs.enable_thinking`.
- llama-swap selector/profile models inherit capabilities from their first
  loadable target; non-chat entries (whisper STT, TTS) are filtered from the
  catalog.
- Embeddings / STT / TTS / rerank: OpenCode 2.4.6 has **no runtime callers**
  for these kinds (model-resolver routes language/decision/image only), so
  there is nothing to wire — see `DESIGN.md`.

## Verify loop

```bash
bun test                 # mapping + audio lowering against live fixtures
bun run check            # tsc --noEmit
./scripts/e2e-serve.sh   # boots `opencode serve` with llama-claw wired in,
                         # checks catalog/extraModels against live llama-swap;
                         # KEEP=1 keeps the server and prints auth
```
