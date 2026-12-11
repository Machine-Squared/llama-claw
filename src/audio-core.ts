// audio-core: pure logic for the `audio` MCP server (src/mcp-listen.ts).
//
// Deliberately model-agnostic: this server knows nothing about llama-swap,
// llama.cpp or any particular model. It reads any audio file, normalizes it
// to the one format every layer accepts (WAV: llama-claw's input_audio
// lowering emits audio/wav + audio/mp3; llama.cpp's miniaudio decodes
// wav + mp3 + flac; the intersection that never needs a format claim is wav)
// and returns a PATH for the agent to fetch with OpenCode's Read tool.
//
// Why a path and not an MCP `audio` content part: core's MCP tool wrapper
// (packages/core/src/tool/mcp.ts toContent) only inlines media whose mime is
// in its MEDIA_MIMES set (png/jpeg/gif/webp/pdf); anything else — audio
// included — is written to the tool-output dir and replaced with a text
// stub. The Read tool, by contrast, accepts magic-sniffed audio/video and
// attaches the bytes as a `file` part inside the tool result, which is the
// pipe core actually feeds to audio-capable models. So the tool's job is to
// produce a clean wav on disk and point the model at it; shipping base64
// through JSON-RPC just to be stubbed out is pure waste.
//
// Everything here is testable: file IO and ffmpeg are injected as deps.

export const SERVER_NAME = "listen"
export const SERVER_VERSION = "0.1.0"
export const TOOL_NAME = "listen"

// Protocol revisions this server is willing to speak (all share the same
// initialize/tools handshake shape we implement). A client may ask for a
// newer one; we answer with our newest known revision and let the client
// decide, which is what MCP negotiation prescribes.
const KNOWN_PROTOCOLS = ["2024-10-07", "2024-11-05", "2025-03-26", "2025-06-18"]
const NEWEST_PROTOCOL = "2025-06-18"

// Input-file ceiling. Huge sources are always a mistake, and even the
// transcoded 16 kHz mono WAV of a very long recording would blow past the
// Read tool's media ingest cap.
export const DEFAULT_MAX_BYTES = 24 * 1024 * 1024

// Transcode target: 16 kHz mono s16le WAV. This is the universal front-end of
// every audio understanding model (Whisper, Qwen-Omni, Gemma audio, FireRed,
// Voxtral all feed their encoders 16 kHz mono), NOT a model-specific choice,
// and it keeps the file small enough for Read's media ingest cap (~2 MB/min).
// Override via env.
export const DEFAULT_SAMPLE_RATE = 16_000
export const DEFAULT_CHANNELS = 1

// OpenCode's Read tool refuses media files above this size (core
// read-filesystem.ts MAX_MEDIA_INGEST_BYTES). The instruction we return is
// useless if Read can't ingest the file, so fail early with a trim hint.
export const MAX_READ_INGEST_BYTES = 20 * 1024 * 1024

export type AudioFormat = "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aiff" | "unknown"

// Magic-byte sniffing: never trust extensions.
export function sniffFormat(bytes: Uint8Array): AudioFormat {
  const b = (o: number) => bytes[o] ?? -1
  const ascii = (o: number, s: string) => {
    if (o + s.length > bytes.length) return false
    for (let i = 0; i < s.length; i++) if (b(o + i) !== s.charCodeAt(i)) return false
    return true
  }
  if (ascii(0, "RIFF") && ascii(8, "WAVE")) return "wav"
  if (ascii(0, "ID3")) return "mp3"
  // MPEG audio frame sync: 11 set bits, then a valid version bits (MPEG 1-2.5 layer 3)
  if ((b(0) === 0xff && (b(1) & 0xe0) === 0xe0 && (b(1) & 0x06) === 0x02) || (b(0) === 0xff && (b(1) & 0xf6) === 0xf4))
    return "mp3"
  if (ascii(0, "fLaC")) return "flac"
  if (ascii(0, "OggS")) return "ogg"
  if (ascii(4, "ftyp")) return "m4a" // mp4/m4a/aac container
  if (ascii(0, "FORM") && (ascii(8, "AIFF") || ascii(8, "AIFC"))) return "aiff"
  return "unknown"
}

// Only pass formats through untouched that BOTH OpenCode's openai-compatible
// serializer accepts (wav, mp3) AND downstream decoders handle natively. flac
// and aiff pass llama.cpp's sniffing but are rejected by the serializer, so
// they get transcoded — normalizing away format ambiguity is the whole point.
export function passesThrough(format: AudioFormat): boolean {
  return format === "wav" || format === "mp3"
}

export interface ListenArgs {
  path: string
  start?: number
  duration?: number
}

export type AudioResult =
  | { ok: true; file: string; format: AudioFormat; note: string }
  | { ok: false; error: string }

export interface Deps {
  readFile: (path: string) => Uint8Array
  // run ffmpeg; args come pre-split; stdout (wav bytes) is returned
  runFfmpeg: (args: string[]) => Uint8Array
  env: Record<string, string | undefined>
  // optional best-effort probe (seconds); undefined on failure
  probeDurationSeconds?: (path: string) => number | undefined
  /**
   * Persist normalized bytes and return the final absolute path. The tool
   * never returns audio inline (core would only stub it to disk anyway), so
   * a stable path we control is the whole delivery mechanism.
   */
  saveAudio: (basename: string, bytes: Uint8Array) => string
}

export function parseListenArgs(input: unknown): ListenArgs | string {
  if (typeof input !== "object" || input === null || Array.isArray(input)) return "arguments must be an object"
  const a = input as Record<string, unknown>
  if (typeof a.path !== "string" || a.path.length === 0) return '"path" must be a non-empty string'
  if (!a.path.startsWith("/")) return '"path" must be an absolute path'
  for (const key of ["start", "duration"] as const) {
    const v = a[key]
    if (v !== undefined && v !== null) {
      if (typeof v !== "number" || !Number.isFinite(v) || v < 0) return `"${key}" must be a non-negative number`
    }
  }
  return {
    path: a.path,
    start: (a.start as number | undefined) ?? undefined,
    duration: (a.duration as number | undefined) ?? undefined,
  }
}

export function transcodeArgs(args: ListenArgs, format: AudioFormat, rate: number, channels: number): string[] {
  const out = ["-hide_banner", "-loglevel", "error", "-nostdin"]
  if (args.start !== undefined) out.push("-ss", String(args.start))
  out.push("-i", args.path)
  if (args.duration !== undefined) out.push("-t", String(args.duration))
  out.push("-map", "0:a:0", "-vn", "-sn", "-ac", String(channels), "-ar", String(rate), "-c:a", "pcm_s16le", "-f", "wav", "-")
  return out
}

// The core of the `listen` tool: sniff, pass through or transcode, and
// produce a Read-able path. Pure given `deps`.
export function listenOnce(args: ListenArgs, deps: Deps): AudioResult {
  const maxBytes = Number(deps.env.LISTEN_MAX_BYTES ?? DEFAULT_MAX_BYTES)
  const rate = Number(deps.env.LISTEN_SAMPLE_RATE ?? DEFAULT_SAMPLE_RATE)
  const channels = Number(deps.env.LISTEN_CHANNELS ?? DEFAULT_CHANNELS)

  let bytes: Uint8Array
  try {
    bytes = deps.readFile(args.path)
  } catch {
    return { ok: false, error: `cannot read "${args.path}" (missing, unreadable, or not a file)` }
  }
  if (bytes.byteLength === 0) return { ok: false, error: `"${args.path}" is empty` }
  if (bytes.byteLength > maxBytes)
    return {
      ok: false,
      error: `file is ${(bytes.byteLength / 1024 / 1024).toFixed(1)} MB, over the ${Math.round(maxBytes / 1024 / 1024)} MB cap (LISTEN_MAX_BYTES); trim it with start/duration`,
    }

  const format = sniffFormat(bytes)
  const wantsTrim = args.start !== undefined || args.duration !== undefined

  if (passesThrough(format) && !wantsTrim) {
    // The original is already in a format Read + the lowering accept, so hand
    // its path back untouched — no copy, no transcode, no scratch file.
    if (bytes.byteLength > MAX_READ_INGEST_BYTES)
      return {
        ok: false,
        error: `file is ${(bytes.byteLength / 1024 / 1024).toFixed(1)} MB, over the ${Math.round(MAX_READ_INGEST_BYTES / 1024 / 1024)} MB the Read tool ingests; call again with start/duration to trim a segment`,
      }
    return { ok: true, file: args.path, format, note: `audio passthrough (${format}, Read-ready as-is)` }
  }

  const ffmpeg = deps.env.FFMPEG ?? "ffmpeg"
  try {
    const wav = deps.runFfmpeg(transcodeArgs(args, format, rate, channels))
    if (wav.byteLength === 0) throw new Error("ffmpeg produced no output")
    if (wav.byteLength > MAX_READ_INGEST_BYTES)
      return {
        ok: false,
        error: `normalized WAV is ${(wav.byteLength / 1024 / 1024).toFixed(1)} MB, over the ${Math.round(MAX_READ_INGEST_BYTES / 1024 / 1024)} MB the Read tool ingests; trim with start/duration`,
      }
    const stem = baseName(args.path).replace(/\.[^.]*$/, "").replace(/[^A-Za-z0-9._-]+/g, "-") || "audio"
    const file = deps.saveAudio(`${stem}.wav`, wav)
    let note = `transcoded ${format} -> wav ${rate} Hz ${channels} ch${wantsTrim ? " (trimmed)" : ""}`
    const seconds = deps.probeDurationSeconds?.(args.path)
    if (seconds !== undefined && Number.isFinite(seconds)) note += `, source duration ${seconds.toFixed(1)}s`
    return { ok: true, file, format: "wav", note }
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e)
    return {
      ok: false,
      error: `ffmpeg failed (${msg}); is ffmpeg on PATH or FFMPEG set? (${format} input${wantsTrim ? " needs trimming" : " needs transcoding"})`,
    }
  }
}

function baseName(path: string): string {
  const parts = path.split("/")
  return parts[parts.length - 1] ?? path
}

// ---- MCP / JSON-RPC plumbing (protocol-shape only, no IO) -------------------

export interface RpcMessage {
  jsonrpc?: string
  id?: string | number | null
  method?: string
  params?: unknown
}

export interface RpcResponse {
  jsonrpc: "2.0"
  id: string | number
  result?: unknown
  error?: { code: number; message: string }
}

const TOOL_DEF = {
  name: TOOL_NAME,
  description:
    "Prepare a local audio or video file so the conversation can hear it: the file is normalized (any format " +
    "ffmpeg can decode; WAV/MP3 pass through untouched, everything else becomes 16 kHz mono WAV) and the tool " +
    "returns the path of a Read-able audio file. You MUST then call the Read tool on that exact path — Read " +
    "attaches the audio to the conversation, which OpenCode delivers as native audio input to the currently " +
    "selected audio-capable model (this tool is model-agnostic). Path must be absolute. Optional start and " +
    "duration (seconds) trim the audio (which also forces a transcode). Audio is expensive in context: trim " +
    "long recordings to the relevant stretch instead of attaching the whole thing.",
  inputSchema: {
    type: "object",
    properties: {
      path: {
        type: "string",
        description: "Absolute path to an audio (or video) file (wav, mp3, flac, ogg/opus, m4a/aac, aiff, mp4, ...)",
      },
      start: { type: "number", minimum: 0, description: "Skip to this offset in seconds (forces transcode)" },
      duration: { type: "number", exclusiveMinimum: 0, description: "Keep at most this many seconds (forces transcode)" },
    },
    required: ["path"],
  },
}

export function negotiateProtocol(requested: unknown): string {
  return typeof requested === "string" && KNOWN_PROTOCOLS.includes(requested) ? requested : NEWEST_PROTOCOL
}

// One JSON-RPC message in, one response out (or null for notifications).
export function handleMessage(msg: RpcMessage, deps: Deps): RpcResponse | null {
  const respond = (result: unknown): RpcResponse | null =>
    msg.id === undefined || msg.id === null ? null : { jsonrpc: "2.0", id: msg.id, result }
  const fail = (code: number, message: string): RpcResponse | null =>
    msg.id === undefined || msg.id === null ? null : { jsonrpc: "2.0", id: msg.id, error: { code, message } }

  switch (msg.method) {
    case "initialize": {
      const params = (msg.params ?? {}) as { protocolVersion?: unknown }
      return respond({
        protocolVersion: negotiateProtocol(params.protocolVersion),
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: SERVER_NAME, version: SERVER_VERSION },
        instructions:
          "The listen tool prepares a local audio/video file for listening: it returns a file path. Always " +
          "follow up by calling the Read tool on that path — Read attaches the audio to the conversation, " +
          "which OpenCode delivers to the selected audio-capable model. It is model-agnostic: point any " +
          "omni / audio-input model at it.",
      })
    }
    case "notifications/initialized":
      return null
    case "ping":
      return respond({})
    case "tools/list":
      return respond({ tools: [TOOL_DEF] })
    case "tools/call": {
      const params = (msg.params ?? {}) as { name?: unknown; arguments?: unknown }
      if (params.name !== TOOL_NAME) return fail(-32602, `unknown tool "${String(params.name)}"`)
      const parsed = parseListenArgs(params.arguments)
      if (typeof parsed === "string")
        return respond({ isError: true, content: [{ type: "text", text: `invalid arguments: ${parsed}` }] })
      const result = listenOnce(parsed, deps)
      if (!result.ok) return respond({ isError: true, content: [{ type: "text", text: result.error }] })
      return respond({
        content: [
          {
            type: "text",
            text:
              `Audio ready: ${result.file} (${result.format}, ${result.note}).\n` +
              "To hear it, call the Read tool on exactly this path: Read attaches the audio to the " +
              "conversation, which OpenCode delivers to the currently selected audio-capable model.",
          },
        ],
      })
    }
    default:
      return fail(-32601, `method not found: ${String(msg.method)}`)
  }
}

export function base64(bytes: Uint8Array): string {
  let s = ""
  const chunk = 0x8000
  for (let i = 0; i < bytes.length; i += chunk) s += String.fromCharCode(...bytes.subarray(i, i + chunk))
  // btoa is global in bun and node >= 16
  return btoa(s)
}
