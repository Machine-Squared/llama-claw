// audio-core: pure logic behind the Read-tool audio interception
// (src/read-audio.ts). No MCP server, no registered tool: the agent just
// calls OpenCode's Read tool on an audio or video file, and the plugin hook
// transparently swaps in a normalized WAV when the raw file would not reach
// the model as audio.
//
// Why interception works (OpenCode v2.5.1 pipeline):
// - The Read tool magic-sniffs files and attaches audio/video as a `file`
//   part in the tool result (read-filesystem.ts: MEDIA_MIMES + Mime.audioVideo).
// - Core's request gate (session/model-request.ts unsupportedMedia) lets audio
//   parts through when the model declares audio input AND the protocol route
//   is named "generate-content" or "interactions" — llama-claw's records are
//   named "interactions" (src/index.ts) — and then src/audio.ts lowers the
//   part to an OpenAI `input_audio` item.
// - VIDEO parts never pass that gate for audio-only models, and exotic audio
//   codecs (ogg/aac/flac/aiff, and mp4's audio track) may fail the lowering or
//   llama.cpp's decoder. So the hook transcodes anything not already
//   Read-ready to 16 kHz mono WAV and rewrites the read call's `path`.
//
// Deliberately model-agnostic: this module knows nothing about llama-swap or
// llama.cpp beyond the format contract: WAV/MP3 are the formats both
// OpenCode's lowering and llama.cpp's miniaudio frontend accept without a
// format claim (Whisper, Qwen-Omni, Gemma audio, Voxtral all feed their
// encoders 16 kHz mono), so that is the universal transcode target.
//
// Everything here is testable: file IO and ffmpeg are injected as deps.

export const DEFAULT_SAMPLE_RATE = 16_000
export const DEFAULT_CHANNELS = 1

// Input-file ceiling. Huge sources are always a mistake, and even the
// transcoded 16 kHz mono WAV of a very long recording would blow past the
// Read tool's media ingest cap.
export const DEFAULT_MAX_BYTES = 24 * 1024 * 1024

// OpenCode's Read tool refuses media files above this size (core
// read-filesystem.ts MAX_MEDIA_INGEST_BYTES). Reaching Read with anything
// bigger just produces a core error, so llama-claw fails earlier with a
// clearer message.
export const MAX_READ_INGEST_BYTES = 20 * 1024 * 1024

export type MediaFormat = "wav" | "mp3" | "flac" | "ogg" | "m4a" | "aiff" | "webm" | "avi" | "unknown"

// Magic-byte sniffing: never trust extensions.
export function sniffFormat(bytes: Uint8Array): MediaFormat {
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
  if (ascii(4, "ftyp")) return "m4a" // mp4/m4a/aac container (audio or video — ffmpeg picks the audio track)
  if (ascii(0, "FORM") && (ascii(8, "AIFF") || ascii(8, "AIFC"))) return "aiff"
  if (b(0) === 0x1a && b(1) === 0x45 && b(2) === 0xdf && b(3) === 0xa3) return "webm" // also plain matroska
  if (ascii(0, "RIFF") && ascii(8, "AVI ")) return "avi"
  return "unknown"
}

// Only these formats go straight to Read untouched: they pass core's media
// gate as audio AND reach llama.cpp's decoder through llama-claw's
// input_audio lowering without a format claim. Everything else — including
// every container whose audio track must be extracted — is transcoded.
export function passesThrough(format: MediaFormat): boolean {
  return format === "wav" || format === "mp3"
}

export interface ListenArgs {
  path: string
  start?: number
  duration?: number
}

export type AudioResult =
  | { ok: true; file: string; format: MediaFormat; note: string }
  | { ok: false; error: string }

export interface Deps {
  /** File size (bytes); throws when missing/unreadable/not a file. */
  stat: (path: string) => number
  /** First bytes of the file for magic sniffing (>= 64 bytes when available). */
  readHead: (path: string) => Uint8Array
  // run ffmpeg; args come pre-split; stdout (wav bytes) is returned
  runFfmpeg: (args: string[]) => Uint8Array
  env: Record<string, string | undefined>
  // optional best-effort probe (seconds); undefined on failure
  probeDurationSeconds?: (path: string) => number | undefined
  /**
   * Persist normalized bytes and return the final absolute path. The hook
   * rewrites the read call to this path, so a stable unique path is the whole
   * delivery mechanism.
   */
  saveAudio: (basename: string, bytes: Uint8Array) => string
}

export function transcodeArgs(args: ListenArgs, format: MediaFormat, rate: number, channels: number): string[] {
  const out = ["-hide_banner", "-loglevel", "error", "-nostdin"]
  if (args.start !== undefined) out.push("-ss", String(args.start))
  out.push("-i", args.path)
  if (args.duration !== undefined) out.push("-t", String(args.duration))
  out.push("-map", "0:a:0", "-vn", "-sn", "-ac", String(channels), "-ar", String(rate), "-c:a", "pcm_s16le", "-f", "wav", "-")
  return out
}

// The core of the interception: sniff, pass through or transcode, and produce
// a Read-able path. Pure given `deps`.
export function listenOnce(args: ListenArgs, deps: Deps): AudioResult {
  const maxBytes = Number(deps.env.LLAMA_CLAW_AUDIO_MAX_BYTES ?? DEFAULT_MAX_BYTES)
  const rate = Number(deps.env.LLAMA_CLAW_AUDIO_SAMPLE_RATE ?? DEFAULT_SAMPLE_RATE)
  const channels = Number(deps.env.LLAMA_CLAW_AUDIO_CHANNELS ?? DEFAULT_CHANNELS)

  let head: Uint8Array
  let size: number
  try {
    head = deps.readHead(args.path)
    size = deps.stat(args.path)
  } catch {
    return { ok: false, error: `cannot read "${args.path}" (missing, unreadable, or not a file)` }
  }
  if (head.byteLength === 0) return { ok: false, error: `"${args.path}" is empty` }
  const format = sniffFormat(head)
  if (format === "unknown") return { ok: true, file: args.path, format, note: "not a recognized media file" }
  if (size > maxBytes)
    return {
      ok: false,
      error: `file is ${(size / 1024 / 1024).toFixed(1)} MB, over the ${Math.round(maxBytes / 1024 / 1024)} MB cap (LLAMA_CLAW_AUDIO_MAX_BYTES)`,
    }

  const wantsTrim = args.start !== undefined || args.duration !== undefined

  if (passesThrough(format) && !wantsTrim) {
    // The original is already in a format Read + the lowering accept, so let
    // the read run untouched — no copy, no ffmpeg, no scratch file.
    if (size > MAX_READ_INGEST_BYTES)
      return {
        ok: false,
        error: `file is ${(size / 1024 / 1024).toFixed(1)} MB, over the ${Math.round(MAX_READ_INGEST_BYTES / 1024 / 1024)} MB the Read tool ingests; it is already wav/mp3 — split or trim it first`,
      }
    return { ok: true, file: args.path, format, note: `audio passthrough (${format}, Read-ready as-is)` }
  }

  const ffmpeg = deps.env.LLAMA_CLAW_FFMPEG ?? deps.env.FFMPEG ?? "ffmpeg"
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
      error: `ffmpeg failed (${msg}); is ffmpeg on PATH or LLAMA_CLAW_FFMPEG set? (${format} input${wantsTrim ? " needs trimming" : " needs transcoding"})`,
    }
  }
}

function baseName(path: string): string {
  const parts = path.split("/")
  return parts[parts.length - 1] ?? path
}
