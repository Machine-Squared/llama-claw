/**
 * Read-tool audio interception.
 *
 * No dedicated `listen` tool and no MCP server: the agent simply calls
 * OpenCode's Read tool on an audio or video file. The `tool.execute.before`
 * hook (registered here) sniffs the target; when the raw bytes would not reach
 * the model as audio (video containers, exotic codecs, oversized passthrough
 * candidates), the first audio track is transcoded to 16 kHz mono WAV under
 * OpenCode's tool-output directory — a location reads are pre-approved for —
 * and the call's `path` input is rewritten to the WAV. Read then attaches it
 * like any other media file, core's "interactions"-route gate lets audio
 * through for audio-capable models, and src/audio.ts lowers it to
 * `input_audio`. wav/mp3 files run through untouched.
 *
 * The same hook appends a sentence to the read tool's description so the
 * capability is discoverable: models see that Read accepts audio/video.
 *
 * This is core's own pattern: packages/core/src/plugin/tool-input-repair.ts
 * rewrites `event.input` in `tool.execute.before` exactly like this, and the
 * promise-plugin adapter maps a thrown Error to a Tool.Error that rejects the
 * single call.
 */
import { spawnSync } from "node:child_process"
import { closeSync, mkdirSync, openSync, readSync, statSync, writeFileSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import { listenOnce, sniffFormat, type Deps } from "./audio-core.ts"

const DESC_APPEND =
  " Audio and video files are accepted too: the audio track is attached as native audio input for audio-capable models."

export interface ReadAudioOptions {
  /** Disable the hook entirely (e.g. when a video-capable model needs raw video). */
  enabled?: boolean
  /** ffmpeg binary (absolute path preferred under NixOS); default: $LLAMA_CLAW_FFMPEG, $FFMPEG, "ffmpeg". */
  ffmpeg?: string
  /** Scratch dir for transcoded WAVs. Default: $XDG_DATA_HOME/opencode/tool-output/llama-claw-listen. */
  scratchDir?: string
}

/** The slice of the plugin tool domain we need (structurally typed for tests). */
export interface ToolDomainLike {
  transform(callback: (editor: { update: (id: string, update: (tool: { description: string }) => void) => void }) => void): unknown
  hook(name: "execute.before", callback: (event: { tool: string; input: unknown }) => void): unknown
}

// ---- pure decision core (tested) ---------------------------------------------

export interface ProbeDeps extends Deps {
  /** true when the path is already a llama-claw scratch WAV (never re-transcode). */
  isScratch: (path: string) => boolean
}

export type ReadRewrite =
  | { readonly kind: "pass" }
  | { readonly kind: "replace"; readonly path: string }
  | { readonly kind: "error"; readonly message: string }

/**
 * Decide what a `read` call on `path` should actually target. `undefined`
 * input or non-absolute paths are ignored (skill:// refs, relative paths,
 * directories — Read's own errors stay readable to the model).
 */
export function resolveReadPath(path: string, deps: ProbeDeps): ReadRewrite {
  if (deps.isScratch(path)) return { kind: "pass" }
  let head: Uint8Array
  try {
    head = deps.readHead(path)
  } catch {
    return { kind: "pass" } // missing/unreadable/directory: let Read produce its own error
  }
  if (head.byteLength === 0 || sniffFormat(head) === "unknown") return { kind: "pass" } // not media (or unrecognized): not our business
  const result = listenOnce({ path }, deps)
  if (!result.ok) return { kind: "error", message: `llama-claw: ${result.error}` }
  if (result.file === path) return { kind: "pass" }
  return { kind: "replace", path: result.file }
}

/** Pure input rewrite for a `read` tool call; anything else is untouched. */
export function rewriteReadInput(event: { tool: string; input: unknown }, deps: ProbeDeps): ReadRewrite {
  if (event.tool !== "read") return { kind: "pass" }
  const input = event.input
  if (!input || typeof input !== "object" || Array.isArray(input)) return { kind: "pass" }
  const path = (input as Record<string, unknown>).path
  if (typeof path !== "string" || !path.startsWith("/")) return { kind: "pass" }
  return resolveReadPath(path, deps)
}

// ---- process wiring -----------------------------------------------------------

function defaultScratchDir(): string {
  const dataHome = process.env.XDG_DATA_HOME || join(homedir(), ".local", "share")
  return join(dataHome, "opencode", "tool-output", "llama-claw-listen")
}

function makeDeps(opts: ReadAudioOptions, scratchDir: string): { deps: ProbeDeps; scratchDir: string } {
  let seq = 0
  const deps: ProbeDeps = {
    stat: (path) => {
      const st = statSync(path)
      if (!st.isFile()) throw new Error("not a file")
      return st.size
    },
    readHead: (path) => {
      const fd = openSync(path, "r")
      try {
        const buf = new Uint8Array(64)
        const n = readSync(fd, buf, 0, 64, 0)
        return n > 0 ? buf.subarray(0, n) : new Uint8Array(0)
      } finally {
        closeSync(fd)
      }
    },
    runFfmpeg: (args) => {
      const bin = opts.ffmpeg ?? process.env.LLAMA_CLAW_FFMPEG ?? process.env.FFMPEG ?? "ffmpeg"
      const proc = spawnSync(bin, args, { encoding: "buffer", maxBuffer: 64 * 1024 * 1024, timeout: 120_000 })
      if (proc.error) throw proc.error
      if (proc.status !== 0) {
        const err = (proc.stderr ?? new Uint8Array()).toString().trim().split("\n").slice(-2).join(" | ")
        throw new Error(err || `${bin} exited ${proc.status}`)
      }
      return new Uint8Array(proc.stdout)
    },
    env: process.env as Record<string, string | undefined>,
    saveAudio: (basename, bytes) => {
      mkdirSync(scratchDir, { recursive: true })
      const stem = basename.replace(/\.wav$/, "")
      const file = join(scratchDir, `${stem}-${Date.now()}-${++seq}.wav`)
      writeFileSync(file, bytes)
      return file
    },
    isScratch: (path) => path.startsWith(scratchDir + "/"),
  }
  return { deps, scratchDir }
}

/** Register the read interception on a plugin ctx's tool domain. Idempotent per ctx call site. */
export function installReadAudio(tool: ToolDomainLike, opts: ReadAudioOptions = {}): void {
  if (opts.enabled === false) return
  const scratchDir = opts.scratchDir ?? defaultScratchDir()
  const { deps } = makeDeps(opts, scratchDir)

  tool.transform((editor) => {
    editor.update("read", (info) => {
      if (!info.description.includes(DESC_APPEND)) info.description += DESC_APPEND
    })
  })

  tool.hook("execute.before", (event) => {
    const outcome = rewriteReadInput(event, deps)
    if (outcome.kind === "pass") return
    if (outcome.kind === "error") throw new Error(outcome.message)
    event.input = { ...(event.input as object), path: outcome.path }
  })
}
