// `audio` MCP server: one tool, `listen`, which normalizes any local audio or
// video file to 16 kHz mono WAV and returns its path. OpenCode v2.5.1 stubs
// non-image MCP binary results to disk (tool/mcp.ts only inlines MEDIA_MIMES),
// so the tool deliberately never returns audio inline; the agent calls the
// Read tool on the returned path, and core attaches those bytes to the request
// for audio-capable models (llama-claw's lowering emits OpenAI `input_audio`).
//
// Zero dependencies by design: NixOS runs this straight from the flake-input
// source with no node_modules, via bun (or node >= 23, which strips types).
//
//   bun src/mcp-listen.ts        # or: node src/mcp-listen.ts
//
// It speaks newline-delimited JSON-RPC 2.0 over stdio (MCP stdio transport).
// All the logic lives in ./audio-core.ts; this file is only process plumbing.

import { spawnSync } from "node:child_process"
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { handleMessage, type Deps, type RpcMessage } from "./audio-core.ts"

function runFfmpeg(args: string[]): Uint8Array {
  const bin = process.env.FFMPEG ?? "ffmpeg"
  const proc = spawnSync(bin, args, {
    encoding: "buffer",
    maxBuffer: 64 * 1024 * 1024,
    timeout: 120_000,
  })
  if (proc.error) throw proc.error
  if (proc.status !== 0) {
    const err = (proc.stderr ?? new Uint8Array()).toString().trim().split("\n").slice(-2).join(" | ")
    throw new Error(err || `ffmpeg exited ${proc.status}`)
  }
  return new Uint8Array(proc.stdout)
}

// Best-effort source duration via ffprobe (ships with ffmpeg); failure is fine.
function probeDurationSeconds(path: string): number | undefined {
  const bin = process.env.FFPROBE ?? "ffprobe"
  try {
    const proc = spawnSync(
      bin,
      ["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path],
      { encoding: "utf8", timeout: 15_000 },
    )
    if (proc.status !== 0) return undefined
    const s = Number.parseFloat(proc.stdout ?? "")
    return Number.isFinite(s) ? s : undefined
  } catch {
    return undefined
  }
}

// Scratch home for transcoded wavs. Unique names per call (timestamp +
// counter) so concurrent listens never clobber each other.
let saveSeq = 0
const saveAudio = (basename: string, bytes: Uint8Array): string => {
  const dir = process.env.LISTEN_SCRATCH_DIR ?? join(tmpdir(), "llama-claw-listen")
  mkdirSync(dir, { recursive: true })
  const stem = basename.replace(/\.wav$/, "")
  const file = join(dir, `${stem}-${Date.now()}-${++saveSeq}.wav`)
  writeFileSync(file, bytes)
  return file
}

const deps: Deps = {
  readFile: (path) => {
    const st = statSync(path)
    if (!st.isFile()) throw new Error("not a file")
    return new Uint8Array(readFileSync(path))
  },
  runFfmpeg,
  env: process.env as Record<string, string | undefined>,
  probeDurationSeconds,
  saveAudio,
}

const log = (...a: unknown[]) => process.stderr.write(`[listen] ${a.join(" ")}\n`)

let buffer = ""
process.stdin.setEncoding("utf8")
process.stdin.on("data", (chunk: string) => {
  buffer += chunk
  let nl: number
  while ((nl = buffer.indexOf("\n")) >= 0) {
    const line = buffer.slice(0, nl).trim()
    buffer = buffer.slice(nl + 1)
    if (!line) continue
    let msg: RpcMessage
    try {
      msg = JSON.parse(line)
    } catch {
      log("dropping non-JSON line")
      continue
    }
    let res: ReturnType<typeof handleMessage>
    try {
      res = handleMessage(msg, deps)
    } catch (e) {
      res =
        msg.id === undefined || msg.id === null
          ? null
          : { jsonrpc: "2.0" as const, id: msg.id, error: { code: -32603, message: e instanceof Error ? e.message : String(e) } }
    }
    if (res) process.stdout.write(JSON.stringify(res) + "\n")
  }
})
process.stdin.on("end", () => process.exit(0))
log(`ready (pid ${process.pid}, ffmpeg=${process.env.FFMPEG ?? "on PATH"})`)
