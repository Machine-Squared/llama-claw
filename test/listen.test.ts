import { describe, expect, test } from "bun:test"
import {
  handleMessage,
  listenOnce,
  MAX_READ_INGEST_BYTES,
  sniffFormat,
  transcodeArgs,
  type Deps,
} from "../src/audio-core.ts"

// Magic-byte fixtures: sniffing never trusts extensions, only headers.
const wavBytes = (fill = 64): Uint8Array => {
  const b = new Uint8Array(fill)
  b.set(new TextEncoder().encode("RIFF"), 0)
  b.set(new TextEncoder().encode("WAVE"), 8)
  return b
}
const m4aBytes = (): Uint8Array => {
  const b = new Uint8Array(64)
  b.set(new TextEncoder().encode("ftyp"), 4)
  return b
}

type Saved = Array<{ basename: string; bytes: Uint8Array }>

const fakeDeps = (opts: {
  files?: Record<string, Uint8Array>
  wavOut?: Uint8Array
  ffmpegError?: string
  duration?: number
}): { deps: Deps; saved: Saved; ffmpegCalls: string[][] } => {
  const saved: Saved = []
  const ffmpegCalls: string[][] = []
  const deps: Deps = {
    readFile: (p) => {
      const f = opts.files?.[p]
      if (!f) throw new Error("missing")
      return f
    },
    runFfmpeg: (args) => {
      ffmpegCalls.push(args)
      if (opts.ffmpegError) throw new Error(opts.ffmpegError)
      return opts.wavOut ?? wavBytes()
    },
    env: {},
    saveAudio: (basename, bytes) => {
      saved.push({ basename, bytes })
      return `/scratch/${basename}`
    },
    probeDurationSeconds: () => opts.duration,
  }
  return { deps, saved, ffmpegCalls }
}

describe("sniffFormat", () => {
  test("magic bytes, not extensions", () => {
    expect(sniffFormat(wavBytes())).toBe("wav")
    expect(sniffFormat(m4aBytes())).toBe("m4a")
    expect(sniffFormat(new Uint8Array([0x49, 0x44, 0x33, 0x04]))).toBe("mp3")
    expect(sniffFormat(new Uint8Array([1, 2, 3, 4]))).toBe("unknown")
  })
})

describe("listenOnce", () => {
  test("wav/mp3 passthrough returns the ORIGINAL path, no copy, no ffmpeg", () => {
    const { deps, saved, ffmpegCalls } = fakeDeps({ files: { "/in/a.mp3": new Uint8Array([0x49, 0x44, 0x33, 0x04]) } })
    const r = listenOnce({ path: "/in/a.mp3" }, deps)
    expect(r.ok).toBe(true)
    if (r.ok) {
      expect(r.file).toBe("/in/a.mp3")
      expect(r.format).toBe("mp3")
      expect(r.note).toContain("passthrough")
    }
    expect(ffmpegCalls).toHaveLength(0)
    expect(saved).toHaveLength(0)
  })

  test("transcodes other formats to wav and saves under a stem-derived name", () => {
    const wav = wavBytes(128)
    const { deps, saved, ffmpegCalls } = fakeDeps({
      files: { "/in/SnapInsta_to_video.mp4": m4aBytes() },
      wavOut: wav,
      duration: 31.7,
    })
    const r = listenOnce({ path: "/in/SnapInsta_to_video.mp4" }, deps)
    expect(r.ok).toBe(true)
    if (r.ok) {
      expect(r.file).toBe("/scratch/SnapInsta_to_video.wav")
      expect(r.note).toContain("transcoded m4a -> wav 16000 Hz 1 ch")
      expect(r.note).toContain("source duration 31.7s")
    }
    expect(ffmpegCalls[0]).toContain("-c:a")
    expect(saved).toHaveLength(1)
    expect(saved[0]!.bytes).toBe(wav)
  })

  test("trimming a wav forces a transcode instead of passthrough", () => {
    const { deps, ffmpegCalls } = fakeDeps({ files: { "/in/a.wav": wavBytes() } })
    const r = listenOnce({ path: "/in/a.wav", start: 5, duration: 10 }, deps)
    expect(r.ok).toBe(true)
    expect(ffmpegCalls[0]).toContain("-ss")
    expect(ffmpegCalls[0]).toContain("-t")
    if (r.ok) expect(r.note).toContain("(trimmed)")
  })

  test("passthrough too big for the Read tool errors with a trim hint", () => {
    const big = wavBytes(MAX_READ_INGEST_BYTES + 1)
    const { deps } = fakeDeps({ files: { "/in/big.wav": big } })
    const r = listenOnce({ path: "/in/big.wav" }, deps)
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.error).toContain("Read tool")
  })

  test("ffmpeg failure surfaces stderr text", () => {
    const { deps } = fakeDeps({ files: { "/in/x.mp4": m4aBytes() }, ffmpegError: "no decoder" })
    const r = listenOnce({ path: "/in/x.mp4" }, deps)
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.error).toContain("no decoder")
  })

  test("missing file errors", () => {
    const { deps } = fakeDeps({})
    const r = listenOnce({ path: "/nope" }, deps)
    expect(r.ok).toBe(false)
  })
})

describe("transcodeArgs", () => {
  test("drops video, pins 16 kHz mono pcm_s16le wav", () => {
    const args = transcodeArgs({ path: "/in/x.m4a" }, "m4a", 16000, 1)
    expect(args).toContain("-map")
    expect(args).toContain("0:a:0")
    expect(args).toContain("-vn")
    expect(args).toContain("-ar")
    expect(args).toContain("16000")
    expect(args.at(-1)).toBe("-")
  })
})

describe("handleMessage tools/call", () => {
  const call = (deps: Deps, args: unknown) =>
    handleMessage({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name: "listen", arguments: args } }, deps)

  test("returns a text-only result instructing the model to Read the path", () => {
    const { deps } = fakeDeps({ files: { "/in/a.mp3": new Uint8Array([0x49, 0x44, 0x33, 0x04]) } })
    const res = call(deps, { path: "/in/a.mp3" })
    expect(res?.error).toBeUndefined()
    const result = res!.result as { isError?: boolean; content: Array<{ type: string; text?: string }> }
    expect(result.isError).toBeUndefined()
    // core stubs any non-image MCP binary block, so audio must never be
    // returned inline — the whole delivery is the path + the Read instruction.
    expect(result.content.every((c) => c.type === "text")).toBe(true)
    const text = result.content.map((c) => c.text).join("\n")
    expect(text).toContain("/in/a.mp3")
    expect(text).toContain("Read tool")
  })

  test("invalid args and unknown tools are errors, not crashes", () => {
    const { deps } = fakeDeps({})
    const bad = call(deps, { path: "relative.wav" }) as { result: { isError: boolean } }
    expect(bad.result.isError).toBe(true)
    const unknown = handleMessage({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "other" } }, deps)
    expect(unknown?.error?.code).toBe(-32602)
  })

  test("initialize advertises the Read follow-up in instructions", () => {
    const { deps } = fakeDeps({})
    const res = handleMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: {} }, deps)
    const result = res!.result as { instructions: string }
    expect(result.instructions).toContain("Read tool")
  })
})
