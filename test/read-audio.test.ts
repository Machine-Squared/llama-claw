import { describe, expect, test } from "bun:test"
import { listenOnce, MAX_READ_INGEST_BYTES, sniffFormat, transcodeArgs } from "../src/audio-core.ts"
import { rewriteReadInput, type ProbeDeps } from "../src/read-audio.ts"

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
}): { deps: ProbeDeps; saved: Saved; ffmpegCalls: string[][] } => {
  const saved: Saved = []
  const ffmpegCalls: string[][] = []
  const deps: ProbeDeps = {
    stat: (p) => {
      const f = opts.files?.[p]
      if (!f) throw new Error("missing")
      return f.byteLength
    },
    readHead: (p) => {
      const f = opts.files?.[p]
      if (!f) throw new Error("missing")
      return f.subarray(0, 64)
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
    isScratch: (p) => p.startsWith("/scratch/"),
  }
  return { deps, saved, ffmpegCalls }
}

describe("sniffFormat", () => {
  test("magic bytes, not extensions", () => {
    expect(sniffFormat(wavBytes())).toBe("wav")
    expect(sniffFormat(m4aBytes())).toBe("m4a")
    expect(sniffFormat(new Uint8Array([0x49, 0x44, 0x33, 0x04]))).toBe("mp3")
    expect(sniffFormat(new Uint8Array([0x1a, 0x45, 0xdf, 0xa3]))).toBe("webm")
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

  test("unrecognized files pass through as-is (not our business)", () => {
    const { deps, ffmpegCalls } = fakeDeps({ files: { "/in/notes.md": new TextEncoder().encode("# hi") } })
    const r = listenOnce({ path: "/in/notes.md" }, deps)
    expect(r.ok).toBe(true)
    if (r.ok) expect(r.file).toBe("/in/notes.md")
    expect(ffmpegCalls).toHaveLength(0)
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
    const { deps } = fakeDeps({ files: { "/in/big.wav": wavBytes(MAX_READ_INGEST_BYTES + 1) } })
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

describe("rewriteReadInput", () => {
  test("read on a video file rewrites path to the transcoded wav", () => {
    const { deps } = fakeDeps({ files: { "/in/clip.mp4": m4aBytes() } })
    const r = rewriteReadInput({ tool: "read", input: { path: "/in/clip.mp4", offset: 3 } }, deps)
    expect(r).toEqual({ kind: "replace", path: "/scratch/clip.wav" })
  })

  test("read on a plain wav or text file is untouched", () => {
    const { deps } = fakeDeps({ files: { "/in/a.wav": wavBytes(), "/in/notes.md": new TextEncoder().encode("hello") } })
    expect(rewriteReadInput({ tool: "read", input: { path: "/in/a.wav" } }, deps)).toEqual({ kind: "pass" })
    expect(rewriteReadInput({ tool: "read", input: { path: "/in/notes.md" } }, deps)).toEqual({ kind: "pass" })
  })

  test("scratch files are never re-transcoded (idempotent reads)", () => {
    const { deps, ffmpegCalls } = fakeDeps({ files: { "/scratch/x.wav": wavBytes() } })
    expect(rewriteReadInput({ tool: "read", input: { path: "/scratch/x.wav" } }, deps)).toEqual({ kind: "pass" })
    expect(ffmpegCalls).toHaveLength(0)
  })

  test("non-read tools and junk inputs are ignored", () => {
    const { deps } = fakeDeps({ files: { "/in/clip.mp4": m4aBytes() } })
    expect(rewriteReadInput({ tool: "shell", input: { path: "/in/clip.mp4" } }, deps)).toEqual({ kind: "pass" })
    expect(rewriteReadInput({ tool: "read", input: "string" }, deps)).toEqual({ kind: "pass" })
    expect(rewriteReadInput({ tool: "read", input: { path: "skill://foo/bar" } }, deps)).toEqual({ kind: "pass" })
    expect(rewriteReadInput({ tool: "read", input: { path: "relative/file.mp4" } }, deps)).toEqual({ kind: "pass" })
  })

  test("missing files pass through so Read produces its own error", () => {
    const { deps } = fakeDeps({})
    expect(rewriteReadInput({ tool: "read", input: { path: "/nope.mp4" } }, deps)).toEqual({ kind: "pass" })
  })

  test("transcode failure surfaces an error outcome (hook turns it into a call failure)", () => {
    const { deps } = fakeDeps({ files: { "/in/silent.mp4": m4aBytes() }, ffmpegError: "Stream map matches no streams" })
    const r = rewriteReadInput({ tool: "read", input: { path: "/in/silent.mp4" } }, deps)
    expect(r.kind).toBe("error")
    if (r.kind === "error") expect(r.message).toContain("Stream map matches no streams")
  })
})
