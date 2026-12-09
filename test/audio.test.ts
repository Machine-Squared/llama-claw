import { describe, expect, test } from "bun:test"
import { Effect } from "effect"
import {
  extractAudio,
  formatFromMime,
  requestHasAudio,
  spliceAudioIntoBody,
  installAudioLowering,
} from "../src/audio.ts"

const NUL = String.fromCharCode(0)
const b64 = Buffer.from("RIFFfake-wav").toString("base64")

const asset = (mime: string, data = b64) => ({
  mediaType: mime,
  source: { type: "base64", data },
  inline: () => ({ mime, base64: data, dataUrl: `data:${mime};base64,${data}` }),
})

// oxlint-disable-next-line typescript-eslint/no-explicit-any
const run = (e: Effect.Effect<any, any>) => Effect.runSync(e as Effect.Effect<any, never>)

describe("formatFromMime", () => {
  test("maps mpeg to mp3 and x-wav to wav", () => {
    expect(formatFromMime("audio/mpeg")).toBe("mp3")
    expect(formatFromMime("audio/x-wav")).toBe("wav")
    expect(formatFromMime("audio/wav")).toBe("wav")
    expect(formatFromMime("audio/ogg")).toBe("ogg")
  })
})

describe("requestHasAudio", () => {
  test("detects audio media parts", () => {
    expect(requestHasAudio({ messages: [{ role: "user", content: [{ type: "media", media: asset("audio/wav") }] }] })).toBe(true)
    expect(requestHasAudio({ messages: [{ role: "user", content: [{ type: "media", media: asset("image/png") }] }] })).toBe(false)
    expect(requestHasAudio({ messages: [{ role: "user", content: "hello" }] })).toBe(false)
  })

  test("detects audio files in tool results", () => {
    const req = {
      messages: [
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              id: "call1",
              result: { type: "content", value: [{ type: "file", mime: "audio/wav", uri: b64, name: "a.wav" }] },
            },
          ],
        },
      ],
    }
    expect(requestHasAudio(req)).toBe(true)
  })
})

describe("extractAudio", () => {
  test("replaces audio media parts with sentinel text, keeps request immutable", () => {
    const original = {
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "transcribe" },
            { type: "media", media: asset("audio/wav") },
          ],
        },
      ],
    }
    const { request, registry } = run(extractAudio(original))
    expect(registry.size).toBe(1)
    const parts = request.messages[0].content
    expect(parts[0]).toEqual({ type: "text", text: "transcribe" })
    expect(parts[1].type).toBe("text")
    expect(parts[1].text).toContain(`${NUL}llama-claw:audio:`)
    // original untouched
    expect(original.messages[0].content[1].type).toBe("media")
  })

  test("converts tool-result audio files to sentinel text items", () => {
    const { request, registry } = run(
      extractAudio({
        messages: [
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                id: "c1",
                result: {
                  type: "content",
                  value: [
                    { type: "text", text: "captured" },
                    { type: "file", mime: "audio/wav", uri: b64, name: "a.wav" },
                  ],
                },
              },
            ],
          },
        ],
      }),
    )
    expect(registry.size).toBe(1)
    const value = request.messages[0].content[0].result.value
    expect(value[1].type).toBe("text")
  })
})

describe("spliceAudioIntoBody", () => {
  const registry = new Map([["7", { data: b64, format: "wav" }]])
  const sentinel = `${NUL}llama-claw:audio:7${NUL}`

  test("string content becomes mixed content array", () => {
    const out = spliceAudioIntoBody({ messages: [{ role: "user", content: `say ${sentinel} now` }] }, registry)
    expect(out.messages[0].content).toEqual([
      { type: "text", text: "say " },
      { type: "input_audio", input_audio: { data: b64, format: "wav" } },
      { type: "text", text: " now" },
    ])
  })

  test("audio-only string content", () => {
    const out = spliceAudioIntoBody({ messages: [{ role: "user", content: sentinel }] }, registry)
    expect(out.messages[0].content).toEqual([{ type: "input_audio", input_audio: { data: b64, format: "wav" } }])
  })

  test("array content text part is split in place", () => {
    const out = spliceAudioIntoBody(
      { messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "x" } }, { type: "text", text: `go ${sentinel}` }] }] },
      registry,
    )
    const parts = out.messages[0].content
    expect(parts[0].type).toBe("image_url")
    expect(parts[1]).toEqual({ type: "text", text: "go " })
    expect(parts[2].type).toBe("input_audio")
  })

  test("tool message sanitizes and gets a follow-up user audio message", () => {
    const out = spliceAudioIntoBody(
      { messages: [{ role: "tool", tool_call_id: "c1", content: `captured\n${sentinel}` }] },
      registry,
    )
    expect(out.messages).toHaveLength(2)
    expect(out.messages[0].role).toBe("tool")
    expect(out.messages[0].content).toBe("captured")
    expect(out.messages[1]).toEqual({ role: "user", content: [{ type: "input_audio", input_audio: { data: b64, format: "wav" } }] })
  })

  test("no-op when no sentinels", () => {
    const body = { messages: [{ role: "user", content: "plain" }] }
    expect(spliceAudioIntoBody(body, registry)).toBe(body)
  })
})

describe("installAudioLowering", () => {
  test("runs the body.from chain end to end with audio", () => {
    const received: unknown[] = []
    const record = {
      protocol: {
        body: {
          from: (request: any) =>
            Effect.sync(() => {
              received.push(request)
              return { model: "m", messages: request.messages.map((m: any) => ({ role: m.role, content: m.content.map((p: any) => p.text ?? p).join(" ") })) }
            }),
        },
      },
    }
    installAudioLowering(record)
    expect((record.protocol.body as any).__llamaClawAudio).toBe(true)
    const request = { messages: [{ role: "user", content: [{ type: "media", media: asset("audio/wav") }] }] }
    const body = run(record.protocol.body.from(request))
    // stock saw only text sentinels
    const lowered = received[0] as any
    expect(lowered.messages[0].content[0].type).toBe("text")
    // caller got spliced audio
    expect(body.messages[0].content).toEqual([{ type: "input_audio", input_audio: { data: b64, format: "wav" } }])
    // idempotent install
    const second = record.protocol.body.from
    installAudioLowering(record)
    expect(record.protocol.body.from).toBe(second)
  })
})
