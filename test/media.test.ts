import { expect, test } from "bun:test"
import { Effect } from "effect"
import { installMediaLowering, normalizeMediaBody } from "../src/media.ts"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

const image = { type: "image_url", image_url: { url: "data:image/png;base64,AA==" } }
const audio = { type: "input_audio", input_audio: { data: "AA==", format: "wav" } }
const text = (value: string) => ({ type: "text", text: value })

test("moves a single trailing image ahead of text for rama templates", () => {
  const body = {
    model: "m",
    messages: [
      { role: "system", content: "system" },
      { role: "user", content: [text("What is this?"), text("Attached file: /tmp/a.png"), image] },
    ],
  }
  const normalized = normalizeMediaBody(body)
  expect(normalized.messages[1].content.map((part: Any) => part.type)).toEqual(["image_url", "text", "text"])
  expect(normalized.messages[1].content[1].text).toBe("What is this?")
  expect(body.messages[1].content[2]).toBe(image)
})

test("leaves already media-first and multi-image layouts alone", () => {
  const first = { messages: [{ role: "user", content: [image, text("hello")] }] }
  expect(normalizeMediaBody(first)).toBe(first)
  const multi = { messages: [{ role: "user", content: [text("hello"), image, image] }] }
  expect(normalizeMediaBody(multi)).toBe(multi)
})

test("removes unsupported PDF file parts but keeps a filename label", () => {
  const body = {
    messages: [
      {
        role: "user",
        content: [text("Read this"), { type: "file", file: { filename: "a.pdf", file_data: "data:application/pdf;base64,AA==" } }],
      },
    ],
  }
  const normalized = normalizeMediaBody(body)
  expect(normalized.messages[0].content).toEqual([text("Read this"), text("Attached file: a.pdf")])
  expect(normalized.messages[0].content.some((part: Any) => part.type === "file")).toBe(false)
})

test("preserves an existing attachment label without duplicating it", () => {
  const body = {
    messages: [
      {
        role: "user",
        content: [text("Attached file: /tmp/a.pdf"), { type: "file", file: { filename: "a.pdf" } }],
      },
    ],
  }
  const normalized = normalizeMediaBody(body)
  expect(normalized.messages[0].content).toEqual([text("Attached file: /tmp/a.pdf")])
})

test("normalizes audio inserted by the audio lowering pass", () => {
  const body = { messages: [{ role: "user", content: [text("transcribe"), audio] }] }
  expect(normalizeMediaBody(body).messages[0].content[0]).toBe(audio)
})

test("installer maps the emitted Effect body and is idempotent", async () => {
  const body = {
    from: (..._args: Any[]) =>
      Effect.succeed({ messages: [{ role: "user", content: [text("hello"), image] }] }),
  }
  const record = { protocol: { body } }
  installMediaLowering(record)
  const wrapped = body.from
  installMediaLowering(record)
  expect(body.from).toBe(wrapped)
  const emitted = await Effect.runPromise(body.from({}))
  expect(emitted.messages[0].content[0]).toBe(image)
})
