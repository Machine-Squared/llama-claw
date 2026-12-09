/**
 * Audio-aware lowering for the stock OpenAI chat-completions protocol.
 *
 * OpenAI Chat has no native audio input part, but llama.cpp's server (behind
 * llama-swap) accepts OpenAI's `{type:"input_audio", input_audio:{data,format}}`
 * content item. The stock protocol rejects audio media with `invalidRequest`,
 * so we wrap `protocol.body.from`:
 *
 * 1. Before lowering: every audio media part (and every audio `file` inside a
 *    tool result) is swapped for a sentinel text part carrying a registry id.
 *    Audio that reaches a tool result lands in the tool message's text, which
 *    OpenAI's tool-role message can actually carry.
 * 2. The stock lowering then runs untouched — sentinels are just text to it.
 * 3. After lowering: sentinels in the emitted body are replaced by the real
 *    `input_audio` items. Text content becomes a mixed content array; a tool
 *    message with audio gets a follow-up `user` message carrying the audio
 *    (tool-role content must stay a plain string).
 *
 * The gate upstream (core's model-request) only lets audio parts through when
 * the model declares audio input and the API name is in {generate-content,
 * interactions} — llama-claw's routes are named "interactions" for exactly
 * that reason.
 */
import { Effect } from "effect"
import { ProviderShared } from "@opencode/ai/internal"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

// Built from char codes so no raw NUL bytes ever live in this source file.
const NUL = String.fromCharCode(0)
const SENTINEL = `${NUL}llama-claw:audio:`
const AUDIO_ID_RE = new RegExp(`${NUL}llama-claw:audio:(\\d+)${NUL}`, "g")

type AudioEntry = { data: string; format: string }
type Registry = Map<string, AudioEntry>

let nextAudioID = 1

function isAudioMime(mime: unknown): mime is string {
  return typeof mime === "string" && mime.startsWith("audio/")
}

/** OpenAI `input_audio.format` wants a codec short name, not a full mime. */
export function formatFromMime(mime: string): string {
  const sub = (mime.split("/")[1] ?? "wav").split(";")[0]!.trim()
  if (sub === "mpeg" || sub === "mp3" || sub === "mpeg3") return "mp3"
  if (sub === "x-wav" || sub === "wave") return "wav"
  return sub === "" ? "wav" : sub
}

function sentinel(id: string): string {
  return `${NUL}llama-claw:audio:${id}${NUL}`
}

/** Cheap pre-scan: does this request carry any audio at all? */
export function requestHasAudio(request: Any): boolean {
  for (const message of request?.messages ?? []) {
    const parts = Array.isArray(message?.content) ? message.content : []
    for (const part of parts) {
      if (part?.type === "media" && isAudioMime(part.media?.mediaType)) return true
      if (
        part?.type === "tool-result" &&
        part.result?.type === "content" &&
        Array.isArray(part.result.value) &&
        part.result.value.some((item: Any) => item?.type === "file" && isAudioMime(item.mime))
      )
        return true
    }
  }
  return false
}

/**
 * Replace audio parts with sentinel text parts, collecting payloads in a
 * registry. Returns a shallow-copied request; the original is never mutated.
 */
export const extractAudio = Effect.fn("llama-claw.extractAudio")(function* (request: Any) {
  const registry: Registry = new Map()
  const messages: Any[] = []
  for (const message of request.messages ?? []) {
    if (!Array.isArray(message?.content)) {
      messages.push(message)
      continue
    }
    let touched = false
    const parts: Any[] = []
    for (const part of message.content) {
      if (part?.type === "media" && isAudioMime(part.media?.mediaType)) {
        const inline = yield* ProviderShared.requireInlineMedia("llama-claw/audio", part.media)
        const id = String(nextAudioID++)
        registry.set(id, { data: inline.base64, format: formatFromMime(part.media.mediaType) })
        parts.push({ type: "text", text: sentinel(id) })
        touched = true
        continue
      }
      if (part?.type === "tool-result" && part.result?.type === "content" && Array.isArray(part.result.value)) {
        const value: Any[] = []
        let subTouched = false
        for (const item of part.result.value) {
          if (item?.type === "file" && isAudioMime(item.mime)) {
            const media = ProviderShared.toolFileMedia(item).media
            const inline = yield* ProviderShared.requireInlineMedia("llama-claw/audio", media)
            const id = String(nextAudioID++)
            registry.set(id, { data: inline.base64, format: formatFromMime(item.mime) })
            value.push({ type: "text", text: sentinel(id) })
            subTouched = true
            continue
          }
          value.push(item)
        }
        if (subTouched) {
          parts.push({ ...part, result: { ...part.result, value } })
          touched = true
          continue
        }
      }
      parts.push(part)
    }
    messages.push(touched ? { ...message, content: parts } : message)
  }
  return { request: { ...request, messages }, registry }
})

function splitOnSentinels(text: string, registry: Registry): { segments: string[]; audios: Any[] } {
  const segments: string[] = []
  const audios: Any[] = []
  let last = 0
  AUDIO_ID_RE.lastIndex = 0
  let match: RegExpExecArray | null
  while ((match = AUDIO_ID_RE.exec(text)) !== null) {
    segments.push(text.slice(last, match.index))
    last = match.index + match[0].length
    const entry = registry.get(match[1]!)
    if (entry) audios.push({ type: "input_audio", input_audio: { data: entry.data, format: entry.format } })
  }
  segments.push(text.slice(last))
  return { segments, audios }
}

function interleave(segments: string[], audios: Any[]): Any[] {
  const parts: Any[] = []
  for (let i = 0; i < audios.length; i++) {
    const seg = segments[i] ?? ""
    if (seg.trim() !== "") parts.push({ type: "text", text: seg })
    parts.push(audios[i]!)
  }
  const tail = segments[segments.length - 1] ?? ""
  if (tail.trim() !== "") parts.push({ type: "text", text: tail })
  if (parts.length === 0) {
    const joined = segments.join(" ").trim()
    return [{ type: "text", text: joined === "" ? " " : joined }]
  }
  return parts
}

/** Replace sentinels in a lowered OpenAI body with real `input_audio` items. */
function containsSentinel(v: Any): boolean {
  if (typeof v === "string") return v.includes(SENTINEL)
  if (Array.isArray(v)) return v.some(containsSentinel)
  if (v && typeof v === "object") return Object.values(v).some(containsSentinel)
  return false
}

export function spliceAudioIntoBody(body: Any, registry: Registry): Any {
  if (!body || registry.size === 0 || !Array.isArray(body.messages)) return body
  if (!body.messages.some((m: Any) => containsSentinel(m?.content))) return body
  const messages: Any[] = []
  for (const msg of body.messages) {
    if (msg?.role === "tool" && typeof msg.content === "string" && msg.content.includes(SENTINEL)) {
      const { segments, audios } = splitOnSentinels(msg.content, registry)
      const text = segments.filter((s) => s.trim() !== "").join("\n").trim()
      messages.push({ ...msg, content: text === "" ? "[audio attached]" : text })
      if (audios.length > 0) messages.push({ role: "user", content: audios })
      continue
    }
    if (typeof msg?.content === "string" && msg.content.includes(SENTINEL)) {
      const { segments, audios } = splitOnSentinels(msg.content, registry)
      messages.push({ ...msg, content: interleave(segments, audios) })
      continue
    }
    if (
      Array.isArray(msg?.content) &&
      msg.content.some((p: Any) => p?.type === "text" && typeof p.text === "string" && p.text.includes(SENTINEL))
    ) {
      const parts: Any[] = []
      for (const p of msg.content) {
        if (p?.type === "text" && typeof p.text === "string" && p.text.includes(SENTINEL)) {
          const { segments, audios } = splitOnSentinels(p.text, registry)
          parts.push(...interleave(segments, audios))
        } else {
          parts.push(p)
        }
      }
      messages.push({ ...msg, content: parts })
      continue
    }
    messages.push(msg)
  }
  return { ...body, messages }
}

/**
 * Install the lowering on a bridged language record (mutates in place).
 * Idempotent. `record` is the raw API record (carries `protocol.body.from`).
 */
export function installAudioLowering(record: Any): void {
  const body = record?.protocol?.body
  if (!body || typeof body.from !== "function" || body.__llamaClawAudio === true) return
  const original = body.from as (...args: Any[]) => Effect.Effect<Any, Any>
  type Fn = (...args: Any[]) => Effect.Effect<Any, Any>
  const handler: ProxyHandler<Fn> = {
    apply(target, thisArg, args) {
      const request = args[0]
      if (!request || typeof request !== "object" || !requestHasAudio(request)) {
        return Reflect.apply(target, thisArg, args)
      }
      return extractAudio(request).pipe(
        Effect.flatMap(({ request: lowered, registry }) =>
          Reflect.apply(target, thisArg, [lowered, ...args.slice(1)]).pipe(
            Effect.map((emitted) => spliceAudioIntoBody(emitted, registry)),
          ),
        ),
      )
    },
  }
  body.from = new Proxy(original, handler)
  body.__llamaClawAudio = true
}
