/**
 * Post-lowering media compatibility for llama.cpp/rama chat completions.
 *
 * OpenCode 2.7 emits a file attachment as a text label followed by a media
 * part. Rama's Mistral-style template moves a single trailing image to the
 * front while rendering; when text precedes it, the media marker is lost and
 * rama rejects the request with "number of media markers ... does not match
 * number of media files". Moving that one trailing media part ahead of the
 * text avoids the template's img_first path. Rama also has no `file` content
 * part (its PDF lowering is unsupported), so remove those parts and retain a
 * text filename label for the model to read with its file tools.
 *
 * This runs after the stock lowering and audio splicing, so it sees the final
 * OpenAI body. It is pure apart from the Effect installer at the bottom.
 */
import { Effect } from "effect"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

const MEDIA_PART = new Set(["image_url", "input_audio", "video_url"])

function isMedia(part: Any): boolean {
  return MEDIA_PART.has(part?.type)
}

function fileName(part: Any): string | undefined {
  const value = part?.file?.filename ?? part?.file?.name ?? part?.name
  return typeof value === "string" && value.length > 0 ? value : undefined
}

/**
 * Normalize an emitted OpenAI chat body without mutating the input.
 * Returns the original object when no change is needed.
 */
export function normalizeMediaBody(body: Any): Any {
  if (!body || !Array.isArray(body.messages)) return body
  let bodyChanged = false
  const messages = body.messages.map((message: Any) => {
    if (!message || !Array.isArray(message.content)) return message
    const original = message.content as Any[]
    const files = original.filter((part) => part?.type === "file")
    let parts = original.filter((part) => part?.type !== "file")
    let messageChanged = files.length > 0

    if (files.length > 0) {
      const names = files.map(fileName).filter((name): name is string => name !== undefined)
      const hasLabel = parts.some(
        (part) =>
          part?.type === "text" &&
          typeof part.text === "string" &&
          (part.text.includes("Attached file") || names.some((name) => part.text.includes(name))),
      )
      // OpenCode normally supplies this label for file: URLs. Inline PDFs may
      // not have one, so retain a useful text fallback rather than sending an
      // empty or unsupported file part.
      if (!hasLabel) {
        const label = names.length > 0 ? `Attached file: ${names.join(", ")}` : "Attached file"
        parts = [...parts, { type: "text", text: label }]
      }
    }

    if (message.role === "user" && parts.length > 1) {
      const media = parts.filter(isMedia)
      const last = parts[parts.length - 1]
      // This is the exact failing shape: one trailing media item with text
      // before it. Multiple images already render correctly in rama.
      if (media.length === 1 && isMedia(last)) {
        parts = [last, ...parts.slice(0, -1)]
        messageChanged = true
      }
    }

    if (messageChanged) {
      bodyChanged = true
      return { ...message, content: parts }
    }
    return message
  })
  return bodyChanged ? { ...body, messages } : body
}

/**
 * Install the post-lowering normalizer on a bridged language record.
 * Idempotent; safe to call when the record has no body.from method.
 */
export function installMediaLowering(record: Any): void {
  const body = record?.protocol?.body
  if (!body || typeof body.from !== "function" || body.__llamaClawMedia === true) return
  const original = body.from as (...args: Any[]) => Effect.Effect<Any, Any>
  type Fn = (...args: Any[]) => Effect.Effect<Any, Any>
  const handler: ProxyHandler<Fn> = {
    apply(target, thisArg, args) {
      return Reflect.apply(target, thisArg, args).pipe(Effect.map((emitted) => normalizeMediaBody(emitted)))
    },
  }
  body.from = new Proxy(original, handler)
  body.__llamaClawMedia = true
}
