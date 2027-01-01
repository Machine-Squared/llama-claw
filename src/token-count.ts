/**
 * Optional server-side prompt token counting for llama-swap/rama.
 *
 * OpenCode computes its own character/4 estimate before the provider sees a
 * request. This module can ask a ready upstream for the exact rendered prompt
 * count and use it to cap the outgoing max_tokens value. It deliberately does
 * not register context/compaction hooks: those change OpenCode's request
 * pipeline and can break prompt-cache alignment. If no count endpoint is
 * available, the request is left untouched.
 */
import { normalizeBaseURL } from "./discover.ts"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

export interface TokenCountTarget {
  baseURL: string
  headers?: Record<string, string>
  limit: { context: number; input?: number; output: number }
  ready: boolean
}

export type TokenCountResolver = (providerID: string, modelID: string) => TokenCountTarget | undefined

export interface TokenCountSession {
  hook(name: "http.request", cb: (event: Any) => unknown): unknown
}

export type TokenCountLog = (...args: unknown[]) => void

const NEGATIVE_CACHE_MS = 60_000
const REQUEST_TIMEOUT_MS = 4_000

/** Match OpenCode's output-limit shape, but with an exact (not estimated) prompt count. */
export function nativeOutputLimit(
  limit: TokenCountTarget["limit"],
  inputTokens: number,
  headroom = 0.01,
): number {
  const requested = Math.min(limit.output > 0 ? limit.output : 32_000, 256_000)
  if (limit.context <= 0 || !Number.isFinite(inputTokens)) return requested
  const room = Math.floor(limit.context * (1 - headroom)) - Math.ceil(inputTokens)
  return Math.min(requested, Math.max(1_024, room))
}

function countBody(body: Any): Any {
  const out = { ...body, stream: false }
  delete out.stream_options
  return out
}

async function postCount(
  url: string,
  body: Any,
  headers: Record<string, string> | undefined,
): Promise<number | undefined> {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS)
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", ...(headers ?? {}) },
      body: JSON.stringify(body),
      signal: ctrl.signal,
    })
    if (res.status === 404 || res.status === 405) return undefined
    if (!res.ok) throw new Error(`token count HTTP ${res.status}`)
    const data = (await res.json()) as Any
    const value = data?.input_tokens ?? data?.prompt_tokens
    return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined
  } finally {
    clearTimeout(timer)
  }
}

/**
 * Try the chat count endpoints, including llama-swap's direct-upstream
 * passthrough. No endpoint is called unless the resolver says the model is
 * ready, so this cannot be used to trigger a load/swap accidentally.
 */
export async function countPromptTokens(
  target: TokenCountTarget,
  body: Any,
): Promise<number | undefined> {
  if (!target.ready) return undefined
  const root = normalizeBaseURL(target.baseURL)
  const model = typeof body?.model === "string" ? body.model : ""
  if (!model) return undefined
  const payload = countBody(body)
  const modelPath = model.split("/").map(encodeURIComponent).join("/")
  const paths = [
    "/v1/chat/completions/input_tokens",
    "/v1/messages/count_tokens",
    `/upstream/${modelPath}/v1/chat/completions/input_tokens`,
    `/upstream/${modelPath}/v1/messages/count_tokens`,
  ]
  for (const path of paths) {
    try {
      const count = await postCount(`${root}${path}`, payload, target.headers)
      if (count !== undefined) return count
    } catch {
      // A network failure, auth failure, or malformed response is not an
      // unsupported route: stop rather than waiting on every fallback.
      return undefined
    }
  }
  return undefined
}

/**
 * Install an HTTP-only token counter. The resolver supplies catalog limits and
 * readiness from the discovery plugin; unsupported endpoints are negatively
 * cached per server/model to avoid probing on every prompt.
 */
export function installTokenCounter(
  session: TokenCountSession,
  resolve: TokenCountResolver,
  log: TokenCountLog = () => {},
): void {
  const unsupported = new Map<string, number>()
  void session.hook("http.request", async (event: Any) => {
    try {
      if (event.kind !== "primary" && event.kind !== "generate") return
      const url = new URL(event.request.url)
      if (!url.pathname.endsWith("/chat/completions")) return
      const text = await event.request.clone().text()
      let body: Any
      try {
        body = JSON.parse(text)
      } catch {
        return
      }
      const modelID = typeof body?.model === "string" ? body.model : ""
      if (!modelID) return
      const providerID = String(event.model?.providerID ?? "")
      const target = resolve(providerID, modelID)
      if (!target?.ready) return
      const key = `${target.baseURL}/${modelID}`
      if ((unsupported.get(key) ?? 0) > Date.now()) return
      const count = await countPromptTokens(target, body)
      if (count === undefined) {
        unsupported.set(key, Date.now() + NEGATIVE_CACHE_MS)
        log(`token-count unavailable provider=${providerID} model=${modelID}`)
        return
      }
      unsupported.delete(key)
      const limit = nativeOutputLimit(target.limit, count)
      const fields = ["max_tokens", "max_completion_tokens"].filter(
        (field) => typeof body[field] === "number",
      )
      let changed = false
      const next = { ...body }
      for (const field of fields) {
        // Never increase an explicitly smaller limit. The exact count can
        // only reduce a limit that OpenCode's estimate allowed too large.
        const capped = Math.min(body[field], limit)
        if (capped !== body[field]) {
          next[field] = capped
          changed = true
        }
      }
      if (!changed) return
      event.request = new Request(event.request.url, {
        method: event.request.method,
        headers: event.request.headers,
        body: JSON.stringify(next),
      })
      log(`token-count provider=${providerID} model=${modelID} input_tokens=${count} max_tokens=${limit}`)
    } catch (e) {
      log(`token-count error: ${(e as Error)?.message ?? String(e)}`)
    }
  })
}
