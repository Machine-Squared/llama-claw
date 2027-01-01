import { expect, test } from "bun:test"
import { countPromptTokens, installTokenCounter, nativeOutputLimit } from "../src/token-count.ts"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

const target = {
  baseURL: "http://127.0.0.1:9930/v1",
  limit: { context: 10_000, output: 4_096 },
  ready: true,
}

function withFetch(handler: (url: string, init?: RequestInit) => Response | Promise<Response>, fn: () => Promise<void>) {
  const original = globalThis.fetch
  globalThis.fetch = (async (input: Any, init?: RequestInit) => handler(String(input), init)) as typeof fetch
  return fn().finally(() => {
    globalThis.fetch = original
  })
}

test("native output limit uses exact input tokens and keeps a minimum room", () => {
  expect(nativeOutputLimit(target.limit, 100)).toBe(4_096)
  expect(nativeOutputLimit(target.limit, 9_000)).toBe(1_024)
  expect(nativeOutputLimit({ context: 0, output: 0 }, 100)).toBe(32_000)
})

test("countPromptTokens tries chat and Anthropic count endpoints", async () => {
  const urls: string[] = []
  await withFetch((url) => {
    urls.push(url)
    if (url.endsWith("/v1/messages/count_tokens")) {
      return new Response(JSON.stringify({ input_tokens: 123 }), { status: 200 })
    }
    return new Response("not found", { status: 404 })
  }, async () => {
    const count = await countPromptTokens(target, { model: "m", messages: [], stream: true })
    expect(count).toBe(123)
  })
  expect(urls).toEqual([
    "http://127.0.0.1:9930/v1/chat/completions/input_tokens",
    "http://127.0.0.1:9930/v1/messages/count_tokens",
  ])
})

test("countPromptTokens does nothing for a model that is not ready", async () => {
  let calls = 0
  await withFetch(() => {
    calls++
    return new Response("{}")
  }, async () => {
    expect(await countPromptTokens({ ...target, ready: false }, { model: "m" })).toBeUndefined()
  })
  expect(calls).toBe(0)
})

test("HTTP hook caps only an excessive max_tokens and preserves explicit smaller limits", async () => {
  const hooks: Record<string, (event: Any) => unknown> = {}
  installTokenCounter(
    { hook: (name: string, cb: (event: Any) => unknown) => void (hooks[name] = cb) },
    () => target,
  )
  await withFetch(() => new Response(JSON.stringify({ input_tokens: 9_000 }), { status: 200 }), async () => {
    const body = { model: "m", messages: [], max_tokens: 8_000, stream: true }
    const event = {
      kind: "primary",
      model: { providerID: "llama-swap" },
      request: new Request("http://127.0.0.1:9930/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      }),
    }
    await hooks["http.request"](event)
    expect(JSON.parse(await event.request.text()).max_tokens).toBe(1_024)

    const explicit = {
      ...event,
      request: new Request(event.request.url, {
        method: "POST",
        headers: event.request.headers,
        body: JSON.stringify({ ...body, max_tokens: 512 }),
      }),
    }
    await hooks["http.request"](explicit)
    expect(JSON.parse(await explicit.request.text()).max_tokens).toBe(512)
  })
})

test("HTTP hook leaves the request unchanged when counting is unavailable", async () => {
  const hooks: Record<string, (event: Any) => unknown> = {}
  installTokenCounter({ hook: (name: string, cb: (event: Any) => unknown) => void (hooks[name] = cb) }, () => target)
  await withFetch(() => new Response("not found", { status: 404 }), async () => {
    const body = { model: "m", messages: [], max_tokens: 8_000 }
    const event = {
      kind: "primary",
      model: { providerID: "llama-swap" },
      request: new Request("http://127.0.0.1:9930/v1/chat/completions", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      }),
    }
    const original = event.request
    await hooks["http.request"](event)
    expect(event.request).toBe(original)
    expect(JSON.parse(await event.request.text())).toEqual(body)
  })
})
