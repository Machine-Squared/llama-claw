import { expect, test } from "bun:test"
import { alignHead, installCompactionAligner } from "../src/compaction-align.ts"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

const chat = (over: Record<string, unknown> = {}) =>
  JSON.stringify({
    model: "Qwen3.8-Flash-Next-Tiered-NoBoost-kv",
    messages: [
      { role: "system", content: "You are an agent." },
      { role: "user", content: "hi" },
    ],
    tools: [
      { type: "function", function: { name: "read", description: "d", parameters: { type: "object" } } },
      { type: "function", function: { name: "write", description: "d", parameters: { type: "object" } } },
    ],
    stream: true,
    reasoning_effort: "xhigh",
    max_tokens: 99232,
    ...over,
  })

test("compaction body is aligned to the warm primary head", () => {
  // The real 2026-12-25 shape: warm primary has the memory block appended to
  // system and lacks plannotator's submit_plan; the compaction draft is the
  // other way around, with the same conversation + a trailing summary prompt.
  const warm = {
    tools: JSON.stringify(JSON.parse(chat()).tools),
    system: "You are an agent.\n<local-memory-plugin>\nrecalled facts\n</local-memory-plugin>",
  }
  const draft = chat({
    messages: [
      { role: "system", content: "You are an agent." },
      { role: "user", content: "hi" },
      { role: "assistant", content: "yo" },
      {
        role: "user",
        content: "Update the existing checkpoint in the conversation above into one consolidated summary.",
      },
    ],
    tools: [
      { type: "function", function: { name: "read", description: "d", parameters: { type: "object" } } },
      { type: "function", function: { name: "submit_plan", description: "plan", parameters: { type: "object" } } },
      { type: "function", function: { name: "write", description: "d", parameters: { type: "object" } } },
    ],
    max_tokens: 99682,
  })
  const { body, what } = alignHead({ warm, draft })
  expect(what).toMatch(/^tools,system\+\d+$/)
  const aligned = JSON.parse(body!)
  expect(JSON.stringify(aligned.tools)).toBe(warm.tools)
  expect(aligned.messages[0].content).toBe(warm.system)
  // Conversation and summary prompt untouched; non-prompt fields kept.
  expect(aligned.messages.length).toBe(4)
  expect(aligned.messages[3].content).toContain("consolidated summary")
  expect(aligned.max_tokens).toBe(99682)
  expect(aligned.reasoning_effort).toBe("xhigh")
})

test("system is not rewritten when it is not a warm-prefix", () => {
  const warm = { tools: undefined, system: "AAAA" }
  const draft = chat({ tools: undefined, messages: [{ role: "system", content: "BBBB" }] })
  const { body, what } = alignHead({ warm, draft })
  expect(body).toBeUndefined()
  expect(what).toBe("identical")
})

test("missing warm tools are removed from the draft", () => {
  const draft = chat()
  const { body, what } = alignHead({ warm: { tools: undefined, system: "You are an agent." }, draft })
  expect(what).toBe("tools")
  expect(JSON.parse(body!).tools).toBeUndefined()
})

test("installCompactionAligner rewrites compaction in place, records primary", async () => {
  const hooks: Record<string, (e: unknown) => unknown> = {}
  const lines: string[] = []
  installCompactionAligner({ hook: (name: string, cb: (e: unknown) => unknown) => void (hooks[name] = cb) }, (l) =>
    lines.push(String(l)),
  )
  const mk = (kind: string, body: string) => ({
    kind,
    sessionID: "ses_1",
    request: {
      url: "http://127.0.0.1:9930/v1/chat/completions",
      method: "POST",
      headers: new Headers({ "content-type": "application/json" }),
      clone: () => ({ text: async () => body }),
    },
  })
  const warmBody = chat({
    messages: [
      { role: "system", content: "You are an agent.\n<local-memory-plugin>\nfacts\n</local-memory-plugin>" },
      { role: "user", content: "hi" },
    ],
  })
  await hooks["http.request"](mk("primary", warmBody))
  // A title request in between must not disturb anything.
  await hooks["http.request"](mk("title", chat()))
  const ev = mk(
    "compaction",
    chat({ messages: [{ role: "system", content: "You are an agent." }, { role: "user", content: "hi" }] }),
  )
  await hooks["http.request"](ev as Any)
  const aligned = JSON.parse(await (ev as Any).request.text())
  expect(aligned.messages[0].content).toContain("<local-memory-plugin>")
  expect(lines.some((l) => l.includes("align-compaction") && l.includes("system+"))).toBe(true)
})

test("disabled with LLAMA_CLAW_ALIGN_COMPACTION=0", () => {
  process.env.LLAMA_CLAW_ALIGN_COMPACTION = "0"
  try {
    let registered = 0
    installCompactionAligner({ hook: () => void registered++ }, () => {})
    expect(registered).toBe(0)
  } finally {
    delete process.env.LLAMA_CLAW_ALIGN_COMPACTION
  }
})
