import { expect, test } from "bun:test"
import { mkdtempSync, readFileSync, readdirSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { installRequestProbe, requestDigest } from "../src/request-probe.ts"

const chat = (over: Record<string, unknown> = {}) =>
  JSON.stringify({
    model: "Mistral-5-Nano-Tiered",
    messages: [
      { role: "system", content: "You are an agent." },
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello" },
    ],
    tools: [{ function: { name: "read", description: "d", parameters: { type: "object" } } }],
    reasoning_effort: "low",
    max_tokens: 8192,
    ...over,
  })

test("digest is stable and diffable", () => {
  const a = requestDigest(chat())
  const b = requestDigest(chat())
  expect(a).toBe(b)
  const o = JSON.parse(a)
  expect(o.tools).toBe(1)
  expect(o.effort).toBe("low")
})

test("tool schema drift changes toolJsonHash but not toolSigHash", () => {
  const withTools = JSON.parse(requestDigest(chat()))
  const schemaDrift = JSON.parse(
    requestDigest(chat({ tools: [{ function: { name: "read", description: "d2", parameters: { type: "object" } } }] })),
  )
  const noTools = JSON.parse(requestDigest(chat({ tools: [] })))
  const absentTools = JSON.parse(requestDigest(chat({ tools: undefined })))
  expect(schemaDrift.toolJsonHash).not.toBe(withTools.toolJsonHash)
  expect(schemaDrift.toolSigHash).toBe(withTools.toolSigHash)
  expect(noTools.tools).toBe(0)
  // `tools: []` is distinguishable from `tools` missing entirely — the flatten
  // path drops the field, so the two states must digest differently.
  expect(noTools.toolJsonLen).toBe(2) // "[]"
  expect(absentTools.toolJsonHash).toBe("")
  expect(absentTools.tools).toBe(0)
})

test("flatten signature: no tools + summary instruction sets marker", () => {
  const d = JSON.parse(
    requestDigest(
      chat({
        tools: undefined,
        messages: [
          { role: "system", content: "You are an agent." },
          {
            role: "user",
            content:
              "You MUST summarize the conversation above into a structured summary that will be given to another agent to resume the work.",
          },
        ],
      }),
    ),
  )
  expect(d.tools).toBe(0)
  expect(d.marker).toBe(true)
})

test("effort change is visible in the digest", () => {
  expect(JSON.parse(requestDigest(chat())).effort).toBe("low")
  expect(JSON.parse(requestDigest(chat({ reasoning_effort: "high" }))).effort).toBe("high")
})

test("installRequestProbe is fully inert when the gate is off", () => {
  // Core flips EVERY request of a provider with a registered context/
  // compaction session hook onto the hook-shape path (model-request.ts:
  // `converted = hooks.has(...)`). A gate-off probe that still registers
  // hooks would change the wire request it is only supposed to observe —
  // the very compaction cache-divergence class this probe hunts. So:
  // no LLAMA_CLAW_DEBUG => zero hooks registered.
  delete process.env.LLAMA_CLAW_DEBUG
  const registered: string[] = []
  installRequestProbe({ hook: (name: string) => registered.push(name) }, () => {})
  expect(registered).toEqual([])
})

test("installRequestProbe registers hooks and survives junk bodies", async () => {
  const hooks: Record<string, (e: unknown) => unknown> = {}
  const session = {
    hook(name: string, cb: (e: unknown) => unknown) {
      hooks[name] = cb
    },
  }
  const lines: string[] = []
  process.env.LLAMA_CLAW_DEBUG = "1"
  try {
    installRequestProbe(session, (l) => lines.push(String(l)))
    expect(Object.keys(hooks).sort()).toEqual(["compaction", "context", "http.request"])

    await hooks["http.request"]({
      kind: "compaction",
      model: { providerID: "llama-claw", id: "Mistral-5-Nano-Tiered", variant: "low" },
      request: {
        url: "http://127.0.0.1:9930/v1/chat/completions",
        clone: () => ({ text: async () => "{not json" }),
      },
    })
    expect(lines.some((l) => l.includes("req kind=compaction") && l.includes("unparseable"))).toBe(true)

    lines.length = 0
    hooks["compaction"]({ sessionID: "ses_1", tools: { read: {}, write: {} }, options: { maxTokens: 100 } })
    expect(lines.some((l) => l.includes("draft kind=compaction") && l.includes("tools=2"))).toBe(true)
  } finally {
    delete process.env.LLAMA_CLAW_DEBUG
  }
})

test("LLAMA_CLAW_DEBUG_WIRE dumps the full body next to the digest", async () => {
  const dir = mkdtempSync(join(tmpdir(), "llama-claw-wire-"))
  const hooks: Record<string, (e: unknown) => unknown> = {}
  const lines: string[] = []
  process.env.LLAMA_CLAW_DEBUG = "1"
  process.env.LLAMA_CLAW_DEBUG_WIRE = dir
  try {
    installRequestProbe({ hook: (name: string, cb: (e: unknown) => unknown) => void (hooks[name] = cb) }, (l) =>
      lines.push(String(l)),
    )
    const body = chat({ messages: [{ role: "user", content: "hi" }] })
    await hooks["http.request"]({
      kind: "primary",
      model: { providerID: "llama-claw", id: "Mistral-5-Nano-Tiered" },
      request: {
        url: "http://127.0.0.1:9930/v1/chat/completions",
        clone: () => ({ text: async () => body }),
      },
    })
    const files = readdirSync(dir).filter((f) => f.endsWith(".json"))
    expect(files.length).toBe(1)
    expect(files[0]).toContain("-primary-")
    expect(readFileSync(join(dir, files[0]), "utf8")).toBe(body)
    expect(lines.some((l) => l.startsWith("wire kind=primary") && l.includes(files[0]))).toBe(true)
  } finally {
    delete process.env.LLAMA_CLAW_DEBUG
    delete process.env.LLAMA_CLAW_DEBUG_WIRE
  }
})
