/**
 * Request-digest probe (diagnostics only): why do compaction requests
 * diverge from the warm conversation at the head of the prompt?
 *
 * llama-swap logs show compaction/flatten prompts sharing nothing but the
 * system region with the cached conversation (LCP ~9.9k of 170k-217k tokens),
 * which pins the divergence to the region right after `[/SYSTEM_PROMPT]` —
 * the `[AVAILABLE_TOOLS]`/`[MODEL_SETTINGS]` block — but not which byte.
 * This probe logs a compact digest of every chat request (kind, tool set,
 * reasoning effort, head of the last message) plus every compaction/context
 * draft to the LLAMA_CLAW_DEBUG log, so the next compaction can be diffed
 * against the normal turns without loading any model.
 *
 * With `LLAMA_CLAW_DEBUG_WIRE=<dir>` set additionally, the FULL request body
 * of every chat request is also written to `<dir>/<ms>-<kind>-<seq>.json`
 * next to the digest, so two request wires can be diffed byte-for-byte
 * (2026-12-25: the Mistral-5-Nano compaction cached exactly the checkpoint
 * below an LCP of 9130 — a wire-level divergence, byte position unknown).
 *
 * Gated: does nothing unless `LLAMA_CLAW_DEBUG` is set (same switch as the
 * rest of llama-claw's debug log).
 */

import { mkdirSync, writeFileSync } from "node:fs"
import { join } from "node:path"

export type Log = (...args: unknown[]) => void

/** Same marker texts the rama fork sniffs for compaction requests. */
const SUMMARY_MARKERS = [
  "structured summary that will be given to another agent",
  "Update the existing checkpoint in the conversation above",
  "did not fill in the required summary template",
  "Your task is to create a detailed summary of the",
]

function fnv(s: string): string {
  let h = 0x811c9dc5
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 0x01000193) >>> 0
  }
  return h.toString(16).padStart(8, "0")
}

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

function textOf(content: unknown): string {
  if (typeof content === "string") return content
  if (Array.isArray(content)) {
    return content
      .map((b) => (b && typeof b === "object" && (b as Any).type === "text" ? String((b as Any).text ?? "") : ""))
      .join("\n")
  }
  return ""
}

/**
 * One-line digest of a chat-completions body. Every field is chosen so two
 * requests can be diffed by eye: identical tools => identical toolJsonHash;
 * identical history head => identical roles/sysHash/lastHash.
 */
export function requestDigest(jsonText: string): string {
  let body: Any
  try {
    body = JSON.parse(jsonText)
  } catch {
    return "unparseable"
  }
  const msgs: Any[] = Array.isArray(body?.messages) ? body.messages : []
  const roles = msgs.map((m) => (typeof m?.role === "string" ? m.role[0] : "?")).join("")
  const sys = msgs
    .filter((m) => m?.role === "system")
    .map((m) => textOf(m.content))
    .join("\n")
  const tools: Any[] | undefined = Array.isArray(body?.tools) ? body.tools : undefined
  const toolSig = tools ? tools.map((t) => `${t?.function?.name ?? "?"}`).join(",") : ""
  const toolJson = tools
    ? JSON.stringify(tools.map((t) => [t?.function?.name ?? "?", JSON.stringify(t?.function ?? {})]).sort())
    : ""
  const last = msgs[msgs.length - 1]
  const lastText = textOf(last?.content)
  const fields: Record<string, unknown> = {
    bytes: jsonText.length,
    msgs: msgs.length,
    roles: roles.length > 24 ? roles.slice(0, 12) + ".." + roles.slice(-12) : roles,
    sysLen: sys.length,
    sysHash: fnv(sys),
    tools: tools?.length ?? 0,
    toolSigHash: toolSig ? fnv(toolSig) : "",
    toolJsonLen: toolJson.length,
    toolJsonHash: toolJson ? fnv(toolJson) : "",
    effort: body?.reasoning_effort,
    ctk: body?.chat_template_kwargs ? JSON.stringify(body.chat_template_kwargs) : undefined,
    respFmt: body?.response_format ? Object.keys(body.response_format).join(",") : undefined,
    maxTok: body?.max_tokens ?? body?.max_completion_tokens,
    lastRole: last?.role,
    lastHash: lastText ? fnv(lastText) : "",
    lastHead: lastText.slice(0, 70),
    marker: SUMMARY_MARKERS.some((m) => lastText.includes(m)) || undefined,
  }
  for (const k of Object.keys(fields)) if (fields[k] === undefined) delete fields[k]
  return JSON.stringify(fields)
}

/** The slice of the plugin session domain the probe needs. */
export interface ProbeSession {
  hook(name: "http.request" | "compaction" | "context", cb: (event: Any) => unknown): unknown
}

export function installRequestProbe(session: ProbeSession, log: Log): void {
  // Install NOTHING when the gate is off. This is not just a cost question:
  // core flips every request of a provider that has a registered `context` or
  // `compaction` session hook onto the hook-shape path (model-request.ts
  // `converted = hooks.has(...)` — messages round-trip through
  // SessionHookMessage.toHook/fromHook and tools are rebuilt from the hook
  // draft). A probe that registers its hooks and only checks the gate inside
  // the callback therefore MUTATES the request pipeline it is supposed to be
  // merely observing — precisely the compaction-vs-normal-turn wire
  // divergence this probe exists to hunt. Gate off = wire-identical to no
  // plugin at all.
  if (!process.env.LLAMA_CLAW_DEBUG) return
  const wireDir = process.env.LLAMA_CLAW_DEBUG_WIRE
  if (wireDir) {
    try {
      mkdirSync(wireDir, { recursive: true })
    } catch {
      // dump failures must never break the request path
    }
  }
  let seq = 0
  void session.hook("http.request", async (event: Any) => {
    try {
      const url = new URL(event.request.url)
      if (!url.pathname.endsWith("/chat/completions")) return
      // clone(): never consume the caller's body stream.
      const text = await event.request.clone().text()
      const variant = event.model?.variant ? `#${event.model.variant}` : ""
      const kind = String(event.kind ?? "req")
      log(`req kind=${kind} model=${event.model?.providerID}/${event.model?.id}${variant} ${requestDigest(text)}`)
      if (wireDir) {
        try {
          const name = `${Date.now()}-${kind}-${String(seq++).padStart(3, "0")}.json`
          writeFileSync(join(wireDir, name), text)
          log(`wire kind=${kind} bytes=${text.length} file=${name}`)
        } catch (e) {
          log(`wire-dump error: ${(e as Error)?.message ?? String(e)}`)
        }
      }
    } catch (e) {
      log(`req-probe error: ${(e as Error)?.message ?? String(e)}`)
    }
  })
  for (const kind of ["compaction", "context"] as const) {
    void session.hook(kind, (event: Any) => {
      if (!process.env.LLAMA_CLAW_DEBUG) return
      try {
        const keys: string[] = event.tools ? Object.keys(event.tools).sort() : []
        log(
          `draft kind=${kind} session=${event.sessionID} tools=${keys.length} toolsHash=${fnv(keys.join(","))} options=${JSON.stringify(event.options ?? {})}`,
        )
      } catch (e) {
        log(`draft-probe error: ${(e as Error)?.message ?? String(e)}`)
      }
    })
  }
}
