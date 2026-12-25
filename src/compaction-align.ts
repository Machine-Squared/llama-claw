/**
 * Compaction prefix aligner.
 *
 * OpenCode builds the summary request to be the warm conversation wire plus
 * one trailing user message (compaction.ts: "Keeping the normal request's
 * prefix intact lets the summary reuse its prompt cache"). In practice the
 * cache is thrown away anyway: the primary request runs the session
 * `context` plugin hooks while the compaction request runs only the
 * `compaction` hooks, and user plugins rewrite the request through the
 * `context` hook alone. Verified byte-for-byte on llama-swap captures
 * (2026-12-25):
 *
 * - tools: a tool registered by a plugin for review flows (plannotator's
 *   `submit_plan`) was present in the compaction wire and absent from the
 *   warm primary — the rendered `[AVAILABLE_TOOLS]` block diverged at the
 *   9th of 15 tools (~9.1k tokens, matching llama.cpp `find_better lcp = 9130`
 *   and the checkpoint rewind to 7,988 cached tokens of a 183k prompt).
 * - system: the local-memory plugin appends its `<local-memory-plugin>`
 *   block in the `context` hook only, so the compaction system message was
 *   the warm one minus its last ~13.6k chars — a second early divergence.
 *
 * This aligner remembers the head region (tools + system message) of the
 * last primary chat request per session, and on each compaction request
 * rewrites the outgoing body back to it: tools are replaced wholesale, and
 * the system message is extended only when the compaction one is an exact
 * prefix of the warm one (i.e. the warm one carries an appended plugin block).
 * Everything after the system message — the conversation and the summary
 * prompt — is left untouched, so llama.cpp's longest-common-prefix scan
 * can reuse the whole warm KV instead of only the head.
 *
 * Only the HTTP body is touched; no session `context`/`compaction` hook is
 * registered, so the request pipeline is not flipped onto the hook-shape
 * path (see request-probe.ts for why that matters). `http.request` hooks
 * only wrap the transport.
 *
 * On by default; `LLAMA_CLAW_ALIGN_COMPACTION=0` turns it off.
 */

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Any = any

export type AlignLog = (...args: unknown[]) => void

/** The slice of the plugin session domain the aligner needs. */
export interface AlignSession {
  hook(name: "http.request", cb: (event: Any) => unknown): unknown
}

type Head = { tools: string | undefined; system: string | undefined }

/** Keep at most this many sessions' heads (each is one serialized tools array + system string). */
const MAX_SESSIONS = 64

function stringSystem(body: Any): string | undefined {
  const first = Array.isArray(body?.messages) ? body.messages[0] : undefined
  return first?.role === "system" && typeof first.content === "string" ? first.content : undefined
}

/**
 * Rewrite `event.request` in place so the compaction body's head region
 * matches the warm primary. Exported for tests; returns the change summary.
 */
export function alignHead(bodies: { warm: Head; draft: string }): { body?: string; what: string } {
  let draft: Any
  try {
    draft = JSON.parse(bodies.draft)
  } catch {
    return { what: "unparseable" }
  }
  const parts: string[] = []
  const draftTools = Array.isArray(draft.tools) ? JSON.stringify(draft.tools) : undefined
  if (bodies.warm.tools !== draftTools && (bodies.warm.tools !== undefined || draftTools !== undefined)) {
    draft.tools = bodies.warm.tools === undefined ? undefined : JSON.parse(bodies.warm.tools)
    if (draft.tools === undefined) delete draft.tools
    parts.push("tools")
  }
  const warmSys = bodies.warm.system
  const draftSys = stringSystem(draft)
  if (
    typeof warmSys === "string" &&
    typeof draftSys === "string" &&
    warmSys !== draftSys &&
    warmSys.startsWith(draftSys)
  ) {
    draft.messages = [{ ...draft.messages[0], content: warmSys }, ...draft.messages.slice(1)]
    parts.push(`system+${warmSys.length - draftSys.length}`)
  }
  if (parts.length === 0) return { what: "identical" }
  return { body: JSON.stringify(draft), what: parts.join(",") }
}

export function installCompactionAligner(session: AlignSession, log: AlignLog): void {
  if (process.env.LLAMA_CLAW_ALIGN_COMPACTION === "0") return
  const warm = new Map<string, Head>()
  void session.hook("http.request", async (event: Any) => {
    try {
      const url = new URL(event.request.url)
      if (!url.pathname.endsWith("/chat/completions")) return
      const kind = String(event.kind ?? "")
      if (kind !== "primary" && kind !== "compaction") return
      const sessionID = String(event.sessionID ?? event.request.headers.get("x-session-affinity") ?? "")
      // clone(): never consume the caller's body stream.
      const text = await event.request.clone().text()
      let body: Any
      try {
        body = JSON.parse(text)
      } catch {
        return
      }
      if (kind === "primary") {
        warm.set(sessionID, {
          tools: Array.isArray(body.tools) ? JSON.stringify(body.tools) : undefined,
          system: stringSystem(body),
        })
        // Evict the oldest session over the cap: an old head is worse than no head.
        while (warm.size > MAX_SESSIONS) warm.delete(warm.keys().next().value as string)
        return
      }
      const cached = warm.get(sessionID)
      if (!cached) return
      const { body: aligned, what } = alignHead({ warm: cached, draft: text })
      if (!aligned) {
        if (what !== "identical") log(`align-compaction skipped: ${what}`)
        return
      }
      event.request = new Request(event.request.url, {
        method: event.request.method,
        headers: event.request.headers,
        body: aligned,
      })
      log(`align-compaction session=${sessionID} ${what}`)
    } catch (e) {
      log(`align-compaction error: ${(e as Error)?.message ?? String(e)}`)
    }
  })
}
