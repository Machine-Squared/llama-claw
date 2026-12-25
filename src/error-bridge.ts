/**
 * Cross-copy error bridging.
 *
 * Core runs requests with ITS OWN copy of @opencode/ai and gates every
 * provider-error path on `error instanceof AIError` — the class from THAT
 * copy (route/client.ts streamError, session to-session-error.ts,
 * runner/step.ts, isRetryable, compaction.ts, ...). An AIError constructed by
 * OUR copy fails that check, so every error our stock OpenAIChat protocol
 * raises mid-request — a provider error frame mid-stream, a malformed SSE
 * body, a finish_reason failure — gets replaced with a generic
 * "Failed to parse <provider>/<api> event", losing both the real message and
 * the retry classification.
 *
 * The bridge (same philosophy as the API-record bridge in index.ts):
 *
 * 1. CAPTURE core's `AIError.prototype`. Errors raised by core's own executor
 *    (HTTP status failures, timeouts, network errors) are core-class
 *    instances and flow through OUR transport.execute — we read their
 *    prototype off the first one we see. For the pathological first request
 *    (HTTP 200 but an error frame — e.g. llama-swap shutting down: the whole
 *    llama.cpp error body as one SSE event on a 200) we seed once per process:
 *    the runtime core hands our transport is `runtime.http` (a core executor),
 *    so before the first real request we fire one request at a closed
 *    localhost port through it. Connection-refused becomes a core AIError and
 *    we grab its prototype.
 *
 * 2. TRANSPLANT. When an effect we wrap fails with OUR copy's AIError and the
 *    core prototype is known, `Object.setPrototypeOf(err, coreProto)` before
 *    re-failing. `instanceof` walks the prototype chain, so core accepts the
 *    error and its own getters (message, status, isRetryable, ...) run over
 *    the plain fields our constructor left on the instance. `toSessionError`
 *    and friends then read `reason` structurally, so the reason must ALSO
 *    carry a `_tag` the core's union knows — see the tag remapping below.
 *
 * Without a captured prototype the guard is a no-op — worst case behaves like
 * before (masked generic error), never worse.
 *
 * REASON TAG REMAPPING (why v0.3.2 exists): OpenCode >= 2.6 core validates
 * every AIError reason through `AIErrorReason.cases[reason._tag].fields`
 * (`withReason` in route/client.ts). Our pinned 2.4.6 copy still raises the
 * old tag names — 2.6 core renamed the taxonomy (UnsupportedOperation ->
 * Unsupported, ContentPolicy -> ContentFilter, InvalidProviderOutput ->
 * InvalidOutput, Transport -> Network, UnknownProvider -> Provider) and
 * dropped the rest. An unknown tag makes core crash with
 * "undefined is not an object (evaluating 'Pe.cases[i._tag].fields')" and
 * the session dies as an unclassifiable "unknown" error. So before transplant
 * we rewrite foreign reasons onto the nearest tag core actually has, using
 * core's own static reason classes probed once against the captured prototype.
 */

import { Effect, Stream } from "effect"
import { HttpClientRequest } from "effect/http"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type AnyErr = new (...args: any[]) => Error

function debugGuard(line: string): void {
  const file = process.env.LLAMA_CLAW_DEBUG
  if (!file) return
  try {
    // oxlint-disable-next-line no-sync
    (globalThis as { Bun?: { writeFileSync?: (p: string, d: string, append?: boolean) => void } }).Bun?.writeFileSync?.(
      file,
      `${new Date().toISOString()} [error-bridge] ${line}\n`,
      true,
    )
  } catch {
    // debug logging must never break error handling
  }
}

/** Our copy's AIError class — set from the ai-load preload cache. */
let ourClass: AnyErr | undefined
/** core copy's AIError.prototype — captured, never invented. */
let coreProto: object | undefined
let seedAttempted = false

/** Teach the bridge which class counts as "ours" (from @opencode/ai/effect). */
export function setOurAIError(cls: unknown): void {
  if (typeof cls === "function" && !ourClass) ourClass = cls as AnyErr
}

/** True once core's prototype is known (unit-test / debug visibility). */
export function coreErrorProtoCaptured(): boolean {
  return coreProto !== undefined
}

/**
 * Our pinned @opencode/ai reason `_tag` -> preferred core candidates, newest
 * core first. A candidate may carry a patch for fields the core class requires
 * that our foreign reason does not have. Tags absent from this table are
 * assumed stable; foreign tags with no compatible core class fall back to
 * `GENERIC_CANDIDATES`.
 */
type Candidate = { tag: string; patch?: (props: Record<string, unknown>) => Record<string, unknown> }

/** 2.6's `Provider` catch-all requires `problem`; our ProviderInternal lacks it. */
const asProblemInternal = (props: Record<string, unknown>): Record<string, unknown> => ({
  problem: "internal",
  ...props,
})

const TAG_RENAMES: Record<string, Candidate[]> = {
  UnsupportedOperation: [{ tag: "Unsupported" }],
  ContentPolicy: [{ tag: "ContentFilter" }],
  InvalidProviderOutput: [{ tag: "InvalidOutput" }],
  Transport: [{ tag: "Network" }],
  UnknownProvider: [{ tag: "Provider", patch: asProblemInternal }, { tag: "ProviderInternal" }],
  // The headline one: every llama-swap mid-stream provider error (shutdown,
  // overload, llama.cpp 5xx frames) maps to ProviderInternal on our pinned
  // copy; 2.6 core renamed the catch-all to `Provider`.
  ProviderInternal: [{ tag: "Provider", patch: asProblemInternal }, { tag: "ProviderInternal" }],
}

/** Fallback candidates for foreign tags core never heard of, newest core first. */
const GENERIC_CANDIDATES: Candidate[] = [
  { tag: "Provider", patch: asProblemInternal },
  { tag: "ProviderInternal" },
  { tag: "InvalidOutput" },
  { tag: "InvalidProviderOutput" },
]

/** Core tag name -> core reason constructor (accepting plain data), probed once per tag. */
const coreTagCtors = new Map<string, ((props: Record<string, unknown>) => unknown) | undefined>()
let genericProbed = false
let coreGeneric: {
  tag: string
  ctor: (props: Record<string, unknown>) => unknown
  patch?: (props: Record<string, unknown>) => Record<string, unknown>
} | undefined

/**
 * Does the running core have reason tag `tag`, constructible from plain data?
 * Core's AIError exposes one static per reason class named after the class
 * identifier (Provider, InvalidOutput, Network, ... on 2.6; the 2.4 names on
 * older cores). A core without the class — or requiring fields the probe
 * lacks — fails to construct, which is a safe "unknown tag" signal.
 */
function coreTagCtor(
  tag: string,
  patch?: (props: Record<string, unknown>) => Record<string, unknown>,
): ((props: Record<string, unknown>) => unknown) | undefined {
  if (coreTagCtors.has(tag)) return coreTagCtors.get(tag)
  const statics = coreProto?.constructor as Record<string, unknown> | undefined
  const ctor = statics?.[tag] as (new (props: Record<string, unknown>) => unknown) | undefined
  let found: ((props: Record<string, unknown>) => unknown) | undefined
  if (typeof ctor === "function") {
    try {
      const made = new ctor((patch ?? ((p: Record<string, unknown>) => p))({ _tag: tag, message: "llama-claw probe" }))
      if (made) found = (props) => new ctor(props)
    } catch {
      // not constructible from plain data: treat as unknown
    }
  }
  coreTagCtors.set(tag, found)
  return found
}

/** The tag/ctor to fold unrecognized foreign reasons into, probed once. */
function coreGenericReason(): {
  tag: string
  ctor: (props: Record<string, unknown>) => unknown
  patch?: (props: Record<string, unknown>) => Record<string, unknown>
} | undefined {
  if (genericProbed) return coreGeneric
  genericProbed = true
  for (const candidate of GENERIC_CANDIDATES) {
    const ctor = coreTagCtor(candidate.tag, candidate.patch)
    if (ctor) {
      coreGeneric = { tag: candidate.tag, ctor, patch: candidate.patch }
      return coreGeneric
    }
  }
  return undefined
}

/**
 * Rewrite a foreign (our pinned copy's) reason onto the nearest `_tag` the
 * running core knows, rebuilt through core's own reason class so downstream
 * `$match` / `cases[...].fields` access works. Reasons core already accepts
 * (stable tags, or a core still carrying the old taxonomy) stay untouched; a
 * core with an entirely unknown taxonomy keeps the old behavior rather than
 * crashing here.
 */
function remapForeignReason(err: object): void {
  const e = err as { reason?: unknown }
  const reason = e.reason as { _tag?: unknown } | undefined
  if (!reason || typeof reason !== "object" || typeof reason._tag !== "string") return
  const props = reason as unknown as Record<string, unknown>
  const tag = reason._tag
  for (const candidate of TAG_RENAMES[tag] ?? []) {
    const ctor = coreTagCtor(candidate.tag, candidate.patch)
    if (!ctor) continue
    try {
      e.reason = ctor(candidate.patch ? candidate.patch({ ...props, _tag: candidate.tag }) : { ...props, _tag: candidate.tag })
    } catch {
      // shape unexpected for this tag: fall through to the generic fold
    }
    break
  }
  if (e.reason === reason && !coreTagCtor(tag)) {
    const generic = coreGenericReason()
    if (generic) {
      try {
        const base = { ...props, _tag: generic.tag }
        e.reason = generic.ctor(generic.patch ? generic.patch(base) : base)
      } catch {
        // leave the original reason alone
      }
    }
  }
  if (process.env.LLAMA_CLAW_DEBUG)
    debugGuard(`remap ${tag} -> ${String((e.reason as { _tag?: string } | undefined)?._tag)} (ctor=${String((coreTagCtor(tag) ? "known" : "unknown"))})`)
}

/** For tests: reset captured state (and optionally inject a stand-in proto). */
export function __resetCoreProto(proto?: object): void {
  coreProto = proto
  seedAttempted = false
  coreTagCtors.clear()
  genericProbed = false
  coreGeneric = undefined
}

/**
 * Rewrite an error at the boundary: transplant our copy's AIError onto core's
 * prototype, or capture core's prototype from a core-class error passing by.
 * Everything else is returned untouched.
 */
export function guardError(err: unknown): unknown {
  if (!err || typeof err !== "object") return err
  if (ourClass && err instanceof ourClass) {
    if (coreProto) {
      remapForeignReason(err)
      if (Object.getPrototypeOf(err) !== coreProto) Object.setPrototypeOf(err, coreProto)
      debugGuard(`transplanted foreign AIError -> reason._tag=${String((err as { reason?: { _tag?: unknown } }).reason?._tag)}`)
    } else {
      debugGuard(`foreign AIError, no core proto yet (reason._tag=${String((err as { reason?: { _tag?: unknown } }).reason?._tag)})`)
    }
    return err
  }
  if (!coreProto && err instanceof Error && (err as { _tag?: unknown })._tag === "AI.Error")
    coreProto = Object.getPrototypeOf(err)
  return err
}

/** Attach guardError to any Effect returned by a wrapped protocol function. */
export function guardEffect(result: unknown): unknown {
  if (!Effect.isEffect(result)) return result
  return Effect.catch(result as Effect.Effect<unknown, unknown>, (err: unknown) => Effect.fail(guardError(err)))
}

/** Guard every failure of the frames stream core reads post-transport. */
export function guardFrames(execution: unknown): unknown {
  if (!execution || typeof execution !== "object") return execution
  const exec = execution as { frames?: unknown }
  if (typeof exec.frames === "undefined" || !Stream.isStream(exec.frames)) {
    debugGuard("guardFrames: no frames stream to guard")
    return execution
  }
  return {
    ...exec,
    frames: Stream.mapError(exec.frames as Stream.Stream<unknown, unknown>, (err: unknown) => {
      debugGuard(
        `frames failure: _tag=${String((err as { _tag?: unknown })?._tag)} reason=${String((err as { reason?: { _tag?: unknown } }).reason?._tag)} ours=${String(!!ourClass && err instanceof ourClass)}`,
      )
      return guardError(err)
    }),
  }
}

/**
 * One-shot: fire a request at a closed port through the core executor that
 * core handed our transport (`runtime.http`) to capture core's AIError
 * prototype. Fire-and-forget semantics: any failure (including the expected
 * connection-refused, which IS the capture) is swallowed.
 */
function seedCoreProto(runtime: unknown): Effect.Effect<void> {
  if (seedAttempted || coreProto) return Effect.void
  const execute = (runtime as { http?: { execute?: unknown } } | undefined)?.http?.execute
  if (typeof execute !== "function") return Effect.void
  seedAttempted = true
  const seedRequest = HttpClientRequest.post("http://127.0.0.1:1/llama-claw-proto-seed")
  return Effect.succeed(seedRequest).pipe(
    Effect.flatMap((req) => (execute as (req: unknown, next?: unknown) => Effect.Effect<unknown, unknown>)(req, undefined)),
    Effect.mapError(guardError),
    Effect.asVoid,
    Effect.timeout("2 seconds"),
    Effect.ignore,
  )
}

/**
 * Wrap the transport's `execute` (already proxy-branded): seed the prototype
 * capture before the first real request, guard the execute effect itself, and
 * guard the frames stream the execution hands to core.
 */
export function wrapExecute(
  execute: (prepared: unknown, request: unknown, runtime: unknown, options?: unknown) => unknown,
): (prepared: unknown, request: unknown, runtime: unknown, options?: unknown) => unknown {
  return (prepared, request, runtime, options) => {
    debugGuard("transport.execute called")
    return seedCoreProto(runtime).pipe(
      Effect.andThen(execute(prepared, request, runtime, options) as Effect.Effect<unknown, unknown>),
      Effect.tap(() => debugGuard("transport.execute ok")),
      Effect.mapError((err) => {
        debugGuard(`transport.execute failed: ${(err as Error)?.name} ${String((err as { _tag?: unknown })?._tag)} reason=${String((err as { reason?: { _tag?: unknown } }).reason?._tag)}`)
        return guardError(err)
      }),
      Effect.map((exec) => {
        debugGuard("transport.execute frames guarded")
        return guardFrames(exec)
      }),
    )
  }
}
