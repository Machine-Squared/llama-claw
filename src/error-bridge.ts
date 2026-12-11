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
 *    and friends then read `reason` structurally — the reason classes carry
 *    the same stable `_tag` strings ("ProviderInternal", ...) across both
 *    copies, so classification and user-facing messages survive intact.
 *
 * Without a captured prototype the guard is a no-op — worst case behaves like
 * before (masked generic error), never worse.
 */

import { Effect, Stream } from "effect"
import { HttpClientRequest } from "effect/http"

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type AnyErr = new (...args: any[]) => Error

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

/** For tests: reset captured state (and optionally inject a stand-in proto). */
export function __resetCoreProto(proto?: object): void {
  coreProto = proto
  seedAttempted = false
}

/**
 * Rewrite an error at the boundary: transplant our copy's AIError onto core's
 * prototype, or capture core's prototype from a core-class error passing by.
 * Everything else is returned untouched.
 */
export function guardError(err: unknown): unknown {
  if (!err || typeof err !== "object") return err
  if (ourClass && err instanceof ourClass) {
    if (coreProto && Object.getPrototypeOf(err) !== coreProto) Object.setPrototypeOf(err, coreProto)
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
  if (typeof exec.frames === "undefined" || !Stream.isStream(exec.frames)) return execution
  return { ...exec, frames: Stream.mapError(exec.frames as Stream.Stream<unknown, unknown>, guardError) }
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
  return (prepared, request, runtime, options) =>
    seedCoreProto(runtime).pipe(
      Effect.andThen(execute(prepared, request, runtime, options) as Effect.Effect<unknown, unknown>),
      Effect.mapError(guardError),
      Effect.map(guardFrames),
    )
}
