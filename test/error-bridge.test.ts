import { describe, expect, test, beforeEach } from "bun:test"
import { Effect } from "effect"
import { Stream } from "effect"
import { __resetCoreProto, guardEffect, guardError, guardFrames, setOurAIError, wrapExecute } from "../src/error-bridge.ts"

// Stand-ins for the two copies. The "core" class plays the role of the
// binary's bundled AIError: what matters is only (a) its prototype, which is
// what core's `instanceof AIError` checks walk, and (b) `_tag === "AI.Error"`,
// which is how the bridge recognizes a core-class error to capture it from.
class CoreAIError extends Error {
  readonly _tag = "AI.Error"
  reason: unknown
  constructor(props: { reason: unknown }) {
    super((props.reason as { message?: string })?.message)
    this.reason = props.reason
  }
}

class OurAIError extends Error {
  readonly _tag = "AI.Error"
  reason: unknown
  constructor(props: { reason: unknown }) {
    super((props.reason as { message?: string })?.message)
    this.reason = props.reason
  }
}

const ourFailure = () => new OurAIError({ reason: { _tag: "ProviderInternal", message: "server is shutting down" } })

// setOurAIError is process-global (never unset in production either).
setOurAIError(OurAIError)

beforeEach(() => {
  __resetCoreProto()
})

/** Run an effect capturing its typed failure value (effect v4 Exit shape). */
async function settle(effect: Effect.Effect<unknown, unknown>): Promise<{ failed?: unknown; ok?: unknown }> {
  return Effect.runPromise(
    Effect.match(effect, {
      onFailure: (e) => ({ failed: e as unknown }),
      onSuccess: (v) => ({ ok: v }),
    }) as Effect.Effect<{ failed?: unknown; ok?: unknown }>,
  )
}

describe("guardError", () => {
  test("captures the core prototype from a core-class error", () => {
    const core = new CoreAIError({ reason: { message: "boom" } })
    expect(guardError(core)).toBe(core)
    // A subsequent foreign-core error must not overwrite the capture.
    const other = new CoreAIError({ reason: { message: "other" } })
    guardError(other)
    const ours = ourFailure()
    expect(guardError(ours)).toBe(ours)
    expect(Object.getPrototypeOf(ours)).toBe(CoreAIError.prototype)
    expect(ours).toBeInstanceOf(CoreAIError)
  })

  test("is inert without a core prototype (never worse than before)", () => {
    const ours = ourFailure()
    expect(guardError(ours)).toBe(ours)
    expect(Object.getPrototypeOf(ours)).toBe(OurAIError.prototype)
  })

  test("leaves unrelated errors alone", () => {
    const plain = new Error("plain")
    expect(guardError(plain)).toBe(plain)
    expect(guardError("string")).toBe("string")
    expect(guardError(null)).toBe(null)
  })
})

describe("guardEffect", () => {
  test("transplants our AIError failures once the core prototype is known", async () => {
    guardError(new CoreAIError({ reason: { message: "seed" } }))
    const result = await settle(guardEffect(Effect.fail(ourFailure())) as Effect.Effect<unknown, unknown>)
    expect(result.failed).toBeInstanceOf(CoreAIError)
    expect((result.failed as OurAIError).reason).toMatchObject({ message: "server is shutting down" })
  })

  test("passes typed failures through untouched when nothing is captured", async () => {
    const err = ourFailure()
    const result = await settle(guardEffect(Effect.fail(err)) as Effect.Effect<unknown, unknown>)
    expect(result.failed).toBe(err)
    expect(result.failed).not.toBeInstanceOf(CoreAIError)
  })

  test("passes through non-effect values", () => {
    expect(guardEffect(42)).toBe(42)
    expect(guardEffect({ not: "an effect" })).toMatchObject({ not: "an effect" })
  })
})

describe("guardFrames", () => {
  test("guards the frames stream", async () => {
    guardError(new CoreAIError({ reason: { message: "seed" } }))
    const execution = guardFrames({ frames: Stream.fail(ourFailure()), http: { status: 200 } }) as {
      frames: Stream.Stream<unknown, unknown>
      http: { status: number }
    }
    expect(execution.http.status).toBe(200)
    const result = await settle(Stream.runCount(execution.frames) as Effect.Effect<unknown, unknown>)
    expect(result.failed).toBeInstanceOf(CoreAIError)
  })

  test("tolerates executions without frames", () => {
    const exec = { noFrames: true }
    expect(guardFrames(exec)).toBe(exec)
  })
})

describe("wrapExecute", () => {
  test("seeds the capture through the core runtime executor, then guards", async () => {
    // The fake core executor fails connection-refused-style with a core-class
    // error — exactly what the seed relies on.
    const runtime = {
      http: {
        execute: () => Effect.fail(new CoreAIError({ reason: { _tag: "Transport", message: "ECONNREFUSED" } })),
      },
    }
    const rawExecute = () => Effect.fail(ourFailure())
    const wrapped = wrapExecute(rawExecute)
    const result = await settle(wrapped({}, {}, runtime) as Effect.Effect<unknown, unknown>)
    // Both the seed capture and the step-level transplant worked.
    expect(result.failed).toBeInstanceOf(CoreAIError)
    expect((result.failed as OurAIError).reason).toMatchObject({ message: "server is shutting down" })
  })

  test("succeeds and wraps frames when execute succeeds", async () => {
    guardError(new CoreAIError({ reason: { message: "seed" } }))
    const runtime = { http: { execute: () => Effect.void } }
    const wrapped = wrapExecute(() => Effect.succeed({ frames: Stream.fail(ourFailure()) }))
    const result = await settle(wrapped({}, {}, runtime) as Effect.Effect<unknown, unknown>)
    expect(result.ok).toBeDefined()
    const streamResult = await settle(
      Stream.runCount((result.ok as { frames: Stream.Stream<unknown, unknown> }).frames) as Effect.Effect<unknown, unknown>,
    )
    expect(streamResult.failed).toBeInstanceOf(CoreAIError)
  })

  test("is inert when no runtime executor is present", async () => {
    const wrapped = wrapExecute(() => Effect.fail(ourFailure()))
    const result = await settle(wrapped({}, {}, undefined) as Effect.Effect<unknown, unknown>)
    expect((result.failed as Error).constructor).toBe(OurAIError)
  })
})
