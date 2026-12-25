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

// A fake core AIError for the 2.6 taxonomy: statics per reason class, each
// rejecting tags it does not know (exactly like core's
// `AIErrorReason.cases[tag].fields` lookup crashing on an unknown tag).
function makeCore26() {
  const known = new Set(["RateLimit", "InvalidRequest", "Authentication", "Provider", "Unsupported", "ContentFilter", "InvalidOutput", "Network", "Timeout"])
  class CoreAIError26 extends Error {
    readonly _tag = "AI.Error"
    reason: unknown
    constructor(props: { reason: unknown }) {
      super((props.reason as { message?: string })?.message)
      this.reason = props.reason
    }
  }
  for (const tag of known) {
    const ctor = class {
      readonly _tag = tag
      readonly message: string
      readonly problem?: string
      constructor(props: { _tag?: string; message?: string; problem?: string }) {
        if (props._tag !== tag) throw new Error(`unknown tag ${String(props._tag)}`)
        // Core's 2.6 Provider catch-all requires `problem` — mirror that so
        // the bridge's field patching is exercised.
        if (tag === "Provider" && props.problem === undefined) throw new Error("missing problem")
        this.message = props.message ?? ""
        this.problem = props.problem
      }
    }
    ;(CoreAIError26 as unknown as Record<string, unknown>)[tag] = ctor
  }
  return CoreAIError26
}

// The old 2.4 taxonomy, for the "core still speaks our tags" case.
function makeCore24() {
  const known = new Set(["ProviderInternal", "UnknownProvider", "Transport", "UnsupportedOperation"])
  class CoreAIError24 extends Error {
    readonly _tag = "AI.Error"
    reason: unknown
    constructor(props: { reason: unknown }) {
      super((props.reason as { message?: string })?.message)
      this.reason = props.reason
    }
  }
  for (const tag of known) {
    const ctor = class {
      readonly _tag = tag
      readonly message: string
      constructor(props: { _tag?: string; message?: string }) {
        if (props._tag !== tag) throw new Error(`unknown tag ${String(props._tag)}`)
        this.message = props.message ?? ""
      }
    }
    ;(CoreAIError24 as unknown as Record<string, unknown>)[tag] = ctor
  }
  return CoreAIError24
}

const foreign = (tag: string, message = "boom") => new OurAIError({ reason: { _tag: tag, message } })

describe("reason tag remapping", () => {
  test("renames 2.4-only tags onto the 2.6 core taxonomy", () => {
    const core26 = makeCore26()
    guardError(new core26({ reason: { _tag: "Provider", message: "seed" } }))

    const renamed = guardError(foreign("UnsupportedOperation")) as OurAIError
    expect(renamed.reason).toMatchObject({ _tag: "Unsupported", message: "boom" })
    const renamed2 = guardError(foreign("ContentPolicy")) as OurAIError
    expect(renamed2.reason).toMatchObject({ _tag: "ContentFilter" })
    const renamed3 = guardError(foreign("InvalidProviderOutput")) as OurAIError
    expect(renamed3.reason).toMatchObject({ _tag: "InvalidOutput" })
  })

  test("renames ProviderInternal (every llama-swap mid-stream error) onto 2.6's Provider", () => {
    const core26 = makeCore26()
    guardError(new core26({ reason: { _tag: "Provider", message: "seed" } }))
    const ours = guardError(foreign("ProviderInternal", "server is shutting down")) as OurAIError
    expect(ours.reason).toMatchObject({ _tag: "Provider", message: "server is shutting down", problem: "internal" })
    expect(ours).toBeInstanceOf(core26)
  })

  test("folds unknown foreign tags into a core generic tag", () => {
    const core26 = makeCore26()
    guardError(new core26({ reason: { _tag: "Provider", message: "seed" } }))
    const folded = guardError(foreign("UnknownProvider")) as OurAIError
    expect((folded.reason as { _tag: string })._tag).toBe("Provider")
    expect(folded.reason).toMatchObject({ message: "boom", problem: "internal" })
    expect(folded).toBeInstanceOf(core26)
  })

  test("rebuilds reasons through validating core classes (2.6.7 real behavior)", () => {
    // Core 2.6.7 reason classes are effect Schema classes that validate at
    // construction: the full foreign reason shape (copy-local `http`/`body`
    // class instances) is rejected, and only a scalar fold constructs. This
    // is the e9b22ab regression: without the scalar retry every llama-swap
    // mid-stream error crashed core with `cases[tag].fields` undefined.
    class CoreValidated extends Error {
      readonly _tag = "AI.Error"
      reason: unknown
      constructor(props: { reason: unknown }) {
        super((props.reason as { message?: string })?.message)
        this.reason = props.reason
      }
    }
    const scalarOnly = class {
      readonly _tag = "Provider"
      readonly message: string
      readonly problem?: string
      constructor(props: Record<string, unknown>) {
        if (props._tag !== "Provider") throw new Error("unknown tag")
        if (props.problem !== "internal" && props.problem !== "overloaded") throw new Error("missing problem")
        for (const v of Object.values(props)) {
          if (v !== null && typeof v !== "string" && typeof v !== "number" && typeof v !== "boolean")
            throw new Error("Schema validation failed")
        }
        this.message = (props.message as string) ?? ""
        this.problem = props.problem as string | undefined
      }
    }
    ;(CoreValidated as unknown as Record<string, unknown>).Provider = scalarOnly
    guardError(new CoreValidated({ reason: { _tag: "Provider", message: "seed", problem: "internal" } }))

    // Foreign reason carries copy-local junk the 2.6 schema rejects, and the
    // real message lives on a prototype GETTER (Schema class) — not an own
    // property — so the scalar fold must pick it up via property access.
    const reason = Object.create({ get message() { return "server is shutting down" } }) as Record<string, unknown>
    reason._tag = "ProviderInternal"
    reason.http = new (class {})()
    reason.body = new (class {})()
    const ours = new OurAIError({ reason })
    const guarded = guardError(ours) as OurAIError
    expect(guarded).toBeInstanceOf(CoreValidated)
    expect(guarded.reason).toMatchObject({ _tag: "Provider", message: "server is shutting down", problem: "internal" })
  })

  test("leaves tags the core still knows untouched (old core, old tag)", () => {
    const core24 = makeCore24()
    guardError(new core24({ reason: { _tag: "ProviderInternal", message: "seed" } }))
    const ours = guardError(foreign("UnsupportedOperation")) as OurAIError
    expect(ours.reason).toMatchObject({ _tag: "UnsupportedOperation" })
    const stillKnown = guardError(foreign("ProviderInternal")) as OurAIError
    expect(stillKnown.reason).toMatchObject({ _tag: "ProviderInternal" })
  })

  test("remapping survives the guardEffect path", async () => {
    const core26 = makeCore26()
    guardError(new core26({ reason: { _tag: "Provider", message: "seed" } }))
    const result = await settle(guardEffect(Effect.fail(foreign("Transport", "socket hung up"))) as Effect.Effect<unknown, unknown>)
    expect(result.failed).toBeInstanceOf(core26)
    expect((result.failed as OurAIError).reason).toMatchObject({ _tag: "Network", message: "socket hung up" })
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
