/**
 * llama-claw: OpenCode provider + discovery plugin for llama-swap.
 *
 * Plugin usage (opencode.json "plugins" array):
 *   { "package": "@machine-squared/llama-claw", "options": { … } }
 *
 * Provider entry (opencode.json "providers"):
 *   "llama-swap": {
 *     "package": "@machine-squared/llama-claw",
 *     "settings": { "baseURL": "http://127.0.0.1:9930/v1", "apiKey": "{file:/run/secrets/llama-swap-key}" }
 *   }
 *
 * llama-swap `apiKeys` auth: the key (literal or `{file:...}`) is sent as
 * `Authorization: Bearer <key>` on discovery AND chat requests.
 *
 * One module, two roles:
 * - default export: the discovery plugin (catalog injection + polling).
 * - `model(modelID, settings)`: the language-package entrypoint core calls to
 *   route requests (core/src/provider.ts importPackage contract).
 *
 * IMPORTANT: this entry must never import "@opencode/ai" at module scope — the
 * plugin loader and the provider loader both land here, and a hard static
 * import would break plugin loading when the module cannot be resolved. The
 * provider module is preloaded during plugin setup (src/ai-load.ts) and cached;
 * `model()` reads the cache.
 */
export { default } from "./plugin.ts"

import { appendFileSync } from "node:fs"
import { resolveApiKey } from "./auth.ts"
import { aiErrorClass, audioInstaller, stockLoadError, stockModel } from "./ai-load.ts"
import { guardEffect, guardError, setOurAIError, wrapExecute } from "./error-bridge.ts"
import { installMediaLowering } from "./media.ts"

// ---------------------------------------------------------------------------
// Cross-copy API bridge
// ---------------------------------------------------------------------------
//
// OpenCode's server binary bundles its own copy of @opencode/ai; this package
// carries its own (verified necessary — bare "@opencode/ai" specifiers do NOT
// resolve to the binary's embedded module graph). Both copies brand API
// records with a module-private Symbol("opencode.ai.api"); each copy's
// `internal()` only unwraps views branded by *its own* symbol.
//
// The handshake that makes a model from our copy routable by core's:
//
// 1. `model()` hands core the raw RECORD (not our copy's view): core's
//    `internal()` accepts any object with a `protocol` field, so the record
//    passes the "not built by Api.http" check.
// 2. core's `LanguageModel.make/update` then wraps that record in core's own
//    view — every object core passes onward (`request.model.api`) is a
//    core-branded view that our copy cannot unwrap.
// 3. So we wrap every function on the record's protocol: at each entry point
//    we scan the arguments for API views (objects carrying a foreign brand
//    symbol), and attach OUR copy's brand symbol pointing at the record behind
//    it. From then on our copy's `internal()` unwraps core's views exactly
//    like its own.
//
// The brand symbol name is the one stable string both copies share; view
// construction is `with`-stable because `with()` spread-copies fields, and
// views are plain extensible objects. This is the whole bridge: no vendored
// protocol code, no core patches, version-tolerant to reshuffles inside
// @opencode/ai as long as that contract holds.
const API_BRAND = "Symbol(opencode.ai.api)"

function brandSymbol(api: object): symbol | undefined {
  return Object.getOwnPropertySymbols(api).find((s) => String(s) === API_BRAND)
}

// oxlint-disable-next-line typescript-eslint/no-explicit-any
type Rec = Record<string, any> & Record<symbol, any>

function debugLog(line: string) {
  const file = process.env.LLAMA_CLAW_DEBUG
  if (!file) return
  try {
    appendFileSync(file, `${new Date().toISOString()} ${line}\n`)
  } catch {
    // debug logging must never break request routing
  }
}

/**
 * Attach our copy's brand to `api` if it is a foreign (core) view over a
 * record. Returns nothing; mutates the view (views are plain objects).
 */
function rebrandApi(api: unknown, ourSymbol: symbol): void {
  if (!api || typeof api !== "object") return
  const syms = Object.getOwnPropertySymbols(api)
  if (syms.includes(ourSymbol)) return
  const foreign = syms.find((s) => String(s) === API_BRAND && s !== ourSymbol)
  if (!foreign) return
  const record = (api as Rec)[foreign]
  if (record && typeof record === "object" && "protocol" in record) {
    // Core's view wrapping one of OUR records: teach our copy to unwrap it.
    ;(api as Rec)[ourSymbol] = record
  }
}

/** Brand the API carried by a protocol-method argument (`request.model.api` etc). */
function rebrandArgs(args: unknown[], ourSymbol: symbol): void {
  for (const arg of args) {
    if (!arg || typeof arg !== "object") continue
    rebrandApi((arg as Rec).model?.api, ourSymbol)
    rebrandApi((arg as Rec).api, ourSymbol)
    rebrandApi(arg, ourSymbol)
  }
}

/**
 * Wrap every function on `value` (recursively, in place) so each call
 * rebrands foreign views first. In-place mutation + Proxy wrappers keep
 * prototypes, getters, symbols and function properties (schema `.ast`,
 * Effect.fn extras) intact — replacing objects with plain copies breaks the
 * stream decode pipeline.
 */
// oxlint-disable-next-line typescript-eslint/no-explicit-any
function wrapDeep(value: any, ourSymbol: symbol, seen = new WeakSet<object>(), depth = 0): void {
  if (!value || typeof value !== "object" || seen.has(value) || depth > 4) return
  seen.add(value)
  const keys: (string | symbol)[] = [...Object.getOwnPropertyNames(value), ...Object.getOwnPropertySymbols(value)]
  for (const key of keys) {
    let current: unknown
    try {
      current = value[key]
    } catch {
      continue // accessor that throws on read: leave alone
    }
    if (typeof current === "function") {
      const existing = current as unknown as Rec
      if (existing.__llamaClawWrapped) continue
      type Fn = (...args: unknown[]) => unknown
      const handler: ProxyHandler<Fn> = {
        apply(target, thisArg, args) {
          rebrandArgs(args, ourSymbol)
          try {
            return guardEffect(Reflect.apply(target, thisArg, args))
          } catch (e) {
            // Surface which protocol entry point threw what — core's error
            // surface flattens it to "Schema validation failed" otherwise.
            debugLog(
              `protocol throw${(e as Error)?.stack ? ":\n" + (e as Error).stack : ": " + String(e)}`.slice(0, 4000),
            )
            throw e
          }
        },
      }
      const wrapper: Fn = new Proxy(current as Fn, handler)
      ;(wrapper as unknown as Rec).__llamaClawWrapped = true
      try {
        value[key] = wrapper
      } catch {
        // read-only property: skip
      }
    } else if (current && typeof current === "object") {
      wrapDeep(current, ourSymbol, seen, depth + 1)
    }
  }
}

/**
 * Shim `nativeKeys` onto a protocol built by our pinned @opencode/ai copy.
 *
 * OpenCode >= 2.6 core drives requests with its OWN @opencode/ai copy, whose
 * `Protocol.withNative` (route/client.ts -> route/protocol.ts) reads
 * `protocol.nativeKeys.includes(key)` unguarded, and `Protocol.extend` spreads
 * `[...inner.nativeKeys]`. Our 2.4.6-built protocols have no such field, so
 * core crashes on the first request that carries any `native` options — which
 * is every request once a model has config settings or effort variants:
 * "undefined is not an object (evaluating 'e.nativeKeys.includes')".
 *
 * An empty list means "this API types no native keys", so core merges every
 * native key onto the body as-written — exactly how 2.5.x passed options to a
 * foreign protocol, and what our 2.4.6 `body.from` already expects.
 *
 * Mutates in place; idempotent. The api view spread-copies the record's fields,
 * so shimming the view shims the same protocol object core later reads.
 */
function shimNativeKeys(api: unknown): void {
  const proto = (api as Rec | null | undefined)?.protocol
  if (proto && typeof proto === "object" && (proto as Rec).nativeKeys === undefined) {
    (proto as Rec).nativeKeys = []
  }
}

/**
 * Bridge the record's protocol (and everything hanging off it) so every entry
 * point rebrands core-built views before our copy's code touches them.
 * Idempotent per record; mutates in place.
 */
function bridgeRecord(record: Rec, ourSymbol: symbol): void {
  if (record.__llamaClawBridged) return
  const inner = record.protocol
  shimNativeKeys(record)
  if (inner && typeof inner === "object") wrapDeep(inner, ourSymbol)
  const transport = record.transport
  if (transport && typeof transport === "object") {
    wrapDeep(transport, ourSymbol)
    // Cross-copy error bridging: seed the core-AIError prototype capture via
    // the core runtime executor, guard the execute effect, and guard the
    // frames stream core reads after the transport (src/error-bridge.ts).
    if (typeof transport.execute === "function")
      transport.execute = wrapExecute(transport.execute as (p: unknown, r: unknown, rt: unknown, o?: unknown) => unknown)
  }
  record.__llamaClawBridged = true
}

/**
 * Normalize the `apiKey` in settings handed to the stock OpenAI-compatible
 * factory:
 *  - `"{file:/abs/path}"` (OpenCode resolves config text at load, but provider
 *    records built without that pass can still carry the token) → file content,
 *  - a real key → moved into a plain `authorization: Bearer <key>` request
 *    header and `apiKey` set to `false`,
 *  - placeholder junk a printed key leaves (`"."`, `"<redacted>"`) → `false`,
 *    so stock auth sends no credential instead of OpenCode's own guard
 *    rejecting the placeholder ("Failed to resolve auth config: ...").
 *
 * Why the header dance: OpenCode's core carries its OWN copy of @opencode/ai
 * and drives requests with it (route/client.ts `resolve(api.auth, ...)`). The
 * `Secret` class our stock build puts on the auth source is a different class
 * in that other copy, so core's `keyed()` guard (`key instanceof Secret`)
 * rejects it with the printed-placeholder error before any I/O — any Secret
 * crossing the copy boundary is dead on arrival. `settings.apiKey = false`
 * makes the auth source pure data (`none`), and `http.headers` is plain
 * strings the executor sends verbatim — the only shape that survives copies.
 *
 * Non-string truthy values (Effect `Config`/`Redacted` credentials) pass
 * through untouched — our copy's keySource unwraps those itself.
 */
// oxlint-disable-next-line typescript-eslint/no-explicit-any
function sanitizeSettings(settings: any): any {
  if (!settings || typeof settings !== "object") return settings
  const value = settings.apiKey
  // Unconfigured: llama-swap is unauthenticated unless it says otherwise, and
  // stock auth would otherwise demand a credential ("Missing auth credential:
  // apiKey") because openai-compatible declares a key auth with no env vars.
  if (value === undefined) return { ...settings, apiKey: false }
  if (typeof value !== "string" && value !== false) return settings
  const key = resolveApiKey(value)
  if (key === false || key === undefined) return { ...settings, apiKey: false }
  const headers = { ...(settings.headers ?? {}), authorization: `Bearer ${key}` }
  return { ...settings, apiKey: false, headers }
}

/**
 * Cross-copy model construction: build with our copy's stock OpenAI-compatible
 * provider, then hand core the bridged record instead of our view.
 */
// oxlint-disable-next-line typescript-eslint/no-explicit-any
function buildRoute(modelID: string, settings: any): unknown {
  settings = sanitizeSettings(settings)
  const stock = stockModel()
  if (!stock) {
    const why = stockLoadError()
      ? `failed to load: ${(stockLoadError() as Error).message}`
      : "not preloaded (llama-claw plugin did not run setup?)"
    throw new Error(`llama-claw: @opencode/ai provider module ${why}`)
  }
  // error-bridge needs to recognize OUR copy's AIError to transplant it onto
  // core's prototype (src/error-bridge.ts); the class arrives with the preload.
  setOurAIError(aiErrorClass())
  const built = stock(modelID, settings) as Rec
  shimNativeKeys(built.api)
  const ourSymbol = brandSymbol(built.api as object)
  if (process.env.LLAMA_CLAW_DEBUG) {
    try {
      const keys = Object.keys(settings ?? {}).map(
        (k) => `${k}=${typeof (settings as Rec)[k] === "string" ? JSON.stringify((settings as Rec)[k]).slice(0, 60) : typeof (settings as Rec)[k]}`,
      )
      debugLog(`model(${modelID}) settings{${keys.join(", ")}}`)
    } catch {}
  }
  const record = ourSymbol ? (built.api as Rec)[ourSymbol] : undefined
  if (!ourSymbol || !record || typeof record !== "object" || !("protocol" in record)) {
    // Unexpected @opencode/ai internals — fall back to raw-record pass-through.
    debugLog(`bridge: no brand on ${modelID}, raw passthrough`)
    return built
  }
  bridgeRecord(record, ourSymbol)
  // Audio + video media parts survive core's modality gate only when the API
  // is named "interactions" (core/src/session/model-request.ts AUDIO_VIDEO_APIS).
  // Our body.from wrapper turns surviving audio into OpenAI `input_audio`
  // items that llama.cpp's server accepts.
  const apiName = settings?.llamaClawApiName
  if (apiName === undefined || apiName === true) record.name = "interactions"
  else if (typeof apiName === "string" && apiName !== "") record.name = apiName
  const install = audioInstaller()
  if (install && settings?.llamaClawAudio !== false) {
    try {
      install(record)
    } catch (e) {
      debugLog(`audio: install failed for ${modelID}: ${(e as Error).message}`)
    }
  }
  // Run after audio splicing: this normalizes the final OpenAI body, including
  // audio parts inserted by the audio wrapper above.
  try {
    installMediaLowering(record)
  } catch (e) {
    debugLog(`media: install failed for ${modelID}: ${(e as Error).message}`)
  }
  debugLog(`bridge: ${modelID} bridged (api=${record.name}, audio=${record.protocol?.body?.__llamaClawAudio === true}, media=${record.protocol?.body?.__llamaClawMedia === true})`)
  return { ...built, api: record }
}

/**
 * Language-package entrypoint: core calls `model(modelID, settings)` to build
 * the request route (core/src/provider.ts importPackage contract, invoked
 * synchronously — hence the preload cache in src/ai-load.ts).
 *
 * P1 replaces the stock OpenAI-compatible route with the llama-claw one
 * (audio-aware lowering, llama-swap defaults) — same signature, config never
 * changes.
 */
// oxlint-disable-next-line typescript-eslint/no-explicit-any
export function model(modelID: string, settings: any): unknown {
  const t0 = Date.now()
  const result = buildRoute(modelID, settings)
  debugLog(`model(${modelID}) route built in ${Date.now() - t0}ms`)
  return result
}
