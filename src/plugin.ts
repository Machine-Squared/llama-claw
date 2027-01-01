/**
 * llama-claw plugin entrypoint: live llama-swap model discovery for OpenCode.
 *
 * Works with the provider config marker: any provider whose `package`
 * contains "llama-claw" (or that is listed in the `servers` option) is treated
 * as a llama-swap server. On each catalog fold the plugin:
 *   1. rewrites the provider package to a loadable language package,
 *   2. upserts every discovered model into the provider's catalog,
 *   3. removes models llama-swap no longer serves.
 * A background poll re-probes /v1/models + /running and calls
 * ctx.provider.reload() when the catalog hash changes.
 */
import { Plugin } from "@opencode/plugin"
import { appendFileSync, mkdirSync } from "node:fs"
import { dirname } from "node:path"
import { authHeaders, firstApiKey, isPlaceholderKey, resolveApiKey } from "./auth.ts"
import { preloadAI } from "./ai-load.ts"
import { catalogHash, mapModels } from "./mapping.ts"
import { fetchModels, fetchRunning, normalizeBaseURL } from "./discover.ts"
import { installReadAudio } from "./read-audio.ts"
import { installRequestProbe } from "./request-probe.ts"
import { installCompactionAligner } from "./compaction-align.ts"
import { installTokenCounter } from "./token-count.ts"
import { DEFAULTS, type MappedModel, type PluginOptions, type ServerOptions } from "./types.ts"

const DEBUG_FILE = process.env.LLAMA_CLAW_DEBUG
if (DEBUG_FILE) {
  try {
    mkdirSync(dirname(DEBUG_FILE), { recursive: true })
  } catch {
    // debug logging must never break startup
  }
}
function debug(...args: unknown[]): void {
  if (!DEBUG_FILE) return
  try {
    appendFileSync(DEBUG_FILE, `${new Date().toISOString()} ${args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")}\n`)
  } catch {}
}

type Editor = Parameters<Parameters<Plugin.Context["provider"]["transform"]>[0]>[0]
type Record_ = ReturnType<Editor["get"]> & object

interface ServerState {
  providerID: string
  baseURL: string
  options: ServerOptions & { languagePackage: string }
  /** resolved llama-swap key: string = Bearer token, false = explicitly keyless, undefined = none configured */
  apiKey?: string | false
  /** the raw configured value (may still be a `{file:...}` token) — written into provider settings so the chat route carries the same key */
  apiKeyRaw?: string | false
  /** last successfully mapped catalog; undefined until first probe succeeds */
  specs?: MappedModel[]
  /** model ids reported ready by the latest successful /running probe */
  ready: Set<string>
  hash?: string
  applied: Set<string>
  probing: boolean
  lastError?: string
  timer?: ReturnType<typeof setInterval>
}

interface Runtime {
  servers: Map<string, ServerState>
  closed: boolean
}

function asRecord(value: unknown): Record<string, unknown> {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {}
}

/** Resolve per-provider options: explicit `servers` entry wins, then record settings. */
function resolveOptions(
  providerID: string,
  record: Record_ | undefined,
  opts: PluginOptions,
): (ServerOptions & { languagePackage: string }) | undefined {
  const languagePackage = opts.languagePackage ?? DEFAULTS.languagePackage
  const explicit = opts.servers?.[providerID]
  const settings = asRecord(record?.provider.settings)
  const settingBase = typeof settings.baseURL === "string" ? settings.baseURL : undefined
  if (explicit) {
    return {
      ...explicit,
      baseURL: normalizeBaseURL(explicit.baseURL),
      languagePackage,
      audioInput: explicit.audioInput ?? defaultMultimodal(languagePackage),
      videoInput: explicit.videoInput ?? false,
      tokenCount: explicit.tokenCount ?? opts.tokenCount,
    }
  }
  const pkg = typeof record?.provider.package === "string" ? record.provider.package : ""
  if (!pkg.includes(opts.matchPackage ?? DEFAULTS.matchPackage)) return undefined
  const baseURL = normalizeBaseURL(settingBase ?? opts.baseURL ?? DEFAULTS.baseURL)
  return {
    baseURL,
    headers: opts.headers,
    languagePackage,
    audioInput: opts.audioInput ?? defaultMultimodal(languagePackage),
    videoInput: opts.videoInput ?? false,
    includeSelectors: opts.includeSelectors,
    defaultContext: opts.defaultContext,
    defaultOutput: opts.defaultOutput,
    tokenCount: opts.tokenCount,
  }
}

/**
 * Audio lowering lives in llama-claw's own language package (`model()` in
 * src/index.ts). When routing through it, audio-capable models may declare
 * audio input; the stock OpenAI-compatible package cannot receive audio, so
 * those routes keep it out of the catalog. Video stays off by default either
 * way (llama.cpp's chat server has no `video_url` support).
 */
function defaultMultimodal(languagePackage: string): boolean {
  return languagePackage === "llama-claw" || languagePackage.includes("llama-claw")
}

/** Resolve and cache the ServerState for an option-declared provider. */
function ensureState(
  providerID: string,
  editor: Editor,
  opts: PluginOptions,
  runtime: Runtime,
): ServerState | undefined {
  const existing = runtime.servers.get(providerID)
  if (existing) return existing
  const record = editor.get(providerID)
  const resolved = resolveOptions(providerID, record, opts)
  if (!resolved) return undefined
  const st: ServerState = {
    providerID,
    baseURL: resolved.baseURL,
    options: resolved,
    ready: new Set(),
    applied: new Set(),
    probing: false,
  }
  refreshApiKey(st, record, opts)
  runtime.servers.set(providerID, st)
  return st
}

/**
 * Re-resolve the llama-swap key for a server. Priority: the provider record's
 * `settings.apiKey` (the value chat requests use — discovery follows the same
 * truth), then the plugin's per-server `apiKey`, then the top-level `apiKey`.
 * Re-run on every fold so a config edit to the key takes effect without a
 * process restart. Values pass through `resolveApiKey` (`{file:...}` files are
 * read here for discovery; the provider settings keep the raw token).
 */
function refreshApiKey(st: ServerState, record: ReturnType<Editor["get"]> | undefined, opts: PluginOptions): void {
  const settings = asRecord(record?.provider.settings)
  const serverOpt = opts.servers?.[st.providerID]?.apiKey
  const topOpt = opts.apiKey
  st.apiKey = firstApiKey(
    resolveApiKey(settings.apiKey),
    resolveApiKey(serverOpt),
    resolveApiKey(topOpt),
  )
  st.apiKeyRaw = serverOpt !== undefined ? serverOpt : topOpt
}

/**
 * Rewrite a provider record to route through llama-claw's language package.
 * NOTE: this only holds while the config's provider entry does NOT declare
 * `package` itself — the core ConfigProviderPlugin transform runs after all
 * external plugin transforms and re-applies `provider.package = item.package`
 * on every fold (packages/core/src/config/plugin/provider.ts, overlayProvider).
 * So the real npm name (or a file:// entry) must live in the config whenever
 * the provider is config-declared; the rewrite here covers records the plugin
 * creates itself and marker leftovers config does not pin.
 * When the plugin knows a configured key but the record's settings carry none
 * (plugin-declared servers often have no settings yet, or a placeholder a
 * printed key left behind), the raw token — possibly still a `{file:...}`
 * indirection, which src/index.ts resolves at request time — is written into
 * settings so chat requests carry the same Bearer token discovery uses.
 * Never a resolved secret: the file is read per request, not stored in state.
 */
// oxlint-disable-next-line typescript-eslint/no-explicit-any
function rewriteConnection(p: { package: string; settings?: Record<string, any> }, st: ServerState): void {
  p.package = st.options.languagePackage
  const settings: Record<string, unknown> = { ...(p.settings ?? {}) }
  const hasKey = typeof settings.apiKey === "string" && !isPlaceholderKey(settings.apiKey)
  if (!hasKey && typeof st.apiKeyRaw === "string" && !isPlaceholderKey(st.apiKeyRaw)) {
    settings.apiKey = st.apiKeyRaw
  }
  settings.baseURL = st.baseURL
  p.settings = settings
}

/** The transform body, factored out so setup can wrap it in try/catch. */
function transformInto(
  editor: Editor,
  opts: PluginOptions,
  runtime: Runtime,
  ctx: Plugin.Context,
  refreshMs: number,
): void {
  debug("transform", editor.list().map((r) => `${r.provider.id}:${r.provider.package}`).length, "providers")
  // Own every server from plugin options, whether or not a record exists
  // yet: editor.update creates the record (like the internal ollama/vllm
  // plugins do), so we never depend on config-overlay visibility.
  for (const providerID of Object.keys(opts.servers ?? {})) {
    const st = ensureState(providerID, editor, opts, runtime)
    if (!st) continue
    // Settings (incl. apiKey) can change between folds; keep discovery in sync.
    refreshApiKey(st, editor.get(providerID), opts)
    editor.update(providerID, (p) => {
      p.name = p.name == null || p.name === providerID ? st.options.displayName ?? p.name ?? providerID : p.name
      p.activation = "enabled"
      rewriteConnection(p, st)
    })
    debug("transform: own", providerID, "specs=", st.specs?.length ?? "none")
    applyToCatalog(editor, st)
    startProbe(ctx, st, runtime, refreshMs)
  }
  // Opportunistic: any provider record visible in the fold whose package
  // carries the marker (e.g. a leftover config entry) is also adopted.
  for (const rec of editor.list()) {
    const providerID = rec.provider.id
    if (runtime.servers.has(providerID)) {
      const st = runtime.servers.get(providerID)!
      applyToCatalog(editor, st)
      continue
    }
    const resolved = resolveOptions(providerID, rec, opts)
    debug("check", providerID, "match=" + (resolved !== undefined), "pkg=" + rec.provider.package)
    if (!resolved) continue
    const st: ServerState = {
      providerID,
      baseURL: resolved.baseURL,
      options: resolved,
      ready: new Set(),
      applied: new Set(),
      probing: false,
    }
    refreshApiKey(st, rec, opts)
    runtime.servers.set(providerID, st)
    editor.update(providerID, (p) => {
      rewriteConnection(p, st)
    })
    applyToCatalog(editor, st)
    startProbe(ctx, st, runtime, refreshMs)
  }
}


function applyToCatalog(editor: Editor, st: ServerState): void {
  const existing = editor.get(st.providerID)?.models
  // First fold for this provider: rewrite the marker package to a real one.
  if (existing && editor.get(st.providerID)?.provider.package.includes("llama-claw")) {
    editor.update(st.providerID, (p) => {
      rewriteConnection(p, st)
    })
  }
  if (!st.specs) return
  const next = new Set<string>()
  for (const m of st.specs) {
    next.add(m.id)
    editor.models.update(st.providerID, m.id, (model) => {
      const userNamed = existing !== undefined && model.name !== undefined && model.name !== model.id
      const userDisabled = existing !== undefined && existing.get(m.id)?.enabled === false
      // Route this catalog model through our language package. The provider
      // record's package is NOT enough: the core config-plugin transform runs
      // after external transforms and re-applies the config's `package` on
      // every read (ConfigProviderPlugin.overlayProvider), clobbering our
      // rewrite. A model-level package wins the merge (`model.package ??
      // provider.package`) and the config overlay only clears it for models
      // the user configured explicitly — never for models we discover here.
      model.package = st.options.languagePackage
      model.name = userNamed ? model.name : m.spec.name
      model.capabilities.tools = m.spec.capabilities.tools
      model.capabilities.input = m.spec.capabilities.input
      model.capabilities.output = m.spec.capabilities.output
      model.limit.context = m.spec.limit.context
      model.limit.output = m.spec.limit.output
      if (m.spec.limit.input !== undefined) model.limit.input = m.spec.limit.input
      else delete model.limit.input
      model.compatibility = { ...(model.compatibility ?? {}), ...m.spec.compatibility }
      model.cost = []
      model.status = m.spec.status ?? "active"
      model.enabled = userDisabled ? false : m.spec.enabled
      // Effort ladder + request defaults from extraModels: the spec owns these
      // wholesale (config-level model options layer on top at request time).
      // `variants` is a REQUIRED Model.Info field — never delete it, only empty it.
      model.variants = (m.spec.variants ?? []) as typeof model.variants
      if (m.spec.settings !== undefined) model.settings = m.spec.settings as typeof model.settings
      else Reflect.deleteProperty(model, "settings")
      if (m.spec.body !== undefined) model.body = m.spec.body as typeof model.body
      else Reflect.deleteProperty(model, "body")
    })
  }
  for (const id of st.applied) {
    if (!next.has(id)) editor.models.remove(st.providerID, id)
  }
  st.applied = next
}

function startProbe(ctx: Plugin.Context, st: ServerState, runtime: Runtime, refreshMs: number): void {
  if (st.timer) return
  const probe = async () => {
    if (runtime.closed || st.probing) return
    st.probing = true
    try {
      const headers = authHeaders(st.apiKey, st.options.headers)
      const [models, running] = await Promise.all([
        fetchModels(st.baseURL, headers),
        fetchRunning(st.baseURL, headers),
      ])
      const specs = mapModels(models, running, st.options)
      st.ready = new Set(running.filter((r) => r.state === "ready").map((r) => r.model ?? ""))
      const hash = catalogHash(specs)
      debug("probe ok", st.providerID, `${specs.length} models`, `hash=${hash}`)
      if (hash !== st.hash) {
        st.hash = hash
        st.specs = specs
        if (st.lastError) console.log(`llama-claw: ${st.providerID} recovered after "${st.lastError}"`)
        st.lastError = undefined
        await ctx.provider.reload()
      }
    } catch (error) {
      st.ready = new Set()
      let message = error instanceof Error ? error.message : String(error)
      if (message.includes("401") && st.apiKey === undefined) {
        message += " — server requires auth; set apiKey (plugin option, servers.<id>.apiKey, or provider settings.apiKey; {file:/abs/path} supported)"
      }
      if (message !== st.lastError) {
        console.error(`llama-claw: probe failed for ${st.providerID} (${st.baseURL}): ${message}`)
        st.lastError = message
      }
      // Keep serving the last good catalog. With no catalog yet, an
      // authoritative extraModels list still builds one — the deploy must
      // survive llama-swap being down at OpenCode startup.
      if (!st.specs && (st.options.extraModels?.length ?? 0) > 0) {
        st.specs = mapModels([], [], st.options)
        st.hash = catalogHash(st.specs)
        await ctx.provider.reload()
      }
    } finally {
      st.probing = false
    }
  }
  st.timer = setInterval(probe, refreshMs)
  void probe()
}

export default Plugin.define({
  id: "llama-claw",
  setup(ctx) {
    // Warm the @opencode/ai provider module so core's synchronous `model()`
    // call has it ready (see src/ai-load.ts).
    preloadAI()
    const opts = (ctx.options ?? {}) as unknown as PluginOptions
    debug("setup", { options: opts })
    const runtime: Runtime = { servers: new Map(), closed: false }
    const refreshMs = opts.refreshMs ?? DEFAULTS.refreshMs

    ctx.provider.transform((editor) => {
      try {
        transformInto(editor, opts, runtime, ctx, refreshMs)
      } catch (e) {
        debug("transform ERROR", (e as Error)?.stack ?? String(e))
      }
    })

    // Read-tool audio interception: `read` on a video/exotic-audio file is
    // transparently re-targeted to a transcoded WAV so core attaches it as
    // native audio for audio-capable models (see src/read-audio.ts).
    try {
      installReadAudio(ctx.tool as unknown as Parameters<typeof installReadAudio>[0], {
        enabled: opts.readAudio,
        ffmpeg: opts.ffmpeg,
        scratchDir: opts.audioScratchDir,
      })
    } catch (e) {
      debug("read-audio install failed", (e as Error)?.stack ?? String(e))
    }

    // Compaction cache-break probe: digest every chat request + every
    // compaction/context draft into the LLAMA_CLAW_DEBUG log (see
    // src/request-probe.ts). Zero cost unless LLAMA_CLAW_DEBUG is set.
    try {
      installRequestProbe(ctx.session as unknown as Parameters<typeof installRequestProbe>[0], debug)
    } catch (e) {
      debug("request-probe install failed", (e as Error)?.stack ?? String(e))
    }

    // Compaction prefix aligner: rewrite the outgoing summary request's
    // tools + system region back to the last primary request's, undoing
    // per-hook plugin drift (plannotator's tool, the memory plugin's system
    // block) so the provider's prompt cache survives compaction (see
    // src/compaction-align.ts). On unless LLAMA_CLAW_ALIGN_COMPACTION=0.
    try {
      installCompactionAligner(ctx.session as unknown as Parameters<typeof installCompactionAligner>[0], debug)
    } catch (e) {
      debug("compaction-align install failed", (e as Error)?.stack ?? String(e))
    }

    // Optional exact prompt counts. The resolver only exposes models whose
    // latest /running probe said ready; unsupported endpoints are cached.
    try {
      installTokenCounter(
        ctx.session as unknown as Parameters<typeof installTokenCounter>[0],
        (providerID, modelID) => {
          const st = runtime.servers.get(providerID)
          if (!st || st.options.tokenCount !== true) return undefined
          const spec = st.specs?.find((m) => m.id === modelID)
          if (!spec) return undefined
          const ready = st.ready.has(modelID) || (spec.selector?.targets.some((id) => st.ready.has(id)) ?? false)
          return {
            baseURL: st.baseURL,
            headers: authHeaders(st.apiKey, st.options.headers),
            limit: spec.spec.limit,
            ready,
          }
        },
        debug,
      )
    } catch (e) {
      debug("token-count install failed", (e as Error)?.stack ?? String(e))
    }

    // Re-fold (and re-probe on settings change) when config is edited elsewhere.
    void (async () => {
      for await (const event of ctx.event.subscribe({ types: ["config.updated"] })) {
        debug("event", event.type)
        if (runtime.closed) break
        await ctx.provider.reload()
      }
    })().catch((error) => console.error("llama-claw: event loop stopped:", error))

    return () => {
      runtime.closed = true
      for (const st of runtime.servers.values()) {
        if (st.timer) clearInterval(st.timer)
      }
      runtime.servers.clear()
    }
  },
})
