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
import { appendFileSync } from "node:fs"
import { preloadAI } from "./ai-load.ts"
import { catalogHash, mapModels } from "./mapping.ts"
import { fetchModels, fetchRunning, normalizeBaseURL } from "./discover.ts"
import { DEFAULTS, type MappedModel, type PluginOptions, type ServerOptions } from "./types.ts"

const DEBUG_FILE = process.env.LLAMA_CLAW_DEBUG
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
  /** last successfully mapped catalog; undefined until first probe succeeds */
  specs?: MappedModel[]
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
  const resolved = resolveOptions(providerID, editor.get(providerID), opts)
  if (!resolved) return undefined
  const st: ServerState = {
    providerID,
    baseURL: resolved.baseURL,
    options: resolved,
    applied: new Set(),
    probing: false,
  }
  runtime.servers.set(providerID, st)
  return st
}

/**
 * Rewrite a provider record to route through llama-claw's language package.
 * NOTE: never write `apiKey` here — provider settings live in core state and
 * its snapshot schema rejects non-string apiKey values (breaks /api/model).
 * Placeholder keys are sanitized at request time instead (see src/index.ts).
 */
// oxlint-disable-next-line typescript-eslint/no-explicit-any
function rewriteConnection(p: { package: string; settings?: Record<string, any> }, st: ServerState): void {
  p.package = st.options.languagePackage
  p.settings = { ...(p.settings ?? {}), baseURL: st.baseURL }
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
      applied: new Set(),
      probing: false,
    }
    runtime.servers.set(providerID, st)
    editor.update(providerID, (p) => {
      p.package = resolved.languagePackage
      p.settings = { ...(p.settings ?? {}), baseURL: resolved.baseURL }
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
      const [models, running] = await Promise.all([
        fetchModels(st.baseURL, st.options.headers),
        fetchRunning(st.baseURL, st.options.headers),
      ])
      const specs = mapModels(models, running, st.options)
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
      const message = error instanceof Error ? error.message : String(error)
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
