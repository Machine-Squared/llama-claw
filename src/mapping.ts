/**
 * Pure mapping: llama-swap /v1/models entries -> OpenCode Model.Info specs.
 * No I/O, no OpenCode imports — unit-testable against recorded fixtures.
 */
import type { LlamaSwapModel, LlamaSwapReasoning, LlamaSwapRunning, MappedModel, ModelSpec, ServerOptions } from "./types.ts"
import { DEFAULTS } from "./types.ts"

/** llama-swap modality token -> OpenCode capability token (undefined = drop). */
const MODALITY: Record<string, string> = {
  text: "text",
  image: "image",
  audio: "audio",
  video: "video",
}

export interface MapContext {
  audioInput: boolean
  videoInput: boolean
  defaultContext: number
  defaultOutput: number
  running: Set<string>
  /** model id -> already-mapped entry, for selector target inheritance. */
  byID: Map<string, MappedModel>
}

export function mapContextBase(options: ServerOptions): Omit<MapContext, "running" | "byID"> {
  return {
    audioInput: options.audioInput ?? false,
    videoInput: options.videoInput ?? DEFAULTS.videoInput,
    defaultContext: options.defaultContext ?? DEFAULTS.defaultContext,
    defaultOutput: options.defaultOutput ?? DEFAULTS.defaultOutput,
  }
}

function inputModalities(model: LlamaSwapModel, ctx: MapContext): string[] {
  const declared = model.architecture?.input_modalities
  if (Array.isArray(declared) && declared.length > 0) {
    const out: string[] = []
    for (const m of declared) {
      const mapped = MODALITY[String(m).toLowerCase()]
      if (!mapped) continue
      if (mapped === "audio" && !ctx.audioInput) continue
      if (mapped === "video" && !ctx.videoInput) continue
      if (!out.includes(mapped)) out.push(mapped)
    }
    return out.length > 0 ? out : ["text"]
  }
  // No architecture block: plain text models. Add vision if advertised.
  const out = ["text"]
  if (model.capabilities?.vision) out.push("image")
  return out
}

function outputModalities(model: LlamaSwapModel): string[] {
  const declared = model.architecture?.output_modalities
  if (Array.isArray(declared) && declared.length > 0) {
    const out: string[] = []
    for (const m of declared) {
      const mapped = MODALITY[String(m).toLowerCase()]
      if (mapped && !out.includes(mapped)) out.push(mapped)
    }
    if (out.length > 0) return out
  }
  return ["text"]
}

function supportsTools(model: LlamaSwapModel): boolean {
  if (model.capabilities?.function_calling === true) return true
  const params = model.supported_parameters
  return Array.isArray(params) && params.includes("tools")
}

/** True for llama-swap virtual selector models (meta.llamaswap.type === "selector"). */
export function isSelector(model: LlamaSwapModel): boolean {
  return model.meta?.llamaswap?.type === "selector"
}

/**
 * llama-swap lists every backend it fronts — including whisper.cpp STT servers
 * (`audio->text`, no text input) and TTS models (`text->audio`). Those never
 * serve /chat/completions, and OpenCode has no STT/TTS runtime to call them
 * with, so they must stay out of the catalog entirely.
 */
function isChatServable(input: string[], output: string[]): boolean {
  return input.includes("text") && output.includes("text")
}

function mapOne(model: LlamaSwapModel, ctx: MapContext): MappedModel | null {
  const ls = model.meta?.llamaswap
  const input = inputModalities(model, ctx)
  const output = outputModalities(model)
  if (!isChatServable(input, output)) return null
  const context =
    model.context_length ?? ls?.max_input_tokens ?? model.meta?.n_ctx ?? ctx.defaultContext
  const outputLimit = ls?.max_output_tokens ?? Math.min(ctx.defaultOutput, Math.max(1, Math.floor(context / 8)))
  const spec: ModelSpec = {
    name: model.name || model.id,
    capabilities: {
      tools: supportsTools(model),
      input,
      output,
    },
    // llama.cpp servers key the output limit off `max_tokens`; force it so
    // reasoning-heavy requests don't silently drop the limit.
    compatibility: { maxTokensField: "max_tokens" },
    limit: { context, output: outputLimit },
    status: "active",
    enabled: true,
    // NOTE: `created` from /v1/models is the per-request list timestamp
    // (OpenAI convention), not the model's release date — it changes on every
    // poll, so it must never enter the spec or the catalog hash.
  }
  if (typeof ls?.input_limit === "number" && ls.input_limit > 0) {
    // prompt room (compaction point) the server knows about but cannot put in
    // `context_length` — tiered servers reserve thinking + answer headroom
    spec.limit.input = ls.input_limit
  }
  applyReasoning(spec, ls?.reasoning)
  const entry: MappedModel = { id: model.id, spec }
  if (ls?.type === "selector" && Array.isArray(ls.targets)) {
    entry.selector = { targets: ls.targets, strategy: ls.strategy }
  }
  ctx.byID.set(model.id, entry)
  return entry
}

/**
 * Inherit chat capabilities for selector models from the first target that is
 * also present in the response; llama-swap reports no architecture for them,
 * but requests route to the target's server, so its capabilities hold.
 */
function refineSelectors(models: MappedModel[], ctx: MapContext): void {
  for (const m of models) {
    if (!m.selector) continue
    const target = m.selector.targets.map((t) => ctx.byID.get(t)).find((t) => t && !t.selector)
    if (!target) continue
    m.spec.capabilities = structuredClone(target.spec.capabilities)
    if (m.spec.limit.context <= 0) m.spec.limit = structuredClone(target.spec.limit)
  }
}

/** Map a whole /v1/models response. Selectors are only kept if includeSelectors. */
export function mapModels(
  models: LlamaSwapModel[],
  running: LlamaSwapRunning[],
  options: ServerOptions,
): MappedModel[] {
  const ctx: MapContext = {
    ...mapContextBase(options),
    running: new Set(running.filter((r) => r.state === "ready").map((r) => r.model ?? "")),
    byID: new Map(),
  }
  const includeSelectors = options.includeSelectors ?? DEFAULTS.includeSelectors
  const mapped = models
    .filter((m) => includeSelectors || !isSelector(m))
    .map((m) => mapOne(m, ctx))
    .filter((m): m is MappedModel => m !== null)
  refineSelectors(mapped, ctx)
  mergeExtraModels(mapped, options)
  return mapped
}

// ---------------------------------------------------------------------------
// extra models + overrides (Nix-authoritative catalog entries)
// ---------------------------------------------------------------------------

const DEFAULT_EFFORTS = ["low", "medium", "high"]

function buildVariants(efforts: string[], thinking: boolean): NonNullable<ModelSpec["variants"]> {
  const variants: NonNullable<ModelSpec["variants"]> = efforts.map((id) => ({ id, settings: { reasoningEffort: id } }))
  if (thinking) {
    // The noreasoning escape: reasoning_effort "none" for servers that honor it
    // server-side, plus enable_thinking=false for jinja templates that consume it.
    variants.push({
      id: "noreasoning",
      settings: { reasoningEffort: "none" },
      body: { chat_template_kwargs: { enable_thinking: false } },
    })
  }
  return variants
}

/**
 * Apply the server's `meta.llamaswap.reasoning` block (declared in the
 * llama-swap config, passed through verbatim — the config is the single
 * source of truth for the effort ladder, exactly like the
 * opencode-models-discovery convention):
 *   - `supported: false`  — thinking is forced off server-side: no variants,
 *     the model stays a plain chat model.
 *   - `efforts`           — one `#<id>` variant per level the chat template
 *     accepts, plus the `#noreasoning` escape; empty = always-thinking or
 *     never-thinking, either way no selectable levels.
 *   - `default`           — the model's default effort, sent as
 *     `settings.reasoningEffort` when no `#variant` is chosen ("none" = the
 *     template's non-thinking mode).
 * `extraModels` entries layer ON TOP (they may override the ladder again).
 */
export function applyReasoning(spec: ModelSpec, reasoning: LlamaSwapReasoning | undefined): void {
  if (reasoning === undefined || reasoning === null || typeof reasoning !== "object") return
  const efforts = (Array.isArray(reasoning.efforts) ? reasoning.efforts : []).filter(
    (e): e is string => typeof e === "string" && e.length > 0,
  )
  if (reasoning.supported !== false && efforts.length > 0) {
    spec.variants = buildVariants(efforts, true)
  }
  if (typeof reasoning.default === "string" && reasoning.default.length > 0) {
    spec.settings = { ...spec.settings, reasoningEffort: reasoning.default }
  }
}

function shallowBodyMerge(
  base: Record<string, unknown> | undefined,
  patch: Record<string, unknown>,
): Record<string, unknown> {
  const out: Record<string, unknown> = { ...base }
  for (const [k, v] of Object.entries(patch)) {
    // shallow-merge nested objects like chat_template_kwargs instead of clobbering
    if (v && typeof v === "object" && !Array.isArray(v) && out[k] && typeof out[k] === "object" && !Array.isArray(out[k])) {
      out[k] = { ...(out[k] as Record<string, unknown>), ...(v as Record<string, unknown>) }
    } else {
      out[k] = v
    }
  }
  return out
}

/**
 * Apply authoritative `extraModels` over discovered specs: patch the fields the
 * extra actually declares (never clobbering the rest), and synthesize models
 * the server does not report at all.
 */
export function mergeExtraModels(models: MappedModel[], options: ServerOptions): void {
  const extras = options.extraModels ?? []
  if (extras.length === 0) return
  const byId = new Map(models.map((m) => [m.id, m]))
  for (const extra of extras) {
    if (!extra || typeof extra.id !== "string") continue
    const existing = byId.get(extra.id)
    if (existing) {
      const merged: MappedModel = { ...existing, spec: { ...existing.spec, capabilities: { ...existing.spec.capabilities } } }
      const spec = merged.spec
      if (extra.name) spec.name = extra.name
      if (extra.enabled !== undefined) spec.enabled = extra.enabled
      if (extra.context !== undefined || extra.input !== undefined || extra.output !== undefined) {
        spec.limit = {
          context: extra.context ?? spec.limit.context,
          input: extra.input ?? spec.limit.input,
          output: extra.output ?? spec.limit.output,
        }
      }
      if (extra.efforts !== undefined) {
        const hadThinking = (spec.variants ?? []).some((v) => v.id === "noreasoning")
        spec.variants = buildVariants(extra.efforts, extra.thinkingVariants ?? hadThinking)
      }
      if (extra.tools !== undefined) spec.capabilities.tools = extra.tools
      if (extra.image !== undefined || extra.audio !== undefined) {
        // add/remove only the flagged modalities on the discovered input;
        // replacing the whole array clobbers modalities the extra doesn't mention
        const input = new Set(spec.capabilities.input)
        if (extra.image !== undefined) {
          if (extra.image) input.add("image")
          else input.delete("image")
        }
        if (extra.audio !== undefined) {
          if (extra.audio) input.add("audio")
          else input.delete("audio")
        }
        spec.capabilities.input = [...input]
      }
      if (extra.settings) spec.settings = { ...spec.settings, ...extra.settings }
      if (extra.body) spec.body = shallowBodyMerge(spec.body, extra.body)
      if (extra.compatibility) spec.compatibility = { ...spec.compatibility, ...extra.compatibility }
      const idx = models.indexOf(existing)
      models[idx] = merged
      byId.set(extra.id, merged)
      continue
    }
    const context = extra.context ?? options.defaultContext ?? DEFAULTS.defaultContext
    const output = extra.output ?? options.defaultOutput ?? DEFAULTS.defaultOutput
    const thinking = extra.thinkingVariants ?? options.thinkingVariants !== false
    const spec: ModelSpec = {
      name: extra.name ?? extra.id,
      capabilities: {
        tools: extra.tools ?? true,
        input: ["text", ...(extra.image ? ["image"] : []), ...(extra.audio ? ["audio"] : [])],
        output: ["text"],
      },
      limit: { context, input: extra.input ?? context, output },
      compatibility: extra.compatibility ? { maxTokensField: "max_tokens", ...extra.compatibility } : { maxTokensField: "max_tokens" },
      status: "active",
      enabled: extra.enabled ?? true,
      variants: buildVariants(extra.efforts ?? DEFAULT_EFFORTS, thinking),
      settings: extra.settings,
      body: extra.body,
    }
    const created: MappedModel = { id: extra.id, spec }
    models.push(created)
    byId.set(extra.id, created)
  }
}

/** Deterministic hash (djb2) of the catalog for change detection. */
export function catalogHash(models: MappedModel[]): string {
  const serialized = models
    .slice()
    .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .map((m) => JSON.stringify([m.id, m.spec, m.selector?.targets ?? null]))
    .join("\n")
  let h = 5381
  for (let i = 0; i < serialized.length; i++) h = (h * 33) ^ serialized.charCodeAt(i)
  return (h >>> 0).toString(16)
}
