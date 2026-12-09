/**
 * Pure mapping: llama-swap /v1/models entries -> OpenCode Model.Info specs.
 * No I/O, no OpenCode imports — unit-testable against recorded fixtures.
 */
import type { LlamaSwapModel, LlamaSwapRunning, MappedModel, ModelSpec, ServerOptions } from "./types.ts"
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
  return mapped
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
