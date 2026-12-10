import { expect, test } from "bun:test"
import { readFileSync } from "node:fs"
import path from "node:path"
import { catalogHash, isSelector, mapModels } from "../src/mapping.ts"
import type { LlamaSwapModel } from "../src/types.ts"

const fixture = JSON.parse(
  readFileSync(path.join(import.meta.dir, "fixtures/models-live.json"), "utf8"),
) as { data: LlamaSwapModel[] }
const models = fixture.data

const base = { baseURL: "http://127.0.0.1:9930/v1" }

test("fixture loads with the live model set", () => {
  expect(models.length).toBeGreaterThan(40)
})

test("omni models declare audio only when audioInput is enabled", () => {
  const off = mapModels(models, [], { ...base, audioInput: false })
  const on = mapModels(models, [], { ...base, audioInput: true })
  const offModel = off.find((m) => m.id === "Qwen3-Omni-30B-A3B-Instruct")!
  const onModel = on.find((m) => m.id === "Qwen3-Omni-30B-A3B-Instruct")!
  expect(offModel.spec.capabilities.input).toEqual(["text", "image"])
  expect(onModel.spec.capabilities.input).toEqual(["text", "image", "audio"])
})

test("limits come from context_length and llamaswap max_output_tokens", () => {
  const mapped = mapModels(models, [], { ...base, audioInput: true })
  const model = mapped.find((m) => m.id === "Qwen3.8-Flash-Next-Tiered")!
  expect(model.spec.limit.context).toBe(262144)
  expect(model.spec.limit.output).toBe(131072)
})

test("tool support is detected from capabilities.function_calling", () => {
  const mapped = mapModels(models, [], base)
  expect(mapped.find((m) => m.id === "Qwen3-Omni-30B-A3B-Captioner")!.spec.capabilities.tools).toBe(false)
  expect(mapped.find((m) => m.id === "Qwen3-Omni-30B-A3B-Instruct")!.spec.capabilities.tools).toBe(true)
})

test("llama.cpp compatibility forces the max_tokens field", () => {
  const mapped = mapModels(models, [], base)
  expect(mapped[0]!.spec.compatibility).toEqual({ maxTokensField: "max_tokens" })
})

test("selectors are detected and can inherit target capabilities", () => {
  const selectors = models.filter(isSelector)
  expect(selectors.length).toBeGreaterThan(0)
  const mapped = mapModels(models, [], { ...base, audioInput: true })
  for (const sel of selectors) {
    const entry = mapped.find((m) => m.id === sel.id)!
    expect(entry.selector).toBeDefined()
    const target = entry.selector!.targets.map((t) => mapped.find((m) => m.id === t)).find((m) => m && !m.selector)
    if (target && target.spec.capabilities.input.includes("audio")) {
      expect(entry.spec.capabilities.input).toContain("audio")
    }
  }
})

test("includeSelectors=false drops virtual models", () => {
  const withSel = mapModels(models, [], { ...base, includeSelectors: true })
  const without = mapModels(models, [], { ...base, includeSelectors: false })
  expect(without.length).toBeLessThan(withSel.length)
})

test("catalog hash is stable across runs and order-independent", () => {
  const a = mapModels(models, [], base)
  const b = mapModels(models, [], base)
  expect(catalogHash(a)).toBe(catalogHash(b))
  expect(catalogHash(b.slice().reverse())).toBe(catalogHash(a))
  const modified = mapModels(models, [], { ...base, audioInput: true })
  expect(catalogHash(modified)).not.toBe(catalogHash(a))
})

test("running state is accepted without error", () => {
  const mapped = mapModels(models, [{ model: "Qwen3.8-Flash-Next-Tiered", state: "ready" }], base)
  expect(mapped.length).toBe(models.filter((m) => !isSelector(m) || true).length)
})

test("skips non-chat models (whisper STT, TTS)", () => {
  const models = [
    {
      id: "whisper-large-v3",
      name: "Whisper Large v3",
      architecture: { modality: "audio->text", input_modalities: ["audio"], output_modalities: ["text"] },
      capabilities: { audio_transcriptions: true },
    },
    {
      id: "tts-1",
      name: "TTS",
      architecture: { modality: "text->audio", input_modalities: ["text"], output_modalities: ["audio"] },
      capabilities: {},
    },
    {
      id: "chat-model",
      name: "Chat",
      architecture: { modality: "text+audio->text", input_modalities: ["text", "audio"], output_modalities: ["text"] },
      capabilities: { function_calling: true },
    },
  ]
  const mapped = mapModels(models as any, [], { baseURL: "http://x", audioInput: true })
  expect(mapped.map((m) => m.id)).toEqual(["chat-model"])
})

test("extraModels patch discovered + synthesize missing", () => {
  const models = [
    {
      id: "chat-model",
      name: "Chat",
      architecture: { modality: "text->text", input_modalities: ["text"], output_modalities: ["text"] },
      capabilities: { function_calling: true, vision: true },
      context_length: 1000,
    },
  ]
  const opts = {
    baseURL: "http://x",
    extraModels: [
      { id: "chat-model", context: 8192, input: 7000, efforts: ["low", "high"], image: false, settings: { reasoningEffort: "medium" } },
      { id: "ghost-model", name: "Ghost", context: 4096, output: 512, audio: true, efforts: [] },
    ],
  }
  const mapped = mapModels(models as any, [], opts as any)
  const ids = mapped.map((m) => m.id).sort()
  expect(ids).toEqual(["chat-model", "ghost-model"])
  const chat = mapped.find((m) => m.id === "chat-model")!
  expect(chat.spec.limit).toEqual({ context: 8192, input: 7000, output: expect.anything() })
  expect(chat.spec.capabilities.input).not.toContain("image") // explicitly turned off
  expect(chat.spec.variants?.map((v) => v.id)).toEqual(["low", "high"]) // thinkingVariants default off when not present before
  expect(chat.spec.settings).toEqual({ reasoningEffort: "medium" })
  const ghost = mapped.find((m) => m.id === "ghost-model")!
  expect(ghost.spec.capabilities.input).toEqual(["text", "audio"])
  expect(ghost.spec.limit).toEqual({ context: 4096, input: 4096, output: 512 })
  expect(ghost.spec.variants?.map((v) => v.id)).toEqual(["noreasoning"]) // thinking default on
})

// ---------------------------------------------------------------------------
// meta.llamaswap.reasoning (NixOS exposes it from the model spec)
// ---------------------------------------------------------------------------

const chatWithMeta = (llamaswap: Record<string, unknown>) => ({
  id: "m",
  name: "M",
  architecture: { modality: "text->text", input_modalities: ["text"], output_modalities: ["text"] },
  capabilities: { function_calling: true },
  context_length: 262144,
  meta: { llamaswap },
})

test("reasoning metadata builds the effort ladder + noreasoning escape", () => {
  const mapped = mapModels(
    [chatWithMeta({ type: "model", reasoning: { supported: true, efforts: ["low", "medium", "xhigh"], default: "medium" } }) as any],
    [],
    base,
  )
  const spec = mapped[0]!.spec
  expect(spec.variants?.map((v) => v.id)).toEqual(["low", "medium", "xhigh", "noreasoning"])
  expect(spec.variants?.[0]!.settings).toEqual({ reasoningEffort: "low" })
  expect(spec.variants?.[3]!.body).toEqual({ chat_template_kwargs: { enable_thinking: false } })
  expect(spec.settings).toEqual({ reasoningEffort: "medium" })
})

test("reasoning.supported=false suppresses variants (voice, no-thinking audio)", () => {
  const mapped = mapModels(
    [chatWithMeta({ type: "model", reasoning: { supported: false, efforts: ["low", "medium", "high"], default: "none" } }) as any],
    [],
    base,
  )
  const spec = mapped[0]!.spec
  expect(spec.variants ?? []).toEqual([])
  expect(spec.settings).toEqual({ reasoningEffort: "none" })
})

test("always-thinking model (efforts []) gets no variants but keeps its default", () => {
  const mapped = mapModels(
    [chatWithMeta({ type: "model", reasoning: { supported: true, efforts: [], default: "medium" } }) as any],
    [],
    base,
  )
  const spec = mapped[0]!.spec
  expect(spec.variants ?? []).toEqual([])
  expect(spec.settings).toEqual({ reasoningEffort: "medium" })
})

test("input_limit becomes limit.input; absent leaves it unset", () => {
  const [withLimit, without] = mapModels(
    [
      chatWithMeta({ type: "model", input_limit: 240144, reasoning: { supported: true, efforts: ["low"], default: "low" } }) as any,
      {
        id: "m2",
        name: "M2",
        architecture: { modality: "text->text", input_modalities: ["text"], output_modalities: ["text"] },
        capabilities: { function_calling: true },
        meta: { llamaswap: { type: "model", max_input_tokens: 131072 } },
      } as any,
    ],
    [],
    base,
  )
  expect(withLimit!.spec.limit).toEqual({ context: 262144, input: 240144, output: expect.any(Number) })
  expect(without!.spec.limit.input).toBeUndefined()
  expect(without!.spec.limit.context).toBe(131072) // meta fallback, no capabilities
})

test("selector metadata carries reasoning + limits; caps still inherit from targets", () => {
  const models = [
    chatWithMeta({ type: "model", max_output_tokens: 32768 }) as any,
    {
      id: "coder",
      name: "Coder",
      meta: {
        llamaswap: {
          type: "selector",
          strategy: "warm",
          targets: ["m"],
          max_input_tokens: 131072,
          max_output_tokens: 32768,
          input_limit: 124518,
          reasoning: { supported: true, efforts: ["low", "medium", "xhigh"], default: "medium" },
        },
      },
    } as any,
  ]
  const mapped = mapModels(models, [], base)
  const sel = mapped.find((m) => m.id === "coder")!
  expect(sel.selector).toBeDefined()
  expect(sel.spec.variants?.map((v) => v.id)).toEqual(["low", "medium", "xhigh", "noreasoning"])
  expect(sel.spec.limit).toEqual({ context: 131072, input: 124518, output: 32768 })
  expect(sel.spec.capabilities.tools).toBe(true) // inherited from target "m"
  expect(sel.spec.settings).toEqual({ reasoningEffort: "medium" })
})

test("extraModels still win over server-declared reasoning", () => {
  const mapped = mapModels(
    [chatWithMeta({ type: "model", reasoning: { supported: true, efforts: ["low", "medium", "high"], default: "medium" } }) as any],
    [],
    { ...base, extraModels: [{ id: "m", efforts: ["low", "xhigh"] }] } as any,
  )
  const spec = mapped[0]!.spec
  expect(spec.variants?.map((v) => v.id)).toEqual(["low", "xhigh", "noreasoning"]) // hadThinking -> escape kept
})
