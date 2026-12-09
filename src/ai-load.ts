/**
 * Lazy loader for the stock OpenAI-compatible provider module from
 * "@opencode/ai/providers/openai-compatible".
 *
 * The package root (./index.ts) is loaded both as the plugin entry and as the
 * provider entry, and must never statically import "@opencode/ai" — the plugin
 * loader would then fail outright whenever that specifier cannot be resolved.
 * The provider module is also needed synchronously by `model()`, so the plugin
 * setup preloads it here; `model()` waits on the cache.
 */

type StockModel = (modelID: string, settings: unknown) => { api: object } & Record<string, unknown>
type AudioInstaller = (record: Record<string, unknown>) => void

let stock: StockModel | null = null
let aiLoadError: unknown
let installAudio: AudioInstaller | null = null

/**
 * Start loading the OpenAI-compatible provider module. Called from the plugin
 * setup so the module graph is warm before core ever routes a request through
 * `model()`. Safe to call repeatedly.
 */
export function preloadAI(): void {
  if (stock || aiLoadError) return
  void import("@opencode/ai/providers/openai-compatible")
    .then((m) => {
      stock = m.model as StockModel
    })
    .catch((e) => {
      aiLoadError = e
    })
  void import("./audio.ts")
    .then((m) => {
      installAudio = m.installAudioLowering as AudioInstaller
    })
    .catch((e) => {
      aiLoadError ??= e
    })
}

/** The stock `model(modelID, settings)` factory, or null while loading. */
export function stockModel(): StockModel | null {
  return stock
}

/** The audio-lowering installer from ./audio.ts, or null while loading. */
export function audioInstaller(): AudioInstaller | null {
  return installAudio
}

/** Why the stock module failed to load, if it did. */
export function stockLoadError(): unknown {
  return aiLoadError
}
