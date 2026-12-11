/**
 * Lazy loader for the stock OpenAI-compatible provider module from
 * "@opencode/ai/providers/openai-compatible".
 *
 * The package root (./index.ts) is loaded both as the plugin entry and as the
 * provider entry, and must never statically import "@opencode/ai" — the plugin
 * loader would then fail outright whenever that specifier cannot be resolved.
 * The provider module is also needed synchronously by `model()`, so the plugin
 * setup preloads it here; `model()` reads the cache.
 *
 * Cross-instance sharing: OpenCode's plugin loader imports the plugin through
 * its sandbox, while the provider loader imports the package entrypoint
 * directly (`import(file://…/src/index.ts)`). When the package lives in a
 * store path these can be DIFFERENT module instances of the same file, and
 * only the plugin instance runs setup()/preloadAI(). The resolved module is
 * therefore parked on `globalThis` under a fixed key so every instance of
 * llama-claw in the process shares one stock module (and one copy of
 * @opencode/ai, whose Effect runtime must stay singular).
 */

type StockModel = (modelID: string, settings: unknown) => { api: object } & Record<string, unknown>
type AudioInstall = (record: Record<string, unknown>) => void

interface SharedState {
  stock?: StockModel
  error?: unknown
  started?: boolean
  audioInstall?: AudioInstall
  aiError?: unknown
}

const SHARED_KEY = "__llamaClawShared"

function shared(): SharedState {
  const g = globalThis as Record<string, unknown>
  return (g[SHARED_KEY] ??= {}) as SharedState
}

/**
 * Start loading the OpenAI-compatible provider module (and the audio lowering
 * helper). Called from the plugin setup (and defensively from `model()` on a
 * cold shared cache). Safe to call repeatedly from any module instance.
 */
export function preloadAI(): void {
  const s = shared()
  if (s.stock || s.error || s.started) return
  s.started = true
  // audio.ts statically imports ProviderShared from "@opencode/ai/internal",
  // so it must stay dynamic too; the installer is shared across instances like
  // the stock module.
  void import("./audio.ts")
    .then((m) => {
      const st = shared()
      if (!st.audioInstall) st.audioInstall = m.installAudioLowering as AudioInstall
    })
    .catch(() => {
      // audio lowering stays off; chat still works
    })
  void import("@opencode/ai/providers/openai-compatible")
    .then((m) => {
      const st = shared()
      if (!st.stock) st.stock = m.model as StockModel
    })
    .catch((e) => {
      const st = shared()
      if (!st.error) st.error = e
    })
  // The AIError class of OUR copy — error-bridge.ts needs it to tell our
  // errors apart from core's when transplanting prototypes.
  void import("@opencode/ai/effect")
    .then((m) => {
      const st = shared()
      if (!st.aiError) st.aiError = (m as { AIError?: unknown }).AIError
    })
    .catch(() => {
      // error bridge stays inert; requests still work, errors just mask
    })
}

/** The stock `model(modelID, settings)` factory, or null while loading. */
export function stockModel(): StockModel | null {
  const s = shared()
  if (!s.stock && !s.error && !s.started) preloadAI()
  return s.stock ?? null
}

/** Why the stock module failed to load, if it did. */
export function stockLoadError(): unknown {
  return shared().error
}

/** The audio lowering installer, or null while loading / if it failed. */
export function audioInstaller(): AudioInstall | null {
  const s = shared()
  if (!s.audioInstall && !s.started) preloadAI()
  return s.audioInstall ?? null
}

/** Our copy's `AIError` class, or null while loading / if it failed. */
export function aiErrorClass(): unknown | null {
  const s = shared()
  if (!s.aiError && !s.started) preloadAI()
  return s.aiError ?? null
}
