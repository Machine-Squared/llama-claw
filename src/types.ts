/**
 * Shared types. Pure module — no runtime imports from OpenCode (the plugin
 * runtime only allows `effect` and `@opencode/plugin` as bare specifiers, and
 * this file is imported by the plugin; only `import type` is safe here).
 */

/** One entry of llama-swap's `GET /v1/models` response (OpenRouter-style). */
export interface LlamaSwapModel {
  id: string
  object?: string
  created?: number
  owned_by?: string
  name?: string
  description?: string
  architecture?: {
    modality?: string
    input_modalities?: string[]
    output_modalities?: string[]
  }
  /** e.g. { function_calling: true, vision: true, audio_transcriptions: true } */
  capabilities?: Record<string, boolean>
  /** e.g. ["tools", "tool_choice", "response_format", "structured_output"] */
  supported_parameters?: string[]
  context_length?: number | null
  meta?: {
    llamaswap?: {
      /** "model" for real models, "selector" for virtual router models. */
      type?: string
      quant?: string
      upstream?: string
      max_input_tokens?: number
      max_output_tokens?: number
      /**
       * Prompt room (OpenCode's compaction point) when it is smaller than
       * max_input_tokens — e.g. tiered servers that reserve thinking + answer
       * headroom inside the context window.
       */
      input_limit?: number
      /**
       * Reasoning ladder declared in the llama-swap config (`metadata.
       * reasoning`, served verbatim here). `efforts` are the levels the chat
       * template accepts (one `#<id>` variant each); `default` is the model's
       * default level ("none" = thinking off via enable_thinking=false);
       * `supported: false` = thinking is forced off server-side (suppresses
       * variants entirely).
       */
      reasoning?: LlamaSwapReasoning
      /** selector: ordered target model ids */
      targets?: string[]
      /** selector: routing strategy, e.g. "warm", "lru" */
      strategy?: string
      [key: string]: unknown
    }
    n_ctx?: number
    [key: string]: unknown
  }
  status?: {
    value?: "loaded" | "unloaded" | string
    not_loaded_reason?: string
    [key: string]: unknown
  }
  [key: string]: unknown
}

/** One entry of `GET /running`. */
export interface LlamaSwapRunning {
  model?: string
  name?: string
  state?: string
  proxy?: string
  ttl?: number
  [key: string]: unknown
}

/** Fields of `Model.Info` this package manages. Structural subset. */
export interface ModelSpec {
  name: string
  type?: string
  capabilities: {
    tools: boolean
    input: string[]
    output: string[]
    temperature?: boolean
  }
  limit: { context: number; input?: number; output: number }
  compatibility?: Record<string, unknown>
  status?: "alpha" | "beta" | "deprecated" | "active"
  enabled: boolean
  /** Reasoning-effort variants (from `meta.llamaswap.reasoning` or `extraModels.efforts`). */
  variants?: Array<{ id: string; settings?: Record<string, unknown>; body?: Record<string, unknown> }>
  /** Default request settings (e.g. reasoningEffort), from the server's reasoning.default or extraModels. */
  settings?: Record<string, unknown>
  /** Raw request-body patches (e.g. chat_template_kwargs), merged by extraModels. */
  body?: Record<string, unknown>
}

/**
 * A Nix-authoritative catalog entry: applied OVER what llama-swap reports, and
 * synthesized when the server is down or omits the model. The deployment (see
 * DESIGN.md / NixOS module) owns limits, effort ladders and modalities; the
 * server owns names and liveness.
 */
export interface ExtraModel {
  id: string
  name?: string
  enabled?: boolean
  context?: number
  input?: number
  output?: number
  tools?: boolean
  image?: boolean
  audio?: boolean
  /** Reasoning-effort ladder; each becomes a `#<id>` variant. [] disables. */
  efforts?: string[]
  /** Append the `#noreasoning` escape variant. Default: keep current. */
  thinkingVariants?: boolean
  settings?: Record<string, unknown>
  body?: Record<string, unknown>
  compatibility?: Record<string, unknown>
}

/** The `meta.llamaswap.reasoning` block (llama-swap config `metadata.reasoning`). */
export interface LlamaSwapReasoning {
  supported?: boolean
  efforts?: string[]
  default?: string
}

/** What a mapped model becomes in OpenCode. */
export interface MappedModel {
  id: string
  spec: ModelSpec
  /** llama-swap virtual selector models route to `targets` instead of a GGUF. */
  selector?: { targets: string[]; strategy?: string }
}

/** Per-server options a user may attach to a provider or to the plugin. */
export interface ServerOptions {
  /** llama-swap base URL, with or without a trailing /v1. */
  baseURL: string
  /** Extra headers for admin/OpenAI requests (auth proxies etc). */
  headers?: Record<string, string>
  /**
   * llama-swap API key, sent as `Authorization: Bearer <key>` on discovery
   * requests (and written into provider settings so chat requests carry it
   * too). May be the literal key or the `"{file:/absolute/path}"` indirection.
   * `false` disables key auth explicitly.
   */
  apiKey?: string | false
  /**
   * Declare audio input modality for models that advertise it. Requires a
   * language package that can lower audio (llama-claw's own). Defaults to
   * true when `languagePackage` is llama-claw's, false for stock providers.
   */
  audioInput?: boolean
  /**
   * Declare video input modality. Same rule as audio: OpenCode's attachment
   * gate strips video unless the language route is one of its native video
   * APIs or the model declares the modality — and the stock openai-compatible
   * route silently drops video regardless. Defaults to true only when
   * `languagePackage` is llama-claw's own.
   */
  videoInput?: boolean
  /** Include llama-swap selector virtual models in the catalog. Default true. */
  includeSelectors?: boolean
  /** Display name for auto-created provider records. Default the provider id. */
  displayName?: string
  /** Fallback context window when llama-swap reports none. Default 8192. */
  defaultContext?: number
  /** Fallback output window. Default 4096. */
  defaultOutput?: number
  /**
   * Use a ready upstream's exact prompt token count to cap outgoing max_tokens.
   * Unsupported endpoints are probed once and cached for a minute. Default false
   * (opt-in) to avoid extra HTTP requests. This never triggers a model load:
   * counting is attempted only for models reported ready by /running. OpenCode's
   * internal compaction estimate is unchanged; this only caps outgoing max_tokens.
   */
  tokenCount?: boolean
  /**
   * Authoritative catalog entries merged over the discovered ones (and
   * synthesized when the server is unreachable). This is how a declarative
   * deployment (NixOS) keeps limits, effort ladders and modality flags in
   * charge of what the live server reports.
   */
  extraModels?: ExtraModel[]
  /** Default `thinkingVariants` for extras without it. Default true. */
  thinkingVariants?: boolean
}

/** Plugin-level options (opencode.json `plugins[].options`). */
export interface PluginOptions extends ServerOptions {
  /**
   * Provider records whose `package` contains this string are treated as
   * llama-swap servers (their settings.baseURL is probed, their catalog is
   * injected). Default "llama-claw".
   */
  matchPackage?: string
  /** Provider ids to manage explicitly, keyed by provider id. */
  servers?: Record<string, Omit<ServerOptions, "audioInput"> & { audioInput?: boolean }>
  /** Poll interval in ms for model list refresh. Default 30000. */
  refreshMs?: number
  /**
   * Package the language route is rewritten to. Default
   * "@machine-squared/llama-claw" — the published package, whose root entry
   * exports `model(modelID, settings)` (audio-aware lowering + llama.cpp
   * defaults). Override to "file:///path/to/llama-claw" for dev checkout.
   */
  languagePackage?: string
  /**
   * Intercept `read` calls on audio/video files: non-Read-ready media (video
   * containers, ogg/aac/flac/aiff audio) is transcoded to 16 kHz mono WAV and
   * the call is transparently re-targeted, so Read attaches it as native
   * audio for audio-capable models. Default true. Set false when a
   * video-capable model should see raw video files.
   */
  readAudio?: boolean
  /** ffmpeg binary for the read-audio hook (absolute path preferred). Default: $LLAMA_CLAW_FFMPEG/$FFMPEG/`ffmpeg`. */
  ffmpeg?: string
  /** Scratch dir for transcoded WAVs. Default: $XDG_DATA_HOME/opencode/tool-output/llama-claw-listen. */
  audioScratchDir?: string
}

export const DEFAULTS = {
  baseURL: "http://127.0.0.1:9930/v1",
  matchPackage: "llama-claw",
  refreshMs: 30_000,
  videoInput: false,
  includeSelectors: true,
  defaultContext: 8192,
  defaultOutput: 4096,
  languagePackage: "@machine-squared/llama-claw",
} as const
