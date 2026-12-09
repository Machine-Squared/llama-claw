/**
 * llama-swap HTTP discovery client. Plain fetch, no dependencies — usable
 * from the plugin runtime (which only provides `effect` and
 * `@opencode/plugin` as bare specifiers).
 *
 * SAFETY: only endpoints that never trigger a model load. `GET /props`
 * autoloads the active model unless `?autoload=false` — never call it without
 * that parameter, and only when a model is known to be ready.
 */
import type { LlamaSwapModel, LlamaSwapRunning } from "./types.ts"

/** Strip trailing slashes and a trailing /v1 to get the llama-swap root URL. */
export function normalizeBaseURL(url: string): string {
  let base = url.trim().replace(/\/+$/, "")
  if (base.endsWith("/v1")) base = base.slice(0, -3).replace(/\/+$/, "")
  return base
}

async function fetchJSON<T>(url: string, init?: RequestInit, timeoutMs = 15_000): Promise<T> {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    const res = await fetch(url, { ...init, signal: ctrl.signal })
    if (!res.ok) throw new Error(`GET ${url} -> HTTP ${res.status} ${res.statusText}`)
    return (await res.json()) as T
  } finally {
    clearTimeout(timer)
  }
}

/** List all models llama-swap serves (virtual selectors included). No swaps triggered. */
export async function fetchModels(
  baseURL: string,
  headers?: Record<string, string>,
): Promise<LlamaSwapModel[]> {
  const data = await fetchJSON<{ data?: LlamaSwapModel[] }>(`${normalizeBaseURL(baseURL)}/v1/models`, {
    headers,
  })
  if (!Array.isArray(data.data)) throw new Error(`${baseURL}/v1/models: unexpected response shape`)
  return data.data
}

/** Currently loaded/starting/stopping models. Best-effort: llama-swap may 500 mid-swap. */
export async function fetchRunning(
  baseURL: string,
  headers?: Record<string, string>,
): Promise<LlamaSwapRunning[]> {
  try {
    const data = await fetchJSON<{ running?: LlamaSwapRunning[] }>(
      `${normalizeBaseURL(baseURL)}/running`,
      { headers },
    )
    return Array.isArray(data.running) ? data.running : []
  } catch {
    return []
  }
}

/** Build/version info. Safe. */
export async function fetchVersion(
  baseURL: string,
  headers?: Record<string, string>,
): Promise<{ version?: string; commit?: string; build_date?: string }> {
  return fetchJSON(`${normalizeBaseURL(baseURL)}/api/version`, { headers })
}
