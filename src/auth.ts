/**
 * API-key handling for llama-swap.
 *
 * llama-swap's `apiKeys` config gates EVERY endpoint — including the discovery
 * ones (`/v1/models`, `/running`) — and accepts `Authorization: Bearer <key>`
 * (and `x-api-key`), so the plugin must send the key itself, not only let the
 * chat route carry it.
 *
 * Key sources, in priority order (plugin.ts):
 *   1. the provider record's `settings.apiKey` — this is what chat requests
 *      use, so discovery follows the same truth,
 *   2. the plugin's per-server `apiKey` option,
 *   3. the plugin's top-level `apiKey` option.
 *
 * Every value goes through `resolveApiKey`, which supports the
 * `"{file:/absolute/path}"` indirection configs use (OpenCode's own config
 * loader substitutes it at load time, but plugin options created elsewhere —
 * or the request path handed our provider module a raw token — may still
 * carry it; resolving here covers both), trims file content (a trailing
 * newline would corrupt the Bearer header), and maps placeholder junk to
 * "no auth" instead of sending a bogus credential.
 */
import { readFileSync } from "node:fs"
import { homedir } from "node:os"

const FILE_TOKEN = /^\s*\{file:\s*([^{}]+?)\s*\}\s*$/

/** Whether a configured value is a placeholder/empty rather than a credential. */
export function isPlaceholderKey(value: string): boolean {
  const v = value.trim()
  return v === "" || v === "." || v.includes("<redacted>") || v.includes("[REDACTED")
}

/** Read a key file, trimmed. Undefined when unreadable (never throws). */
export function readFileKey(path: string): string | undefined {
  try {
    const expanded = path.startsWith("~") ? homedir() + path.slice(1) : path
    const content = readFileSync(expanded, "utf8").trim()
    return content === "" ? undefined : content
  } catch {
    return undefined
  }
}

/**
 * Normalize a configured API key:
 *  - `false` → false (explicitly keyless)
 *  - `"{file:/path}"` → file contents trimmed; undefined when unreadable
 *  - empty string → undefined (not configured; other sources may still win)
 *  - placeholder junk (".", "<redacted>", printed-secret remnants) → false
 *  - any other string → the trimmed token
 *  - anything else → undefined (not configured)
 */
export function resolveApiKey(value: unknown): string | false | undefined {
  if (value === false) return false
  if (typeof value !== "string") return undefined
  const file = FILE_TOKEN.exec(value)
  if (file) return readFileKey(file[1] as string)
  const key = value.trim()
  if (isPlaceholderKey(key)) return key === "" ? undefined : false
  return key
}

/** Pick the first source that yields a usable token; a placeholder elsewhere must not mask one. */
export function firstApiKey(...values: Array<string | false | undefined>): string | false | undefined {
  const usable = values.filter((v): v is string | false => v !== undefined)
  const token = usable.find((v) => typeof v === "string")
  return token ?? usable[0]
}

/** Headers for llama-swap requests: user headers plus the bearer token (when any). */
export function authHeaders(
  apiKey: string | false | undefined,
  extra?: Record<string, string>,
): Record<string, string> | undefined {
  const headers: Record<string, string> = { ...(extra ?? {}) }
  if (typeof apiKey === "string" && apiKey !== "") headers["Authorization"] = `Bearer ${apiKey}`
  return Object.keys(headers).length > 0 ? headers : undefined
}
