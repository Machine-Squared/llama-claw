import { expect, test } from "bun:test"
import { mkdtempSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { authHeaders, firstApiKey, isPlaceholderKey, resolveApiKey } from "../src/auth.ts"

const dir = mkdtempSync(join(tmpdir(), "llama-claw-auth-"))

test("literal keys pass through, trimmed", () => {
  expect(resolveApiKey("hunter2")).toBe("hunter2")
  expect(resolveApiKey("  hunter2\n")).toBe("hunter2")
  expect(resolveApiKey(false)).toBe(false)
  expect(resolveApiKey(undefined)).toBeUndefined()
  expect(resolveApiKey({})).toBeUndefined()
})

test("{file:...} indirection reads the file and trims", () => {
  const path = join(dir, "key")
  writeFileSync(path, "sk-secret\n")
  expect(resolveApiKey(`{file:${path}}`)).toBe("sk-secret")
  expect(resolveApiKey(`  {file: ${path}}  `)).toBe("sk-secret")
  const empty = join(dir, "empty-key")
  writeFileSync(empty, "\n\n")
  expect(resolveApiKey(`{file:${empty}}`)).toBeUndefined()
})

test("unreadable {file:...} is 'not configured', never a crash", () => {
  expect(resolveApiKey("{file:/nonexistent/llama-swap-key}")).toBeUndefined()
})

test("placeholders a printed key leaves are 'no auth', empty is 'unset'", () => {
  expect(resolveApiKey("")).toBeUndefined()
  expect(resolveApiKey("   ")).toBeUndefined()
  expect(resolveApiKey(".")).toBe(false)
  expect(resolveApiKey("<redacted>")).toBe(false)
  expect(resolveApiKey('The key is "<redacted>"')).toBe(false)
  expect(resolveApiKey("[REDACTED:LLAMA_SWAP_KEY]")).toBe(false)
  expect(isPlaceholderKey("<redacted>")).toBe(true)
  expect(isPlaceholderKey("sk-real")).toBe(false)
})

test("firstApiKey prefers a usable token over placeholders elsewhere", () => {
  expect(firstApiKey(undefined, "b", "c")).toBe("b")
  expect(firstApiKey(false, "x")).toBe("x") // a placeholder must not mask a real key
  expect(firstApiKey(false, undefined)).toBe(false)
  expect(firstApiKey(undefined, undefined)).toBeUndefined()
})

test("authHeaders carries the bearer token", () => {
  expect(authHeaders("sk-secret")).toEqual({ Authorization: "Bearer sk-secret" })
  expect(authHeaders("sk-secret", { "x-tra": "1" })).toEqual({ "x-tra": "1", Authorization: "Bearer sk-secret" })
  expect(authHeaders(false)).toBeUndefined()
  expect(authHeaders(undefined, { "x-tra": "1" })).toEqual({ "x-tra": "1" })
  expect(authHeaders(undefined)).toBeUndefined()
})
