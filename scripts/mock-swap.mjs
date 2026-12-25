#!/usr/bin/env node
/**
 * Minimal llama-swap stand-in that enforces `Authorization: Bearer <KEY>` on
 * every endpoint (like llama-swap's own apiKeys auth), and serves just enough
 * of /v1/models + /running for the plugin's discovery loop. One model carries
 * a meta.llamaswap.reasoning block to exercise effort-variant discovery.
 *
 *   KEY=topsecret PORT=19931 node scripts/mock-swap.mjs
 */
import { createServer } from "node:http"
import { writeFileSync } from "node:fs"

const KEY = process.env.KEY ?? "topsecret"
const PORT = Number(process.env.PORT ?? 19931)

const MODELS = [
  {
    id: "reasoner",
    name: "Reasoner",
    architecture: { modality: "text->text", input_modalities: ["text"], output_modalities: ["text"] },
    capabilities: { function_calling: true },
    supported_parameters: ["tools", "tool_choice"],
    context_length: 131072,
    meta: {
      llamaswap: {
        type: "model",
        reasoning: { supported: true, efforts: ["low", "medium", "xhigh"], default: "medium" },
      },
      n_ctx: 131072,
    },
    status: { value: "unloaded" },
  },
  {
    id: "plain",
    name: "Plain",
    architecture: { modality: "text->text", input_modalities: ["text"], output_modalities: ["text"] },
    capabilities: { function_calling: true },
    supported_parameters: ["tools"],
    context_length: 131072,
    meta: { llamaswap: { type: "model" }, n_ctx: 131072 },
    status: { value: "unloaded" },
  },
  {
    // Audio-capable model for the read-audio hook E2E: declares audio input
    // so core's media gate passes audio parts on the "interactions" route.
    id: "listener",
    name: "Listener",
    architecture: { modality: "audio+text->text", input_modalities: ["text", "audio"], output_modalities: ["text"] },
    capabilities: { function_calling: true, audio_transcriptions: true },
    supported_parameters: ["tools", "tool_choice"],
    context_length: 131072,
    meta: { llamaswap: { type: "model" }, n_ctx: 131072 },
    status: { value: "unloaded" },
  },
]

let chatCount = 0

createServer((req, res) => {
  const auth = req.headers.authorization ?? ""
  console.log(req.method, req.url, auth ? "auth:yes" : "auth:NO")
  const send = (code, body) => {
    res.writeHead(code, { "content-type": "application/json" })
    res.end(JSON.stringify(body))
  }
  if (auth !== `Bearer ${KEY}`) return send(401, { error: { message: "unauthorized: invalid or missing API key" } })
  if (req.method === "POST" && req.url?.startsWith("/v1/chat/completions")) {
    let raw = ""
    req.on("data", (c) => (raw += c))
    req.on("end", () => {
      let model = "mock"
      try {
        model = JSON.parse(raw).model ?? model
      } catch {}
      chatCount++
      // CHAT_TOOLCALL=<path>: scripted agent loop for the read-audio hook E2E.
      // Request #1: answer with a `read` tool_call on <path> (the plugin hook
      // must intercept it and transcode to WAV before Read attaches it).
      // Request #2 (tool result follows): dump the raw body to CHAT_DUMP so
      // the test can assert the lowered `input_audio` item, then finish.
      if (process.env.CHAT_TOOLCALL) {
        const chunk = (delta, finish = null) =>
          `data: ${JSON.stringify({
            id: "chatcmpl-mock",
            object: "chat.completion.chunk",
            created: 0,
            model,
            choices: [{ index: 0, delta, finish_reason: finish }],
          })}\n\n`
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
        if (chatCount === 1) {
          res.write(
            chunk({
              role: "assistant",
              tool_calls: [
                {
                  index: 0,
                  id: "call_e2e_1",
                  type: "function",
                  function: { name: "read", arguments: JSON.stringify({ path: process.env.CHAT_TOOLCALL }) },
                },
              ],
            }),
          )
          res.write(chunk({}, "tool_calls"))
        } else {
          if (process.env.CHAT_DUMP) writeFileSync(process.env.CHAT_DUMP, raw)
          res.write(chunk({ role: "assistant", content: "TOOLDONE" }))
          res.write(chunk({}, "stop"))
        }
        res.end("data: [DONE]\n\n")
        return
      }
      // CHAT_MALFORMED=1: HTTP 200 SSE whose frame body is not valid JSON.
      // The stock 2.4.6 protocol raises InvalidProviderOutputError mid-stream
      // (route/framing.js) — a tag OpenCode >= 2.6 core renamed to
      // InvalidOutput. Pre-fix, core's withReason crashes on the foreign tag
      // with "undefined is not an object (evaluating 'Pe.cases[i._tag].fields')".
      if (process.env.CHAT_MALFORMED === "1") {
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
        res.end("data: {oops not json\n\n")
        return
      }
      // CHAT_ERROR=sse: reproduce llama-swap/llama.cpp's shutdown response —
      // HTTP 200, but the "stream" carries only a provider error frame.
      // OpenCode's OpenAIChat protocol must surface "server is shutting down",
      // not the generic "Failed to parse <route> event".
      if (process.env.CHAT_ERROR === "sse") {
        res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
        res.end(
          `data: ${JSON.stringify({ error: { code: 503, message: "server is shutting down", type: "unavailable_error" } })}\n\n`,
        )
        return
      }
      const chunk = (delta, finish = null) =>
        `data: ${JSON.stringify({
          id: "chatcmpl-mock",
          object: "chat.completion.chunk",
          created: 0,
          model,
          choices: [{ index: 0, delta, finish_reason: finish }],
        })}\n\n`
      res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" })
      res.write(chunk({ role: "assistant", content: `PONG from mock (${model})` }))
      res.write(chunk({}, "stop"))
      res.end("data: [DONE]\n\n")
    })
    return
  }
  if (req.url?.startsWith("/v1/models")) return send(200, { data: MODELS })
  if (req.url?.startsWith("/running")) return send(200, { running: [] })
  if (req.url?.startsWith("/api/version")) return send(200, { version: "mock" })
  send(404, { error: { message: "not found" } })
}).listen(PORT, "127.0.0.1", () => console.log(`mock-swap listening on 127.0.0.1:${PORT} (key: ${KEY})`))
