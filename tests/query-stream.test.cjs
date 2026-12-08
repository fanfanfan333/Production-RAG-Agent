const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");

// Run the actual TypeScript modules without adding a test framework.
function loadTs(file) {
  const module = { exports: {} };
  const code = ts.transpileModule(fs.readFileSync(file, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS },
  }).outputText;
  const localRequire = (name) => name.startsWith("@/")
    ? loadTs(path.resolve(__dirname, "..", name.slice(2) + ".ts"))
    : require(name);
  vm.runInThisContext(`(function(require, module, exports) {${code}\n})`)(localRequire, module, module.exports);
  return module.exports;
}

const { streamQuery } = loadTs(path.resolve(__dirname, "../lib/api/query.ts"));
const { getStreamApiBase } = loadTs(path.resolve(__dirname, "../lib/api/client.ts"));

test("streaming uses the same-origin proxy by default", () => {
  assert.equal(getStreamApiBase(), process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "/api");
});

async function runStream(t, content, split = false, onError = (error) => { throw error; }) {
  const original = global.fetch;
  t.after(() => { global.fetch = original; });
  const bytes = new TextEncoder().encode(content);
  global.fetch = async () => new Response(new ReadableStream({
    start(controller) {
      if (split) for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
      else controller.enqueue(bytes);
      controller.close();
    },
  }), { headers: { "content-type": "text/event-stream" } });
  const received = { tokens: [], done: [] };
  const promise = streamQuery({
    query: "question",
    onToken: (token) => received.tokens.push(token),
    onSources: () => {},
    onDone: (id) => received.done.push(id),
    onError,
  });
  return { promise, received };
}

test("truncated answers cannot be marked complete", async (t) => {
  const { promise, received } = await runStream(t, 'data: {"type":"token","content":"partial"}\n\n');
  await assert.rejects(promise, /中断/);
  assert.deepEqual(received.done, []);
  assert.deepEqual(received.tokens, ["partial"]);
});

test("UTF-8 byte splits and CRLF preserve answer and conversation ID", async (t) => {
  const { promise, received } = await runStream(t,
    'data: {"type":"token","content":"营业收入"}\r\n\r\ndata: {"type":"done","conversation_id":"c1"}\r\n\r\ndata: [DONE]\r\n', true);
  await promise;
  assert.deepEqual(received.tokens, ["营业收入"]);
  assert.deepEqual(received.done, ["c1"]);
});

test("completion marker without trailing newline is accepted", async (t) => {
  const { promise, received } = await runStream(t, "data: [DONE]");
  await promise;
  assert.equal(received.done.length, 1);
});

test("an error followed by the wire terminator never completes the failed answer", async (t) => {
  const errors = [];
  const { promise, received } = await runStream(t,
    'data: {"type":"chunk","content":"部分"}\n\ndata: {"type":"error","message":"模型不可用"}\n\ndata: [DONE]\n\n',
    true, (error) => errors.push(error.message));
  await promise;
  assert.deepEqual(received.tokens, ["部分"]);
  assert.deepEqual(received.done, []);
  assert.deepEqual(errors, ["模型不可用"]);
});

test("do not dispatch buffered data after stop or after success", async (t) => {
  const abort = new AbortController();
  const original = global.fetch;
  t.after(() => { global.fetch = original; });
  const bytes = new TextEncoder().encode(
    'data: {"type":"chunk","content":"首块"}\n\ndata: {"type":"chunk","content":"旧块"}\n\ndata: [DONE]\n\n');
  global.fetch = async () => new Response(new ReadableStream({
    start(controller) {
      controller.enqueue(bytes);
      controller.close();
    },
  }), { headers: { "content-type": "text/event-stream" } });
  const events = [];
  await streamQuery({
    query: "question", signal: abort.signal,
    onToken(token) { events.push(token); abort.abort(); },
    onSources() {}, onDone() { events.push("done"); }, onError() {},
  });
  assert.deepEqual(events, ["首块"]);
});

test("success stops processing any stale data bundled after the terminal event", async (t) => {
  const { promise, received } = await runStream(t,
    'data: {"type":"done","conversation_id":"c1"}\n\ndata: {"type":"chunk","content":"旧块"}\n\ndata: [DONE]\n\n');
  await promise;
  assert.deepEqual(received.tokens, []);
  assert.deepEqual(received.done, ["c1"]);
});

test("a failure thrown by the caller is not converted into answer text", async (t) => {
  const { promise, received } = await runStream(t,
    'data: {"type":"error","message":"模型不可用"}\n\ndata: [DONE]\n\n');
  await assert.rejects(promise, /模型不可用/);
  assert.deepEqual(received.tokens, []);
  assert.deepEqual(received.done, []);
});

test("history playback keeps a refusal and its unused-source status together", () => {
  const { normalizeTurnMeta } = loadTs(path.resolve(__dirname, "../lib/api/normalize.ts"));
  const { restoreChatMessages } = loadTs(path.resolve(__dirname, "../lib/chat-history.ts"));
  const [message] = restoreChatMessages([
    {
      role: "assistant",
      content: "原文未给出。",
      ...normalizeTurnMeta({
        answer_status: { refused: true, sources_used: false, note: "来源未采用" },
        sources: [{ document_id: "abc", filename: "notes.txt" }],
      }),
    },
  ], () => "restored-1");
  assert.equal(message.id, "restored-1");
  assert.equal(message.sources.length, 1);
  assert.deepEqual(message.answerStatus, { refused: true, sourcesUsed: false, note: "来源未采用" });
});
