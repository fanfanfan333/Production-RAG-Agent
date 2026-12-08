const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");

test("a missing Ollama model is distinct from an unreachable backend", () => {
  const code = ts.transpileModule(fs.readFileSync("lib/api/normalize.ts", "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS },
  }).outputText;
  const exports = {};
  new Function("require", "exports", code)(require, exports);
  const health = exports.normalizeHealth({
    status: "degraded", ollama: "model_missing", postgres: "connected", qdrant: "connected",
  });
  assert.equal(health.status, "degraded");
  assert.equal(health.ollama, "model_missing");
  assert.equal(health.backend, "connected");
});
