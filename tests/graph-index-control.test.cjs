const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");

test("opening a document reads the saved graph index state without starting a job", async () => {
  const code = ts.transpileModule(
    fs.readFileSync("components/documents/graph-index-control.tsx", "utf8"),
    { compilerOptions: { module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } }
  ).outputText;
  const effects = [];
  const calls = [];
  const states = [];
  const modules = {
    react: {
      useState: (initial) => [initial, (value) => states.push(value)],
      useRef: (current) => ({ current }),
      useEffect: (effect) => effects.push(effect),
    },
    "react/jsx-runtime": { jsx: () => null, jsxs: () => null },
    "@/components/ui/button": { Button: () => null },
    "@/lib/api/client": {
      apiFetch: async (path, init) => {
        calls.push([path, init?.method ?? "GET"]);
        return { status: "completed", cursor: 2, total: 2 };
      },
    },
  };
  const module = { exports: {} };
  new Function("require", "exports", code)((name) => modules[name], module.exports);
  module.exports.GraphIndexControl({ documentId: "doc-1" });
  effects.forEach((effect) => effect());
  await new Promise(setImmediate);
  assert.deepEqual(calls, [["/documents/doc-1/graph-index", "GET"]]);
  assert.ok(states.includes("已完成 2/2"));
});
