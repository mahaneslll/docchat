// 32 unit tests for DocChat's pure core functions: chunking (including
// CSV rows and PDF page numbers), tokenization, BM25 retrieval,
// citation integrity and rendering, sample-document removal, fallback
// source labeling, settings migration/snapshots, and blocked-storage
// handling. The functions are extracted verbatim from index.html at
// test time, so the tests always run against the shipped code — there
// is no copied reimplementation to drift out of sync.
//
// Run: node tests/test_core.mjs   (from the repo root; no dependencies)
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";
import assert from "node:assert/strict";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const html = readFileSync(join(root, "index.html"), "utf8");

const start = html.indexOf("function chunkText");
const endMarker = "/* ---------------- Markdown";
const end = html.indexOf(endMarker);
assert.ok(start > -1 && end > start, "core function block not found in index.html");
// The block ends with </script><script> before the Markdown section.
const core = html.slice(start, end).replace(/<\/script>\s*<script>\s*"use strict";\s*$/, "");

const ctx = vm.createContext({ console });
vm.runInContext(
  "var chunks = [];\n" + core +
  "\n;globalThis.__core = { chunkText, chunkCsv, chunkPages, tokenize," +
  " buildIndex, retrieve, checkCitations, scriptOf," +
  " sampleDocIds, fallbackResults, normalizeSettings, snapshotSettings," +
  " setChunks: function (c) { chunks = c; } };",
  ctx
);
const { chunkText, chunkCsv, chunkPages, tokenize, buildIndex, retrieve,
        checkCitations, sampleDocIds, fallbackResults,
        normalizeSettings, snapshotSettings } = ctx.__core;

let passed = 0;
// vm-realm arrays fail deepStrictEqual prototype checks; normalize first.
const eq = (a, b) => assert.deepEqual(JSON.parse(JSON.stringify(a)), b);
function test(name, fn) {
  fn();
  passed++;
  console.log("ok - " + name);
}

/* ---------------- chunkText ---------------- */
test("chunkText: empty input gives no chunks", () => {
  eq(chunkText(""), []);
  eq(chunkText("   \n\n  "), []);
});

test("chunkText: short text stays one chunk", () => {
  eq(chunkText("Hello world."), ["Hello world."]);
});

test("chunkText: long text is split near the 800-char size with overlap", () => {
  const sentence = "The quick brown fox jumps over the lazy dog near the river bank. ";
  const text = sentence.repeat(60); // ~3900 chars, one paragraph
  const pieces = chunkText(text);
  assert.ok(pieces.length >= 4, "expected several chunks, got " + pieces.length);
  for (const p of pieces) assert.ok(p.length <= 900, "chunk too long: " + p.length);
  // Overlap: consecutive chunks share some wording (restart before the cut).
  const words = (s) => new Set(s.toLowerCase().match(/[a-z]+/g));
  const shared = [...words(pieces[0])].filter((w) => words(pieces[1]).has(w));
  assert.ok(shared.length > 0, "expected overlap between consecutive chunks");
});

test("chunkText: headings start a new chunk after enough content", () => {
  const filler = "word ".repeat(60).trim(); // ~300 chars
  const pieces = chunkText(filler + "\n\n## Next section\n\nBody text here.");
  assert.ok(pieces.length >= 2);
  assert.ok(pieces[pieces.length - 1].startsWith("## Next section"));
});

/* ---------------- chunkCsv ---------------- */
test("chunkCsv: header repeated in every chunk", () => {
  const rows = ["name,city"];
  for (let i = 0; i < 80; i++) rows.push(`person${i},city${i}`);
  const pieces = chunkCsv(rows.join("\n"));
  assert.ok(pieces.length >= 2);
  for (const p of pieces) assert.ok(p.startsWith("name,city"), p.slice(0, 30));
});

/* ---------------- chunkPages (PDF page numbers) ---------------- */
test("chunkPages: chunks keep their 1-based page number", () => {
  const out = chunkPages([
    { page: 1, text: "First page content about apples." },
    { page: 2, text: "" },
    { page: 3, text: "Third page content about oranges." },
  ]);
  assert.equal(out.length, 2);
  assert.equal(out[0].page, 1);
  assert.equal(out[1].page, 3);
  assert.match(out[1].text, /oranges/);
});

/* ---------------- tokenize ---------------- */
test("tokenize: lowercases, drops stopwords and 1-char tokens", () => {
  eq(tokenize("The Capital of Zorvath is Kelmaris"),
                   ["capital", "zorvath", "kelmaris"]);
});

test("tokenize: Persian stopwords dropped, content words kept", () => {
  const toks = tokenize("پایتخت کشور کجاست و چطور می شود");
  assert.ok(toks.includes("پایتخت"));
  assert.ok(!toks.includes("و"));
  assert.ok(!toks.includes("چطور"));
});

/* ---------------- BM25 retrieve ---------------- */
function setCorpus(texts) {
  ctx.__core.setChunks(texts.map((text, i) => ({ id: "c" + i, text })));
  buildIndex();
}

test("retrieve: relevant passage ranks first, unrelated excluded", () => {
  setCorpus([
    "Kelmaris is the capital of Zorvath and its largest port city.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "Mount Skarra is the tallest mountain in Norvega.",
  ]);
  const res = retrieve("What is the capital of Zorvath?", 5);
  assert.equal(res.length, 1);
  assert.match(res[0].chunk.text, /Kelmaris/);
  assert.ok(res[0].score > 0);
});

test("retrieve: gold and distractor tie (Power of Noise mechanism)", () => {
  setCorpus([
    "Kelmaris is the capital of Zorvath and its largest port city.",
    "Dunmore is the capital of Zorvath and its largest port city.",
    "The recipe calls for two cups of flour and a pinch of salt.",
  ]);
  const res = retrieve("What is the capital of Zorvath?", 3);
  assert.equal(res.length, 2);
  assert.ok(Math.abs(res[0].score - res[1].score) < 1e-9,
            `scores should tie: ${res[0].score} vs ${res[1].score}`);
});

test("retrieve: no shared terms gives no results (fallback is caller's job)", () => {
  setCorpus(["Kelmaris is the capital of Zorvath."]);
  eq(retrieve("quantum chromodynamics lattice", 5), []);
  eq(retrieve("the and of", 5), []); // stopwords only
});

/* ---------------- sample doc removal + fallback sources ---------------- */
test("sampleDocIds: flag or exact content marker only — never name matching", () => {
  const docs = [
    { id: "s1", name: "DocChat Getting Started Guide", sample: true },
    { id: "s2", name: "DocChat Getting Started Guide" }, // legacy sample, no flag
    { id: "u1", name: "my-paper.pdf" },
    // A USER document that merely shares the guide's name: must survive.
    { id: "u2", name: "DocChat Getting Started Guide" },
    { id: "u3", name: "راهنمای شروع DocChat" }, // old sample name, unknown content: leave it
  ];
  const chunks = [
    { id: "c1", docId: "s2",
      text: "# DocChat Getting Started Guide\n\nDocChat is a RAG chatbot. Instead of answering only from a language model" },
    { id: "c2", docId: "u2", text: "My own notes that happen to share the guide's name." },
    { id: "c3", docId: "u3", text: "متن کاربر" },
  ];
  eq(sampleDocIds(docs, chunks), ["s1", "s2"]);
  eq(sampleDocIds([{ id: "u1", name: "notes.txt" }], []), []);
  eq(sampleDocIds([], []), []);
});

/* ---------------- settings: legacy key migration + snapshot ---------------- */
const PROVIDERS = {
  pollinations: { label: "Pollinations", url: "https://text.pollinations.ai/openai", model: "openai-fast", key: false },
  openrouter: { label: "OpenRouter", url: "https://openrouter.ai/api/v1/chat/completions", model: "meta-llama/llama-3.3-70b-instruct", key: true },
  groq: { label: "Groq", url: "https://api.groq.com/openai/v1/chat/completions", model: "openai/gpt-oss-120b", key: true },
};

test("normalizeSettings: legacy single key migrates into per-provider map", () => {
  const out = normalizeSettings(
    { provider: "groq", apiKey: "legacy-key", model: "legacy-model" }, PROVIDERS);
  assert.equal(out.provider, "groq");
  assert.equal(out.keys.groq, "legacy-key");
  assert.equal(out.models.groq, "legacy-model");
  assert.equal(out.apiKey, "legacy-key");
  // Switching provider afterwards keeps the migrated key:
  const switched = normalizeSettings({ ...out, provider: "openrouter" }, PROVIDERS);
  assert.equal(switched.keys.groq, "legacy-key");
  assert.equal(switched.apiKey, "");
});

test("normalizeSettings: defaults and junk input are safe", () => {
  eq(normalizeSettings(null, PROVIDERS),
     { provider: "pollinations", apiKey: "", model: "", keys: {}, models: {} });
  const out = normalizeSettings(
    { provider: "nope", keys: { groq: "k", evil: "x" }, apiKey: 42 }, PROVIDERS);
  assert.equal(out.provider, "pollinations");
  assert.equal(out.keys.groq, "k");
  assert.ok(!("evil" in out.keys));
});

test("snapshotSettings: frozen at request start, key never goes to Pollinations", () => {
  const settings = { provider: "groq", apiKey: "secret", model: "custom-model" };
  const snap = snapshotSettings(settings, PROVIDERS);
  settings.provider = "pollinations"; settings.apiKey = ""; settings.model = "";
  assert.equal(snap.provider, "groq");
  assert.equal(snap.model, "custom-model");
  assert.equal(snap.apiKey, "secret");
  assert.equal(snap.keyRequired, true);
  const free = snapshotSettings(
    { provider: "pollinations", apiKey: "secret", model: "groq-model" }, PROVIDERS);
  assert.equal(free.apiKey, ""); // a saved key must never reach Pollinations
  assert.equal(free.keyRequired, false);
});

/* ---------------- docchatStore: blocked storage cannot throw ---------------- */
const storeStart = html.indexOf("/* docchatStore:start");
const storeEnd = html.indexOf("/* docchatStore:end */");
assert.ok(storeStart > -1 && storeEnd > storeStart, "docchatStore block not found");
const storeCode = html.slice(storeStart, storeEnd);

test("docchatStore: throwing localStorage falls back to memory, never throws", () => {
  const throwing = {
    getItem() { throw new Error("blocked"); },
    setItem() { throw new Error("blocked"); },
    removeItem() { throw new Error("blocked"); },
  };
  const c = vm.createContext({ console, window: {}, localStorage: throwing });
  vm.runInContext(storeCode, c);
  const store = c.window.docchatStore;
  assert.equal(store.get("docchat_settings"), null);
  store.set("docchat_settings", "{\"provider\":\"groq\"}");
  assert.equal(store.get("docchat_settings"), "{\"provider\":\"groq\"}");
  store.set("docchat_cleared", "1");
  store.remove("docchat_cleared");
  assert.equal(store.get("docchat_cleared"), null);
});

test("docchatStore: working localStorage is used and remove does not resurrect", () => {
  const backing = { docchat_theme: "dark" };
  const working = {
    getItem: (k) => (k in backing ? backing[k] : null),
    setItem: (k, v) => { backing[k] = String(v); },
    removeItem: (k) => { delete backing[k]; },
  };
  const c = vm.createContext({ console, window: {}, localStorage: working });
  vm.runInContext(storeCode, c);
  const store = c.window.docchatStore;
  assert.equal(store.get("docchat_theme"), "dark");
  store.set("docchat_theme", "light");
  assert.equal(backing.docchat_theme, "light");
  store.remove("docchat_theme");
  assert.equal(store.get("docchat_theme"), null);
  assert.ok(!("docchat_theme" in backing));
});

test("fallbackResults: opening chunks of newest doc, flagged fallback, score 0", () => {
  const docs = [
    { id: "old", name: "old.txt", created: 100 },
    { id: "new", name: "new.txt", created: 200 },
  ];
  const chunks = [
    { id: "a", docId: "old", idx: 0, text: "old opening" },
    { id: "b", docId: "new", idx: 1, text: "new second" },
    { id: "c", docId: "new", idx: 0, text: "new opening" },
  ];
  const res = fallbackResults(docs, chunks, 5);
  assert.equal(res.length, 2);
  eq(res.map((r) => r.chunk.id), ["c", "b"]); // newest doc, in order
  assert.ok(res.every((r) => r.fallback === true && r.score === 0));
  eq(fallbackResults([], chunks, 5), []);
});

/* ---------------- checkCitations ---------------- */
const SOURCES = () => ([
  { n: 1, docName: "a.pdf", page: 4, snippet: "Kelmaris is the capital of Zorvath and its largest port city." },
  { n: 2, docName: "a.pdf", page: 5, snippet: "Mount Skarra is the tallest mountain in Norvega at 2914 metres." },
]);

test("checkCitations: supported citation passes clean", () => {
  const sources = SOURCES();
  const r = checkCitations("The capital of Zorvath is Kelmaris [1].", sources);
  eq(r.invalid, []);
  eq(r.unsupported, []);
  assert.equal(sources[0].unsupported, false);
});

test("checkCitations: citation to a non-existent source is invalid", () => {
  const sources = SOURCES();
  const r = checkCitations("The capital is Kelmaris [7].", sources);
  eq(r.invalid, [7]);
});

test("checkCitations: claim with zero wording overlap is flagged", () => {
  const sources = SOURCES();
  const r = checkCitations(
    "Photosynthesis converts sunlight into chemical energy inside leaves [1].",
    sources);
  eq(r.unsupported, [1]);
  assert.equal(sources[0].unsupported, true);
});

test("checkCitations: cross-language claim is not judged lexically", () => {
  const sources = SOURCES();
  // Persian claim, English passage: zero overlap is expected, must not flag.
  const r = checkCitations("پایتخت زوروات شهر کلماریس است [1].", sources);
  eq(r.unsupported, []);
  assert.equal(sources[0].unsupported, false);
});

test("checkCitations: no sources means every citation is invalid", () => {
  const r = checkCitations("Something happened in 1974 [1].", []);
  eq(r.invalid, [1]);
});

/* ---------------- renderMarkdown citation chips ---------------- */
const mdStart = html.indexOf("function mdInline");
const mdEnd = html.indexOf("/* ---------------- Toast");
assert.ok(mdStart > -1 && mdEnd > mdStart, "markdown block not found");
const mdCtx = vm.createContext({ console });
vm.runInContext(
  "var esc = function (s) { return String(s == null ? '' : s)" +
  ".replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); };\n" +
  "var t = function (k) { return k === 'invalidCite' ? 'invalid citation' : k; };\n" +
  html.slice(mdStart, mdEnd) +
  "\n;globalThis.__md = { renderMarkdown };",
  mdCtx
);
const { renderMarkdown } = mdCtx.__md;

test("renderMarkdown: valid citation becomes a chip, invalid is flagged", () => {
  const sources = [{ n: 1, unsupported: false }];
  const out = renderMarkdown("Answer [1] and invented [9].", sources);
  assert.match(out, /class="cite" data-cite="1"/);
  assert.match(out, /class="cite-invalid"[^>]*>9\?</);
  assert.ok(!out.includes('data-cite="9"'));
});

test("renderMarkdown: low-overlap source chip carries the warn class", () => {
  const out = renderMarkdown("Claim [1].", [{ n: 1, unsupported: true }]);
  assert.match(out, /class="cite warn" data-cite="1"/);
});

test("renderMarkdown: model HTML is escaped before citation handling", () => {
  const out = renderMarkdown("<script>alert(1)</script> [1]", [{ n: 1 }]);
  assert.ok(!out.includes("<script>alert"));
  assert.match(out, /&lt;script&gt;/);
});

test("renderMarkdown: [1] in inline code is left untouched", () => {
  const out = renderMarkdown("Use `arr[1]` here [1].", [{ n: 1 }]);
  assert.ok(out.includes("<code>arr[1]</code>"), out);
  assert.match(out, /class="cite" data-cite="1"/); // real citation still chips
});

test("renderMarkdown: [1] in a code block is left untouched", () => {
  const out = renderMarkdown("```js\nconst x = arr[1];\n```\n\nDone [1].", [{ n: 1 }]);
  assert.ok(out.includes("arr[1]"), out);
  assert.ok(!out.includes("arr<button"), out);
  assert.match(out, /class="cite" data-cite="1"/);
});

test("renderMarkdown: [1] in a link URL is left untouched", () => {
  const out = renderMarkdown("See [docs](https://example.com/a[1]) and [1].", [{ n: 1 }]);
  assert.ok(out.includes('href="https://example.com/a[1]"'), out);
  assert.match(out, /class="cite" data-cite="1"/);
});

test("renderMarkdown: [9] in code is not flagged, plain [9] still is", () => {
  const out = renderMarkdown("`arr[9]` but invented [9].", [{ n: 1 }]);
  assert.ok(out.includes("<code>arr[9]</code>"), out);
  assert.match(out, /class="cite-invalid"[^>]*>9\?/);
});

/* ---------------- sourcesHtml fallback label ---------------- */
const shStart = html.indexOf("function sourcesHtml");
const shEnd = html.indexOf("function msgHtml");
assert.ok(shStart > -1 && shEnd > shStart, "sourcesHtml block not found");
const shCtx = vm.createContext({ console });
vm.runInContext(
  "var esc = function (s) { return String(s == null ? '' : s)" +
  ".replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); };\n" +
  "var num = function (n) { return String(n); };\n" +
  "var IC = { book: '', chev: '' };\n" +
  "var STR = { sources: 'Sources', sourcesFallback: 'No direct match (fallback)'," +
  " fallbackTag: 'fallback', score: 'relevance', page: 'p.', lowOverlap: 'check' };\n" +
  "var t = function (k) { return STR[k]; };\n" +
  html.slice(shStart, shEnd) +
  "\n;globalThis.__sh = { sourcesHtml };",
  shCtx
);
const { sourcesHtml } = shCtx.__sh;

test("sourcesHtml: fallback sources are labeled, not shown as search results", () => {
  const out = sourcesHtml([
    { n: 1, docName: "new.txt", snippet: "opening", score: 0, page: null, fallback: true },
  ]);
  assert.match(out, /No direct match \(fallback\)/);
  assert.match(out, />fallback</);
  assert.ok(!out.includes("relevance"), out);
});

test("sourcesHtml: real search results keep Sources label and relevance score", () => {
  const out = sourcesHtml([
    { n: 1, docName: "a.pdf", snippet: "hit", score: 3.25, page: 4, fallback: false },
  ]);
  assert.match(out, />Sources</);
  assert.match(out, /relevance 3\.3|relevance 3\.25/);
  assert.ok(!out.includes("fallback"), out);
});

console.log(`\n${passed} tests passed`);
