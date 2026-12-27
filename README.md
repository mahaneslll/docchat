# DocChat — Chat with your documents

A clean, Claude-like **RAG (Retrieval-Augmented Generation) chatbot** that is **local-first** and ships as a **single HTML file** (documents are indexed in your browser; answering uses an AI provider, and PDF support lazy-loads pdf.js from a CDN when a PDF is uploaded (each session; the browser cache may help)). Upload a document, ask questions, and get answers grounded in your document with citations.

**Live demo:** https://mahaneslll.github.io/docchat/

## ✨ Features

- **Zero install** — one `index.html` file; open it in a browser. No server or build step. Answering needs an internet connection to the chosen AI provider, and PDF upload lazy-loads pdf.js from a CDN each session.
- **Document upload** — `.txt`, `.md`, `.pdf`, `.csv`, `.json`, or paste text directly.
- **Local RAG** — documents are chunked into passages of about 800 characters (long paragraphs are split with overlap) and stored in your browser's IndexedDB; the BM25 index is built in memory on your device. When you ask a question, your question, the matching passages (with document names and page numbers) — or, if nothing matches, the opening passages of your newest document as a fallback — and recent conversation messages, including previous answers, are sent to the AI provider you chose (the free Pollinations service by default) so it can write the answer.
- **Grounded answers with citations** — replies reference the retrieved passages like `[1]`, and you can expand each source to see the exact text used (with the PDF page number when the source is a PDF). Citations that match no provided source are flagged instead of rendered as source chips, and a cited claim that shares no wording with its passage gets a "check this" warning.
- **Free by default** — answers come from Pollinations, a free no-key AI service, with honest rate-limit handling. Optionally add your own OpenRouter, Groq, or Gemini API key in Settings for higher limits (optional; stored only in this browser (localStorage when available, with an in-memory fallback for the session if storage is blocked)). Note the default OpenRouter model is a paid model.
- **Claude-like interface** — warm, minimal design, conversation sidebar, document panel, rounded composer.
- **Light / Dark / System theme** — follows your device by default, remembered across visits.
- **Multilingual answers** — ask in any language; DocChat asks the model to reply in the same language (how well that works depends on the model; the free default sometimes ignores it).
- **Mobile friendly** — responsive layout with a collapsible sidebar.

## 🚀 Quick start

1. Download `index.html` (or clone this repo).
2. Open it in any modern browser.
3. Try the built-in sample guide, or upload a document. The sample guide is removed automatically when you add your first real document, so it cannot pollute search results.
4. Ask a question about your document.

That's it — no API key, no account, no installation.

## 🧠 How it works

```
Upload document
      │
      ▼
Chunking (~800 chars; overlap for long paragraphs)
      │
      ▼
BM25 index (in memory; chunks stored in IndexedDB)
      │
Question ──► Retrieve top-k chunks ──► LLM prompt with context ──► Answer + citations
```

- **Retrieval:** BM25 over tokenized chunks, computed locally — no embedding API needed.
- **Generation:** the retrieved passages — or, if retrieval finds no match, clearly labeled fallback passages from the opening of the newest document — are sent to the chosen provider with document names, page numbers, the question, and recent conversation messages. The model is instructed to answer from the passages and cite its sources. If the sources do not contain the answer, it should say so first; it may then add a brief general-knowledge answer, clearly separated and without citations.
- **Privacy:** documents and chat history stay in your browser (IndexedDB/localStorage). When you ask a question, your question, the retrieved passages (with document names and page numbers) — or, if retrieval finds no match, the opening passages of your newest document as a fallback — and recent conversation messages, including previous answers, are sent to the AI provider you choose — Pollinations by default, or OpenRouter/Groq/Gemini if you add your own key.

## ⚙️ Settings

- **Provider:** Pollinations (free, no key, default) · OpenRouter (default model is paid) · Groq · Gemini
- **API key:** optional; stored only in this browser (localStorage when available, with an in-memory fallback for the session if storage is blocked)
- **Appearance:** System / Light / Dark

## ⚠️ Limitations

Honest limits of the current design:

- **Retrieval is lexical only.** BM25 matches wording, not meaning: synonyms and paraphrases can miss, and a question in one language over a document in another (e.g. a Persian question on an English PDF) often retrieves nothing. In that case DocChat falls back to the first passages of the newest document, which helps "summarize this" but can answer from only part of a long document. Hybrid embedding retrieval is planned but not implemented.
- **Citation checks are shallow.** Invalid citation numbers are flagged, and a cited claim sharing no content words with its passage is marked for checking — but that overlap check is lexical, is skipped for cross-language answers, and cannot prove a claim is actually supported by its source.
- **PDF support needs the internet when a PDF is uploaded.** pdf.js is lazy-loaded from a CDN in each session (the browser cache may help, but is not guaranteed), so PDF upload may not work offline (the rest of the app does, apart from the LLM call). PDF text extraction is plain text: tables, columns, and layout are flattened.
- **Scale.** Retrieval rescans chunk term frequencies per question; fine for a handful of documents, slow for a large library. There is no server-side index.
- **Answer quality depends on the provider.** The free default endpoint is rate-limited (about one question per 45 seconds) and its model may ignore citation or language instructions more often than a stronger model behind your own API key.

## 🧪 Tests & experiments

- 32 unit tests for chunking, tokenization, BM25 retrieval, citation checks, PDF page numbers, sample-document removal, fallback labeling, settings migration/snapshots, and blocked-storage handling — extracted verbatim from `index.html`, no dependencies:

  ```bash
  node tests/test_core.mjs
  ```

- [`experiments/`](experiments/) — a small-scale Power of Noise (SIGIR 2024) study: in a Python replica of DocChat's BM25 retriever, an answer-token-different distractor (two tokens for person-name answers) reached the top-3 in all 12 cases; in separate oracle-fed generation tests (passages handed to the model directly, not retrieved — the two halves were measured separately, not end to end), committed answers collapsed (11–12/12 without a distractor → 2/12 with one in the auditable 2026-12-27 run) while exact-match stayed high (11–12/12). Raw results, reproduction steps, and limitations included. The model never committed to the distractor alone (0/12); a paired exact McNemar test on committed answers gives p ≈ 0.004.

## 📄 License

MIT — see [LICENSE](LICENSE).

---

Built by [Mahan Eslahi](https://github.com/mahaneslll) · Also check out [InsightCast AI](https://github.com/mahaneslll/insightcast-ai), an LSTM electricity-forecasting project with honest baseline benchmarking.
