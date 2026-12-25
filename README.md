# DocChat — Chat with your documents

A clean, Claude-like **RAG (Retrieval-Augmented Generation) chatbot** that runs entirely in your browser as a **single HTML file**. Upload a document, ask questions, and get answers grounded in your document with citations.

**Live demo:** https://mahaneslll.github.io/docchat/

## ✨ Features

- **Zero install** — one `index.html` file; open it and it works. No server, no build step.
- **Document upload** — `.txt`, `.md`, `.pdf`, `.csv`, `.json`, or paste text directly.
- **Local RAG** — documents are chunked (~800 characters with overlap) and indexed on your device with a BM25 retriever stored in IndexedDB. Your documents are stored only in your browser; when you ask a question, the matching passages are sent to the AI provider you chose so it can write the answer.
- **Grounded answers with citations** — replies reference the retrieved passages like `[1]`, and you can expand each source to see the exact text used.
- **Free by default** — answers come from a free no-key AI endpoint, with honest rate-limit handling. Optionally add your own OpenRouter, Groq, or Gemini API key in Settings for higher limits (stored only in your browser).
- **Claude-like interface** — warm, minimal design, conversation sidebar, document panel, rounded composer.
- **Light / Dark / System theme** — follows your device by default, remembered across visits.
- **Multilingual answers** — ask in any language; DocChat replies in the same language.
- **Mobile friendly** — responsive layout with a collapsible sidebar.

## 🚀 Quick start

1. Download `index.html` (or clone this repo).
2. Open it in any modern browser.
3. Upload a document or try the built-in sample guide.
4. Ask a question about your document.

That's it — no API key, no account, no installation.

## 🧠 How it works

```
Upload document
      │
      ▼
Chunking (~800 chars, overlapping)
      │
      ▼
BM25 index (IndexedDB, on-device)
      │
Question ──► Retrieve top-k chunks ──► LLM prompt with context ──► Answer + citations
```

- **Retrieval:** BM25 over tokenized chunks, computed locally — no embedding API needed.
- **Generation:** the retrieved passages are injected into the prompt so the model answers from your document, not from memory, and cites its sources.
- **Privacy:** documents and chat history stay in your browser (IndexedDB/localStorage). Only your question and the retrieved passages are sent to the AI provider you choose.

## ⚙️ Settings

- **Provider:** Free (no key) · OpenRouter · Groq · Gemini
- **API key:** optional, stored only in your browser's localStorage
- **Appearance:** System / Light / Dark

## 📄 License

MIT — see [LICENSE](LICENSE).

---

Built by [Mahan Eslahi](https://github.com/mahaneslll) · Also check out [InsightCast AI](https://github.com/mahaneslll/insightcast-ai), an LSTM electricity-forecasting project with honest baseline benchmarking.
