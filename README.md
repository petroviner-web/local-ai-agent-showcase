<h1 align="center">Local AI Agent</h1>

<p align="center">
  <b>A private AI assistant that runs entirely on a laptop: it reads your documents, code, web pages and recordings, and answers questions about them with cited sources. No cloud AI service, no data leaves the machine.</b><br/>
  Python · FastAPI · Docker Compose · Ollama (Qwen3 4B, BGE-M3) · Qdrant · faster-whisper · CUDA · HIP (ROCm) · Model Context Protocol
</p>

> **Note:** this repository is a project showcase. It holds the architecture, progress and measured results only. The source code is private and is available on request for interviews.

---

## In short

You drop in PDFs, Word files, notes, source code, web pages or audio/video. The agent splits them into pieces, turns each piece into a vector and stores it in a vector database. When you ask a question (typed or spoken, in Serbian or English), it finds the most relevant pieces and the local language model answers from them, citing `[1]`, `[2]`… with links to the exact source.

It is built to be **explainable**: no LangChain or LlamaIndex. The agent talks to Ollama, Qdrant and Whisper over their plain HTTP APIs, so every step (chunking, retrieval, prompt, tool call) is visible in about 3,000 lines of own code.

It runs on a modest gaming laptop: **GTX 1650 with 4 GB VRAM, 16 GB RAM, Ryzen 5 3550H**. The chat model, the embedding model and Whisper share that 4 GB GPU.

## Architecture

```mermaid
flowchart LR
    B["Browser<br/>chat · Knowledge tab · mic"] <-->|"HTTP, streamed answers"| A
    M["MCP clients<br/>Claude Code, VS Code…"] <-->|"Streamable HTTP /mcp"| A
    F[("Files, folders (read-only),<br/>web pages, audio/video")] --> A

    subgraph DC["Docker Compose · every port bound to 127.0.0.1"]
        A["agent<br/>FastAPI, Python<br/>ingestion · retrieval · RAG · agent loop · eval"]
        O["ollama<br/>Qwen3 4B chat + BGE-M3 embeddings<br/>on the GPU"]
        Q["qdrant<br/>vector database"]
        W["whisper<br/>faster-whisper large-v3-turbo<br/>int8 on the GPU"]
    end

    A -->|"embed, generate"| O
    A -->|"store, search vectors"| Q
    A -->|"transcribe"| W
```

| Container | Role |
|-----------|------|
| `agent` | Own code: ingestion, chunking, retrieval, RAG prompt, tool-calling loop, web UI, MCP server, evaluation runner |
| `ollama` | Runs the chat model (Qwen3 4B Instruct, optional "thinking" Qwen3 4B) and the multilingual embedding model BGE-M3 |
| `qdrant` | Stores the vectors and payloads (source, page, heading, timestamps) |
| `whisper` | Speech-to-text for audio/video files and voice questions |
| `gpu` (profile) | Side module: hand-written CUDA vector search, ported to HIP |

### How a question is answered

```mermaid
flowchart LR
    Q["Question"] --> E["Embed with BGE-M3"]
    E --> S["Search Qdrant<br/>top-k, score ≥ 0.40"]
    S --> P["Fit chunks into the<br/>context budget"]
    P --> L["Qwen3 answers<br/>with [n] citations"]
    L --> U["Streamed to the browser<br/>with expandable sources"]
```

In **agent** mode the model can instead call tools in a loop: `search_documents`, a safe AST-based `calculator`, `current_datetime` and `list_sources`. Each step is shown above the answer.

## How far it is

| Phase | Status | What it added |
|-------|--------|---------------|
| 0–1 Skeleton & models | ✅ | Docker Compose with GPU passthrough, health check, streamed chat, model picker (instruct vs thinking) |
| 2 Ingestion | ✅ | PDF, Word, Markdown, source code, web pages → structure-aware chunks → BGE-M3 → Qdrant; content-hash skipping, secret filtering, background jobs, cross-lingual test search |
| 3 RAG chat | ✅ | Retrieval with score threshold, follow-up aware queries, answers citing `[1]`, `[2]`…; GPU memory split so the embedding and chat models stay loaded together on 4 GB |
| GPU module | ✅ | Vector search as a CUDA kernel (naive vs warp-per-row), ported to **HIP** with hipify and manual warp-size fixes, run through HIP's NVIDIA backend |
| 4 Agent | ✅ | Tool-calling loop; measured where the small model picked the wrong tool and fixed it (few-shot rules, relevance-gated first search, date in system prompt) |
| 5 Evaluation | ✅ | Fixed question set and runner: accuracy, retrieval hit@k / MRR, tool choice, fake citations, latency |
| 6 Speech | ✅ | Whisper service: audio/video indexed with timestamps (`meeting.wav @ 0:32–0:55`), 🎤 voice questions |
| 7 MCP server | ✅ | Knowledge base exposed to other AI apps over the Model Context Protocol; read-only by default |
| Next | ⏳ | User-written test questions, spoken answers (local TTS) |
| Optional | ⏳ | LoRA fine-tune on a free cloud GPU, served back through Ollama |

## Measured results

**Answer quality** (fixed 26-question set, same model in all three modes):

| Mode | Correct |
|------|---------|
| Model alone | 27% |
| RAG | 85% |
| Agent with tools | **26 / 26** |

On questions about the user's own documents: 6% without retrieval → 100% with it. Retrieval hit@1: 94%.

After adding speech the set grew to 30 questions (including audio): agent **29/30**, document questions still 16/16. Audio questions went from 1/4 to 4/4 after splitting transcripts into smaller chunks.

The evaluation also found two real bugs, both fixed and re-measured: long code chunks overflowing the 4096-token context, and the small model writing tool calls as plain text instead of calling them.

**GPU vector search** (`gpu/` module, 100 000 vectors × 1024 dimensions):

- warp-per-row kernel **26× faster** than one CPU core, same top-5 results as the CPU
- about **117 GB/s** effective memory bandwidth on the GTX 1650
- HIP port runs at the same speed as the CUDA original

**Speed:** about 14 tokens/s for the chat model at 82% GPU offload; a spoken question is transcribed in about 3.5 s once Whisper is loaded.

## What was added, in order

| Date | Change |
|------|--------|
| 2026-12-06 | Project skeleton: Docker Compose (Ollama, Qdrant, agent), health check |
| 2026-12-07 | Streamed chat with model picker |
| 2026-12-07 | Ingestion of PDF, Word, Markdown, code and web pages; Knowledge tab with test search |
| 2026-12-07 | RAG answers with cited sources; both models kept on the 4 GB GPU |
| 2026-12-07 | GPU module: CUDA vector-search kernels ported to HIP (ROCm 6.4), benchmark against CPU |
| 2026-12-07 | Agent with tool calling and a mode picker (chat / RAG / agent) |
| 2026-12-08 | Evaluation set and runner; fixes found by it (context budget, text tool calls) |
| 2026-12-08 | Speech: Whisper service, audio/video ingestion with timestamps, mic button |
| 2026-12-10 | Evaluation saves after every answer and can resume; results after Whisper |
| 2026-12-10 | MCP server with read-only tools: `search_knowledge`, `ask_local_agent`, `list_sources`, `transcribe` |
| 2026-12-10 | Opt-in MCP write tools: `index_url` (public pages only, SSRF-checked), `index_folder`, `add_note`, `index_status`; no deleting over MCP |

## Privacy and security

- Every port is bound to `127.0.0.1`: nothing is reachable from other devices.
- Project folders are mounted read-only; a `.noindex` marker keeps a folder out of the index.
- Secrets (keys, tokens) are filtered out during ingestion.
- MCP: private sources can be hidden from cloud AI clients (`MCP_EXCLUDE`); write tools are off by default; `index_url` rejects private and loopback addresses; DNS-rebinding protection is on.

## Models and licences

| Component | Licence |
|-----------|---------|
| Ollama | MIT |
| Qdrant | Apache 2.0 |
| Qwen3 4B Instruct / Thinking | Apache 2.0 |
| BGE-M3 | MIT |
| faster-whisper, Whisper large-v3-turbo weights | MIT |
| FastAPI, Pydantic, HTTPX, pypdf, python-docx, trafilatura | MIT / BSD / Apache 2.0 |
| MCP Python SDK | MIT |
| HIP, hipcc, hipify (ROCm 6.4) | MIT |
| nvidia/cuda base image, cuBLAS / cuDNN | NVIDIA licences |

---

Author: Stefan Petrović · [github.com/petroviner-web](https://github.com/petroviner-web)
