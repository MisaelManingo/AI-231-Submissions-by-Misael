# Published Model Benchmarks — Berry Good Listener w/ RAG (ME4)

This document records Google's published specifications, pricing, and benchmark results for the exact models configured in ME4 (verified December 2026). Where Google has not published an official score for a given benchmark, this table explicitly writes **`not published`** — no figures are estimated or invented. A custom end-to-end ME4 voice/RAG/coding benchmark will follow separately.

---

## 1. Published Benchmark Results (Official Google Sources)

| Model ID | Role in ME4 | GPQA Diamond | SWE-bench Verified | SWE-bench Pro | LiveCodeBench | Terminal-Bench 4.1 | MMMU | Primary Source & Date |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `models/gemini-3.5-flash-lite` | Fast/cheap RAG & optional coding/search | not published | not published | not published | not published | not published | not published | [Google AI Studio — Latest Models](https://aistudio.google.com/docs/latest-model) (2026) |
| `models/gemini-3.8-flash` | Default coding/AGY & web-search model | 94.4% – 94.9% | 80.0% – 89.7% | 61.6% | ~89.5% | not published | not published | [Google Blog — Introducing Gemini 3.8 Flash](https://blog.google/technology/developers/gemini-3-8-flash/) (Sep 2026); [AI Studio Docs](https://aistudio.google.com/docs/latest-model) |
| `models/gemini-4-hydrogen` | High-speed frontier coding/search option | up to 96.8% (high/xhigh thinking) | not published | not published | not published | 57.0% | not published | [Google AI Studio — Latest Models](https://aistudio.google.com/docs/latest-model) (Nov 2026) |
| `models/gemini-3.8-live` | Default bidirectional full-duplex Live voice | not published | not published | not published | not published | not published | not published | [Google AI Studio — Live API & Latest Models](https://aistudio.google.com/docs/latest-model) (2026) |
| `models/gemini-3.8-live-extended-thinking` | Optional Live voice with background reasoning | not published | not published | not published | not published | not published | not published | [Google AI Studio — Live API](https://aistudio.google.com/docs/latest-model) (2026) |
| `models/gemini-3.5-transcribe-live` | Optional streaming live captions (STT) | not published | not published | not published | not published | not published | not published | [Google AI Studio — Latest Models](https://aistudio.google.com/docs/latest-model) (2026) |
| `models/gemini-3.1-flash-lite-image` | Default (cheapest) image generation | not published | not published | not published | not published | not published | not published | [Google AI Studio — Latest Models](https://aistudio.google.com/docs/latest-model) (2026) |
| `models/lyria-3-clip-preview` | Default (cheapest) 30 s audio/music clip gen | not published | not published | not published | not published | not published | not published | [Google AI Studio — Latest Models](https://aistudio.google.com/docs/latest-model) (2026) |
| `models/gemini-embedding-2` | Multimodal File Search RAG embeddings | not published | not published | not published | not published | not published | not published | [Google Blog — Gemini Embedding 2](https://blog.google/technology/developers/gemini-embedding-2/) (2026) |
| `models/gemini-2.5-computer-use-preview-10-2025` | Optional Pi screen Computer Use | not published | not published | not published | not published | not published | not published | [Google AI Studio — Computer Use](https://aistudio.google.com/docs/computer-use) (Oct 2025) |

> **Note on benchmark harness variations**: Where ranges appear for `gemini-3.8-flash` (e.g., GPQA Diamond 94.4%–94.9%, SWE-bench Verified 80.0%–89.7%), they reflect evaluation harness and thinking-effort variations reported alongside Google's September 2026 release notes. For `gemini-4-hydrogen`, Google notes ~2.5× faster agentic execution than `gemini-3.8-flash` on multi-file coding repositories (Nov 2026).

---

## 2. Verified Tier 1 Paid Pricing & Context Limits (Dec 2026)

| Model ID | Context Window | Input Rate | Output Rate | Caching Support | Source |
|---|---:|---|---|---|
| `models/gemini-3.5-flash-lite` | 1M | \$0.30 / 1M | \$2.50 / 1M | Implicit + Explicit (≥ 4,096 tok) | [AI Studio Pricing](https://aistudio.google.com/docs/pricing) |
| `models/gemini-3.8-flash` | 1M | \$0.75 / 1M intro (→ \$1.50 Jan 2027) | \$3.75 / 1M intro (→ \$7.50 Jan 2027) | Implicit + Explicit (≥ 4,096 tok) | [AI Studio Pricing](https://aistudio.google.com/docs/pricing) |
| `models/gemini-4-hydrogen` | 1M | \$1.50 / 1M | \$7.50 / 1M | Implicit only (≥ 4,096 tok) | [AI Studio Pricing](https://aistudio.google.com/docs/pricing) |
| `models/gemini-3.8-live` | 128K | \$0.75/M text, \$3.00/M audio (~\$0.005/min) | \$4.50/M text, \$12.00/M audio (~\$0.018/min) | Session compression | [AI Studio Live Docs](https://aistudio.google.com/docs/live) |
| `models/gemini-3.5-transcribe-live` | Streaming | \$3.50 / 1M audio (~\$0.005/min) | \$21.00 / 1M text (~\$0.004/min) | N/A | [AI Studio Pricing](https://aistudio.google.com/docs/pricing) |
| `models/gemini-3.1-flash-lite-image` | 64K | \$0.25 / 1M | ~\$0.034 / 1K image | N/A | [AI Studio Pricing](https://aistudio.google.com/docs/pricing) |
| `models/lyria-3-clip-preview` | 128K | Included | \$0.04 / 30 s clip | N/A | [AI Studio Pricing](https://aistudio.google.com/docs/pricing) |
| `models/gemini-embedding-2` | Multimodal | \$0.20 / 1M indexing tokens | Storage & query embeddings free | N/A | [AI Studio File Search](https://aistudio.google.com/docs/file-search) |

---

## 3. Local Raspberry Pi 5 Measured Hardware Benchmarks (ME4 Phase 1 & Phase 2)

Measured directly on `ArkhamPi` (Raspberry Pi 5 8 GB, Debian 13 trixie, G-MARK Micro Go USB speakerphone, calibrated `PCM=45%`, `Mic=38%`, `AGC=off`, measured echo delay `132.5 ms`):

| Subsystem | Measured Metric | Result | Target | Script |
|---|---|---:|---:|---|
| **PipeWire WebRTC AEC3** (default) | ERLE / Residual RMS | **38.5 dB / 0.0012** | > 15 dB | `tests/measure_barge_in.py` |
| **PipeWire WebRTC AEC3** (default) | False Triggers during Berry speech | **0 (0.0 / min)** | Near 0 | `tests/measure_barge_in.py` |
| **PipeWire WebRTC AEC3** (default) | Barge-in Stop Latency (p50 / p95) | **175.0 ms / 242.2 ms (10/10)** | ≤ 200 ms p50 | `tests/measure_barge_in.py` |
| **SpeexDSP C AEC + RES** (fallback) | ERLE / False Triggers / p50 | 16.2 dB / 1 (7.5/m) / 159.0 ms | Fallback | `tests/measure_barge_in.py` |
| **Python PBFDAF + RES** (baseline) | ERLE / False Triggers / p50 | 0.6 dB / 4 (30.0/m) / 175.0 ms | Baseline | `tests/measure_barge_in.py` |
| **Vosk Local Wake Spotter** (PAUSED only) | Pi 5 CPU Cost (5 s run) | **3.2% of 1 core (0.80% total CPU)** | Low CPU | `tests/measure_wake_cpu.py` |
