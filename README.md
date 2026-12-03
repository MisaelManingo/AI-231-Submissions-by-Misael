# AI 231 Submissions by Misael Maningo

This repository contains Machine Exercises, projects, and assignments for **AI 231: Advanced Deep Learning** by **Misael Maningo**.

---

## 📂 Repository Structure

| Directory | Topic / Machine Exercise | Key Technologies | Agent Used | Status |
|---|---|---|---|---|
| [`ME1 - Einops/Einsum`](./ME1%20-%20Einops/Einsum/) | Custom 3-Layer CNN for MNIST Classification | PyTorch, `einops`, `torch.einsum`, First-Principles CNN | Antigravity w/ Google Flash 3.8 | Completed (Test Acc: 98.99%) |
| [`ME2 - Voice Command Model`](./ME2%20-%20Voice%20Command%20Model/) | On-Device Tiny Voice Command & Personalized Wake Word Spotter on Raspberry Pi 5 | BC-ResNet-1, RobustWakeNet, ONNX Runtime INT8, Pure NumPy DSP, 20-Class Acoustic Intent & OOS Rejection | Antigravity w/ Google Flash 3.8 | Completed (Test Acc: 83.62% ± 0.18%, FAR: 4.97%) |
| [`ME3 - Full-duplex Agent`](./ME3%20-%20Full-duplex%20Agent/) | Full-Duplex Voice-Enabled AI Agent ("Berry") on Raspberry Pi 5 with fullscreen GUI | Pipecat, Gemini 3.8 Live, local Silero VAD barge-in, MCP tools, live captions (Gemini 3.5 Transcribe Live), English + Filipino, pygame GUI | Claude Code w/ Sonnet 5.5 | Completed |
| [`ME4 - Berry Good Listener with RAG`](./ME4%20-%20Berry%20Good%20Listener%20with%20RAG/) | Document-Grounded Personal Dev Assistant ("Berry Good Listener w/ RAG") on Raspberry Pi 5 | Gemini 3.8 Live + File Search RAG (`gemini-embedding-2`, `gemini-3.8-flash`), PipeWire WebRTC AEC3 (38.5 dB ERLE), Offline-First PyQt5 Clippy Overlay, Sandboxed Coding + `gh` CLI, Safe GPIO Allowlist, 20×4 I2C LCD Dashboard | Antigravity w/ Gemini 4 Neon | Completed |

---

## 🛠️ Machine Exercise Overview

### 1. [ME1: Einops & Einsum CNN](./ME1%20-%20Einops/Einsum/)
- Implements convolutional layers, spatial reductions, and dense projections strictly from first principles using tensor contractions and index manipulations.
- Verified on MNIST achieving **98.99% test accuracy**.

### 2. [ME2: Edge Voice Command Model & Wake Word Spotter](./ME2%20-%20Voice%20Command%20Model/)
- Complete, 100% on-device edge voice assistant deployed on **Raspberry Pi 5** using a **G-Mark Micro Go USB mic/speaker**.
- Zero PyTorch dependencies on device: pure NumPy Mel-Spectrogram extraction + ONNX Runtime CPU.
- **Personalized Wake Word Spotter ("Hey Raspberry")**: 27.4 KB INT8, 98.5% confidence on user takes, 0.00% on idle noise.
- **20-Class Voice Command Model (BC-ResNet-1)**: 110 KB INT8 (0.0685 M parameters), 83.62% ± 0.18% test accuracy across 121 unseen speakers on the multi-source Hugging Face benchmark, combined OOS FAR of 4.97% (at tuned $\tau^* = 0.77$).
- Full real-time smart-home state management with continuous ALSA audio capture, adaptive peak normalization, and VAD energy gating.
- Full multi-seed A100 training logs, DS-CNN baseline comparison, INT8 ONNX export, and one-command reproduction (`./reproduce.sh`).

### 3. [ME3: Full-Duplex Voice Agent "Berry"](./ME3%20-%20Full-duplex%20Agent/)
- Always-listening, interruptible speech-to-speech assistant on **Raspberry Pi 5** (Pipecat + Gemini 3.8 Live) with local voice barge-in, an attention gate that ignores speech not addressed to it, and MCP smart-home/media/productivity tools.
- Fullscreen GUI with state-coloured backgrounds, rolling user transcript, streamed AI transcript and live interim captions; English + Filipino; music routed to the HDMI speaker.
- Launch with `./start_all.sh` (see the ME3 README for flags, setup and the benchmark).

### 4. [ME4: Berry Good Listener w/ RAG](./ME4%20-%20Berry%20Good%20Listener%20with%20RAG/)
- Extends ME3 into a **document-grounded personal software-development and hardware-prototyping assistant** on **Raspberry Pi 5** with **Multimodal RAG** via Gemini File Search (`models/gemini-embedding-2` + `gemini-3.8-flash`), SHA-256 incremental indexing, Office-to-PDF & embedded image extraction, exact file/page citations, fuzzy filename matching, sandboxed `pandas` CSV/XLSX analysis, and transparent `web_search` fallback with clickable source links.
- **True AEC Full-Duplex Barge-In**: Calibrated G-MARK Micro Go gains + PipeWire WebRTC AEC3 achieving **38.5 dB ERLE**, **0.0 false triggers/min**, and **175 ms p50 stop latency** (with SpeexDSP & Python PBFDAF fallbacks), plus `ACTIVE`/`PAUSED`/`STOPPED` power states and **0.80% total CPU** local Vosk `"wake up"` spotting.
- **Offline-First Launcher & Clippy Overlay GUI**: PyQt5 desktop workspace scaled for 7-inch 1080p monitors—inspect History, stage Knowledge files/ZIPs, and change Settings offline before clicking **`▶ Start Berry`**, with separate auto-sizing User & Berry speech bubbles, docked Berry mascot, sandboxed coding + `gh` CLI (repos & GitHub Pages), hardware-safe GPIO allowlist, and a 6-page 20×4 I2C LCD dashboard.

---

## 👥 Contributors

- **Misael Maningo** ([@MisaelManingo](https://github.com/MisaelManingo)) - Student / Developer
- **Google Antigravity** - AI Assistant / Autonomous Coding Agent (ME1, ME2, ME4)
- **Claude Code** - AI Assistant / Autonomous Coding Agent (ME3)
