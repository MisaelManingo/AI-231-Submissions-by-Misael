# Architecture — Berry Good Listener w/ RAG (ME4)

## 1. System Overview

ME4 decouples the real-time full-duplex voice runtime (`~/AI_231_venv`, Python 3.13) from the Clippy-style PyQt5 overlay GUI (`/usr/bin/python3`) across a non-blocking Unix stream IPC socket (`/run/user/1000/berry_me4_ipc.sock`), guaranteeing that UI rendering, I2C LCD writes, document indexing, and long coding tasks **never block audio callbacks or the asyncio event loop**.

```mermaid
flowchart LR
    subgraph Audio["Full-Duplex Audio & AEC (No Listen-Probes)"]
        GM_MIC["G-MARK Mic\n(PCM=45%, Mic=38%)"] --> PW["PipeWire module-echo-cancel\n(WebRTC AEC3, 38.5 dB ERLE)"]
        SPK_OUT["Berry TTS 48kHz"] --> PW
        PW --> VAD["Silero VAD + Hysteresis\n(128 ms confirm -> 175 ms stop)"]
        PW --> WAKE["Vosk Wake Spotter\n(PAUSED state only, 0.8% CPU)"]
    end

    subgraph Core["Berry Agent Process (agent/pipeline.py)"]
        VAD --> LIVE["BerryLiveService\n(gemini-3.8-live / ext-thinking\nCompression + Resumption + GoAway)"]
        LIVE --> SPK_OUT
        LIVE <--> REG["ToolRegistry\n(Python @register_tool + ME3 MCP)"]
        SET["SettingsManager\n(berry_settings.json hot-apply)"] --> REG
        SET --> LIVE
        TM["TaskManager\n(Buzzer + Quiet Voice Queue)"] <--> REG
        COST["TokenCostTracker"] --> IPC["AgentIPCServer\n(20Hz active / 2.5Hz idle)"]
        LOG["ConversationLogger\n(conversations/*.md)"] <-- LIVE
    end

    subgraph Tools["Separate-Call & Sandboxed Subsystems"]
        REG --> RAG["RAGIndexer\n(File Search + gemini-embedding-2\n+ LibreOffice/PyMuPDF + pandas)"]
        REG --> CODE["GeminiCodingBackend\n+ WorkspaceSandbox"]
        REG --> GH["GitHub CLI (gh)\nAllowlist + Denylist"]
        REG --> GPIO["SafeGPIORunner\n(pins.yaml + AllowlistedPinFactory)"]
        REG --> CU["Computer Use & Maps\n(Default OFF)"]
        REG --> WX["Wi-Fi Geolocation +\nGoogle Weather / Open-Meteo"]
    end

    subgraph Outputs["User Interfaces & Hardware"]
        IPC <--> GUI["PyQt5 Clippy Overlay\n(Dock + Click-Through Bubble + Panel)"]
        LCD["LCDDashboard\n(6 Rotating Pages + CGRAM Icons)"]
        BUZZ["GPIO 6 Buzzer (Reserved)"]
    end
```

---

## 2. Key Architectural Decisions

### 2.1 Zero Hardcoded Tools in System Prompt (`core/prompt.py` + `tools/registry.py`)
- The system instruction contains ONLY Berry's persona, bilingual/empathy/confirmation behavior, and a runtime `<150`-token personalization block (`Misael Andre D. Maningo`, UP Diliman MEng AI, `Asia/Manila`, current date/time, Wi-Fi/IP location).
- Every capability self-registers via `@register_tool(group=..., slow=..., confirm=...)` (generating schemas from Python type hints and docstrings) or is imported from ME3's `MCPServer`.
- Disabled feature groups (`computer_use=False`, `maps_grounding=False`, offline mode) are **excluded from function declarations** at session start/reconnect to minimize prompt tokens.

### 2.2 Acoustic Echo Cancellation & Fast Barge-In (`agent/aec_backends.py`, `agent/audio_transport.py`, `agent/vad.py`)
- ME3's periodic listen-probe pause loop was completely removed.
- `calibrate_gmark_mixer()` calibrates both `PCM` (45%) and `Mic` (38%) with hardware AGC off so speaker echo stays strictly unclipped (`peak=0.68`, `0.00%` clip).
- `PipeWireEchoCancelManager` runs a user-space PipeWire `module-echo-cancel` (`libspa-aec-webrtc`) filter chain synchronized to G-MARK's clock, achieving **38.5 dB ERLE** and **0.0 false triggers/min**. `SpeexDSPAEC` (`libspeexdsp.so.1` via ctypes) and `PythonPBFDAFAEC` remain selectable fallbacks behind `AECBackend`.
- On confirmed speech during playback (`128 ms` hysteresis window), `cancel_playback_immediately()` flushes the playback queue and signals `InterruptionFrame` + `UserStartedSpeakingFrame` with pre-rolled echo-cancelled onset audio (**175 ms median stop latency**).

### 2.3 Session Continuity & Tier 1 Token Economy (`agent/pipeline.py`, `core/token_tracker.py`)
- Live sessions enable `ContextWindowCompressionConfig(sliding_window=...)` and `SessionResumptionConfig(handle=...)`.
- Because Pipecat 1.15.0 omits `GoAway` handling, `BerryLiveService._handle_server_message()` detects `message.go_away` and triggers proactive transparent resumption.
- Separate non-Live calls (`search_documents`, `web_search`, `start_coding_task`, `search_maps`, `computer_use_task`) route to cost-effective models (`gemini-3.5-flash-lite` / `gemini-3.8-flash` / `gemini-4-hydrogen`, default `MEDIUM` effort). Explicit caching is gated on verified ≥ 4,096-token static prefixes; shorter calls rely on free implicit caching.

### 2.4 RAG Pipeline (`rag/preprocessor.py`, `rag/indexer.py`, `tools/rag_tools.py`)
- `watchdog` monitors `knowledge/` and hashes files into `knowledge/.manifest.json` (SHA-256).
- Modified files delete their previous remote File Search document(s) before re-uploading.
- Office files (`.docx`, `.pptx`, `.xlsx`) convert to PDF via headless LibreOffice for accurate page/slide citations; embedded raster images in PDFs (PyMuPDF) and PPTX (`python-pptx`) are extracted with `source_file` and `page_or_slide` custom metadata.
- `analyze_table` runs read-only local `pandas` for exact numeric queries on CSV/XLSX files, citing file, sheet, and 1-based row numbers.

### 2.5 Defense-in-Depth Security (`coding/sandbox.py`, `tools/github_tools.py`, `hardware/gpio_runner.py`, `tools/computer_use.py`)
- **Coding Sandbox**: `os.path.realpath` containment rejects `..`, escaping symlinks, and absolute paths; `shell=False` always; strict executable allowlist + dangerous-command denylist; `resource.setrlimit` CPU/FD caps; secret env vars scrubbed before spawning child processes.
- **CodingBackend**: Empirically verified in Phase 0 that hosted `antigravity-preview-latest` requires `environment="remote"` (returns 400 without it). Default local backend is `GeminiCodingBackend`, unified with `AntigravityLocalSDKBackend` and `AntigravityRemoteBackend` behind `CodingBackend`.
- **GitHub**: Blocks `gh repo delete`, `gh secret`, `gh api -X DELETE`, `git push --force/-f`, `git rebase`, `git reset --hard`.
- **GPIO Runner**: Reads `hardware/pins.yaml`, wraps `gpiozero` with `AllowlistedPinFactory` blocking all Berry/reserved pins (including GPIO 6 buzzer), runs a mandatory `MockFactory` dry-run first, enforces max 30 s timeout, and guarantees pin teardown on exit.
