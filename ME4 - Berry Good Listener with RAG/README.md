# Berry Good Listener w/ RAG (ME4) — Raspberry Pi 5 Personal Dev Assistant

**Berry Good Listener w/ RAG (ME4)** extends ME3 into a full-duplex, document-grounded personal software-development and hardware-prototyping assistant on Raspberry Pi 5 (8 GB).

---

## Key Capabilities

- **True AEC Full-Duplex Barge-In (No Listen-Probes)**: Calibrated G-MARK Micro Go mixer gains (`PCM=45%`, `Mic=38%`) + PipeWire WebRTC AEC3 (**38.5 dB ERLE**, **0.0 false triggers/min**, **175 ms median stop latency**), with SpeexDSP and Python PBFDAF fallbacks.
- **Offline-First Launcher & Clippy Overlay GUI**: Double-clicking the desktop shortcut (or running `./gui/start_gui.sh`) opens the white/pink Control & Workspace window **immediately offline**—browse History, stage Knowledge files/ZIPs, and configure Settings before clicking **`▶ Start Berry`** to launch the voice agent. Scaled cleanly for 7-inch 1080p screens (`QT_SCALE_FACTOR=1.40`), with separate auto-sizing User & Berry speech bubbles, clickable links in Chat & bubble, and edge-docked Berry mascot (`assets/logo.svg`).
- **Power States**: `ACTIVE`, `PAUSED` (voice `"Berry, sleep"` or UI Pause keeps Live alive with zero mic packets sent; optional constrained-grammar Vosk `"wake up"` spotter uses **0.80% total Pi 5 CPU**), and explicit `STOPPED` full shutdown.
- **Scalable Tool Registry**: Self-registering Python modules + reused ME3 MCP tools; zero tools hardcoded in the system prompt; settings-gated declarations to save Tier 1 tokens.
- **Multimodal RAG (Gemini File Search)**: Watches `knowledge/`, hashes via SHA-256 manifest, converts Office docs to PDF (LibreOffice headless) + extracts embedded PDF/PPTX images, indexes with `models/gemini-embedding-2`, cites file & page/slide, falls back transparently to `web_search`, and runs sandboxed `pandas` (`analyze_table`) for exact CSV/XLSX math.
- **Sandboxed Coding Agent, GitHub CLI & Safe GPIO**: `GeminiCodingBackend` (default active behind unified `CodingBackend`), strict `realpath` sandbox + allowlist/denylist (`shell=False`), safe `gh` CLI (create repo, commit, push, GitHub Pages, PRs; destructive ops blocked), and `SafeGPIORunner` enforcing `hardware/pins.yaml` with mandatory dry-run.
- **Location, Weather & Startup Health Check**: Wi-Fi AP scan (`nmcli`/`iw`) → Google Geolocation API (IP fallback) + Google Weather API primary (15-min cache, within 10k/mo free tier) with Open-Meteo fallback; startup RTT/throughput probe with offline local-only mode.
- **Pluggable 20×4 I2C LCD Dashboard**: 6 configurable rotating pages (Git, Active Task, Berry/Live/RTT, Pi Health, RAG, Session Cost) with clean printable-ASCII status badges (`[I] [L] [T] [S] [Z] [!]`) and exclusive dashboard ownership (default pages 1–3).

---

## Setup & Installation

### 1. Python Dependencies (`~/AI_231_venv`)
```bash
source ~/AI_231_venv/bin/activate
cd "/home/misael/MEng AI/AI 231/ME 4 - Berry Good Listener with RAG"
pip install -r requirements-me4.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` (mode `600`) and populate your keys:
```env
GEMINI_API_KEY=your_gemini_tier1_key
GOOGLE_CLOUD_API_KEY=your_gcp_geolocation_and_weather_key
```
> Keep `.env` untracked (ignored by `.gitignore`). If `GOOGLE_CLOUD_API_KEY` is blank, weather automatically falls back to Open-Meteo and location falls back to IP/UP Diliman default.

### 3. Switch Display Server to X11 (Recommended Option A)
For native always-on-top edge docking, ARGB transparency, click-through speech bubbles, global hotkeys, and full `xdotool` + `scrot` Computer Use:
```bash
./scripts/switch_to_x11.sh
sudo reboot
```
- **Multi-HDMI / 7-inch Display Auto-Fix**: `./scripts/switch_to_x11.sh` also installs `~/.config/autostart/berry-x11-display.desktop` calling `./scripts/fix_x11_display.sh`, which automatically detects whichever HDMI port is plugged in (`HDMI-2` or `HDMI-1`), forces `1920x1080@60 --primary`, disables disconnected outputs, and applies crisp `Xft.dpi: 132` scaling.
- **Reversible anytime back to Wayland (`labwc`)**:
```bash
./scripts/switch_to_wayland.sh
sudo reboot
```

### 4. Verify GitHub CLI Login
```bash
gh auth status
```

---

## Running Berry Good Listener w/ RAG

### Offline-First Desktop Launcher (Recommended)
Double-click **Berry Good Listener w/ RAG** on the Desktop (or run `./gui/start_gui.sh`):
- Opens the full Control & Workspace window offline (edit Settings, stage Knowledge files/ZIPs, browse History) without needing internet or starting the voice agent.
- Click **`▶ Start Berry`** inside the window (or right-click the docked Berry icon) to start the full-duplex voice agent, **`■ Stop Berry`** to stop the agent while keeping the window open, or `./scripts/stop_berry.sh` from a terminal to stop everything cleanly.

### Direct Full Stack / CLI Modes
```bash
./start_all.sh                                       # Start agent + GUI together
./gui/start_gui.sh --autostart                       # Launch window and auto-start Berry
./start_all.sh --gui-only --test-mode                # Overlay visual test cycle
~/AI_231_venv/bin/python3 run_agent.py --mock        # Headless agent with mock hardware
```

### Optional `systemd` User Service
```bash
mkdir -p ~/.config/systemd/user
cp scripts/berry-good-listener.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now berry-good-listener.service
```

---

## Hardware Pin Map

See [hardware/pins.yaml](hardware/pins.yaml) for the authoritative allocation:
- **Used by Berry**: GPIO 2/3 (I2C1 20×4 LCD `0x27`), GPIO 5 (Push Button), **GPIO 6 (Active Buzzer — strictly reserved for notifications)**, GPIO 10 (SPI0 MOSI 10× WS2813 NeoPixel strip), GPIO 17/27/22 (RGB Status LED), GPIO 23/24 (TM1637).
- **Free for User GPIO Experiments**: GPIO `4, 12, 13, 16, 18, 19, 20, 21, 25, 26` + `berry_strip_helper`.

---

## Testing & Verification

```bash
# Full automated unit, security, GPIO allowlist, RAG, and LCD dashboard test suite
~/AI_231_venv/bin/pytest tests/ -v

# Live G-MARK Micro Go hardware gain calibration & 3-backend AEC benchmark
XDG_RUNTIME_DIR=/run/user/1000 ~/AI_231_venv/bin/python3 tests/measure_barge_in.py --compare-backends

# Paused-state Vosk local wake-word CPU profiler
~/AI_231_venv/bin/python3 tests/measure_wake_cpu.py
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for architecture diagrams and [BENCHMARKS.md](BENCHMARKS.md) for published model benchmarks and local Pi 5 measurements.
