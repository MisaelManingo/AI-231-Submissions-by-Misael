#!/usr/bin/env python3
"""
Bi-Directional Non-Blocking Local IPC for Berry Good Listener (ME4).
Connects the headless voice agent (`AI_231_venv`) and the PyQt5 Overlay GUI
(`/usr/bin/python3`) via a local Unix stream socket using newline-delimited JSON.

Design guarantees:
- Non-blocking writes; drops stale telemetry if GUI is absent or slow (never blocks audio).
- Supports multiple simultaneous GUI/CLI observers cleanly.
- Carries:
    Agent -> GUI : state, power_state, rms, spectrum[12], transcript, citations,
                   tasks, rag_progress, token_stats, health, settings, image, confirm
    GUI -> Agent : set_power_state, update_settings, cancel_task, import_files,
                   import_zip, open_url, confirm_reply, shutdown
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional


DEFAULT_IPC_SOCKET = Path(os.getenv("ME4_IPC_SOCKET", f"/run/user/{os.getuid()}/berry_me4_ipc.sock"))


class AgentIPCServer:
    """Asyncio Unix stream server owned by the voice agent."""

    def __init__(
        self,
        socket_path: Path = DEFAULT_IPC_SOCKET,
        on_command: Optional[Callable[[dict], Any]] = None,
    ):
        self.socket_path = Path(socket_path)
        self.on_command = on_command
        self._server: Optional[asyncio.AbstractServer] = None
        self._clients: set[asyncio.StreamWriter] = set()
        self._event_queue: deque[dict] = deque(maxlen=256)
        self._running = False
        self._publish_task: Optional[asyncio.Task] = None

        # High-frequency state snapshot (coalesced at 20 Hz active / 2 Hz idle)
        self._state = "idle"
        self._power_state = "active"
        self._mic_level = 0.0
        self._speaker_level = 0.0
        self._spectrum = [0.0] * 12
        self._last_snapshot_ts = 0.0

    # -- Compatibility helpers matching ME3 AgentStatePublisher ---------------
    def set_state(self, state: str, level: Optional[float] = None, rms: Optional[float] = None, **kwargs):
        self._state = state
        lvl = level if level is not None else rms
        if lvl is not None:
            if state == "listening":
                self._mic_level = max(0.0, min(float(lvl), 1.0))
            elif state == "speaking":
                self._speaker_level = max(0.0, min(float(lvl), 1.0))
        if state in ("idle", "thinking", "paused", "error"):
            self._mic_level = 0.0
            self._speaker_level = 0.0
            if state != "listening":
                self._spectrum = [0.0] * 12

    def set_power_state(self, power_state: str):
        self._power_state = power_state
        if power_state == "paused":
            self._state = "paused"
            self._mic_level = 0.0
            self._speaker_level = 0.0
            self._spectrum = [0.0] * 12
        self.publish_event("power", {"power_state": power_state})

    def update_mic_level(self, rms: float):
        self._mic_level = max(0.0, min(float(rms), 1.0))
        if self._power_state == "active" and self._state != "listening":
            self._state = "listening"

    def update_speaker_level(self, rms: float):
        val = max(0.0, min(float(rms), 1.0))
        self._speaker_level = max(self._speaker_level, val)
        if self._power_state == "active":
            self._state = "speaking"

    def update_spectrum(self, bins: list[float]):
        if len(bins) == 12:
            self._spectrum = list(bins)

    def publish_transcript(self, who: str, op: str, text: str = "", citations: Optional[list] = None):
        payload: dict[str, Any] = {"type": "tr", "who": who, "op": op, "text": text, "t": time.time()}
        if citations:
            payload["citations"] = citations
        self._event_queue.append(payload)

    def publish_image(self, path: str, seconds: float = 15.0):
        self._event_queue.append({"type": "img", "path": str(path), "secs": float(seconds), "t": time.time()})

    def publish_event(self, event_type: str, data: dict):
        self._event_queue.append({"type": event_type, **data, "t": time.time()})

    # -- Server lifecycle -----------------------------------------------------
    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None):
        if self._running:
            return
        self._running = True
        if loop is None:
            loop = asyncio.get_running_loop()
        loop.create_task(self._start_server())
        self._publish_task = loop.create_task(self._publish_loop())

    async def _start_server(self):
        try:
            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            if self.socket_path.exists():
                self.socket_path.unlink()
            self._server = await asyncio.start_unix_server(self._handle_client, path=str(self.socket_path))
            os.chmod(self.socket_path, 0o600)
            print(f"🔌 [IPC SERVER]: Listening on {self.socket_path}", flush=True)
        except Exception as exc:
            print(f"⚠️ [IPC SERVER]: Failed to bind {self.socket_path}: {exc}", flush=True)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._clients.add(writer)
        # Immediately push current state snapshot to newly attached GUI
        self._send_to_writer(
            writer,
            {
                "type": "state",
                "state": self._state,
                "power_state": self._power_state,
                "level": 0.0,
                "spectrum": self._spectrum,
                "t": time.time(),
            },
        )
        if self.on_command:
            try:
                res = self.on_command({"cmd": "sync_full_state"})
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass
        try:
            while self._running:
                raw = await reader.readline()
                if not raw:
                    break
                try:
                    msg = json.loads(raw.decode("utf-8", errors="ignore"))
                except Exception:
                    continue
                if isinstance(msg, dict) and self.on_command:
                    try:
                        res = self.on_command(msg)
                        if asyncio.iscoroutine(res):
                            asyncio.create_task(res)
                    except Exception as exc:
                        print(f"⚠️ [IPC CMD ERROR]: {exc}", flush=True)
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            self._clients.discard(writer)
            try:
                writer.close()
            except Exception:
                pass

    def _send_to_writer(self, writer: asyncio.StreamWriter, payload: dict) -> bool:
        try:
            line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            writer.write(line)
            return True
        except Exception:
            return False

    def _broadcast(self, payload: dict):
        if not self._clients:
            return
        dead = []
        for w in list(self._clients):
            if not self._send_to_writer(w, payload):
                dead.append(w)
        for w in dead:
            self._clients.discard(w)

    async def _publish_loop(self):
        while self._running:
            try:
                now = time.monotonic()
                active_anim = self._state in ("listening", "speaking", "thinking")
                interval = 0.05 if active_anim else 0.40  # 20 Hz active, 2.5 Hz idle

                if self._state == "speaking":
                    level = self._speaker_level
                    self._speaker_level = 0.0 if self._speaker_level < 0.005 else self._speaker_level * 0.86
                elif self._state == "listening":
                    level = self._mic_level
                    self._mic_level = 0.0 if self._mic_level < 0.005 else self._mic_level * 0.86
                else:
                    level = 0.0

                if self._clients and (now - self._last_snapshot_ts >= interval):
                    self._last_snapshot_ts = now
                    self._broadcast(
                        {
                            "type": "state",
                            "state": self._state,
                            "power_state": self._power_state,
                            "level": round(float(level), 3),
                            "spectrum": self._spectrum if self._state == "listening" else [0.0] * 12,
                            "t": time.time(),
                        }
                    )

                while self._event_queue:
                    ev = self._event_queue.popleft()
                    self._broadcast(ev)

                await asyncio.sleep(0.04)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.05)

    def close(self):
        self._running = False
        if self._publish_task and not self._publish_task.done():
            self._publish_task.cancel()
        for w in list(self._clients):
            try:
                w.close()
            except Exception:
                pass
        self._clients.clear()
        if self._server:
            try:
                self._server.close()
            except Exception:
                pass
            self._server = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except Exception:
                pass


class GUIIPCClient:
    """Non-blocking Unix stream client used inside the PyQt5 Overlay GUI process."""

    def __init__(self, socket_path: Path = DEFAULT_IPC_SOCKET):
        self.socket_path = Path(socket_path)
        self._sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._last_connect_try = 0.0

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def ensure_connected(self) -> bool:
        if self._sock is not None:
            return True
        now = time.monotonic()
        if now - self._last_connect_try < 1.0:
            return False
        self._last_connect_try = now
        if not self.socket_path.exists():
            return False
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.5)
            s.connect(str(self.socket_path))
            s.setblocking(False)
            self._sock = s
            self._buf.clear()
            return True
        except OSError:
            return False

    def poll_messages(self) -> list[dict]:
        if not self.ensure_connected():
            return []
        msgs: list[dict] = []
        try:
            while True:
                chunk = self._sock.recv(8192)
                if not chunk:
                    self._disconnect()
                    break
                self._buf.extend(chunk)
        except BlockingIOError:
            pass
        except OSError:
            self._disconnect()

        while b"\n" in self._buf:
            idx = self._buf.index(b"\n")
            raw = bytes(self._buf[:idx])
            del self._buf[: idx + 1]
            if not raw:
                continue
            try:
                msgs.append(json.loads(raw.decode("utf-8", errors="ignore")))
            except Exception:
                pass
        return msgs

    def send_command(self, cmd: str, **kwargs) -> bool:
        if not self.ensure_connected():
            return False
        try:
            payload = (json.dumps({"cmd": cmd, **kwargs}, ensure_ascii=False) + "\n").encode("utf-8")
            self._sock.sendall(payload)
            return True
        except OSError:
            self._disconnect()
            return False

    def _disconnect(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self._buf.clear()

    def close(self):
        self._disconnect()
