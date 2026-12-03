#!/usr/bin/env python3
"""
Conversation Logger for Berry Good Listener (ME4).
Saves every session as clean, secret-scrubbed Markdown under conversations/.
Logs are read-only history viewable in the expanded GUI and are never resumed.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional


# Patterns scrubbed before writing any log line
_SECRET_PATTERNS = [
    (re.compile(r"AIza[0-9A-Za-z_\-]{30,}"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"gh[pousr]_[0-9A-Za-z_]{20,}"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"sk-[0-9A-Za-z_\-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(['\"]?(?:api[_-]?key|token|secret|password)['\"]?\s*[:=]\s*['\"]?)([^\s'\",}]+)"), r"\1[REDACTED]"),
]


def scrub_secrets(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


class ConversationLogger:
    """Thread-safe Markdown session logger."""

    def __init__(self, conversations_dir: Path, session_title: str = "Berry Session"):
        self.dir = Path(conversations_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.started_at = datetime.now()
        fname = self.started_at.strftime("%Y-%m-%d_%H-%M-%S") + ".md"
        self.path = self.dir / fname
        self._initialized = False
        self._title = session_title

    def _ensure_header(self):
        if self._initialized:
            return
        header = (
            f"# {self._title} — {self.started_at.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            f"_Read-only conversation transcript saved by Berry Good Listener (ME4)._\n\n"
            f"---\n\n"
        )
        self.path.write_text(header, encoding="utf-8")
        self._initialized = True

    def _append(self, block: str):
        with self._lock:
            self._ensure_header()
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(block)

    def log_turn(self, speaker: str, text: str, citations: Optional[list[dict]] = None):
        clean = scrub_secrets(text).strip()
        if not clean:
            return
        ts = datetime.now().strftime("%H:%M:%S")
        label = "User" if speaker.lower() == "user" else "Berry"
        lines = [f"**[{ts}] {label}:** {clean}\n"]
        if citations:
            lines.append("  - _Citations:_ " + "; ".join(
                f"{c.get('source', 'doc')} (p.{c.get('page', '?')})" for c in citations
            ) + "\n")
        lines.append("\n")
        self._append("".join(lines))

    def log_tool_call(self, tool_name: str, args: dict, result_preview: str, duration_ms: float = 0.0):
        ts = datetime.now().strftime("%H:%M:%S")
        safe_args = scrub_secrets(str(args))[:240]
        safe_res = scrub_secrets(str(result_preview))[:300].replace("\n", " ")
        self._append(
            f"> `[{ts}] tool:{tool_name}` ({duration_ms:.0f} ms) args=`{safe_args}`  \n"
            f"> Result: {safe_res}\n\n"
        )

    @staticmethod
    def list_sessions(conversations_dir: Path, limit: int = 50) -> list[Path]:
        d = Path(conversations_dir)
        if not d.exists():
            return []
        return sorted(d.glob("*.md"), key=lambda p: p.name, reverse=True)[:limit]
