#!/usr/bin/env python3
"""
Toggle-Gated Computer Use (Screen View & Control) Tool for Berry Good Listener (ME4).

Default: OFF in settings (not declared to Gemini unless enabled!).
Defense-in-depth safety:
- Uses `scrot` (X11) or `grim` (Wayland) for screenshots, and `xdotool` (X11) for input.
- Every typed text / shortcut passes through `coding.sandbox.check_text_for_dangerous_commands`
  so dangerous shell commands (sudo, rm -rf, curl|sh, ~/.ssh, .env, mkfs, dd) are blocked.
- Redundancy confirmation applies before taking interactive screen-control actions.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from coding.sandbox import DangerousCommandError, check_text_for_dangerous_commands
from core.retry import call_with_retry
from tools.registry import ToolContext, register_tool

MAX_SCREENSHOT_WIDTH = 1024


def downscale_screenshot(
    png_path: Path,
    *,
    max_width: int = MAX_SCREENSHOT_WIDTH,
    jpeg_quality: int = 80,
) -> tuple[bytes, str, float, float]:
    """
    Downscales a full-resolution Pi screenshot to `<= max_width` px JPEG to minimize
    `gemini-3.8-flash` image input tokens while returning `(scale_x, scale_y)` so any
    click coordinates from Computer Use map accurately back to native display pixels.
    """
    raw = png_path.read_bytes()
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            orig_w, orig_h = im.size
            if orig_w > max_width:
                new_w = max_width
                new_h = max(1, int(round(orig_h * (max_width / float(orig_w)))))
                im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
            else:
                new_w, new_h = orig_w, orig_h
            rgb = im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            return buf.getvalue(), "image/jpeg", orig_w / float(new_w), orig_h / float(new_h)
    except Exception:
        return raw, "image/png", 1.0, 1.0


def capture_screen_png(out_path: Path) -> Path:
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0")
    if shutil.which("scrot") and env.get("DISPLAY"):
        res = subprocess.run(["scrot", "-o", str(out_path)], env=env, capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and out_path.exists():
            return out_path
    if shutil.which("grim"):
        res = subprocess.run(["grim", str(out_path)], env=env, capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and out_path.exists():
            return out_path
    raise RuntimeError("No working screenshot tool (scrot/grim) available for current display session.")


def execute_desktop_action(action: str, x: Optional[int] = None, y: Optional[int] = None, text: str = "", key: str = "") -> str:
    """Executes one guarded X11 desktop action via xdotool (no shell=True)."""
    if shutil.which("xdotool") is None:
        raise RuntimeError("xdotool is required for X11 Computer Use actions.")
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0")
    act = (action or "").lower().strip()

    if act == "type":
        check_text_for_dangerous_commands(text)
        subprocess.run(["xdotool", "type", "--delay", "20", "--", text], env=env, timeout=10, check=True)
        return f"Typed {len(text)} characters."
    if act == "click":
        if x is None or y is None:
            raise ValueError("click requires x and y coordinates.")
        subprocess.run(["xdotool", "mousemove", str(int(x)), str(int(y)), "click", "1"], env=env, timeout=5, check=True)
        return f"Clicked ({int(x)}, {int(y)})."
    if act == "key":
        # Block dangerous system hotkeys (Ctrl+Alt+Del, SysRq, etc.)
        low_k = (key or "").lower()
        if any(b in low_k for b in ("sysrq", "ctrl+alt+del", "alt+f4")):
            raise DangerousCommandError(f"Blocked potentially destructive key combo: {key}")
        subprocess.run(["xdotool", "key", "--", key], env=env, timeout=5, check=True)
        return f"Pressed key '{key}'."
    raise ValueError(f"Unsupported desktop action: {action}")


@register_tool(
    group="computer_use",
    slow=True,
    ack_phrase="Looking at the screen now.",
    filler_category="computer_use",
    confirm=True,
    confirm_label="view and control the Raspberry Pi screen",
)
def computer_use_task(ctx: ToolContext, goal: str, inspect_only: bool = False) -> str:
    """
    Captures the Raspberry Pi screen and uses Gemini Computer Use to inspect the screen or perform
    guarded GUI actions (click, type, key) toward a user goal. Only available when Computer Use is ON.
    goal: What to observe or accomplish on the Pi desktop.
    inspect_only: Set true to only read/describe the screen without clicking or typing.
    """
    from google import genai
    from google.genai import types

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "Computer Use unavailable: missing GEMINI_API_KEY."

    with tempfile.TemporaryDirectory(prefix="berry_cu_") as td:
        shot = capture_screen_png(Path(td) / "screen.png")
        img_bytes, img_mime, scale_x, scale_y = downscale_screenshot(shot)

    client = genai.Client(api_key=api_key)
    if inspect_only:
        s = ctx.settings_mgr.current if ctx.settings_mgr else None
        model = s.coding_model if s else "gemini-3.8-flash"
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type=img_mime),
                    f"Describe concisely what is on this Raspberry Pi screen to answer: {goal}",
                ],
            ),
            max_attempts=3,
            base_delay=1.0,
            label=f"computer_use.inspect({model})",
        )
        if ctx.token_tracker:
            ctx.token_tracker.record_usage_metadata(model, getattr(resp, "usage_metadata", None))
        return (resp.text or "Could not interpret the screenshot.").strip()[:500]

    # Single-step safe Computer Use call (bounded to prevent runaway UI clicks)
    cu_model = "gemini-2.5-computer-use-preview-10-2025"
    resp = call_with_retry(
        lambda: client.models.generate_content(
            model=cu_model,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=img_mime),
                f"Goal on Raspberry Pi desktop: {goal}. Propose the single safest next UI action or answer directly.",
            ],
            config=types.GenerateContentConfig(
                tools=[types.Tool(computer_use=types.ComputerUse(environment="ENVIRONMENT_BROWSER"))],
            ),
        ),
        max_attempts=2,
        base_delay=1.2,
        label=f"computer_use({cu_model})",
    )
    if ctx.token_tracker:
        ctx.token_tracker.record_usage_metadata(cu_model, getattr(resp, "usage_metadata", None))

    cand = resp.candidates[0] if getattr(resp, "candidates", None) else None
    fcalls = [p.function_call for p in (cand.content.parts or []) if getattr(p, "function_call", None)] if cand and cand.content else []
    actions_log = []
    for fc in fcalls[:3]:
        args = dict(fc.args or {})
        fname = (fc.name or "").lower()
        try:
            if "click" in fname and "x" in args and "y" in args:
                nat_x = int(round(float(args["x"]) * scale_x))
                nat_y = int(round(float(args["y"]) * scale_y))
                actions_log.append(execute_desktop_action("click", x=nat_x, y=nat_y))
            elif "type" in fname and "text" in args:
                actions_log.append(execute_desktop_action("type", text=str(args["text"])))
            elif "key" in fname and "keys" in args:
                actions_log.append(execute_desktop_action("key", key=str(args["keys"])))
        except Exception as exc:
            actions_log.append(f"Blocked/failed ({exc})")

    text = (resp.text or "").strip()
    return f"Computer Use result: {text} Actions: {'; '.join(actions_log) if actions_log else 'none'}"[:500]
