#!/usr/bin/env python3
"""
Core Self-Registering Tools for Berry Good Listener w/ RAG (ME4):
- Power control: sleep_assistant ("Berry, sleep")
- Task manager: get_task_status ("what's the status?"), cancel_task ("cancel the task")
- Location & Weather: get_weather, get_location
- Web search (separate Google Search call on user-selected search_model)
- Image & Sound generation (cheapest models by default, redundancy-confirmed, background TaskManager)
- Browser preview: open_in_browser (for GitHub Pages / pushed repos)
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from core.retry import call_with_retry
from tools.registry import ToolContext, register_tool


@register_tool(group="core_local")
def sleep_assistant(ctx: ToolContext) -> str:
    """
    Puts Berry into PAUSED (sleep) mode when the user says 'Berry, sleep' or asks Berry to pause.
    Keeps the Live session alive but mutes microphone input until woken by voice ('wake up'), hotkey, or UI.
    """
    if ctx.power_ctrl is not None:
        ctx.power_ctrl.pause(reason="voice:sleep")
        return "Entering paused sleep mode now."
    return "Power controller unavailable."


@register_tool(group="core_local")
def get_task_status(ctx: ToolContext, task_name: str = "") -> str:
    """
    Reports the status, step, and elapsed time of running or recent background tasks.
    Use when the user asks 'what's the status?' or asks about a background job.
    task_name: Optional task name filter.
    """
    if ctx.task_mgr is None:
        return "No background task manager active."
    return ctx.task_mgr.format_status_speech(task_name)


@register_tool(group="core_local")
def cancel_task(ctx: ToolContext, task_name: str = "") -> str:
    """
    Cancels a currently running background task when the user says 'cancel the task' or 'stop the job'.
    task_name: Optional task name or ID; defaults to the most recent running task.
    """
    if ctx.task_mgr is None:
        return "No background task manager active."
    return ctx.task_mgr.cancel(task_name)


@register_tool(group="weather")
def get_weather(ctx: ToolContext, force_refresh: bool = False) -> str:
    """
    Gets live local outdoor weather (cached 15 minutes) using Google Weather API with Open-Meteo fallback.
    force_refresh: Set true only if the user explicitly asks to refresh weather now.
    """
    svc = ctx.location_svc
    if svc is None:
        from tools.location_weather import LocationWeatherService
        svc = LocationWeatherService()
    try:
        w = svc.get_weather(force_refresh=bool(force_refresh))
        feels = f", feels like {w.feels_like_c}°C" if w.feels_like_c is not None else ""
        rain = f", {w.precip_prob_pct}% rain chance" if w.precip_prob_pct is not None else ""
        return (
            f"Weather in {w.location_label}: {w.temp_c}°C{feels}, {w.condition}, "
            f"{w.humidity_pct}% humidity, wind {w.wind_kmh} km/h{rain} (via {w.source})."
        )
    except Exception as exc:
        return f"Weather lookup failed: {exc}"


@register_tool(group="weather")
def get_location(ctx: ToolContext) -> str:
    """Returns the user's current approximate location determined from Wi-Fi/IP geolocation."""
    svc = ctx.location_svc
    if svc is None:
        from tools.location_weather import LocationWeatherService
        svc = LocationWeatherService()
    loc = svc.get_location()
    return f"Current location: {loc.label} ({loc.lat:.4f}, {loc.lon:.4f}, source={loc.source})."


@register_tool(group="web_search", slow=True, ack_phrase="On it, searching the web now.", filler_category="web_search")
def web_search(ctx: ToolContext, query: str, news: bool = False) -> str:
    """
    Searches the live web or latest news using a separate Gemini call with Google Search grounding.
    Use for recent events, current prices/scores, explicit web lookup requests, or as fallback when
    local reference documents do not answer the question. Clearly attribute facts as coming from the web.
    query: Search query in English or Filipino.
    news: Set true for breaking news or headlines.
    """
    from google import genai
    from google.genai import types

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "Web search unavailable: no GEMINI_API_KEY configured."

    s = ctx.settings_mgr.current if ctx.settings_mgr else None
    model = s.search_model if s else "gemini-3.8-flash"
    effort = s.effort_level if s else "MEDIUM"

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=25_000))
    kind = "latest news headlines about" if news else "accurate up-to-date facts about"
    prompt = (
        f"Search the web for {kind}: {query}\n"
        "Answer concisely in 2 to 3 plain spoken sentences (max 420 chars), no markdown or raw URLs. "
        "Mention the source name and date where helpful."
    )
    cfg_kwargs: dict = {"tools": [types.Tool(google_search=types.GoogleSearch())]}
    try:
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=effort)
    except Exception:
        pass
    resp = call_with_retry(
        lambda: client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        ),
        max_attempts=3,
        base_delay=1.0,
        label=f"web_search({model})",
    )
    if ctx.token_tracker:
        ctx.token_tracker.record_usage_metadata(model, getattr(resp, "usage_metadata", None))

    # Extract grounding web links & publish to GUI Chat + Bubble as clickable links
    links: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    cand = resp.candidates[0] if getattr(resp, "candidates", None) else None
    gm = getattr(cand, "grounding_metadata", None) if cand else None
    for ch in (getattr(gm, "grounding_chunks", None) or []):
        web = getattr(ch, "web", None)
        if web is None:
            continue
        uri = (getattr(web, "uri", None) or "").strip()
        title = (getattr(web, "title", None) or uri).strip()
        if uri and uri.startswith(("http://", "https://")) and uri not in seen_urls:
            seen_urls.add(uri)
            links.append({"title": title[:70], "url": uri})
            if len(links) >= 5:
                break
    if links and ctx.ipc is not None:
        ctx.ipc.publish_event("links", {"heading": f"Web sources ({query[:40]})", "links": links})

    text = " ".join((resp.text or "").split())
    return f"[Web Search via {model}] {text[:450]}" if text else "Web search returned no useful result."


@register_tool(
    group="image_gen",
    slow=True,
    ack_phrase="Starting image generation now.",
    filler_category="media_gen",
    confirm=True,
    confirm_label="generate an image",
)
def generate_image(ctx: ToolContext, prompt: str) -> str:
    """
    Generates an image in the background using the configured image generation model (default Nano Banana 2 Lite)
    and displays it in the Berry GUI.
    prompt: Detailed English description of the image to generate.
    """
    from google import genai
    from google.genai import types
    from config import BASE_DIR

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    s = ctx.settings_mgr.current if ctx.settings_mgr else None
    model = s.image_model if s else "gemini-3.1-flash-lite-image"
    images_dir = BASE_DIR / "workspace" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    def _run(task):
        task.step = f"Calling {model}"
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt.strip()[:600],
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="16:9"),
                ),
            ),
            max_attempts=2,
            base_delay=1.5,
            label=f"generate_image({model})",
        )
        part = next((p for p in (resp.candidates[0].content.parts or []) if p.inline_data), None)
        if part is None:
            raise RuntimeError("Model returned no image data.")
        ext = {"image/png": "png", "image/jpeg": "jpg"}.get(part.inline_data.mime_type, "jpg")
        path = images_dir / f"img_{time.strftime('%Y%m%d_%H%M%S')}.{ext}"
        path.write_bytes(part.inline_data.data)
        if ctx.token_tracker:
            ctx.token_tracker.record_unit(model, kind="image")
        if ctx.ipc:
            ctx.ipc.publish_image(str(path), 20.0)
        return f"Saved image to workspace/images/{path.name}."

    if ctx.task_mgr:
        t = ctx.task_mgr.submit(name="Generate Image", kind="image_gen", fn=_run)
        return f"Image generation started in background (task {t.id}) using {model}."
    return _run(type("T", (), {"step": ""})())


@register_tool(
    group="sound_gen",
    slow=True,
    ack_phrase="Starting audio generation now.",
    filler_category="media_gen",
    confirm=True,
    confirm_label="generate an audio clip",
)
def generate_sound(ctx: ToolContext, prompt: str) -> str:
    """
    Generates a short music or sound clip in the background using the configured audio model
    (default Lyria 3 Clip) and saves it to workspace/sounds/.
    prompt: Detailed English description of the sound or music clip.
    """
    from google import genai
    from google.genai import types
    from config import BASE_DIR

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    s = ctx.settings_mgr.current if ctx.settings_mgr else None
    model = s.audio_model if s else "lyria-3-clip-preview"
    sounds_dir = BASE_DIR / "workspace" / "sounds"
    sounds_dir.mkdir(parents=True, exist_ok=True)

    def _run(task):
        task.step = f"Calling {model}"
        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90_000))
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt.strip()[:600],
                config=types.GenerateContentConfig(response_modalities=["AUDIO", "TEXT"]),
            ),
            max_attempts=2,
            base_delay=1.5,
            label=f"generate_sound({model})",
        )
        part = next((p for p in (resp.candidates[0].content.parts or []) if p.inline_data), None)
        if part is None:
            raise RuntimeError("Model returned no audio data.")
        ext = "wav" if "wav" in (part.inline_data.mime_type or "") else "mp3"
        path = sounds_dir / f"snd_{time.strftime('%Y%m%d_%H%M%S')}.{ext}"
        path.write_bytes(part.inline_data.data)
        if ctx.token_tracker:
            ctx.token_tracker.record_unit(model, kind="audio")
        mp = getattr(ctx.hw_mgr, "music_player", None) if ctx.hw_mgr else None
        if mp and hasattr(mp, "play_oneshot"):
            mp.play_oneshot(path, 0.8)
        return f"Saved sound clip to workspace/sounds/{path.name}."

    if ctx.task_mgr:
        t = ctx.task_mgr.submit(name="Generate Audio", kind="sound_gen", fn=_run)
        return f"Audio generation started in background (task {t.id}) using {model}."
    return _run(type("T", (), {"step": ""})())


@register_tool(group="core_local")
def open_in_browser(ctx: ToolContext, url: str) -> str:
    """
    Opens an http or https URL in Chromium on the Raspberry Pi screen.
    Use after pushing a repo or publishing a GitHub Pages site if the user says yes.
    url: Safe http:// or https:// URL to open.
    """
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "Refused: only valid http:// or https:// URLs can be opened in the browser."
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0")
    for browser in ("chromium", "chromium-browser", "firefox", "xdg-open"):
        try:
            subprocess.Popen(
                [browser, url.strip()],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )
            return f"Opened {url} in {browser} on the Raspberry Pi screen."
        except FileNotFoundError:
            continue
    return "No browser binary found on this Raspberry Pi."
