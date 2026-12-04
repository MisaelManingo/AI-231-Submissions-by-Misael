#!/usr/bin/env python3
"""
Toggle-Gated Google Maps Grounding Tool for Berry Good Listener w/ RAG (ME4).
Default: OFF in settings (not declared to Gemini unless enabled!).
Makes a separate Gemini call with types.Tool(google_maps=types.GoogleMaps())
anchored to the user's cached Wi-Fi/IP coordinates.
"""

from __future__ import annotations

import os

from core.retry import call_with_retry
from tools.registry import ToolContext, register_tool


@register_tool(group="maps", slow=True, ack_phrase="Checking Google Maps now.", filler_category="maps")
def search_maps(ctx: ToolContext, query: str) -> str:
    """
    Finds nearby places, landmarks, hours, or directions using Google Maps grounding anchored to
    the user's current location. Only available when Google Maps Grounding is toggled ON.
    query: Place, business, campus building, or route query (e.g. 'coffee shops near UP Diliman').
    """
    from google import genai
    from google.genai import types

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return "Google Maps search unavailable: missing GEMINI_API_KEY."

    s = ctx.settings_mgr.current if ctx.settings_mgr else None
    model = s.search_model if s else "gemini-3.8-flash"

    lat, lon, label = 14.6538, 121.0685, "UP Diliman, Quezon City, PH"
    if ctx.location_svc is not None:
        loc = ctx.location_svc.get_location()
        lat, lon, label = loc.lat, loc.lon, loc.label

    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(
        tools=[types.Tool(google_maps=types.GoogleMaps())],
        tool_config=types.ToolConfig(
            retrieval_config=types.RetrievalConfig(
                lat_lng=types.LatLng(latitude=lat, longitude=lon),
            )
        ),
    )
    prompt = (
        f"User is near {label} ({lat:.4f}, {lon:.4f}). "
        f"Answer concisely in 2-3 spoken plain-text sentences (no markdown): {query}"
    )
    resp = call_with_retry(
        lambda: client.models.generate_content(model=model, contents=prompt, config=cfg),
        max_attempts=3,
        base_delay=1.0,
        label=f"search_maps({model})",
    )
    if ctx.token_tracker:
        ctx.token_tracker.record_usage_metadata(model, getattr(resp, "usage_metadata", None))
    text = " ".join((resp.text or "").split())
    return f"[Google Maps] {text[:450]}" if text else "Google Maps returned no matching places."
