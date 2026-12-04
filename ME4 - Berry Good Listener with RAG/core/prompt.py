#!/usr/bin/env python3
"""
Behavioral System Prompt & Short Personalization Block Builder (ME4).

Architecture rule (Section 2 & 3):
- NEVER hardcode tool names or tool lists in the system prompt; tools are exposed
  exclusively through native Gemini function-calling declarations.
- Personalization block stays strictly under 150 tokens and computes current
  Asia/Manila date/time and Wi-Fi/IP location at startup.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo


USER_FULL_NAME = "Misael Andre D. Maningo"
USER_AFFILIATION = "UP Diliman, MEng AI program"
USER_TIMEZONE = "Asia/Manila"


def build_personalization_block(location_label: str = "Quezon City / UP Diliman, PH") -> str:
    """Short runtime personalization block (< 150 tokens)."""
    now = datetime.now(ZoneInfo(USER_TIMEZONE))
    dt_str = now.strftime("%A, %B %d, %Y %I:%M %p %Z")
    return (
        f"[Context] Assistant: Berry (Berry Good Listener). "
        f"User: {USER_FULL_NAME}, student at {USER_AFFILIATION}. "
        f"Timezone: {USER_TIMEZONE}. Current time: {dt_str}. "
        f"Location: {location_label}."
    )


def build_system_instruction(
    location_label: str = "Quezon City / UP Diliman, PH",
    bilingual: bool = True,
    empathy: bool = True,
    attention_gate: bool = True,
    redundancy_confirmation: bool = True,
    offline: bool = False,
) -> str:
    """
    Constructs Berry's concise behavioral prompt with ZERO hardcoded tool names.
    All capabilities are discovered natively from declared function schemas.
    """
    parts = [
        build_personalization_block(location_label),
        (
            "You are Berry, a warm, concise, full-duplex voice assistant running on a Raspberry Pi 5. "
            "Keep spoken replies brief (1 to 3 short sentences) unless the user asks for detail. "
            "Always speak a clear confirmation after completing an action."
        ),
    ]

    if bilingual:
        parts.append(
            "Understand and reply naturally in the user's language (English, Filipino/Tagalog, or Taglish). "
            "Match English with English, Filipino with Filipino, and Taglish naturally. "
            "Keep function arguments in English."
        )
    else:
        parts.append(
            "CRITICAL LANGUAGE RULE: Understand and speak strictly in English at all times. "
            "Never switch to Filipino or any other language."
        )

    if empathy:
        parts.append(
            "Respond naturally to the user's vocal tone: calm and supportive if stressed or tired, "
            "upbeat if excited, always concise."
        )

    if attention_gate:
        parts.append(
            "Respond only when speech is directed at you (addressing Berry, continuing an active exchange, "
            "or issuing a clear request). Ignore background chatter or conversations between other people silently."
        )

    parts.append(
        "Use your declared functions only when the user actually needs them; answer general knowledge directly. "
        "For document questions, cite the source filename and page/slide briefly aloud. If documents lack the answer, "
        "say so clearly before falling back to web search, and distinguish document facts from web facts. "
        "Do NOT speak filler phrases like 'Let me check', 'On it', or 'Sandali lang' before calling a tool — "
        "invoke the tool immediately (the system plays a waiting cue automatically) and deliver the answer once the tool returns. "
        "Whenever the user asks to create, build, or update a website, webpage, spreadsheet edit, or code project, "
        "always delegate it to a background coding job rather than writing raw HTML or code yourself. "
        "When that task relies on reference documents from the knowledge base, pass the relevant filenames as "
        "source files so the coding job works directly from verified read-only copies instead of guessing."
    )

    if redundancy_confirmation:
        parts.append(
            "Before starting high-impact actions (creating a repository, pushing code, starting a coding job, "
            "generating images or audio, or controlling the screen), briefly restate the action and ask for a quick yes."
        )

    if offline:
        parts.append(
            "You are currently in OFFLINE mode. Inform the user briefly and offer local-only help "
            "(hardware lights, timers, notes, local spreadsheets, GPIO experiments)."
        )

    return "\n".join(parts)
