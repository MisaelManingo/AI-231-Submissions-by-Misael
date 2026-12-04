#!/usr/bin/env python3
"""
One-Time Voice-Matched Filler WAV Generator for Berry Good Listener w/ RAG (ME4).

Connects to `models/gemini-3.8-live` using the exact same `GEMINI_VOICE_ID` (`Kore`)
and 24 kHz mono PCM16 output format as Berry's live voice sessions, generates each
short filler clip in `agent/fillers.py` (`en` and `en_fil`), trims silence, normalizes
RMS loudness, and saves clean RIFF WAV files to `assets/fillers/{en,en_fil}/`.

Usage:
    /home/misael/AI_231_venv/bin/python3 scripts/generate_fillers.py
    /home/misael/AI_231_venv/bin/python3 scripts/generate_fillers.py --force
    /home/misael/AI_231_venv/bin/python3 scripts/generate_fillers.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.fillers import FILLER_CATALOG
from config import GEMINI_LIVE_MODEL, GEMINI_VOICE_ID, GOOGLE_API_KEY

SAMPLE_RATE = 24000
FILLERS_DIR = BASE_DIR / "assets" / "fillers"


def _trim_and_normalize(pcm_bytes: bytes, sr: int = SAMPLE_RATE, target_rms: float = 0.16) -> bytes:
    """Trims leading/trailing silence and normalizes RMS to match Gemini Live playback volume."""
    if not pcm_bytes:
        return b""
    samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) < 480:
        return pcm_bytes

    # Find speech bounds above -40 dBFS (~0.01) with 40 ms lead/tail pad
    abs_s = np.abs(samples)
    above = np.where(abs_s > 0.012)[0]
    if len(above) > 0:
        pad = int(0.04 * sr)
        start = max(0, int(above[0]) - pad)
        end = min(len(samples), int(above[-1]) + pad)
        samples = samples[start:end]

    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms > 1e-4:
        gain = min(2.2, target_rms / rms)
        samples = np.clip(samples * gain, -0.96, 0.96)

    # Apply tiny 8 ms fade-in / fade-out to prevent speaker clicks
    fade = min(int(0.008 * sr), len(samples) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        samples[:fade] *= ramp
        samples[-fade:] *= ramp[::-1]

    return (samples * 32767.0).astype("<i2").tobytes()


def _write_wav(path: Path, pcm_bytes: bytes, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)


async def _synthesize_one(client, model: str, voice: str, phrase: str, lang: str) -> bytes:
    from google.genai import types

    lang_hint = (
        "Speak naturally in warm Filipino/Taglish with a crisp, friendly Philippine tone."
        if lang == "en_fil"
        else "Speak naturally in warm, concise English."
    )
    sys_inst = (
        f"You are a voice-over synthesizer. {lang_hint} "
        "Speak ONLY the exact phrase inside quotes—no extra words, no greeting, no follow-up."
    )
    cfg = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
            language_code="en-US" if lang == "en" else None,
        ),
        system_instruction=sys_inst,
    )

    audio_buf = bytearray()
    async with client.aio.live.connect(model=model, config=cfg) as session:
        await session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[types.Part(text=f'Say ONLY this exact short phrase naturally: "{phrase}"')],
            ),
            turn_complete=True,
        )
        # Gemini 3.x Live expects a realtime nudge alongside client_content
        await session.send_realtime_input(text=" ")

        async def _recv():
            async for msg in session.receive():
                sc = getattr(msg, "server_content", None)
                if sc and sc.model_turn and sc.model_turn.parts:
                    for part in sc.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            audio_buf.extend(part.inline_data.data)
                if sc and sc.turn_complete and audio_buf:
                    break

        await asyncio.wait_for(_recv(), timeout=20.0)

    return bytes(audio_buf)


async def generate_all(force: bool = False, dry_run: bool = False, only_category: str = "") -> int:
    from google import genai

    tasks: list[tuple[str, str, str, str, Path]] = []
    for lang, cats in FILLER_CATALOG.items():
        for cat, entries in cats.items():
            if only_category and cat != only_category:
                continue
            for stem, phrase in entries:
                out_path = FILLERS_DIR / lang / f"{stem}.wav"
                if out_path.exists() and not force:
                    continue
                tasks.append((lang, cat, stem, phrase, out_path))

    if not tasks:
        print(f"✅ All filler WAV clips already exist in {FILLERS_DIR} (use --force to regenerate).")
        return 0

    print(
        f"🎙️  Generating {len(tasks)} voice-matched filler WAVs "
        f"(model={GEMINI_LIVE_MODEL}, voice={GEMINI_VOICE_ID}) -> {FILLERS_DIR}"
    )
    if dry_run:
        for lang, cat, stem, phrase, out_path in tasks:
            print(f"  [dry-run] {lang}/{stem}.wav ({cat}): {phrase!r}")
        return 0

    if not GOOGLE_API_KEY:
        print("❌ Missing GEMINI_API_KEY / GOOGLE_API_KEY in .env.")
        return 1

    client = genai.Client(api_key=GOOGLE_API_KEY)
    ok_count = 0
    for idx, (lang, cat, stem, phrase, out_path) in enumerate(tasks, start=1):
        print(f"  [{idx}/{len(tasks)}] {lang}/{stem}.wav <- {phrase!r} ...", end=" ", flush=True)
        raw = b""
        for attempt in range(1, 3):
            try:
                raw = await _synthesize_one(client, GEMINI_LIVE_MODEL, GEMINI_VOICE_ID, phrase, lang)
                if raw:
                    break
            except Exception as exc:
                if attempt == 2:
                    print(f"FAILED ({exc})")
                else:
                    await asyncio.sleep(1.5)
        if not raw:
            continue
        clean = _trim_and_normalize(raw)
        _write_wav(out_path, clean)
        dur = len(clean) / (2.0 * SAMPLE_RATE)
        print(f"OK ({dur:.2f}s, {len(clean) // 1024} KB)")
        ok_count += 1
        await asyncio.sleep(0.3)

    print(f"✅ Generated {ok_count}/{len(tasks)} local filler WAV clips.")
    return 0 if ok_count == len(tasks) else 2


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate voice-matched local WAV fillers for Berry ME4.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing WAV files")
    parser.add_argument("--dry-run", action="store_true", help="List clips that would be generated without calling API")
    parser.add_argument("--category", type=str, default="", help="Generate only one category (e.g. rag, web_search)")
    args = parser.parse_args()
    rc = asyncio.run(generate_all(force=args.force, dry_run=args.dry_run, only_category=args.category))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
