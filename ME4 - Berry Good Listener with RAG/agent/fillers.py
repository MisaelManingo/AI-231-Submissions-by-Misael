#!/usr/bin/env python3
"""
Pre-Recorded Local WAV Filler Audio Bank & Player for Berry Good Listener w/ RAG (ME4).

Design:
- Eliminates silent/dropped spoken acknowledgments on BLOCKING long-running tools
  (web_search, search_documents, start_coding_task, search_maps, computer_use, etc.).
- Plays voice-matched local 24 kHz WAV clips (generated once via scripts/generate_fillers.py
  using gemini-3.8-live with GEMINI_VOICE_ID) directly through GMarkAudioOutputTransport,
  which feeds PipeWire WebRTC AEC3's reference sink -> 0 ms network latency, $0.00 API cost,
  and zero self-interruption.
- Respects `language_mode`:
    * `en_only` -> strictly English filler clips & text.
    * `en_fil`  -> automatically chooses Filipino/Taglish filler when the user's recent
                   utterance contains Filipino/Tagalog cues, otherwise English.
"""

from __future__ import annotations

import re
import threading
import wave
from pathlib import Path
from typing import Optional

import numpy as np


# Authoritative catalog shared by runtime player and scripts/generate_fillers.py
# Structure: FILLER_CATALOG[lang][category] = [(filename_stem, spoken_phrase), ...]
FILLER_CATALOG: dict[str, dict[str, list[tuple[str, str]]]] = {
    "en": {
        "rag": [
            ("rag_1", "Let me check your documents."),
            ("rag_2", "One moment, checking your files."),
        ],
        "web_search": [
            ("web_search_1", "On it, searching the web."),
            ("web_search_2", "Let me look that up online."),
        ],
        "coding": [
            ("coding_1", "On it, starting the coding task."),
            ("coding_2", "Got it, kicking off that code job now."),
        ],
        "maps": [
            ("maps_1", "Checking Google Maps now."),
        ],
        "computer_use": [
            ("computer_use_1", "Looking at the screen now."),
        ],
        "media_gen": [
            ("media_gen_1", "On it, generating that for you now."),
        ],
        "github": [
            ("github_1", "Working on GitHub now."),
        ],
        "gpio": [
            ("gpio_1", "Running a safe check on your GPIO script."),
        ],
        "general": [
            ("general_1", "On it, one moment."),
            ("general_2", "Let me check on that."),
        ],
    },
    "en_fil": {
        "rag": [
            ("rag_1", "Sige, tingnan ko sa documents mo."),
            ("rag_2", "Sandali lang, titingnan ko sa files."),
        ],
        "web_search": [
            ("web_search_1", "Sandali lang, ise-search ko sa web."),
            ("web_search_2", "Sige, hahanapin ko online."),
        ],
        "coding": [
            ("coding_1", "Sige, sisimulan ko na ang coding task."),
            ("coding_2", "Sige, gagawin ko na yung code sa background."),
        ],
        "maps": [
            ("maps_1", "Sandali lang, titingnan ko sa Google Maps."),
        ],
        "computer_use": [
            ("computer_use_1", "Titingnan ko ang screen ngayon."),
        ],
        "media_gen": [
            ("media_gen_1", "Sige, ginagawa ko na ngayon."),
        ],
        "github": [
            ("github_1", "Sige, inaayos ko na sa GitHub."),
        ],
        "gpio": [
            ("gpio_1", "Sandali lang, i-check ko muna ang GPIO script."),
        ],
        "general": [
            ("general_1", "Sige, sandali lang."),
            ("general_2", "Sandali lang, titingnan ko."),
        ],
    },
}

# Common Filipino/Tagalog/Taglish function words and cues for lightweight utterance language detection
_FILIPINO_WORDS = frozenset({
    "ano", "anong", "sino", "sinong", "saan", "nasaan", "kailan", "bakit", "paano", "pano",
    "pwede", "puwede", "paki", "pakihanap", "pakitingnan", "tulungan", "hanapin", "tingnan",
    "tignan", "gumawa", "gawa", "gawin", "basahin", "sabihin", "itanong", "tanong",
    "ako", "ikaw", "ka", "siya", "tayo", "kami", "kayo", "sila", "ko", "mo", "niya", "natin", "namin",
    "ang", "mga", "sa", "ng", "na", "pa", "ba", "po", "opo", "hindi", "di", "oo", "sige", "oo",
    "kung", "para", "tungkol", "balita", "dokumento", "larawan", "kanta", "musika", "ilaw",
    "oras", "panahon", "ulit", "nga", "lang", "naman", "kasi", "dito", "diyan", "doon",
    "ito", "iyan", "iyon", "meron", "mayroon", "may", "wala", "walang", "yung", "ung", "yun",
    "ngayon", "bukas", "kahapon", "kailangan", "gusto", "ayaw", "punta", "malapit", "saan",
    "kumusta", "kamusta", "salamat", "pasensya", "sandali", "pakisabi", "pakibasa", "pakisearch",
    "maghanap", "magsearch", "magtanong", "naman", "talaga", "medyo", "sobrang", "grabe",
})
_WORD_RE = re.compile(r"[a-zA-Z']+")


def detect_filipino_utterance(text: str) -> bool:
    """Lightweight heuristic returning True when `text` contains Filipino/Tagalog/Taglish cues."""
    if not text:
        return False
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if not tokens:
        return False
    # High-confidence Tagalog markers (single hit is enough)
    strong = {
        "ano", "anong", "sino", "saan", "nasaan", "kailan", "bakit", "paano", "pano",
        "pwede", "puwede", "paki", "pakihanap", "pakitingnan", "pakisearch", "pakibasa",
        "hanapin", "tingnan", "tignan", "gumawa", "gawin", "balita", "dokumento", "ilaw",
        "kumusta", "kamusta", "salamat", "hindi", "meron", "mayroon", "wala", "walang",
        "yung", "ngayon", "tungkol", "kailangan", "gusto", "natin", "namin", "opo", "sige",
    }
    if any(tok in strong for tok in tokens):
        return True
    # Otherwise require >= 2 softer Filipino particles/pronouns to avoid false positives on English words
    hits = sum(1 for tok in tokens if tok in _FILIPINO_WORDS)
    return hits >= 2


def _load_wav_as_stereo_48k(wav_path: Path, target_rate: int = 48000) -> Optional[np.ndarray]:
    """Loads a local PCM16 mono/stereo WAV file and resamples cleanly to 48 kHz float32 stereo."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sampwidth != 2 or not raw:
            return None
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)

        if sr == 24000 and target_rate == 48000:
            arr_48k = np.repeat(arr, 2)
        elif sr == 16000 and target_rate == 48000:
            arr_48k = np.repeat(arr, 3)
        elif sr == target_rate:
            arr_48k = arr
        else:
            target_len = max(1, int(round(len(arr) * target_rate / float(sr))))
            arr_48k = np.interp(
                np.linspace(0, max(0, len(arr) - 1), target_len),
                np.arange(len(arr)),
                arr,
            ).astype(np.float32)

        return np.column_stack((arr_48k, arr_48k)).astype(np.float32)
    except Exception as exc:
        print(f"⚠️ [FILLERS]: Could not load {wav_path.name}: {exc}", flush=True)
        return None


class LocalFillerPlayer:
    """
    Preloads local WAV fillers into memory and plays them via GMarkAudioSystem
    when slow tools trigger (0 ms network wait, $0.00 API cost, PipeWire AEC3 protected).
    """

    def __init__(
        self,
        fillers_dir: Path,
        audio_system=None,
        language_mode: str = "en_fil",
    ):
        self.fillers_dir = Path(fillers_dir)
        self.audio_system = audio_system
        self.language_mode = language_mode if language_mode in ("en_fil", "en_only") else "en_fil"
        self._last_user_is_filipino = False
        self._lock = threading.Lock()
        self._rr_index: dict[tuple[str, str], int] = {}
        # _bank[lang][category] = [(phrase, stereo_48k_or_None), ...]
        self._bank: dict[str, dict[str, list[tuple[str, Optional[np.ndarray]]]]] = {}
        self.loaded_wav_count = 0
        self.reload()

    def reload(self) -> int:
        """Loads all available pre-recorded WAV clips from disk into memory."""
        bank: dict[str, dict[str, list[tuple[str, Optional[np.ndarray]]]]] = {}
        loaded = 0
        for lang, cats in FILLER_CATALOG.items():
            bank[lang] = {}
            for cat, entries in cats.items():
                items: list[tuple[str, Optional[np.ndarray]]] = []
                for stem, phrase in entries:
                    wp = self.fillers_dir / lang / f"{stem}.wav"
                    pcm = _load_wav_as_stereo_48k(wp) if wp.exists() else None
                    if pcm is not None:
                        loaded += 1
                    items.append((phrase, pcm))
                bank[lang][cat] = items
        with self._lock:
            self._bank = bank
            self.loaded_wav_count = loaded
        if loaded:
            print(f"🔊 [FILLERS]: Preloaded {loaded} local WAV filler clips from {self.fillers_dir}", flush=True)
        else:
            print(
                f"ℹ️  [FILLERS]: No local WAV clips in {self.fillers_dir} yet "
                "(run scripts/generate_fillers.py to generate voice-matched fillers).",
                flush=True,
            )
        return loaded

    def set_language_mode(self, mode: str) -> None:
        self.language_mode = "en_only" if str(mode).lower() == "en_only" else "en_fil"
        if self.language_mode == "en_only":
            self._last_user_is_filipino = False

    def observe_user_text(self, text: str) -> None:
        """Updates recent user language state so bilingual mode plays matching Filipino/English fillers."""
        if self.language_mode == "en_only":
            self._last_user_is_filipino = False
            return
        if text and text.strip():
            self._last_user_is_filipino = detect_filipino_utterance(text)

    def _active_bank_lang(self) -> str:
        if self.language_mode == "en_only":
            return "en"
        return "en_fil" if self._last_user_is_filipino else "en"

    def select_clip(self, category: str) -> tuple[str, Optional[np.ndarray]]:
        """Selects the next round-robin (phrase, stereo_48k_pcm) for the given category and active language."""
        lang = self._active_bank_lang()
        cat_key = category if category in FILLER_CATALOG.get(lang, {}) else "general"
        with self._lock:
            items = self._bank.get(lang, {}).get(cat_key) or self._bank.get("en", {}).get("general") or []
            if not items:
                return ("On it.", None)
            key = (lang, cat_key)
            idx = self._rr_index.get(key, 0) % len(items)
            self._rr_index[key] = idx + 1
            phrase, pcm = items[idx]
            # If the chosen Filipino WAV isn't generated yet, fall back to English WAV for audio while keeping text
            if pcm is None and lang != "en":
                en_items = self._bank.get("en", {}).get(cat_key) or self._bank.get("en", {}).get("general") or []
                for _en_phrase, en_pcm in en_items:
                    if en_pcm is not None:
                        pcm = en_pcm
                        break
            return phrase, pcm

    def play(self, category: str = "general", fallback_text: str = "") -> tuple[str, bool]:
        """
        Immediately queues the local WAV filler into GMarkAudioSystem (non-blocking).
        Returns (display_phrase, audio_was_played).
        """
        phrase, pcm = self.select_clip(category)
        display_phrase = phrase or fallback_text or "On it."
        played = False
        if pcm is not None and self.audio_system is not None and hasattr(self.audio_system, "play_local_pcm_48k"):
            try:
                self.audio_system.play_local_pcm_48k(pcm)
                played = True
            except Exception as exc:
                print(f"⚠️ [FILLERS]: Playback failed ({exc})", flush=True)
        return display_phrase, played
