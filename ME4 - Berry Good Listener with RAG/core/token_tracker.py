#!/usr/bin/env python3
"""
Per-Session Token & Tier 1 Cost Estimator for Berry Good Listener (ME4).
Tracks usage across Gemini Live, RAG, Web Search, Coding, Transcribe,
Image Gen, Audio Gen, and File Search Embeddings, feeding the GUI and LCD page 6.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


# Verified Gemini API Tier 1 Paid Pricing (USD per 1M tokens, Dec 2026)
# Introductory 3.8 Flash rate ($0.75/$3.75) applies through Dec 31, 2026.
MODEL_RATES_PER_M: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"in": 0.30, "out": 2.50, "cached": 0.075},
    "gemini-3.8-flash": {"in": 0.75, "out": 3.75, "cached": 0.1875},
    "gemini-4-hydrogen": {"in": 1.50, "out": 7.50, "cached": 0.375},
    "gemini-3.8-live": {"in": 0.75, "out": 4.50, "audio_in": 3.00, "audio_out": 12.00},
    "gemini-3.8-live-extended-thinking": {"in": 0.75, "out": 4.50, "audio_in": 3.00, "audio_out": 12.00},
    "gemini-3.5-transcribe-live": {"in": 3.50, "out": 21.00, "audio_in": 3.50},
    "gemini-embedding-2": {"in": 0.20, "out": 0.0},
    "gemini-2.5-computer-use-preview-10-2025": {"in": 1.25, "out": 10.00},
}

UNIT_COSTS_USD: dict[str, float] = {
    "gemini-3.1-flash-lite-image": 0.034,
    "gemini-3.1-flash-image": 0.067,
    "gemini-2.5-flash-image": 0.039,
    "gemini-3-pro-image": 0.134,
    "lyria-3-clip-preview": 0.04,
    "lyria-3-pro-preview": 0.08,
    "lyria-3.5": 0.06,
}


def _norm_model(name: str) -> str:
    return (name or "").replace("models/", "").strip().lower()


@dataclass
class TokenCostTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    audio_input_tokens: int = 0
    audio_output_tokens: int = 0
    images_generated: int = 0
    clips_generated: int = 0
    cost_usd: float = 0.0
    by_model: dict[str, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self):
        self._lock = threading.Lock()

    def record_tokens(
        self,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
        audio_input_tokens: int = 0,
        audio_output_tokens: int = 0,
    ) -> float:
        m = _norm_model(model)
        rates = MODEL_RATES_PER_M.get(m, {"in": 0.75, "out": 3.75, "cached": 0.1875})
        billable_in = max(0, int(input_tokens) - int(cached_tokens))
        delta = (
            (billable_in / 1_000_000.0) * rates.get("in", 0.75)
            + (int(cached_tokens) / 1_000_000.0) * rates.get("cached", rates.get("in", 0.75) * 0.25)
            + (int(output_tokens) / 1_000_000.0) * rates.get("out", 3.75)
            + (int(audio_input_tokens) / 1_000_000.0) * rates.get("audio_in", 3.00)
            + (int(audio_output_tokens) / 1_000_000.0) * rates.get("audio_out", 12.00)
        )
        with self._lock:
            self.input_tokens += int(input_tokens)
            self.output_tokens += int(output_tokens)
            self.cached_tokens += int(cached_tokens)
            self.audio_input_tokens += int(audio_input_tokens)
            self.audio_output_tokens += int(audio_output_tokens)
            self.cost_usd += delta
            entry = self.by_model.setdefault(m, {"tokens": 0, "cost_usd": 0.0})
            entry["tokens"] += int(input_tokens) + int(output_tokens) + int(audio_input_tokens) + int(audio_output_tokens)
            entry["cost_usd"] += delta
        return delta

    def record_usage_metadata(self, model: str, usage_metadata) -> float:
        if usage_metadata is None:
            return 0.0
        inp_total = int(getattr(usage_metadata, "prompt_token_count", 0) or 0)
        tool_inp = int(getattr(usage_metadata, "tool_use_prompt_token_count", 0) or 0)
        out_total = int(getattr(usage_metadata, "candidates_token_count", 0) or 0)
        if out_total == 0:
            out_total = int(getattr(usage_metadata, "response_token_count", 0) or 0)
        thoughts = int(getattr(usage_metadata, "thoughts_token_count", 0) or 0)
        cached = int(getattr(usage_metadata, "cached_content_token_count", 0) or 0)

        audio_in = 0
        audio_out = 0
        for d in getattr(usage_metadata, "prompt_tokens_details", None) or []:
            mod = str(getattr(d, "modality", "")).upper()
            if "AUDIO" in mod:
                audio_in += int(getattr(d, "token_count", 0) or 0)
        for d in getattr(usage_metadata, "response_tokens_details", None) or []:
            mod = str(getattr(d, "modality", "")).upper()
            if "AUDIO" in mod:
                audio_out += int(getattr(d, "token_count", 0) or 0)

        text_in = max(0, (inp_total + tool_inp) - audio_in)
        text_out = max(0, (out_total + thoughts) - audio_out)
        return self.record_tokens(
            model,
            input_tokens=text_in,
            output_tokens=text_out,
            cached_tokens=cached,
            audio_input_tokens=audio_in,
            audio_output_tokens=audio_out,
        )

    def record_audio_seconds(self, model: str, in_seconds: float = 0.0, out_seconds: float = 0.0) -> float:
        # Gemini Live audio tokenization ~ 32 tokens/sec (approx. 1,920 tok/min)
        in_tok = int(in_seconds * 32)
        out_tok = int(out_seconds * 32)
        return self.record_tokens(model, audio_input_tokens=in_tok, audio_output_tokens=out_tok)

    def record_unit(self, model: str, kind: str = "image", count: int = 1) -> float:
        m = _norm_model(model)
        cost = UNIT_COSTS_USD.get(m, 0.04) * count
        with self._lock:
            if kind == "image":
                self.images_generated += count
            else:
                self.clips_generated += count
            self.cost_usd += cost
        return cost

    def snapshot(self) -> dict:
        with self._lock:
            total = (
                self.input_tokens
                + self.output_tokens
                + self.audio_input_tokens
                + self.audio_output_tokens
            )
            return {
                "total_tokens": total,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cached_tokens": self.cached_tokens,
                "audio_tokens": self.audio_input_tokens + self.audio_output_tokens,
                "images": self.images_generated,
                "clips": self.clips_generated,
                "cost_usd": round(self.cost_usd, 5),
            }
