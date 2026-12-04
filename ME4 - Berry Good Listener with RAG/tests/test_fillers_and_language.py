#!/usr/bin/env python3
"""Unit tests for local WAV filler bank, VAD strict gating, filler barge-in guard, and Language Mode."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.audio_transport import GMarkAudioOutputTransport
from agent.fillers import LocalFillerPlayer, detect_filipino_utterance
from agent.vad import LocalVADBargeInProcessor
from core.prompt import build_system_instruction
from core.settings import SettingsManager
from pipecat.frames.frames import Frame, InputAudioRawFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def _write_test_wav(path: Path, sr: int = 24000, dur_s: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    pcm = (np.sin(2 * np.pi * 440.0 * t) * 8000).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)


def test_detect_filipino_utterance_and_filler_language_selection():
    assert detect_filipino_utterance("Ano ang balita ngayon tungkol sa AI?") is True
    assert detect_filipino_utterance("Pwede mo bang i-check yung PDF?") is True
    assert detect_filipino_utterance("What is the weather in Quezon City today?") is False
    assert detect_filipino_utterance("Search the web for Raspberry Pi 5 specs.") is False

    with tempfile.TemporaryDirectory() as td:
        fdir = Path(td)
        _write_test_wav(fdir / "en" / "rag_1.wav")
        _write_test_wav(fdir / "en_fil" / "rag_1.wav")

        played_chunks = []

        class _DummyAudio:
            def play_local_pcm_48k(self, pcm):
                played_chunks.append(pcm.shape)
                return len(pcm) / 48000.0

        player = LocalFillerPlayer(fdir, audio_system=_DummyAudio(), language_mode="en_fil")
        assert player.loaded_wav_count == 2

        # English utterance in en_fil mode -> English filler
        player.observe_user_text("Summarize the briefing slides")
        phrase, ok = player.play("rag")
        assert ok is True
        assert "documents" in phrase.lower() or "files" in phrase.lower()
        assert len(played_chunks) == 1 and played_chunks[0][1] == 2

        # Filipino/Taglish utterance in en_fil mode -> Filipino/Taglish filler
        player.observe_user_text("Pwede mo bang tingnan ang documents ko?")
        phrase_fil, ok_fil = player.play("rag")
        assert ok_fil is True
        assert any(w in phrase_fil.lower() for w in ("sige", "sandali", "tingnan", "titingnan"))

        # English Only mode -> strictly English even if user speaks Tagalog
        player.set_language_mode("en_only")
        player.observe_user_text("Ano ang nakalagay sa dokumento?")
        phrase_en, _ = player.play("rag")
        assert not any(w in phrase_en.lower() for w in ("sige", "sandali", "tingnan"))


def test_output_transport_local_pcm_sets_filler_guard():
    out = GMarkAudioOutputTransport()
    pcm = np.zeros((4800, 2), dtype=np.float32)  # 0.1 s @ 48 kHz
    dur = out.play_local_pcm_48k(pcm)
    assert abs(dur - 0.1) < 1e-3
    assert out.is_playing is True
    assert not out.playback_queue.empty()
    assert out.filler_playing_until > 0.0


@pytest.mark.asyncio
async def test_vad_emits_zero_audio_during_playback_and_filler():
    class _Transport:
        def __init__(self, filler: bool = False):
            self.is_playing = True
            self.is_filler_playing = filler
            self.cancelled = False

        def cancel_playback_immediately(self):
            self.cancelled = True
            self.is_playing = False
            return 0.5

    transport = _Transport(filler=False)
    vad = LocalVADBargeInProcessor(audio_transport=transport, confirm_ms=128)
    audio_frames = []

    class _Sink(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                audio_frames.append(frame)

    pipeline = Pipeline([vad, _Sink()])
    task = PipelineTask(pipeline)
    runner = PipelineRunner()
    rt = asyncio.create_task(runner.run(task))
    await asyncio.sleep(0.15)

    # 1. During playback with no barge-in: ZERO silent InputAudioRawFrames sent downstream
    rng = np.random.default_rng(7)
    for _ in range(8):
        noise = (rng.normal(0, 0.005, 512).astype(np.float32) * 32767).astype(np.int16).tobytes()
        await vad.queue_frame(InputAudioRawFrame(audio=noise, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.015)

    assert len(audio_frames) == 0, "Playback must emit ZERO silent frames downstream!"

    # 2. During active local WAV filler: even loud audio does NOT self-interrupt
    transport.is_filler_playing = True
    loud = (np.sin(2 * np.pi * 200 * np.arange(512) / 16000.0) * 18000).astype(np.int16).tobytes()
    for _ in range(6):
        await vad.queue_frame(InputAudioRawFrame(audio=loud, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.015)

    await runner.cancel()
    await rt
    assert not transport.cancelled, "Local WAV filler must not self-interrupt!"
    assert len(audio_frames) == 0


def test_prompt_and_settings_language_mode():
    with tempfile.TemporaryDirectory() as td:
        mgr = SettingsManager(Path(td) / "s.json")
        assert mgr.current.language_mode == "en_fil"
        assert mgr.current.coding_backend == "agy_cli"
        mgr.update({"language_mode": "en_only", "coding_backend": "gemini_api"})
        mgr2 = SettingsManager(Path(td) / "s.json")
        assert mgr2.current.language_mode == "en_only"
        assert mgr2.current.coding_backend == "gemini_api"

    p_bi = build_system_instruction(bilingual=True)
    p_en = build_system_instruction(bilingual=False)
    assert "Taglish" in p_bi
    assert "strictly in English" in p_en
    assert "Do NOT speak filler phrases" in p_bi
    assert "Do NOT speak filler phrases" in p_en
