#!/usr/bin/env python3
"""Unit tests for Phase 1: AEC backends, Silero VAD hysteresis barge-in, and startup health check."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import fftconvolve

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.aec_backends import PlaybackReference, PythonPBFDAFAEC, SpeexDSPAEC
from agent.audio_transport import GMarkAudioOutputTransport, compute_spectrum_12
from agent.health_check import run_startup_health_check
from agent.vad import LocalVADBargeInProcessor
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    UserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def _make_speech_like(n_samples: int, sr: int = 16000, amp: float = 0.25, f0: float = 160.0) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / sr
    mod = 0.65 + 0.35 * np.sin(2 * np.pi * 4.2 * t)
    sig = (
        0.55 * np.sin(2 * np.pi * f0 * t)
        + 0.30 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
    )
    return (amp * mod * sig).astype(np.float32)


def _simulate_echo(far_end: np.ndarray, delay_samples: int = 128, gain: float = 0.65) -> np.ndarray:
    rng = np.random.default_rng(42)
    ir = np.zeros(delay_samples + 400, dtype=np.float32)
    ir[delay_samples] = 1.0
    t = np.arange(400, dtype=np.float32) / 16000.0
    ir[delay_samples:] += rng.normal(0, 0.12, 400).astype(np.float32) * np.exp(-t / 0.02)
    ir *= gain
    return fftconvolve(far_end, ir)[: len(far_end)].astype(np.float32)


def test_no_listen_probe_methods_exist():
    """Verifies ME3's periodic pause-to-listen loop was completely removed."""
    out = GMarkAudioOutputTransport()
    assert not hasattr(out, "set_listen_pause")
    assert not hasattr(out, "pause_target")
    assert not hasattr(LocalVADBargeInProcessor, "_probe_step")


def test_speexdsp_aec_reduces_echo():
    """SpeexDSP C library AEC + RES achieves strong echo attenuation (> 10 dB ERLE)."""
    sr = 16000
    n = sr * 8
    rng = np.random.default_rng(7)
    far = (rng.normal(0, 0.18, n)).astype(np.float32)
    echo = _simulate_echo(far, delay_samples=160, gain=0.7)
    aec = SpeexDSPAEC(sample_rate=sr, frame_size=512, filter_length_ms=256)
    try:
        out = np.zeros(n, dtype=np.float32)
        for i in range(0, n - 512, 512):
            out[i : i + 512] = aec.process(echo[i : i + 512], far[i : i + 512])
        tail_mic = float(np.sqrt(np.mean(echo[sr * 4 :] ** 2)))
        tail_out = float(np.sqrt(np.mean(out[sr * 4 :] ** 2)))
        erle_db = 20.0 * np.log10(tail_mic / (tail_out + 1e-12))
        assert erle_db > 10.0, f"Expected SpeexDSP ERLE > 10 dB, got {erle_db:.1f} dB"
    finally:
        aec.close()


def test_python_pbfdaf_aec_reduces_echo():
    """Delay-aligned Python PBFDAF + RES achieves strong echo attenuation (> 10 dB ERLE)."""
    sr = 16000
    n = sr * 8
    rng = np.random.default_rng(9)
    far = (rng.normal(0, 0.18, n)).astype(np.float32)
    echo = _simulate_echo(far, delay_samples=160, gain=0.7)
    aec = PythonPBFDAFAEC(frame_size=512, partitions=8, mu=0.55)
    out = np.zeros(n, dtype=np.float32)
    for i in range(0, n - 512, 512):
        out[i : i + 512] = aec.process(echo[i : i + 512], far[i : i + 512])
    tail_mic = float(np.sqrt(np.mean(echo[sr * 4 :] ** 2)))
    tail_out = float(np.sqrt(np.mean(out[sr * 4 :] ** 2)))
    erle_db = 20.0 * np.log10(tail_mic / (tail_out + 1e-12))
    assert erle_db > 10.0, f"Expected PBFDAF ERLE > 10 dB, got {erle_db:.1f} dB"


def test_spectrum_12_shape_and_bounds():
    sig = _make_speech_like(512, amp=0.4)
    bins = compute_spectrum_12(sig, 16000)
    assert len(bins) == 12
    assert all(0.0 <= b <= 1.0 for b in bins)
    assert max(bins) > 0.1


class _MockTransport:
    def __init__(self):
        self.is_playing = True
        self.cancelled = False
        self.cancel_ts = 0.0

    def cancel_playback_immediately(self):
        self.cancelled = True
        self.is_playing = False
        self.cancel_ts = time.perf_counter()
        return 0.5


@pytest.mark.asyncio
async def test_vad_barge_in_under_200ms_and_rejects_noise():
    transport = _MockTransport()
    vad = LocalVADBargeInProcessor(audio_transport=transport, confirm_ms=128)
    received = []

    class _Sink(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            received.append(type(frame).__name__)

    pipeline = Pipeline([vad, _Sink()])
    task = PipelineTask(pipeline)
    runner = PipelineRunner()
    rt = asyncio.create_task(runner.run(task))
    await asyncio.sleep(0.25)

    # 1. Residual echo/noise frames during playback must NOT trigger barge-in
    rng = np.random.default_rng(1)
    for _ in range(12):
        noise = (rng.normal(0, 0.008, 512).astype(np.float32) * 32767).astype(np.int16).tobytes()
        await vad.queue_frame(InputAudioRawFrame(audio=noise, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.032)
    assert not transport.cancelled, "Residual echo noise falsely triggered barge-in!"

    # 2. Sustained user speech must stop playback within ~200 ms of onset
    speech = _make_speech_like(512 * 8, amp=0.55, f0=155.0)
    for i in range(8):
        chunk = (np.clip(speech[i * 512 : (i + 1) * 512], -0.95, 0.95) * 32767).astype(np.int16).tobytes()
        await vad.queue_frame(InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.032)
        if transport.cancelled:
            break

    await asyncio.sleep(0.15)
    await runner.cancel()
    await rt

    assert transport.cancelled, "Sustained speech did not trigger barge-in!"
    assert "InterruptionFrame" in received
    assert "UserStartedSpeakingFrame" in received
    assert vad.last_barge_latency_ms is not None and vad.last_barge_latency_ms <= 220.0, (
        f"Barge-in latency too high: {vad.last_barge_latency_ms} ms"
    )


@pytest.mark.asyncio
async def test_vad_paused_state_blocks_audio_and_routes_wake():
    transport = _MockTransport()
    transport.is_playing = False
    vad = LocalVADBargeInProcessor(audio_transport=transport)
    wake_chunks = []
    forwarded = []
    vad.wake_audio_callback = lambda b: wake_chunks.append(len(b))
    vad.set_paused(True)

    class _Sink(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                forwarded.append(frame)

    pipeline = Pipeline([vad, _Sink()])
    task = PipelineTask(pipeline)
    runner = PipelineRunner()
    rt = asyncio.create_task(runner.run(task))
    await asyncio.sleep(0.15)

    pcm = (np.ones(512, dtype=np.int16) * 5000).tobytes()
    for _ in range(4):
        await vad.queue_frame(InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.02)

    await runner.cancel()
    await rt

    assert len(forwarded) == 0, "PAUSED state must send zero mic audio downstream!"
    assert len(wake_chunks) == 4, "PAUSED state must feed mic audio to wake-word callback!"


@pytest.mark.asyncio
async def test_startup_health_check_offline_no_key():
    report = await run_startup_health_check(api_key="")
    assert report.status == "offline"
