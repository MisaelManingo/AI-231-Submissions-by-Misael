#!/usr/bin/env python3
"""
G-MARK Micro Go Hardware Gain Calibration & AEC Barge-In Measurement Script (ME4).

1. Calibrates BOTH speaker (PCM) and mic (Mic) hardware mixer levels so Berry's
   own speech does not clip the mic preamp (crucial for AEC convergence).
2. Benchmarks all 3 AEC backends on real G-MARK Micro Go hardware:
     - PipeWire module-echo-cancel (WebRTC AEC3)
     - SpeexDSP C library (libspeexdsp.so.1 + RES)
     - Python Delay-Aligned PBFDAF + RES
3. Measures:
     - Raw mic peak & clipping % during playback
     - ERLE (Echo Return Loss Enhancement, dB)
     - False-trigger rate during Berry's continuous speech (triggers / 60 s)
     - Barge-in stop latency (p50, p95, max ms) via synthetic near-end injection
       over live residual echo (and optional --interactive live voice mode).

Usage:
  ~/AI_231_venv/bin/python3 tests/measure_barge_in.py --compare-backends
  ~/AI_231_venv/bin/python3 tests/measure_barge_in.py --calibrate-gain
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import scipy.signal
import sounddevice as sd
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.aec_backends import (
    PipeWireEchoCancelManager,
    PythonPBFDAFAEC,
    SpeexDSPAEC,
    calibrate_gmark_mixer,
    find_gmark_alsa_card,
)
from agent.audio_transport import find_audio_device_indices
from agent.vad import BARGE_FLOOR_MULT, BARGE_MIN_RMS, BARGE_ONSET_CONF, BARGE_SUSTAIN_CONF
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams


def _load_or_make_speech(duration_s: float = 12.0, sr: int = 16000) -> np.ndarray:
    """Uses recorded speech sample if available, else realistic modulated speech-band signal."""
    rec_dir = BASE_DIR.parent / "ME 3 - Full-duplex Agent" / "tests" / "recordings"
    for name in ("user_voice_16k_processed.wav", "live_splice_turn_4.wav"):
        p = rec_dir / name
        if p.exists():
            data, fs = sf.read(str(p), dtype="float32")
            if data.ndim > 1:
                data = data[:, 0]
            if fs != sr:
                data = scipy.signal.resample(data, int(len(data) * sr / fs)).astype(np.float32)
            # Normalize to RMS 0.14 (typical TTS speech level)
            rms = float(np.sqrt(np.mean(data ** 2))) + 1e-9
            data = np.clip(data / rms * 0.14, -0.85, 0.85)
            reps = int(np.ceil((duration_s * sr) / len(data)))
            return np.tile(data, reps)[: int(duration_s * sr)].astype(np.float32)

    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.1 * t) * np.cos(2 * np.pi * 1.3 * t)
    sig = (
        0.5 * np.sin(2 * np.pi * 165 * t)
        + 0.3 * np.sin(2 * np.pi * 330 * t)
        + 0.2 * np.sin(2 * np.pi * 520 * t)
    )
    return (0.22 * env * sig).astype(np.float32)


def _record_play_raw_alsa(play_16k: np.ndarray, speaker_gain: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
    """Plays 16k mono on G-MARK (upsampled to 48k stereo) and captures 16k mono raw mic simultaneously."""
    in_idx, out_idx = find_audio_device_indices()
    n16 = len(play_16k)
    play_48k = np.repeat(play_16k * speaker_gain, 3).astype(np.float32)
    stereo_48k = np.column_stack((play_48k, play_48k))

    rec_chunks = []
    pos = [0]
    done = threading.Event()

    def out_cb(outdata, frames, time_info, status):
        p = pos[0]
        end = min(p + frames, len(stereo_48k))
        n = end - p
        if n > 0:
            outdata[:n] = stereo_48k[p:end]
        if n < frames:
            outdata[n:] = 0
            done.set()
        pos[0] = end

    def in_cb(indata, frames, time_info, status):
        rec_chunks.append(indata[:, 0].copy())

    with sd.InputStream(device=in_idx, channels=1, samplerate=48000, blocksize=1536, dtype="float32", callback=in_cb), \
         sd.OutputStream(device=out_idx, channels=2, samplerate=48000, blocksize=960, dtype="float32", callback=out_cb):
        done.wait(timeout=len(play_16k) / 16000.0 + 2.0)
        time.sleep(0.25)

    raw_48k = np.concatenate(rec_chunks) if rec_chunks else np.zeros(len(play_48k), dtype=np.float32)
    sos_lpf = scipy.signal.butter(4, 7500, btype="lowpass", fs=48000, output="sos")
    mic_16k = scipy.signal.sosfilt(sos_lpf, raw_48k)[::3].astype(np.float32)
    sos_hpf = scipy.signal.butter(2, 95, btype="highpass", fs=16000, output="sos")
    mic_16k = scipy.signal.sosfilt(sos_hpf, mic_16k).astype(np.float32)
    m = min(len(mic_16k), n16)
    return mic_16k[:m], (play_16k[:m] * speaker_gain).astype(np.float32)


def _record_play_pipewire_aec(play_16k: np.ndarray, speaker_gain: float = 0.55) -> np.ndarray:
    """Plays into PipeWire WebRTC AEC sink and captures from PipeWire AEC source."""
    mgr = PipeWireEchoCancelManager(sample_rate=48000)
    if not mgr.start():
        raise RuntimeError("PipeWire WebRTC AEC manager failed to start")
    env = PipeWireEchoCancelManager._env()
    play_48k = np.repeat(play_16k * speaker_gain, 3).astype(np.float32)
    stereo_48k = np.column_stack((play_48k, play_48k))
    pcm_out = (np.clip(stereo_48k, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    try:
        rec = subprocess.Popen(
            [
                "pw-record", "-a", "--target", mgr.SOURCE_NAME,
                "--rate", "16000", "--channels", "1", "--format", "s16", "--latency", "20ms", "-",
            ],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
        )
        play = subprocess.Popen(
            [
                "pw-play", "-a", "--target", mgr.SINK_NAME,
                "--rate", "48000", "--channels", "2", "--format", "s16", "--latency", "20ms", "-",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
        )
        rec_bytes = bytearray()

        def _reader():
            while True:
                b = rec.stdout.read(2048)
                if not b:
                    break
                rec_bytes.extend(b)

        t_r = threading.Thread(target=_reader, daemon=True)
        t_r.start()
        time.sleep(0.25)  # let graph settle
        # Stream at real-time pace
        step = 960 * 4  # 20 ms stereo s16
        for i in range(0, len(pcm_out), step):
            play.stdin.write(pcm_out[i : i + step])
            play.stdin.flush()
        play.stdin.close()
        play.wait(timeout=5)
        time.sleep(0.25)
        rec.terminate()
        rec.wait(timeout=2)
        t_r.join(timeout=1)

        arr = np.frombuffer(bytes(rec_bytes), dtype="<i2").astype(np.float32) / 32768.0
        sos_hpf = scipy.signal.butter(2, 95, btype="highpass", fs=16000, output="sos")
        arr = scipy.signal.sosfilt(sos_hpf, arr).astype(np.float32)
        return arr[: len(play_16k)]
    finally:
        mgr.stop()


def estimate_delay_samples(mic: np.ndarray, ref: np.ndarray, max_delay_ms: int = 300) -> int:
    """Cross-correlates mic and ref envelopes to find exact acoustic + buffer delay."""
    max_d = int(max_delay_ms * 16)
    n = min(len(mic), len(ref), 16000 * 5)
    m = mic[:n] - np.mean(mic[:n])
    r = ref[:n] - np.mean(ref[:n])
    corr = scipy.signal.correlate(m, r, mode="full")
    zero = n - 1
    window = corr[zero : zero + max_d]
    return int(np.argmax(np.abs(window)))


def evaluate_vad_metrics(
    residual_16k: np.ndarray,
    near_end_speech_16k: np.ndarray,
    confirm_frames: int = 4,
) -> dict:
    """
    Runs Silero VAD hysteresis on echo-only residual to count false triggers, then
    injects near-end user speech at 10 offsets to measure barge-in stop latency (ms).
    """
    vad = SileroVADAnalyzer(params=VADParams(confidence=0.45, start_secs=0.096, stop_secs=0.75))
    vad.set_sample_rate(16000)

    # 1. False-trigger rate during echo-only tail (after 2.0 s convergence)
    start_f = (16000 * 2) // 512
    total_f = len(residual_16k) // 512
    false_triggers = 0
    res_floor = 0.008
    streak = 0
    active = False
    cooldown = 0

    for fi in range(start_f, total_f):
        seg = residual_16k[fi * 512 : (fi + 1) * 512]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        pcm = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        conf = float(vad.voice_confidence(pcm)[0])
        rms_gate = max(BARGE_MIN_RMS, BARGE_FLOOR_MULT * res_floor)
        is_sp = (conf >= (BARGE_SUSTAIN_CONF if active else BARGE_ONSET_CONF)) and (
            rms >= (rms_gate * 0.80 if active else rms_gate)
        )
        rate = 0.04 if conf < 0.45 else 0.002
        res_floor = float(np.clip(res_floor + rate * (min(rms, max(res_floor * 2.5, 0.04)) - res_floor), 0.003, 0.12))

        if cooldown > 0:
            cooldown -= 1
            continue
        if is_sp:
            active = True
            streak += 1
            if streak >= confirm_frames:
                false_triggers += 1
                streak = 0
                active = False
                cooldown = 16
        else:
            streak = max(0, streak - 1)
            if streak == 0:
                active = False

    eval_secs = max((total_f - start_f) * 0.032, 0.1)

    # 2. Barge-in latency across 10 speech-onset trials over real residual echo
    latencies_ms = []
    # Extract continuously voiced segments from near_end_speech_16k so every trial injects active speech at t=0
    voiced_blocks = []
    for k in range(0, len(near_end_speech_16k) - 512, 512):
        blk = near_end_speech_16k[k : k + 512]
        if float(np.sqrt(np.mean(blk ** 2))) >= 0.08:
            voiced_blocks.append(blk)
    ne = np.concatenate(voiced_blocks) if len(voiced_blocks) >= 12 else near_end_speech_16k.copy()
    ne = ne / (float(np.sqrt(np.mean(ne ** 2))) + 1e-9) * 0.18
    trial_len = 512 * 16  # 512 ms window per trial
    for trial in range(10):
        offset_f = start_f + int((total_f - start_f - 20) * (trial / 10.0))
        if offset_f * 512 + trial_len > len(residual_16k):
            break
        local_floor = res_floor
        t_streak = 0
        t_active = False
        # 5 frames of echo-only warmup + 11 frames with user speech mixed in
        for step in range(16):
            idx = (offset_f + step) * 512
            seg = residual_16k[idx : idx + 512].copy()
            if step >= 5:
                s0 = ((trial * 1200) + (step - 5) * 512) % max(len(ne) - 512, 1)
                seg = np.clip(seg + ne[s0 : s0 + 512], -0.98, 0.98)
            rms = float(np.sqrt(np.mean(seg ** 2)))
            pcm = (seg * 32767.0).astype(np.int16).tobytes()
            conf = float(vad.voice_confidence(pcm)[0])
            rms_gate = max(BARGE_MIN_RMS, BARGE_FLOOR_MULT * local_floor)
            is_sp = (conf >= (BARGE_SUSTAIN_CONF if t_active else BARGE_ONSET_CONF)) and (
                rms >= (rms_gate * 0.80 if t_active else rms_gate)
            )
            if step < 5:
                local_floor = float(np.clip(0.85 * local_floor + 0.15 * rms, 0.003, 0.12))
                continue
            if is_sp:
                t_active = True
                t_streak += 1
                if t_streak >= confirm_frames:
                    # Latency = frames since speech onset * 32 ms + ~15 ms playback buffer flush
                    latencies_ms.append((step - 5 + 1) * 32.0 + 15.0)
                    break
            else:
                t_streak = max(0, t_streak - 1)
                if t_streak == 0:
                    t_active = False

    return {
        "eval_secs": round(eval_secs, 1),
        "false_triggers": false_triggers,
        "false_triggers_per_min": round(false_triggers * 60.0 / eval_secs, 2),
        "barge_trials_detected": len(latencies_ms),
        "barge_p50_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else None,
        "barge_p95_ms": round(float(np.percentile(latencies_ms, 95)), 1) if latencies_ms else None,
        "barge_max_ms": round(float(np.max(latencies_ms)), 1) if latencies_ms else None,
        "residual_rms": round(float(np.sqrt(np.mean(residual_16k[16000 * 2 :] ** 2))), 4),
    }


def calibrate_gain_sweep(play_16k: np.ndarray) -> tuple[int, int]:
    """Sweeps (speaker PCM %, mic %) on G-MARK to find highest linear non-clipping setting."""
    card = find_gmark_alsa_card()
    print(f"\n=== G-MARK Micro Go Gain Calibration (ALSA Card {card}) ===")
    short_play = play_16k[: 16000 * 3]
    best = (45, 38)
    for spk_pct, mic_pct in [(55, 50), (50, 42), (45, 38), (42, 32)]:
        calibrate_gmark_mixer(card=card, speaker_pct=spk_pct, mic_pct=mic_pct, disable_agc=True)
        time.sleep(0.15)
        mic, _ = _record_play_raw_alsa(short_play, speaker_gain=0.55)
        peak = float(np.max(np.abs(mic))) if len(mic) else 0.0
        clip_pct = float(np.mean(np.abs(mic) >= 0.92) * 100.0) if len(mic) else 0.0
        rms = float(np.sqrt(np.mean(mic ** 2))) if len(mic) else 0.0
        status = "LINEAR OK" if (peak < 0.78 and clip_pct == 0.0) else "HOT/CLIPPING"
        print(f"  PCM={spk_pct:2d}% Mic={mic_pct:2d}% -> peak={peak:.3f} rms={rms:.3f} clip={clip_pct:.2f}% [{status}]")
        if peak < 0.78 and clip_pct == 0.0:
            best = (spk_pct, mic_pct)
            break
    calibrate_gmark_mixer(card=card, speaker_pct=best[0], mic_pct=best[1], disable_agc=True)
    print(f"Selected calibrated mixer levels: PCM={best[0]}%, Mic={best[1]}%\n")
    return best


def main():
    parser = argparse.ArgumentParser(description="ME4 Barge-in AEC Calibration & Benchmark")
    parser.add_argument("--calibrate-gain", action="store_true", help="Run hardware gain sweep first")
    parser.add_argument("--compare-backends", action="store_true", help="Compare all 3 AEC backends on G-MARK")
    parser.add_argument("--duration", type=float, default=10.0, help="Seconds of speech per backend test")
    parser.add_argument("--speaker-pct", type=int, default=45)
    parser.add_argument("--mic-pct", type=int, default=38)
    args = parser.parse_args()

    play_16k = _load_or_make_speech(duration_s=args.duration, sr=16000)
    near_16k = _load_or_make_speech(duration_s=4.0, sr=16000)

    spk_pct, mic_pct = args.speaker_pct, args.mic_pct
    if args.calibrate_gain or args.compare_backends:
        spk_pct, mic_pct = calibrate_gain_sweep(play_16k)
    else:
        calibrate_gmark_mixer(speaker_pct=spk_pct, mic_pct=mic_pct, disable_agc=True)

    # Raw baseline recording (also feeds SpeexDSP & Python PBFDAF identically for fair comparison)
    print("Recording raw ALSA speaker->mic echo baseline on G-MARK Micro Go...")
    raw_mic, ref_16k = _record_play_raw_alsa(play_16k, speaker_gain=0.55)
    raw_rms = float(np.sqrt(np.mean(raw_mic[16000 * 2 :] ** 2))) + 1e-9
    raw_peak = float(np.max(np.abs(raw_mic)))
    delay_samp = estimate_delay_samples(raw_mic, ref_16k)
    print(f"Raw baseline: peak={raw_peak:.3f}, tail_rms={raw_rms:.4f}, estimated delay={delay_samp/16.0:.1f} ms")

    results = []

    # 1. PipeWire WebRTC AEC3
    print("\n[1/3] Testing PipeWire module-echo-cancel (WebRTC AEC3)...")
    try:
        pw_res = _record_play_pipewire_aec(play_16k, speaker_gain=0.55)
        pw_rms = float(np.sqrt(np.mean(pw_res[16000 * 2 :] ** 2))) + 1e-9
        pw_erle = 20.0 * np.log10(raw_rms / pw_rms)
        pw_m = evaluate_vad_metrics(pw_res, near_16k)
        results.append(("PipeWire WebRTC AEC3", round(pw_erle, 1), pw_m))
    except Exception as exc:
        print(f"  PipeWire WebRTC AEC3 error: {exc}")

    # 2. SpeexDSP C library (delay-aligned)
    print("[2/3] Testing SpeexDSP C AEC + RES (delay-aligned)...")
    speex = SpeexDSPAEC(sample_rate=16000, frame_size=512, filter_length_ms=256)
    sp_out = np.zeros_like(raw_mic)
    shift = max(0, delay_samp - 128)  # leave ~8 ms causal headroom
    aligned_ref = np.concatenate((np.zeros(shift, dtype=np.float32), ref_16k))[: len(raw_mic)]
    for i in range(0, len(raw_mic) - 512, 512):
        sp_out[i : i + 512] = speex.process(raw_mic[i : i + 512], aligned_ref[i : i + 512])
    speex.close()
    sp_rms = float(np.sqrt(np.mean(sp_out[16000 * 2 :] ** 2))) + 1e-9
    sp_erle = 20.0 * np.log10(raw_rms / sp_rms)
    results.append(("SpeexDSP AEC+RES", round(sp_erle, 1), evaluate_vad_metrics(sp_out, near_16k)))

    # 3. Python PBFDAF + RES (delay-aligned)
    print("[3/3] Testing Python Delay-Aligned PBFDAF + RES...")
    py_aec = PythonPBFDAFAEC(frame_size=512, partitions=8, mu=0.55)
    py_out = np.zeros_like(raw_mic)
    for i in range(0, len(raw_mic) - 512, 512):
        py_out[i : i + 512] = py_aec.process(raw_mic[i : i + 512], aligned_ref[i : i + 512])
    py_rms = float(np.sqrt(np.mean(py_out[16000 * 2 :] ** 2))) + 1e-9
    py_erle = 20.0 * np.log10(raw_rms / py_rms)
    results.append(("Python PBFDAF+RES", round(py_erle, 1), evaluate_vad_metrics(py_out, near_16k)))

    print("\n" + "=" * 86)
    print(f"ME4 BARGE-IN AEC COMPARISON (G-MARK PCM={spk_pct}%, Mic={mic_pct}%, delay={delay_samp/16.0:.1f} ms)")
    print("=" * 86)
    print(
        f"{'Backend':<22} | {'ERLE(dB)':>8} | {'ResRMS':>7} | {'FalseTrig':>9} | {'p50(ms)':>7} | {'p95(ms)':>7} | {'Detected':>8}"
    )
    print("-" * 86)
    for name, erle, m in results:
        p50 = f"{m['barge_p50_ms']:.1f}" if m["barge_p50_ms"] is not None else "N/A"
        p95 = f"{m['barge_p95_ms']:.1f}" if m["barge_p95_ms"] is not None else "N/A"
        print(
            f"{name:<22} | {erle:>8.1f} | {m['residual_rms']:>7.4f} | "
            f"{m['false_triggers']:>4d} ({m['false_triggers_per_min']:>4.1f}/m) | "
            f"{p50:>7} | {p95:>7} | {m['barge_trials_detected']:>2d}/10"
        )
    print("=" * 86)


if __name__ == "__main__":
    main()
