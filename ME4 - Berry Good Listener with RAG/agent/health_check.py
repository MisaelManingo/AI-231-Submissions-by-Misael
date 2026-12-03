#!/usr/bin/env python3
"""
Startup Health Check for Berry Good Listener (ME4).
Pings Gemini REST & Live endpoints at launch, measures RTT (ms) and rough
download throughput (KB/s), and classifies network health as:
  - 'online'  : healthy latency & throughput
  - 'slow'    : reachable, but RTT > warn_rtt_ms or throughput < warn_kbps
  - 'offline' : unreachable / timed out (assistant enters local-only offline mode)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, asdict
from typing import Optional

import httpx


DEFAULT_REST_URL = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_WARN_RTT_MS = 900.0
DEFAULT_WARN_KBPS = 50.0
DEFAULT_TIMEOUT_S = 6.0


@dataclass
class HealthReport:
    status: str  # "online" | "slow" | "offline"
    rest_rtt_ms: Optional[float] = None
    live_rtt_ms: Optional[float] = None
    throughput_kbps: Optional[float] = None
    message: str = ""
    checked_at: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


async def run_startup_health_check(
    api_key: str,
    warn_rtt_ms: float = DEFAULT_WARN_RTT_MS,
    warn_kbps: float = DEFAULT_WARN_KBPS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    rest_url: str = DEFAULT_REST_URL,
) -> HealthReport:
    """Probes Gemini API connectivity, RTT, and rough throughput."""
    checked_at = time.time()
    if not api_key:
        return HealthReport(
            status="offline",
            message="No GEMINI_API_KEY configured; starting in local offline mode.",
            checked_at=checked_at,
        )

    rest_rtt_ms: Optional[float] = None
    throughput_kbps: Optional[float] = None
    live_rtt_ms: Optional[float] = None

    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            t0 = time.perf_counter()
            resp = await client.get(
                rest_url,
                params={"key": api_key, "pageSize": 20},
            )
            t1 = time.perf_counter()
            rest_rtt_ms = round((t1 - t0) * 1000.0, 1)
            nbytes = len(resp.content)
            elapsed = max(t1 - t0, 1e-4)
            throughput_kbps = round((nbytes / 1024.0) / elapsed, 1)

            if resp.status_code >= 500:
                return HealthReport(
                    status="offline",
                    rest_rtt_ms=rest_rtt_ms,
                    throughput_kbps=throughput_kbps,
                    message=f"Gemini API returned HTTP {resp.status_code}; entering offline mode.",
                    checked_at=checked_at,
                )
            if resp.status_code in (401, 403):
                return HealthReport(
                    status="offline",
                    rest_rtt_ms=rest_rtt_ms,
                    throughput_kbps=throughput_kbps,
                    message=f"Gemini API rejected key (HTTP {resp.status_code}); entering offline mode.",
                    checked_at=checked_at,
                )

            # Lightweight second probe to measure warmed TLS RTT (approximates Live WS RTT)
            t2 = time.perf_counter()
            await client.get(rest_url, params={"key": api_key, "pageSize": 1})
            t3 = time.perf_counter()
            live_rtt_ms = round((t3 - t2) * 1000.0, 1)

    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError, OSError) as exc:
        return HealthReport(
            status="offline",
            message=f"Cannot reach Gemini endpoints ({type(exc).__name__}); entering local offline mode.",
            checked_at=checked_at,
        )
    except Exception as exc:
        return HealthReport(
            status="offline",
            message=f"Startup health check error ({type(exc).__name__}: {exc}); entering offline mode.",
            checked_at=checked_at,
        )

    effective_rtt = live_rtt_ms if live_rtt_ms is not None else (rest_rtt_ms or 0.0)
    slow_reasons = []
    if effective_rtt > warn_rtt_ms:
        slow_reasons.append(f"high latency ({effective_rtt:.0f} ms > {warn_rtt_ms:.0f} ms)")
    if throughput_kbps is not None and throughput_kbps < warn_kbps:
        slow_reasons.append(f"low throughput ({throughput_kbps:.1f} KB/s)")

    if slow_reasons:
        return HealthReport(
            status="slow",
            rest_rtt_ms=rest_rtt_ms,
            live_rtt_ms=live_rtt_ms,
            throughput_kbps=throughput_kbps,
            message=f"Gemini connection is slow: {', '.join(slow_reasons)}.",
            checked_at=checked_at,
        )

    return HealthReport(
        status="online",
        rest_rtt_ms=rest_rtt_ms,
        live_rtt_ms=live_rtt_ms,
        throughput_kbps=throughput_kbps,
        message=f"Gemini online (RTT {effective_rtt:.0f} ms, {throughput_kbps:.0f} KB/s).",
        checked_at=checked_at,
    )
