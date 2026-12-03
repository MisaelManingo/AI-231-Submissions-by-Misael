#!/usr/bin/env python3
"""
Wi-Fi Geolocation & Weather Service for Berry Good Listener w/ RAG (ME4).

Section 13 implementation:
- Scans nearby Wi-Fi APs via `nmcli` (fallback `iw`), calls Google Geolocation API
  using separate `GOOGLE_CLOUD_API_KEY` (with `considerIp: true` fallback when <2 APs
  are visible, e.g., phone hotspot). Caches location until active network changes.
- Primary weather source: Google Maps Platform Weather API (10,000 free calls/mo;
  15-min TTL cache keeps 24/7 usage under ~2,880 calls/mo = $0/mo).
- Automatic fallback: Open-Meteo keyless REST API (ME3 proven source) whenever
  GOOGLE_CLOUD_API_KEY is unset or Google Weather API returns an error.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

import httpx


DEFAULT_LAT = 14.6538   # UP Diliman, Quezon City
DEFAULT_LON = 121.0685
DEFAULT_LABEL = "UP Diliman, Quezon City, PH"

WEATHER_CODE_MAP = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    80: "Rain showers",
    95: "Thunderstorm",
}


@dataclass
class LocationInfo:
    lat: float
    lon: float
    accuracy_m: float
    label: str
    source: str  # "google_wifi" | "google_ip" | "ip_fallback" | "default"
    network_sig: str
    fetched_at: float


@dataclass
class WeatherInfo:
    temp_c: float
    feels_like_c: Optional[float]
    humidity_pct: int
    wind_kmh: float
    condition: str
    precip_prob_pct: Optional[int]
    location_label: str
    source: str  # "google_weather" | "open_meteo"
    fetched_at: float


def scan_wifi_aps() -> tuple[list[dict], str]:
    """Scans visible Wi-Fi BSSIDs and signal strengths via nmcli (fallback iw)."""
    aps: list[dict] = []
    try:
        out = subprocess.run(
            ["nmcli", "-t", "-f", "BSSID,SIGNAL,CHAN,SSID", "dev", "wifi", "list"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        for line in out.splitlines():
            # Escaped colons in nmcli terse output: AA\:BB\:CC\:DD\:EE\:FF:90:1:SSID
            m = re.match(r"^((?:[0-9A-Fa-f]{2}\\:){5}[0-9A-Fa-f]{2}):(\d+):(\d+):(.*)$", line.strip())
            if not m:
                continue
            bssid = m.group(1).replace("\\:", ":").upper()
            sig_pct = int(m.group(2))
            chan = int(m.group(3))
            # Convert nmcli 0..100 signal quality to rough dBm (-100..-30)
            rssi = int(-100 + sig_pct * 0.7)
            aps.append({"macAddress": bssid, "signalStrength": rssi, "channel": chan})
    except Exception:
        pass

    if not aps:
        try:
            out = subprocess.run(["iw", "dev", "wlan0", "scan"], capture_output=True, text=True, timeout=6).stdout
            cur_mac = None
            cur_sig = -70
            for line in out.splitlines():
                m_bss = re.match(r"^BSS\s+([0-9a-f:]{17})", line.strip(), re.I)
                if m_bss:
                    if cur_mac:
                        aps.append({"macAddress": cur_mac.upper(), "signalStrength": cur_sig})
                    cur_mac = m_bss.group(1)
                    cur_sig = -70
                m_sig = re.search(r"signal:\s*(-?\d+)", line)
                if m_sig:
                    cur_sig = int(m_sig.group(1))
            if cur_mac:
                aps.append({"macAddress": cur_mac.upper(), "signalStrength": cur_sig})
        except Exception:
            pass

    sig = ",".join(sorted(a["macAddress"] for a in aps[:6])) or "no-wifi"
    return aps[:15], sig


class LocationWeatherService:
    """Cached location (refresh on network change) and weather (15-min TTL)."""

    def __init__(
        self,
        google_cloud_api_key: Optional[str] = None,
        weather_cache_s: float = 900.0,
    ):
        self.api_key = (
            google_cloud_api_key
            if google_cloud_api_key is not None
            else os.getenv("GOOGLE_CLOUD_API_KEY", "").strip()
        )
        self.weather_cache_s = float(weather_cache_s)
        self._lock = threading.Lock()
        self._loc_cache: Optional[LocationInfo] = None
        self._weather_cache: Optional[WeatherInfo] = None

    def get_location(self, force_refresh: bool = False) -> LocationInfo:
        aps, net_sig = scan_wifi_aps()
        with self._lock:
            if (
                not force_refresh
                and self._loc_cache is not None
                and self._loc_cache.network_sig == net_sig
            ):
                return self._loc_cache

        loc: Optional[LocationInfo] = None
        if self.api_key:
            try:
                body: dict = {"considerIp": True}
                if len(aps) >= 2:
                    body["wifiAccessPoints"] = aps
                r = httpx.post(
                    "https://www.googleapis.com/geolocation/v1/geolocate",
                    params={"key": self.api_key},
                    json=body,
                    timeout=5.0,
                )
                if r.status_code == 200:
                    j = r.json()
                    coords = j.get("location", {})
                    lat, lon = float(coords["lat"]), float(coords["lng"])
                    acc = float(j.get("accuracy", 1000.0))
                    src = "google_wifi" if len(aps) >= 2 else "google_ip"
                    label = self._reverse_label(lat, lon)
                    loc = LocationInfo(lat, lon, acc, label, src, net_sig, time.time())
            except Exception as exc:
                print(f"⚠️ [LOCATION]: Google Geolocation failed ({exc}); using IP/default fallback.", flush=True)

        if loc is None:
            # Lightweight IP geolocation fallback (keyless)
            try:
                r = httpx.get("https://ipapi.co/json/", timeout=4.0)
                if r.status_code == 200:
                    j = r.json()
                    if "latitude" in j and "longitude" in j:
                        city = j.get("city") or "Quezon City"
                        country = j.get("country_code") or "PH"
                        loc = LocationInfo(
                            float(j["latitude"]),
                            float(j["longitude"]),
                            5000.0,
                            f"{city}, {country}",
                            "ip_fallback",
                            net_sig,
                            time.time(),
                        )
            except Exception:
                pass

        if loc is None:
            loc = LocationInfo(DEFAULT_LAT, DEFAULT_LON, 5000.0, DEFAULT_LABEL, "default", net_sig, time.time())

        with self._lock:
            self._loc_cache = loc
        return loc

    def _reverse_label(self, lat: float, lon: float) -> str:
        # Avoid extra Geocoding SKU charges; recognize UP Diliman / Metro Manila cleanly
        if 14.62 <= lat <= 14.69 and 121.03 <= lon <= 121.10:
            return "UP Diliman, Quezon City, PH"
        if 14.40 <= lat <= 14.80 and 120.90 <= lon <= 121.15:
            return "Metro Manila, PH"
        return f"{lat:.3f}, {lon:.3f}"

    def _fetch_google_weather(self, lat: float, lon: float, label: str) -> Optional[WeatherInfo]:
        if not self.api_key:
            return None
        try:
            r = httpx.get(
                "https://weather.googleapis.com/v1/currentConditions:lookup",
                params={
                    "key": self.api_key,
                    "location.latitude": f"{lat:.5f}",
                    "location.longitude": f"{lon:.5f}",
                },
                timeout=6.0,
            )
            if r.status_code != 200:
                return None
            j = r.json()
            temp_c = float(j.get("temperature", {}).get("degrees", 26.0))
            feels = j.get("feelsLikeTemperature", {}).get("degrees")
            hum = int(j.get("relativeHumidity", 65))
            wind = float(j.get("wind", {}).get("speed", {}).get("value", 0.0))
            cond = j.get("weatherCondition", {}).get("description", {}).get("text", "Clear")
            precip = j.get("precipitation", {}).get("probability", {}).get("percent")
            return WeatherInfo(
                temp_c=round(temp_c, 1),
                feels_like_c=round(float(feels), 1) if feels is not None else None,
                humidity_pct=hum,
                wind_kmh=round(wind, 1),
                condition=str(cond),
                precip_prob_pct=int(precip) if precip is not None else None,
                location_label=label,
                source="google_weather",
                fetched_at=time.time(),
            )
        except Exception as exc:
            print(f"⚠️ [WEATHER]: Google Weather API failed ({exc}); falling back to Open-Meteo.", flush=True)
            return None

    def _fetch_open_meteo(self, lat: float, lon: float, label: str) -> WeatherInfo:
        r = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
            },
            headers={"User-Agent": "BerryGoodListener-ME4"},
            timeout=6.0,
        )
        r.raise_for_status()
        curr = r.json().get("current", {})
        wcode = int(curr.get("weather_code", 0))
        return WeatherInfo(
            temp_c=round(float(curr.get("temperature_2m", 26.0)), 1),
            feels_like_c=round(float(curr.get("apparent_temperature", 27.0)), 1),
            humidity_pct=int(curr.get("relative_humidity_2m", 65)),
            wind_kmh=round(float(curr.get("wind_speed_10m", 0.0)), 1),
            condition=WEATHER_CODE_MAP.get(wcode, "Clear"),
            precip_prob_pct=None,
            location_label=label,
            source="open_meteo",
            fetched_at=time.time(),
        )

    def get_weather(self, force_refresh: bool = False) -> WeatherInfo:
        now = time.time()
        with self._lock:
            if (
                not force_refresh
                and self._weather_cache is not None
                and (now - self._weather_cache.fetched_at) < self.weather_cache_s
            ):
                return self._weather_cache

        loc = self.get_location()
        info = self._fetch_google_weather(loc.lat, loc.lon, loc.label)
        if info is None:
            info = self._fetch_open_meteo(loc.lat, loc.lon, loc.label)

        with self._lock:
            self._weather_cache = info
        return info
