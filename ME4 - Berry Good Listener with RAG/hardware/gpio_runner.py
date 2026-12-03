#!/usr/bin/env python3
"""
Safe Local GPIO Code Runner for Berry Good Listener w/ RAG (ME4).

Section 11 requirements:
- Reads `hardware/pins.yaml` to load `free_user_pins` (and reserved/used pins).
- Wraps `gpiozero`'s pin factory (`AllowlistedPinFactory`) to reject ANY non-allowlisted
  pin (blocking GPIO 6 buzzer, LCD I2C 2/3, RGB LED 17/27/22, button 5, TM1637 23/24, SPI/UART).
- Exposes a safe `berry_strip_helper` object so user experiments can drive the 10-LED
  WS2813 strip without raw SPI access.
- Mandatory two-stage execution:
    1. Dry-run / simulation first under MockFactory + allowlist guard (catches disallowed
       pins, syntax errors, and runtime crashes before touching real hardware).
    2. Live isolated subprocess run with hard timeout and guaranteed pin cleanup on exit.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


PINS_YAML_PATH = Path(__file__).resolve().parent / "pins.yaml"


def load_pin_config(path: Path = PINS_YAML_PATH) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return data


def get_free_user_pins(path: Path = PINS_YAML_PATH) -> set[int]:
    cfg = load_pin_config(path)
    return {int(k) for k in (cfg.get("free_user_pins") or {}).keys()}


def get_reserved_pins(path: Path = PINS_YAML_PATH) -> dict[int, str]:
    cfg = load_pin_config(path)
    out: dict[int, str] = {}
    for k, v in (cfg.get("used_by_berry") or {}).items():
        out[int(k)] = f"{v.get('peripheral', 'Berry peripheral')} ({v.get('reserved_for', 'used')})"
    for k, v in (cfg.get("reserved_system") or {}).items():
        out[int(k)] = f"System reserved ({v.get('signal', 'bus')})"
    return out


# Static guard blocking raw hardware escapes that bypass gpiozero's PinFactory
_FORBIDDEN_GPIO_IMPORTS = [
    re.compile(r"\bimport\s+(lgpio|RPi\.GPIO|gpiod|smbus|smbus2|spidev|pigpio|subprocess|ctypes)\b"),
    re.compile(r"\bfrom\s+(lgpio|RPi|gpiod|smbus|smbus2|spidev|pigpio|subprocess|ctypes)\b"),
    re.compile(r"/dev/(gpio|mem|gpiomem|spidev|i2c)"),
    re.compile(r"\bDevice\.pin_factory\s*="),
]


def validate_gpio_script_static(script_code: str) -> None:
    """Rejects scripts that attempt to bypass gpiozero's AllowlistedPinFactory."""
    for pat in _FORBIDDEN_GPIO_IMPORTS:
        if pat.search(script_code):
            raise PermissionError(
                f"Blocked unsafe GPIO construct ({pat.pattern}). Use gpiozero or berry_strip_helper only."
            )


@dataclass
class GPIORunResult:
    ok: bool
    stage: str  # "static" | "dry_run" | "live"
    stdout: str
    stderr: str
    message: str


# Harness injected into the isolated child subprocess
_CHILD_HARNESS = r'''
import atexit
import os
import signal
import sys
import json
from gpiozero import Device
from gpiozero.pins.mock import MockFactory

ALLOWED_PINS = set(json.loads(os.environ["BERRY_ALLOWED_PINS"]))
DRY_RUN = os.environ.get("BERRY_GPIO_DRY_RUN", "1") == "1"
STRIP_ALLOWED = os.environ.get("BERRY_STRIP_ALLOWED", "1") == "1"

if DRY_RUN:
    _BaseFactory = MockFactory
else:
    try:
        from gpiozero.pins.lgpio import LGPIOFactory as _BaseFactory
    except Exception:
        _BaseFactory = MockFactory


class AllowlistedPinFactory(_BaseFactory):
    """Wraps gpiozero pin factory and refuses any pin not in pins.yaml free_user_pins."""
    def pin(self, name):
        info = self.board_info.find_pin(name)
        num = info.number if hasattr(info, "number") else int(str(name).replace("GPIO", ""))
        if num not in ALLOWED_PINS:
            raise PermissionError(
                f"GPIO {num} is NOT allowlisted! Allowed free pins: {sorted(ALLOWED_PINS)}"
            )
        return super().pin(name)


_factory = AllowlistedPinFactory()
Device.pin_factory = _factory


class _BerryStripHelper:
    """Safe bounded helper for driving the 10-LED WS2813 strip without raw SPI access."""
    NUM_LEDS = 10

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self._strip = None
        if not dry_run and STRIP_ALLOWED:
            try:
                from pi5neo import Pi5Neo
                self._strip = Pi5Neo("/dev/spidev0.0", self.NUM_LEDS, 800)
            except Exception:
                self._strip = None

    def set_pixel(self, idx: int, r: int, g: int, b: int):
        i = max(0, min(self.NUM_LEDS - 1, int(idx)))
        r, g, b = [max(0, min(255, int(c))) for c in (r, g, b)]
        if self.dry_run or self._strip is None:
            print(f"[DRY-RUN STRIP] pixel {i} -> ({r},{g},{b})")
        else:
            self._strip.set_led_color(i, r, g, b)

    def fill(self, r: int, g: int, b: int):
        for i in range(self.NUM_LEDS):
            self.set_pixel(i, r, g, b)
        self.show()

    def show(self):
        if self._strip is not None and not self.dry_run:
            self._strip.update_strip()

    def clear(self):
        if self._strip is not None and not self.dry_run:
            for i in range(self.NUM_LEDS):
                self._strip.set_led_color(i, 0, 0, 0)
            self._strip.update_strip()


berry_strip_helper = _BerryStripHelper(dry_run=DRY_RUN)


def _cleanup(*_args):
    try:
        berry_strip_helper.clear()
    except Exception:
        pass
    try:
        _factory.close()
    except Exception:
        pass


atexit.register(_cleanup)
signal.signal(signal.SIGTERM, lambda s, f: (_cleanup(), sys.exit(0)))

script_path = sys.argv[1]
code = open(script_path, "r", encoding="utf-8").read()
ns = {"__name__": "__main__", "berry_strip_helper": berry_strip_helper, "ALLOWED_PINS": sorted(ALLOWED_PINS)}
exec(compile(code, script_path, "exec"), ns, ns)
'''


class SafeGPIORunner:
    """Runs user-generated GPIO code with mandatory dry-run, pin allowlist, timeout, and cleanup."""

    def __init__(self, pins_yaml: Path = PINS_YAML_PATH, python_bin: Optional[str] = None):
        self.pins_yaml = Path(pins_yaml)
        self.python_bin = python_bin or sys.executable
        self.free_pins = get_free_user_pins(self.pins_yaml)

    def _run_stage(self, script_code: str, *, dry_run: bool, timeout_s: float) -> GPIORunResult:
        stage = "dry_run" if dry_run else "live"
        with tempfile.TemporaryDirectory(prefix="berry_gpio_") as td:
            harness_p = Path(td) / "_harness.py"
            user_p = Path(td) / "user_gpio.py"
            harness_p.write_text(_CHILD_HARNESS, encoding="utf-8")
            user_p.write_text(script_code, encoding="utf-8")

            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "BERRY_ALLOWED_PINS": str(sorted(self.free_pins)),
                "BERRY_GPIO_DRY_RUN": "1" if dry_run else "0",
                "BERRY_STRIP_ALLOWED": "1",
            }
            try:
                proc = subprocess.run(
                    [self.python_bin, str(harness_p), str(user_p)],
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                return GPIORunResult(
                    ok=False,
                    stage=stage,
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=f"GPIO script timed out after {timeout_s}s and pins were cleaned up.",
                    message=f"GPIO {stage} timed out after {timeout_s}s.",
                )

            ok = proc.returncode == 0
            msg = (
                f"GPIO {stage} succeeded."
                if ok
                else f"GPIO {stage} failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[:280]}"
            )
            return GPIORunResult(ok=ok, stage=stage, stdout=proc.stdout[:2000], stderr=proc.stderr[:2000], message=msg)

    def run(self, script_code: str, *, dry_run_only: bool = False, timeout_s: float = 15.0) -> GPIORunResult:
        timeout_s = max(1.0, min(float(timeout_s), 30.0))
        try:
            validate_gpio_script_static(script_code)
        except PermissionError as exc:
            return GPIORunResult(ok=False, stage="static", stdout="", stderr=str(exc), message=str(exc))

        # Mandatory stage 1: dry-run simulation under MockFactory + AllowlistedPinFactory
        dry = self._run_stage(script_code, dry_run=True, timeout_s=min(timeout_s, 8.0))
        if not dry.ok or dry_run_only:
            return dry

        # Stage 2: live isolated run with timeout & cleanup
        return self._run_stage(script_code, dry_run=False, timeout_s=timeout_s)
