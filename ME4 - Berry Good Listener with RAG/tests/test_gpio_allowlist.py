#!/usr/bin/env python3
"""
Phase 5 GPIO Allowlist & Safe Runner Tests:
- Verifies hardware/pins.yaml free vs reserved pins.
- Verifies AllowlistedPinFactory rejects buzzer (GPIO 6), LCD (GPIO 2/3), RGB LED (17/27/22),
  button (GPIO 5), TM1637 (23/24), and raw SPI/lgpio bypasses.
- Verifies free user pins (e.g. GPIO 18, 25) and berry_strip_helper succeed in dry-run & cleanup.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from hardware.gpio_runner import SafeGPIORunner, get_free_user_pins, get_reserved_pins


def test_pins_yaml_partition():
    free = get_free_user_pins()
    reserved = get_reserved_pins()
    assert 6 in reserved and 6 not in free, "GPIO 6 (buzzer) MUST be reserved!"
    assert 2 in reserved and 3 in reserved, "I2C LCD pins MUST be reserved!"
    assert 17 in reserved and 27 in reserved and 22 in reserved, "RGB LED pins MUST be reserved!"
    assert 18 in free and 25 in free
    assert free.isdisjoint(reserved.keys()), "Free and reserved pins must never overlap!"


@pytest.mark.parametrize("forbidden_pin", [6, 2, 3, 5, 10, 17, 22, 23, 24, 27])
def test_gpio_runner_blocks_reserved_pins(forbidden_pin):
    runner = SafeGPIORunner()
    code = f"from gpiozero import LED\nled = LED({forbidden_pin})\nled.on()\n"
    res = runner.run(code, dry_run_only=True, timeout_s=5.0)
    assert not res.ok, f"Reserved pin GPIO {forbidden_pin} should have been rejected!"
    assert "NOT allowlisted" in res.stderr or "PermissionError" in res.stderr


def test_gpio_runner_blocks_raw_bypass_imports():
    runner = SafeGPIORunner()
    res = runner.run("import lgpio\nh = lgpio.gpiochip_open(0)\n", dry_run_only=True)
    assert not res.ok and res.stage == "static"


def test_gpio_runner_allows_free_pin_and_strip_helper_dry_run():
    runner = SafeGPIORunner()
    code = (
        "from gpiozero import LED\n"
        "led = LED(18)\n"
        "led.on()\n"
        "print('LED18:', led.is_lit)\n"
        "led.off()\n"
        "berry_strip_helper.fill(255, 64, 128)\n"
    )
    res = runner.run(code, dry_run_only=True, timeout_s=5.0)
    assert res.ok, f"Expected free pin GPIO 18 dry-run to pass, got: {res.stderr}"
    assert "LED18: True" in res.stdout
    assert "[DRY-RUN STRIP]" in res.stdout


def test_gpio_runner_enforces_timeout():
    runner = SafeGPIORunner()
    res = runner.run("import time\ntime.sleep(10)\n", dry_run_only=True, timeout_s=1.0)
    assert not res.ok
    assert "timed out" in res.message.lower()
