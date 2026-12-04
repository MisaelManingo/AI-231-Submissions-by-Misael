#!/usr/bin/env python3
"""Self-registering safe GPIO experimentation tools for Berry Good Listener (ME4)."""

from __future__ import annotations

from hardware.gpio_runner import SafeGPIORunner, get_free_user_pins, get_reserved_pins
from tools.registry import ToolContext, register_tool


@register_tool(group="gpio")
def list_gpio_pins(ctx: ToolContext) -> str:
    """
    Lists Raspberry Pi 5 BCM GPIO pins that are free for user experiments versus pins reserved by Berry
    (LCD, RGB LED, TM1637, push button, active buzzer GPIO 6, NeoPixel strip).
    """
    free = sorted(get_free_user_pins())
    reserved = get_reserved_pins()
    return (
        f"Free BCM GPIO pins for user experiments: {free}. "
        f"NeoPixel strip is accessible via berry_strip_helper. "
        f"Reserved/used pins (blocked): {sorted(reserved.keys())} (GPIO 6 buzzer is strictly reserved for notifications)."
    )


@register_tool(group="gpio", slow=True, ack_phrase="Running a safe dry-run on your GPIO script first.", filler_category="gpio")
def run_gpio_experiment(
    ctx: ToolContext,
    script_code: str,
    dry_run_only: bool = False,
    timeout_s: float = 15.0,
) -> str:
    """
    Executes user-generated gpiozero Python code in an isolated runner enforcing hardware/pins.yaml.
    Always runs a MockFactory dry-run simulation first; rejects non-allowlisted pins (including buzzer GPIO 6),
    enforces a timeout (max 30s), and cleans up pins on exit.
    script_code: Python code using gpiozero (e.g. LED(18), PWMLED(12)) and/or berry_strip_helper.
    dry_run_only: Set true to simulate only without driving physical pins.
    timeout_s: Execution timeout in seconds (default 15, max 30).
    """
    runner = SafeGPIORunner()
    res = runner.run(script_code, dry_run_only=bool(dry_run_only), timeout_s=float(timeout_s))
    if not res.ok:
        return f"GPIO runner blocked/failed during {res.stage}: {res.message}"
    out = res.stdout.strip()[:400]
    return f"GPIO {res.stage} passed and cleaned up pins. Output: {out or '(no stdout)'}"
