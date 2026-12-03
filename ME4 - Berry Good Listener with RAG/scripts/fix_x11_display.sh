#!/usr/bin/env bash
# Auto-configures X11 primary HDMI display (HDMI-2 or HDMI-1) and 7-inch readable DPI.
# Safe for demo day: whichever HDMI port is physically connected gets enabled as --primary,
# preferring 1920x1080@60 and falling back to --auto if a classroom projector uses another mode.

export DISPLAY="${DISPLAY:-:0}"

sleep 0.5
XR_OUT="$(xrandr --query 2>/dev/null || true)"
if [ -z "$XR_OUT" ]; then
    exit 0
fi

# Find first connected HDMI output (prefer HDMI-2 if connected, else HDMI-1)
PRIMARY=""
for out in HDMI-2 HDMI-1; do
    if echo "$XR_OUT" | grep -q "^${out} connected"; then
        PRIMARY="$out"
        break
    fi
done

if [ -n "$PRIMARY" ]; then
    # Turn off disconnected HDMI outputs so X11 never renders to a ghost screen
    for out in HDMI-1 HDMI-2; do
        if [ "$out" != "$PRIMARY" ] && echo "$XR_OUT" | grep -q "^${out} disconnected"; then
            xrandr --output "$out" --off 2>/dev/null || true
        fi
    done

    # Prefer 1920x1080@60 when supported by the connected display, else --auto
    if echo "$XR_OUT" | awk "/^${PRIMARY} connected/,/^[^ ]/" | grep -q "1920x1080"; then
        xrandr --output "$PRIMARY" --mode 1920x1080 --rate 60 --primary 2>/dev/null \
            || xrandr --output "$PRIMARY" --auto --primary 2>/dev/null || true
    else
        xrandr --output "$PRIMARY" --auto --primary 2>/dev/null || true
    fi
fi

# Readable X11 DPI for small 7-inch 1080p monitors (harmlessly bypassed under Wayland)
if command -v xrdb >/dev/null 2>&1; then
    printf 'Xft.dpi: 132\n' | xrdb -merge 2>/dev/null || true
fi
