#!/usr/bin/env bash
# Offline-First Launcher for Berry Good Listener w/ RAG (ME4)
# Opens the Berry Workspace/Settings/RAG window FIRST (works 100% offline!)
# Preserves your current X11 7-inch display resolution (pass --fix-display only if you want
# scripts/fix_x11_display.sh to force 1920x1080).

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export QT_AUTO_SCREEN_SCALE_FACTOR=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GUI_SCRIPT="${SCRIPT_DIR}/overlay_app.py"

FIX_DISPLAY=0
GUI_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --gui-only) ;;
        --fix-display) FIX_DISPLAY=1 ;;
        *) GUI_ARGS+=("$arg") ;;
    esac
done

# Only reset HDMI mode if explicitly requested via --fix-display (preserves lowered 7-inch resolution)
if [ "$FIX_DISPLAY" = "1" ] && [ -x "${BASE_DIR}/scripts/fix_x11_display.sh" ]; then
    "${BASE_DIR}/scripts/fix_x11_display.sh" >/dev/null 2>&1 || true
fi

# Resolution-aware Qt scale factor unless explicitly overridden via ME4_UI_SCALE
if [ -n "${ME4_UI_SCALE:-}" ]; then
    export QT_SCALE_FACTOR="${ME4_UI_SCALE}"
elif [ -z "${QT_SCALE_FACTOR:-}" ]; then
    CUR_W=""
    if command -v xrandr >/dev/null 2>&1; then
        CUR_W="$(xrandr --current 2>/dev/null | awk '/\*/ {split($1,a,"x"); print a[1]; exit}')"
    fi
    if [ -n "$CUR_W" ] && [ "$CUR_W" -ge 1600 ] 2>/dev/null; then
        export QT_SCALE_FACTOR="1.35"
    else
        export QT_SCALE_FACTOR="1.00"
    fi
fi

if command -v xcompmgr >/dev/null 2>&1; then
    pgrep -x xcompmgr >/dev/null 2>&1 || (xcompmgr -c -f -n >/dev/null 2>&1 &)
fi

exec /usr/bin/python3 "${GUI_SCRIPT}" "${GUI_ARGS[@]}"
