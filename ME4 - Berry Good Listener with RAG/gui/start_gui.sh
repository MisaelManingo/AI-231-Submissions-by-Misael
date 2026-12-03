#!/usr/bin/env bash
# Offline-First Launcher for Berry Good Listener w/ RAG (ME4)
# Opens the Berry Workspace/Settings/RAG window FIRST (works 100% offline!)
# so you can inspect/edit settings and stage documents before clicking "▶ Start Berry".
# Pass --autostart to launch the voice agent automatically immediately.

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
export QT_AUTO_SCREEN_SCALE_FACTOR=0
export QT_SCALE_FACTOR="${ME4_UI_SCALE:-1.40}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GUI_SCRIPT="${SCRIPT_DIR}/overlay_app.py"

# Ensure X11 primary display (HDMI-2/HDMI-1) and compositor are active
if [ -x "${BASE_DIR}/scripts/fix_x11_display.sh" ]; then
    "${BASE_DIR}/scripts/fix_x11_display.sh" >/dev/null 2>&1 || true
fi
if command -v xcompmgr >/dev/null 2>&1; then
    pgrep -x xcompmgr >/dev/null 2>&1 || (xcompmgr -c -f -n >/dev/null 2>&1 &)
fi

# Strip legacy --gui-only flag safely (default is already offline-first GUI)
GUI_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --gui-only) ;;
        *) GUI_ARGS+=("$arg") ;;
    esac
done

exec /usr/bin/python3 "${GUI_SCRIPT}" "${GUI_ARGS[@]}"
