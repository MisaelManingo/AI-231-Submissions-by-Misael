#!/usr/bin/env bash
# Unified Launcher for Berry Good Listener w/ RAG (ME4)
# Starts the voice agent (AI_231_venv) + PyQt5 Clippy Overlay GUI (/usr/bin/python3).

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
GUI_SCRIPT="${SCRIPT_DIR}/overlay_app.py"
AGENT_SCRIPT="${BASE_DIR}/run_agent.py"
VENV_PYTHON="/home/misael/AI_231_venv/bin/python3"

# Under pure X11 (Openbox), ensure xcompmgr compositor is running for ARGB alpha transparency
if [ "${XDG_SESSION_TYPE:-}" = "x11" ] && command -v xcompmgr >/dev/null 2>&1; then
    pgrep -x xcompmgr >/dev/null 2>&1 || (xcompmgr -c -f -n >/dev/null 2>&1 &)
fi

START_AGENT=true
GUI_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --gui-only) START_AGENT=false ;;
        *) GUI_ARGS+=("$arg") ;;
    esac
done

AGENT_PID=""
cleanup() {
    if [ -n "$AGENT_PID" ] && kill -0 "$AGENT_PID" 2>/dev/null; then
        kill -SIGINT "$AGENT_PID" 2>/dev/null
        wait "$AGENT_PID" 2>/dev/null
    fi
}
trap cleanup SIGINT SIGTERM EXIT

if [ "$START_AGENT" = true ]; then
    if ! pgrep -f "ME 4.*run_agent.py" >/dev/null 2>&1; then
        cd "${BASE_DIR}"
        "${VENV_PYTHON}" "${AGENT_SCRIPT}" &
        AGENT_PID=$!
        sleep 1.5
    fi
fi

/usr/bin/python3 "${GUI_SCRIPT}" "${GUI_ARGS[@]}"
