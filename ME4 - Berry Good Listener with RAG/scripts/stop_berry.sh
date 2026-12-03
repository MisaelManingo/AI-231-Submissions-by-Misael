#!/usr/bin/env bash
# Cleanly stops all running Berry Good Listener w/ RAG (ME4) processes.
pkill -SIGINT -f "[M]E 4.*overlay_app.py" 2>/dev/null || true
pkill -SIGINT -f "[M]E 4.*run_agent.py" 2>/dev/null || true
sleep 1
pkill -SIGTERM -f "[b]erry_pw_aec" 2>/dev/null || true
echo "Berry Good Listener w/ RAG stopped."
