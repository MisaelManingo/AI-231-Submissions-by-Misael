#!/usr/bin/env bash
# Revert Display Server back to Raspberry Pi OS Default Wayland (labwc)
# Undoes scripts/switch_to_x11.sh cleanly and removes the X11 xcompmgr autostart entry.

set -euo pipefail

echo "Switching Raspberry Pi 5 desktop session back to default Wayland (labwc)..."
sudo raspi-config nonint do_wayland W3

# Remove the X11-only autostart entries if present
rm -f "${HOME}/.config/autostart/xcompmgr-berry.desktop"
rm -f "${HOME}/.config/autostart/berry-x11-display.desktop"

echo "Done! Default Wayland (labwc) restored. Please reboot ('sudo reboot') for Wayland to take effect."
