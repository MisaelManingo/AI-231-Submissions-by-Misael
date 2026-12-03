#!/usr/bin/env bash
# Option A Display Server Switch: Wayland (labwc) -> X11 (Xorg + Openbox + xcompmgr)
# Enables native always-on-top edge-docking, ARGB transparency, click-through bubble,
# global hotkeys, and full xdotool + scrot Computer Use on Raspberry Pi 5.
# Reversible anytime via: sudo raspi-config nonint do_wayland W3

set -euo pipefail

echo "Switching Raspberry Pi 5 desktop session to X11 (Openbox)..."
sudo raspi-config nonint do_wayland W1

# Ensure xcompmgr starts on X11 login for PyQt5 translucent overlay transparency
AUTOSTART_DIR="${HOME}/.config/autostart"
mkdir -p "${AUTOSTART_DIR}"
cat > "${AUTOSTART_DIR}/xcompmgr-berry.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=xcompmgr (Berry Overlay Transparency)
Exec=xcompmgr -c -f -n
OnlyShowIn=LXDE;Openbox;XFCE;
X-GNOME-Autostart-enabled=true
EOF

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cat > "${AUTOSTART_DIR}/berry-x11-display.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Berry X11 HDMI Display & 7-inch DPI Fix
Exec="${SCRIPT_DIR}/fix_x11_display.sh"
OnlyShowIn=LXDE;Openbox;XFCE;
X-GNOME-Autostart-enabled=true
EOF

echo "Done! X11 + HDMI auto-primary + xcompmgr configured. Please reboot ('sudo reboot') for X11 to take effect."
echo "To revert back to Wayland (labwc) anytime: sudo raspi-config nonint do_wayland W3 && sudo reboot"
