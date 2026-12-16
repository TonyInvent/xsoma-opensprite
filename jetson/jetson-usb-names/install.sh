#!/usr/bin/env bash
# Install stable USB names and restore the CAN interfaces on the lab Jetson.
set -euo pipefail
cd -- "$(dirname -- "$0")"
case "$#:${1:-}" in
  0:) exec /usr/bin/python3 ./restore-can-usb.py --apply ;;
  1:--check) exec /usr/bin/python3 ./restore-can-usb.py ;;
  *) echo "Usage: bash install.sh [--check]" >&2; exit 2 ;;
esac
