#!/usr/bin/env bash
# Install the Deep Research web UI as a system-level systemd service.
#
# Usage:
#   sudo /home/researcher/deep_research/deploy/install-system-service.sh
#
# The service starts after searxng.service and waits for SearXNG on
# 127.0.0.1:8888 before launching the web UI on 0.0.0.0:8080.
set -euo pipefail

RENDER_ONLY=0
if [[ "${1:-}" == "--render-only" ]]; then
  RENDER_ONLY=1
  shift
fi

if [[ "$RENDER_ONLY" -eq 0 && "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Run as root: sudo $0" >&2
  exit 1
fi

RUN_USER="${SUDO_USER:-researcher}"
if [[ "$RENDER_ONLY" -eq 1 && -z "${SUDO_USER:-}" ]]; then
  RUN_USER="$(id -un)"
fi
REPO="${1:-/home/researcher/deep_research}"
UNIT_SRC="$REPO/deploy/deep-research-web.service"
UNIT_DST="/etc/systemd/system/deep-research-web.service"
ENV_DIR="/home/${RUN_USER}/.config/deep-research"
ENV_FILE="$ENV_DIR/deep-research.env"

if [[ ! -f "$UNIT_SRC" ]]; then
  echo "Unit file not found: $UNIT_SRC" >&2
  exit 1
fi
if ! id -u "$RUN_USER" >/dev/null 2>&1; then
  echo "Service user does not exist: $RUN_USER (run sudo as the service user)" >&2
  exit 1
fi

render_unit() {
  # The unit ships with /home/researcher paths and User/Group=researcher;
  # retarget all three to the invoking user so a non-researcher install
  # (e.g. /home/xun) still starts.
  sed \
    -e "s#/home/researcher#/home/${RUN_USER}#g" \
    -e "s/^User=researcher$/User=${RUN_USER}/" \
    -e "s/^Group=researcher$/Group=${RUN_USER}/" \
    "$UNIT_SRC"
}

if [[ "$RENDER_ONLY" -eq 1 ]]; then
  render_unit
  exit 0
fi

render_unit > "$UNIT_DST"
chmod 644 "$UNIT_DST"
install -d -m 700 "$ENV_DIR"
if [[ ! -f "$ENV_FILE" ]]; then
  install -o "$RUN_USER" -g "$RUN_USER" -m 600 \
    "$REPO/deploy/deep-research-web.env.example" "$ENV_FILE"
  echo "Created $ENV_FILE — edit it to add TAVILY/FIRECRAWL keys."
fi

systemctl daemon-reload
systemctl enable --now deep-research-web.service
systemctl status deep-research-web.service --no-pager || true

echo
echo "Web UI: http://127.0.0.1:8080/  (or http://<host-ip>:8080/)"
echo "Logs:   journalctl -u deep-research-web.service -f"
