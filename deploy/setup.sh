#!/usr/bin/env bash
# Put Qareed on the web from a fresh Ubuntu server. Run from the repository root:  sudo ./deploy/setup.sh
# Asks for the domain, then builds and starts everything. The site runs on the open Qwen model.
# To also offer Claude, run it as  sudo ANTHROPIC_API_KEY=sk-ant-... ./deploy/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker..."
  curl -fsSL https://get.docker.com | sh
fi

# a little swap so the image build and the model fit comfortably on a 4 GB machine
if [ ! -f /swapfile ] && [ "$(free -m | awk '/^Mem:/{print $2}')" -lt 6000 ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

ENV=deploy/.env
if [ ! -f "$ENV" ]; then
  read -rp "Domain for the site (e.g. poetry.ivad.im): " DOMAIN
  KEY="${ANTHROPIC_API_KEY:-}"
  CODE=$(openssl rand -hex 4)
  cat > "$ENV" <<CONF
DOMAIN=$DOMAIN
ANTHROPIC_API_KEY=$KEY
QAREED_ACCESS_CODE=$CODE
QAREED_MAX_PER_HOUR=60
CONF
  chmod 600 "$ENV"
fi
set -a; . "$ENV"; set +a

docker compose -f deploy/docker-compose.yml up -d --build
echo
echo "Starting. The Qwen model (about 1.3 GB) downloads during the first few minutes; the site answers once it has loaded."
echo "Send this link; the access code is in it:"
echo
echo "    https://$DOMAIN/?code=$QAREED_ACCESS_CODE"
echo
echo "Logs: docker compose -f deploy/docker-compose.yml logs -f"
