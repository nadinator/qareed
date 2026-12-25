#!/usr/bin/env bash
# Put Qareed on the web from a fresh Ubuntu server. Run from the repository root:  sudo ./deploy/setup.sh
# Asks for the domain, then builds and starts everything. The site runs on Qwen3.5-9B, an open model.
# Made for 8 CPUs, 16 GB of memory or more, and a 50 GB disk (Google Cloud: e2-standard-8).
# To also offer Claude, run it as  sudo ANTHROPIC_API_KEY=sk-ant-... ./deploy/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker..."
  curl -fsSL https://get.docker.com | sh
fi

MEM_GB=$(( ($(free -m | awk '/^Mem:/{print $2}') + 512) / 1024 ))
CPUS=$(nproc)
FREE_GB=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
if [ "$MEM_GB" -lt 12 ]; then
  echo "Warning: this server has about $MEM_GB GB of memory. Qwen3.5-9B needs 12 GB, so the site will use a smaller, much weaker model."
fi
if [ "$CPUS" -lt 8 ]; then
  echo "Warning: this server has $CPUS CPUs. Qwen3.5-9B will be very slow; 8 are recommended."
fi
if [ "$FREE_GB" -lt 12 ]; then
  echo "Warning: only $FREE_GB GB of disk is free. The image and Qwen3.5-9B need about 10 GB."
fi

# a little swap so the image build fits comfortably on a small machine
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
echo "Starting. The Qwen model (5.7 GB) downloads during the first few minutes; the site answers once it has loaded."
echo "Send this link; the access code is in it:"
echo
echo "    https://$DOMAIN/?code=$QAREED_ACCESS_CODE"
echo
echo "Logs: docker compose -f deploy/docker-compose.yml logs -f"
