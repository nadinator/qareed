#!/usr/bin/env bash
# Put Qareed on the web from a fresh Ubuntu server. Run from the repository root:  sudo ./deploy/setup.sh
# Asks for the domain and a Gemini API key, then builds and starts everything.
# The default model is Google Gemini (free tier); Qareed's own model runs on the server if its .gguf file is in
# deploy/models. Claude and Fanar run on each visitor's own key. 2 CPUs and 8 GB of memory are enough
# (Google Cloud: e2-standard-2); the own model writes faster with 4 CPUs.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker..."
  curl -fsSL https://get.docker.com | sh
fi

# a little swap so the image build fits comfortably on a small machine
if [ ! -f /swapfile ] && [ "$(free -m | awk '/^Mem:/{print $2}')" -lt 6000 ]; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile >/dev/null && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

ENV=deploy/.env
mkdir -p deploy/models
if [ ! -f "$ENV" ]; then
  read -rp "Domain for the site (e.g. poetry.ivad.im): " DOMAIN
  echo "A Gemini API key from https://aistudio.google.com/apikey, in a project with no billing account,"
  read -rsp "so that it can never be charged (input hidden): " GEMINI; echo
  CODE=$(openssl rand -hex 4)
  cat > "$ENV" <<CONF
DOMAIN=$DOMAIN
GEMINI_API_KEY=$GEMINI
QAREED_PROVIDER=gemini
QAREED_MENU=gemini,own,fanar,claude
QAREED_PRELOAD=own
QAREED_OWN_DIR=/models
QAREED_ACCESS_CODE=$CODE
QAREED_MAX_PER_HOUR=60
CONF
  chmod 600 "$ENV"
fi
set -a; . "$ENV"; set +a
ls deploy/models/*.gguf >/dev/null 2>&1 || echo "No model file in deploy/models: Qareed's own model won't be in the menu until one is copied there."

docker compose -f deploy/docker-compose.yml up -d --build
echo
echo "Starting. The site answers in a minute or two."
echo "Send this link; the access code is in it:"
echo
echo "    https://$DOMAIN/?code=$QAREED_ACCESS_CODE"
echo
echo "Logs: docker compose -f deploy/docker-compose.yml logs -f"
