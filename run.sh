#!/usr/bin/env sh
# One command: creates a private Python environment on first run, installs Qareed into it, starts it.
# Usage: ./run.sh                 interactive session
#        ./run.sh serve           web interface
#        ./run.sh "اكتب قصيدة ..." one poem
set -e
cd "$(dirname "$0")"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Qareed needs Python 3.10 or newer: https://www.python.org/downloads/  (or run: docker compose run --rm qareed)" >&2
  exit 1
fi
STAMP=".venv/.qareed-installed"
if [ ! -f "$STAMP" ] || [ pyproject.toml -nt "$STAMP" ]; then
  echo "Setting up Qareed (first run only, about a minute)..."
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --quiet --disable-pip-version-check --upgrade pip
  .venv/bin/python -m pip install --quiet --disable-pip-version-check -e ".[test]"
  touch "$STAMP"
fi
export PYTHONUTF8=1
exec .venv/bin/qareed "$@"
