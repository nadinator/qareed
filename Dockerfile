# docker compose run --rm qareed          interactive session
# docker compose up web                   web interface on http://localhost:8765
# trixie (Debian 13): the llama.cpp Arm build needs a newer glibc than bookworm has
FROM python:3.12-slim-trixie
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 QAREED_HOME=/cache QAREED_RESULTS=/results QAREED_NO_BROWSER=1 \
    QAREED_BIDI=convert TERM=xterm-256color COLORTERM=truecolor
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
# the llama.cpp runtime is small, so it goes in the image; the 1.3 GB model is fetched into the /cache volume on first run
RUN QAREED_HOME=/opt/qareed python -c "from qareed.providers.llamacpp import ensure_binary; print(ensure_binary())"
ENV QAREED_LLAMA_DIR=/opt/qareed/llama.cpp
VOLUME ["/cache", "/results"]
EXPOSE 8765
ENTRYPOINT ["qareed"]
