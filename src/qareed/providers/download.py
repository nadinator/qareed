"""Downloads with resume, retries and a progress callback."""
from __future__ import annotations

import time
from pathlib import Path

import httpx

from .base import Progress, ProviderError

HEADERS = {"User-Agent": "qareed/1.0"}


def fetch_bytes(url: str, what: str, progress: Progress | None = None) -> bytes:
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=120), headers=HEADERS) as c:
        with c.stream("GET", url) as r:
            if r.status_code != 200:
                raise ProviderError(f"Download of {what} failed (HTTP {r.status_code}): {url}")
            total = int(r.headers.get("content-length") or 0) or None
            buf = bytearray()
            for chunk in r.iter_bytes(1 << 16):
                buf += chunk
                if progress:
                    progress(what, len(buf), total)
            return bytes(buf)


def download(url: str, dest: Path, what: str, progress: Progress | None = None, retries: int = 4) -> Path:
    """Stream url to dest, resuming a partial .part file; returns dest."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        headers = dict(HEADERS, **({"Range": f"bytes={have}-"} if have else {}))
        try:
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=120), headers=headers) as c:
                with c.stream("GET", url) as r:
                    if r.status_code == 416:            # already complete
                        part.rename(dest)
                        return dest
                    if r.status_code not in (200, 206):
                        raise ProviderError(f"Download of {what} failed (HTTP {r.status_code}): {url}")
                    if r.status_code == 200:
                        have = 0                         # server ignored the range: start over
                    size = int(r.headers.get("content-length") or 0)
                    total = have + size if size else None
                    with open(part, "ab" if have else "wb") as f:
                        done = have
                        for chunk in r.iter_bytes(1 << 20):
                            f.write(chunk)
                            done += len(chunk)
                            if progress:
                                progress(what, done, total)
            part.rename(dest)
            return dest
        except (httpx.HTTPError, OSError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise ProviderError(f"Download of {what} failed after {retries} tries: {last_err}. Check the internet connection "
                        f"and run the command again; it resumes where it stopped.")
