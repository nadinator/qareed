"""Hugging Face access for training. Everything training needs is public, so it is downloaded without a login.

huggingface_hub sends a saved login with every request, and the Hub answers 401 when that login has expired, even for
public files. The library then reports that the dataset "doesn't exist", which is misleading.
QAREED_USE_HF_LOGIN=1 sends the saved login anyway, for a private or gated dataset.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

HUB = "https://huggingface.co"


def saved_login() -> str | None:
    """Where a saved login comes from, if there is one. Its value is never read or shown."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(name, "").strip():
            return f"the {name} environment variable"
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    f = Path(os.environ.get("HF_TOKEN_PATH") or home / "token")
    return str(f) if f.exists() else None


def public_access(say: Callable[[str], None] = lambda m: None) -> None:
    """Call before importing transformers or datasets: they read these settings once, on import."""
    # On a GPU, transformers downloads optional speed-up kernels that need packages it doesn't install (triton).
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if os.environ.get("QAREED_USE_HF_LOGIN") == "1":
        return
    if where := saved_login():
        say(f"not using the saved Hugging Face login ({where}): everything needed is public")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if os.environ.get("HF_ENDPOINT", HUB).rstrip("/") != HUB:
        say(f"not using HF_ENDPOINT={os.environ['HF_ENDPOINT']}")
    os.environ["HF_ENDPOINT"] = os.environ.get("QAREED_HF_ENDPOINT", HUB)


def status(dataset: str) -> str:
    """What the Hub answers to a plain request without a login, for error messages."""
    import httpx
    try:
        r = httpx.get(f"{os.environ.get('HF_ENDPOINT', HUB)}/api/datasets/{dataset}", timeout=20, follow_redirects=True)
        return f"HTTP {r.status_code} {r.headers.get('x-error-message', '')}".strip()
    except httpx.HTTPError as e:
        return f"no answer ({type(e).__name__}: {e})"
