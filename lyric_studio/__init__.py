"""Automated lyric synchronization and reference-styled video renderer."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "1.1.0"


def load_dotenv_if_present(env_path: str | Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    target = Path(env_path) if env_path else Path(__file__).resolve().parent.parent / ".env"
    if not target.exists():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


load_dotenv_if_present()
