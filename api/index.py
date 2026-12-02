"""
Vercel Python Serverless entrypoint for Mugen: Nightfall Archive.
Routes /api/* and /data/anime_club_faq.csv to the shared NightfallHandler.
"""

from __future__ import annotations

import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server import (  # noqa: E402
    DEFAULT_DATA_PATH,
    DEFAULT_STATIC_DIR,
    ArchiveStore,
    load_local_env,
    make_handler,
)

load_local_env(ROOT_DIR / ".env")
_STORE = ArchiveStore(data_path=DEFAULT_DATA_PATH)
_NightfallHandler = make_handler(
    store=_STORE,
    static_dir=DEFAULT_STATIC_DIR,
    data_path=DEFAULT_DATA_PATH,
)


class handler(_NightfallHandler, BaseHTTPRequestHandler):
    """Vercel serverless HTTP handler."""
