"""Small shared helpers: logging, timing, hashing, name normalisation."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import unicodedata
from contextlib import contextmanager
from typing import Any, Iterator

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT, datefmt="%H:%M:%S")
    return logger


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        msg = f"{label}: {time.perf_counter() - t0:.1f}s"
        (logger or get_logger("ff")).info(msg)


def hash_dict(d: dict[str, Any], length: int = 10) -> str:
    """Stable short hash of a JSON-serialisable dict (order-independent)."""
    payload = json.dumps(d, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:length]


_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def normalize_name(name: str | None) -> str:
    """Lower-case ASCII name with punctuation and suffixes removed.

    ``"Ja'Marr Chase"`` -> ``"jamarr chase"``; ``"Kenneth Walker III"`` -> ``"kenneth walker"``;
    ``"D.J. Moore"`` -> ``"dj moore"``. Used for fuzzy joins across data vendors.
    """
    if name is None:
        return ""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", "and")
    s = re.sub(r"[.'\"`,()]", "", s)
    s = re.sub(r"[-_/]", " ", s)
    parts = [p for p in s.split() if p not in _SUFFIXES]
    return " ".join(parts)
