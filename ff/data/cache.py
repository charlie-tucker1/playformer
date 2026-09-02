"""Idempotent, atomic download cache with retries (parquet / csv / json)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ff.paths import CACHE_DIR, RAW_DIR
from ff.utils import get_logger

log = get_logger(__name__)

NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"
FFOPP_BASE = "https://github.com/ffverse/ffopportunity/releases/download/latest-data"
DYNASTYPROCESS_BASE = "https://raw.githubusercontent.com/dynastyprocess/data/master/files"
USER_AGENT = "Mozilla/5.0 (compatible; playformer-ff/0.1)"


class MissingResource(RuntimeError):
    """Raised when a remote file does not exist (HTTP 404)."""


_session: requests.Session | None = None


def session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(total=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET", "HEAD"))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.mount("http://", HTTPAdapter(max_retries=retry))
        s.headers["User-Agent"] = USER_AGENT
        _session = s
    return _session


def _is_fresh(path: Path, max_age_hours: float | None) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    if max_age_hours is None:
        return True
    return (time.time() - path.stat().st_mtime) < max_age_hours * 3600


def download(url: str, dest: str | Path, *, force: bool = False, max_age_hours: float | None = None,
             headers: dict[str, str] | None = None, params: dict[str, Any] | None = None,
             timeout: int = 180) -> Path:
    """Download ``url`` to ``dest`` atomically unless a fresh copy exists.

    Raises :class:`MissingResource` on 404. ``max_age_hours=None`` means a cached
    file never expires (use for immutable historical seasons).
    """
    dest = Path(dest)
    if not force and _is_fresh(dest, max_age_hours):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    r = session().get(url, headers=headers, params=params, timeout=timeout, stream=True)
    if r.status_code == 404:
        raise MissingResource(url)
    r.raise_for_status()
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    os.replace(tmp, dest)
    log.info("downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def raw_path(name: str) -> Path:
    return RAW_DIR / name


def cache_path(name: str) -> Path:
    return CACHE_DIR / name


def read_parquet(path: str | Path, columns: Iterable[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=list(columns) if columns is not None else None)


def cached_parquet(name: str, url: str, *, columns: Iterable[str] | None = None,
                   force: bool = False, max_age_hours: float | None = None) -> pd.DataFrame:
    return read_parquet(download(url, raw_path(name), force=force, max_age_hours=max_age_hours), columns)


def cached_csv(name: str, url: str, *, force: bool = False, max_age_hours: float | None = None, **read_kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(download(url, raw_path(name), force=force, max_age_hours=max_age_hours), low_memory=False, **read_kwargs)


def cached_json(name: str, url: str, *, force: bool = False, max_age_hours: float | None = 24,
                headers: dict[str, str] | None = None, params: dict[str, Any] | None = None,
                directory: Path | None = None) -> Any:
    path = (directory or CACHE_DIR) / name
    download(url, path, force=force, max_age_hours=max_age_hours, headers=headers, params=params)
    with open(path) as f:
        return json.load(f)


def load_seasons(name_template: str, url_template: str, seasons: Iterable[int], *,
                 columns: Iterable[str] | None = None, allow_missing: bool = True,
                 mutable_seasons: Iterable[int] = (), max_age_hours: float = 12) -> pd.DataFrame:
    """Concatenate per-season parquet files. ``{season}`` is substituted in both templates.

    Seasons in ``mutable_seasons`` (e.g. the in-progress season) are re-fetched
    when older than ``max_age_hours``; other seasons are cached forever.
    """
    frames = []
    mutable = set(mutable_seasons)
    for season in seasons:
        try:
            df = cached_parquet(name_template.format(season=season), url_template.format(season=season),
                                columns=columns, max_age_hours=max_age_hours if season in mutable else None)
        except MissingResource:
            if allow_missing:
                log.warning("no remote file for %s", name_template.format(season=season))
                continue
            raise
        if "season" not in df.columns:
            df["season"] = season
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
