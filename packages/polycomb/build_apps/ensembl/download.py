"""HTTP downloads with patient retries: EBI's servers regularly refuse connections."""

from __future__ import annotations

import functools
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEOUT = (30, 300)  # connect, read (seconds)


@functools.cache
def session() -> requests.Session:
    retry = Retry(
        total=10,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
        respect_retry_after_header=True,
    )
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers["User-Agent"] = "metadata-servers-reference-tables"
    return s


def get(url: str, **kwargs) -> requests.Response:
    response = session().get(url, timeout=TIMEOUT, **kwargs)
    response.raise_for_status()
    return response


def download(url: str, dest: Path) -> Path:
    """Stream ``url`` to ``dest``, via a temporary file so a failure leaves nothing."""
    partial = dest.with_name(dest.name + ".partial")
    with get(url, stream=True) as response, partial.open("wb") as f:
        for chunk in response.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    partial.rename(dest)
    return dest
