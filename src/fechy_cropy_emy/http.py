"""Shared HTTP client with retries."""

from __future__ import annotations

import time
from typing import Any

import httpx

from fechy_cropy_emy import __version__
from fechy_cropy_emy.config import HttpConfig

RETRY_STATUS = {429, 500, 502, 503, 504}


def make_client(cfg: HttpConfig, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        timeout=cfg.timeout,
        follow_redirects=True,
        headers={"User-Agent": f"fechy-cropy-emy/{__version__}"},
        transport=transport,
    )


def get(
    client: httpx.Client, url: str, cfg: HttpConfig, params: dict[str, Any] | None = None
) -> httpx.Response:
    """GET with retries on transport errors and retryable status codes.

    Non-retryable HTTP errors (e.g. 404) are raised immediately.
    """
    for attempt in range(cfg.retries + 1):
        try:
            response = client.get(url, params=params)
        except httpx.TransportError:
            if attempt == cfg.retries:
                raise
        else:
            if response.status_code not in RETRY_STATUS or attempt == cfg.retries:
                response.raise_for_status()
                return response
        time.sleep(cfg.backoff * 2**attempt)
    raise AssertionError("unreachable")
