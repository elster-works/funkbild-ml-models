"""Polite async HTTP client with per-tier concurrency limits and exponential backoff."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any

import httpx

from funkbild_dataset.config import PipelineConfig

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


class PoliteHttpClient:
    """Bounded-concurrency async HTTP client with graceful 429/5xx retries."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self._cfg = cfg
        self._html_sem = asyncio.Semaphore(cfg.html_concurrency)
        self._store_sem = asyncio.Semaphore(3)
        self._twitch_sem = asyncio.Semaphore(1)
        self._next_twitch_page = 0.0
        self._download_sem = asyncio.Semaphore(cfg.download_concurrency)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> PoliteHttpClient:
        limits = httpx.Limits(
            max_connections=max(32, self._cfg.download_concurrency + self._cfg.html_concurrency + 8),
            max_keepalive_connections=24,
        )
        self._client = httpx.AsyncClient(
            headers={"User-Agent": self._cfg.user_agent, "Accept-Language": "en-US,en;q=0.9"},
            timeout=httpx.Timeout(self._cfg.request_timeout_s, connect=10.0),
            follow_redirects=True,
            limits=limits,
            http2=True,
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _sem_for_url(self, url: str, is_binary: bool) -> asyncio.Semaphore:
        if is_binary:
            return self._download_sem
        if url.startswith("https://www.twitchmetrics.net/"):
            return self._twitch_sem
        if "store.steampowered.com" in url:
            return self._store_sem
        return self._html_sem

    async def _request(
        self,
        url: str,
        *,
        is_binary: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        if self._client is None:
            raise RuntimeError("PoliteHttpClient must be used inside 'async with'")
        sem = self._sem_for_url(url, is_binary=is_binary)
        last_exc: Exception | None = None

        for attempt in range(self._cfg.max_retries + 1):
            try:
                async with sem:
                    if sem is self._twitch_sem:
                        # Share the page budget across all concurrent game lookups.
                        await asyncio.sleep(max(0.0, self._next_twitch_page - time.monotonic()))
                        self._next_twitch_page = time.monotonic() + 1.5
                    resp = await self._client.get(url, headers=extra_headers)
                    if sem is self._twitch_sem and resp.status_code == 429:
                        seconds = resp.headers.get("Retry-After", "")
                        self._next_twitch_page = time.monotonic() + max(
                            60, int(seconds) if seconds.isdigit() else 0
                        )
                if resp.status_code in RETRYABLE_STATUSES:
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        delay = min(float(retry_after), 30.0)
                    else:
                        delay = min(2.0**attempt + random.uniform(0.2, 0.8), 20.0)
                    if attempt < self._cfg.max_retries:
                        logger.debug(
                            "HTTP %d for %s (attempt %d/%d); sleeping %.1fs",
                            resp.status_code,
                            url[:90],
                            attempt + 1,
                            self._cfg.max_retries,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                # Do not retry hard 4xx client errors (400/401/403/404)
                if status is not None and 400 <= status < 500 and status != 429:
                    raise
                if attempt < self._cfg.max_retries:
                    delay = min(1.5 * (2.0**attempt) + random.uniform(0.1, 0.6), 18.0)
                    await asyncio.sleep(delay)
                else:
                    raise
        assert last_exc is not None
        raise last_exc

    async def get_text(self, url: str, extra_headers: dict[str, str] | None = None) -> str:
        resp = await self._request(url, is_binary=False, extra_headers=extra_headers)
        return resp.text

    async def get_json(self, url: str, extra_headers: dict[str, str] | None = None) -> Any:
        resp = await self._request(url, is_binary=False, extra_headers=extra_headers)
        return resp.json()

    async def get_bytes(self, url: str, extra_headers: dict[str, str] | None = None) -> bytes:
        resp = await self._request(url, is_binary=True, extra_headers=extra_headers)
        return resp.content
