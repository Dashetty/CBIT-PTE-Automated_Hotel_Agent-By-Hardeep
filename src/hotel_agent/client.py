from __future__ import annotations

import asyncio
import json
import random
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from hotel_agent.config import Settings


class APIError(Exception):
    def __init__(
        self,
        status_code: int,
        method: str,
        path: str,
        body: Any = None,
        response_text: str = "",
    ) -> None:
        self.status_code = status_code
        self.method = method
        self.path = path
        self.body = body
        self.response_text = response_text
        super().__init__(f"{method} {path} failed with HTTP {status_code}: {response_text}")


class DayFinishedError(APIError):
    """Raised when the API reports 410 Gone / hotel day is over."""


class RateLimiter:
    """Rate limiter enforcing both minimum spacing and a 1-second rolling cap."""

    def __init__(self, max_rps: float = 3.5, hard_window_cap: int = 4) -> None:
        self.min_interval = 1.0 / max_rps if max_rps > 0 else 0.0
        self.hard_window_cap = hard_window_cap
        self._timestamps: deque[float] = deque()
        self._last_request: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            while self._timestamps and now - self._timestamps[0] >= 1.0:
                self._timestamps.popleft()

            wait_time = 0.0
            if self._last_request > 0 and self.min_interval > 0:
                wait_time = max(wait_time, (self._last_request + self.min_interval) - now)
            if len(self._timestamps) >= self.hard_window_cap:
                wait_time = max(wait_time, (self._timestamps[0] + 1.02) - now)

            if wait_time > 0:
                await asyncio.sleep(wait_time)
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= 1.0:
                    self._timestamps.popleft()

            self._last_request = now
            self._timestamps.append(now)


class HotelAPIClient:
    def __init__(
        self,
        settings: Settings,
        run_dir: Path | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.run_dir = run_dir
        self.rate_limiter = RateLimiter(max_rps=settings.max_rps, hard_window_cap=4)
        self.total_requests = 0
        self.total_errors = 0
        self._log_lock = asyncio.Lock()
        self._client = httpx.AsyncClient(
            base_url=settings.api_base_url,
            headers={
                "Authorization": f"Bearer {settings.api_key}",
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(15.0),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> HotelAPIClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def _log_entry(self, entry: dict[str, Any]) -> None:
        if self.run_dir is None:
            return
        log_path = self.run_dir / "api.jsonl"
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        async with self._log_lock:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line)

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        max_retries: int = 4,
    ) -> Any:
        retryable_statuses = {429, 500, 502, 503, 504}
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            await self.rate_limiter.acquire()
            started = time.monotonic()
            self.total_requests += 1
            try:
                resp = await self._client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                )
                latency_ms = round((time.monotonic() - started) * 1000, 1)
                raw_text = resp.text
                try:
                    parsed: Any = resp.json() if raw_text else {}
                except ValueError:
                    parsed = raw_text

                await self._log_entry(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "attempt": attempt + 1,
                        "method": method,
                        "path": path,
                        "params": params,
                        "json": json_body,
                        "status": resp.status_code,
                        "latency_ms": latency_ms,
                        "response": parsed,
                    }
                )

                if resp.status_code < 400:
                    return parsed

                if resp.status_code == 410 or "hotel day is over" in raw_text.lower():
                    raise DayFinishedError(
                        status_code=resp.status_code,
                        method=method,
                        path=path,
                        body=json_body,
                        response_text=raw_text,
                    )

                if resp.status_code in retryable_statuses and attempt < max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = None
                    if retry_after:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            delay = None
                    if delay is None:
                        delay = min(8.0, 0.5 * (2**attempt)) + random.uniform(0.05, 0.25)
                    await asyncio.sleep(delay)
                    continue

                self.total_errors += 1
                raise APIError(
                    status_code=resp.status_code,
                    method=method,
                    path=path,
                    body=json_body,
                    response_text=raw_text,
                )
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                latency_ms = round((time.monotonic() - started) * 1000, 1)
                last_exc = exc
                await self._log_entry(
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "attempt": attempt + 1,
                        "method": method,
                        "path": path,
                        "params": params,
                        "json": json_body,
                        "status": None,
                        "latency_ms": latency_ms,
                        "error": repr(exc),
                    }
                )
                if attempt < max_retries:
                    delay = min(8.0, 0.5 * (2**attempt)) + random.uniform(0.05, 0.25)
                    await asyncio.sleep(delay)
                    continue
                self.total_errors += 1
                raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Unexpected retry exhaustion on {method} {path}")

    async def get_status(self) -> dict[str, Any]:
        return await self.request("GET", "/status")

    async def get_rooms(self) -> Any:
        return await self.request("GET", "/rooms")

    async def get_bookings(self, page: int | None = None) -> Any:
        params = {"page": page} if page is not None else None
        return await self.request("GET", "/bookings", params=params)

    async def get_all_bookings(self) -> dict[str, Any]:
        first = await self.get_bookings(page=1)
        if isinstance(first, list):
            return {"bookings": first}
        if not isinstance(first, dict):
            return {"bookings": []}

        all_bookings: list[Any] = list(first.get("bookings", []))
        pages = int(first.get("pages", 1) or 1)
        latest_hotel_time = first.get("hotel_time")

        for p in range(2, pages + 1):
            page_resp = await self.get_bookings(page=p)
            if isinstance(page_resp, dict):
                all_bookings.extend(page_resp.get("bookings", []))
                if page_resp.get("hotel_time"):
                    latest_hotel_time = page_resp.get("hotel_time")
            elif isinstance(page_resp, list):
                all_bookings.extend(page_resp)

        return {
            "bookings": all_bookings,
            "hotel_time": latest_hotel_time,
            "report_time": first.get("report_time"),
            "pages": pages,
        }

    async def get_events(self, after: int | str = 0) -> dict[str, Any]:
        return await self.request("GET", "/events", params={"after": after})

    async def assign(self, booking_id: str, room: int | str) -> Any:
        return await self.request(
            "POST",
            "/assign",
            json_body={"booking_id": booking_id, "room": room},
        )

    async def clean(self, room: int | str) -> Any:
        return await self.request("POST", "/clean", json_body={"room": room})

    async def repair(self, room: int | str) -> Any:
        return await self.request("POST", "/repair", json_body={"room": room})

    async def reply(
        self,
        message_id: str,
        text: str,
        topics: list[str],
        escalate: bool,
    ) -> Any:
        return await self.request(
            "POST",
            "/reply",
            json_body={
                "message_id": message_id,
                "text": text,
                "topics": topics,
                "escalate": escalate,
            },
        )
