from __future__ import annotations

import re

_TIME_12H_RE = re.compile(
    r"(?:^|[T\s])(\d{1,2})(?::(\d{2}))?(?::\d{2})?\s*(am|pm)\b",
    re.IGNORECASE,
)
_TIME_24H_RE = re.compile(r"(?:^|[T\s])(\d{1,2}):(\d{2})(?::\d{2})?")


def parse_hotel_time(value: str | int | None) -> int | None:
    """Parse 'HH:MM', '5:55pm', '11pm', ISO datetime, or int minutes into minutes since midnight."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)

    m12 = _TIME_12H_RE.search(s)
    if m12:
        hours = int(m12.group(1))
        minutes = int(m12.group(2) or 0)
        ampm = m12.group(3).lower()
        if not (1 <= hours <= 12 and 0 <= minutes <= 59):
            return None
        if ampm == "pm" and hours != 12:
            hours += 12
        elif ampm == "am" and hours == 12:
            hours = 0
        return hours * 60 + minutes

    match = _TIME_24H_RE.search(s)
    if not match:
        return None
    hours = int(match.group(1))
    minutes = int(match.group(2))
    if not (0 <= hours <= 47 and 0 <= minutes <= 59):
        return None
    return hours * 60 + minutes


def format_hotel_time(minutes: int | None) -> str:
    """Format minutes since midnight back to 'HH:MM'."""
    if minutes is None:
        return "--:--"
    h, m = divmod(max(0, int(minutes)), 60)
    return f"{h:02d}:{m:02d}"


def minutes_diff(start: int | None, end: int | None) -> int | None:
    """Return end - start in minutes, or None if either is missing."""
    if start is None or end is None:
        return None
    return end - start
