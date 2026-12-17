from __future__ import annotations

import time
from collections import deque
from typing import Any

from hotel_agent.models import Booking, GuestMessage, Notice, NoticeActionPlan, Room
from hotel_agent.nlp import parse_comment_deterministic
from hotel_agent.time_utils import format_hotel_time, parse_hotel_time


class HotelState:
    def __init__(self) -> None:
        self.hotel_time: str = "06:00"
        self.hotel_minutes: int = 360
        self.day_finished: bool = False
        self.event_cursor: int = 0
        self.seen_event_ids: set[str] = set()
        self.cancelled_booking_ids: set[str] = set()
        self.room_id_is_int: bool = False

        self.rooms: dict[str, Room] = {}
        self.bookings: dict[str, Booking] = {}
        self.messages: dict[str, GuestMessage] = {}
        self.notices: list[Notice] = []

        # Operator controls
        self.blocked_floors: set[int] = set()
        self.blocked_floor_until: dict[int, int | None] = {}
        self.blocked_rooms: set[str] = set()
        self.auto_assign_paused: bool = False
        self.max_cleaners: int = 2
        self.max_repairs: int = 1
        self.active_repair_room: str | None = None

        self.recent_actions: deque[str] = deque(maxlen=40)
        self.recent_events: deque[str] = deque(maxlen=40)

    def add_action_log(self, text: str) -> None:
        self.recent_actions.append(f"[{self.hotel_time}] {text}")

    def add_event_log(self, text: str) -> None:
        self.recent_events.append(f"[{self.hotel_time}] {text}")

    def update_hotel_time(self, raw_time: str | int | None) -> None:
        mins = parse_hotel_time(raw_time)
        if mins is None:
            return
        if mins >= self.hotel_minutes or self.hotel_minutes == 0:
            self.hotel_minutes = mins
            self.hotel_time = format_hotel_time(mins)

    @staticmethod
    def normalize_room_id(value: Any) -> str | None:
        if value is None or value == "":
            return None
        return str(value).strip()

    def api_room_id(self, room_str: str) -> int | str:
        if self.room_id_is_int and room_str.isdigit():
            return int(room_str)
        return room_str

    @staticmethod
    def infer_room_type(room_str: str) -> str:
        last = room_str[-1:]
        if last in ("1", "2"):
            return "single"
        if last in ("3", "4"):
            return "double"
        if last == "5":
            return "family"
        return "single"

    @staticmethod
    def infer_floor(room_str: str) -> int:
        if room_str and room_str[0].isdigit():
            return int(room_str[0])
        return 1

    def expire_timed_blocks(self) -> None:
        for room in self.rooms.values():
            if room.blocked and room.blocked_until is not None and self.hotel_minutes >= room.blocked_until:
                room.blocked = False
                room.blocked_until = None
                room.must_be_clean_by = None
                room.block_reason = ""
                self.blocked_rooms.discard(room.room)
                self.add_action_log(f"Auto-unblocked room {room.room}")

        for fl in list(self.blocked_floor_until):
            until = self.blocked_floor_until[fl]
            if until is not None and self.hotel_minutes >= until:
                self.blocked_floor_until.pop(fl, None)
                self.blocked_floors.discard(fl)
                for room in self.rooms.values():
                    if room.floor == fl and room.room not in self.blocked_rooms and room.blocked_until is None:
                        room.blocked = False
                        room.must_be_clean_by = None
                        room.block_reason = ""
                self.add_action_log(f"Auto-unblocked floor {fl}")

    def expire_departed_guests(self) -> None:
        for b in self.bookings.values():
            if (
                not b.cancelled
                and not b.checked_out
                and not b.checked_in
                and b.arrived_at is not None
                and (self.hotel_minutes - b.arrived_at) >= 30
            ):
                b.cancelled = True
                b.waiting_for_room = False
                b.status = "walked_out"
                b.room = None
                self.add_action_log(f"Guest {b.booking_id} waited >=30m; marked walked_out")

    def sync_status(self, payload: dict[str, Any]) -> None:
        self.update_hotel_time(payload.get("hotel_time"))
        for key in ("finished", "day_finished", "is_finished", "completed", "done"):
            if key in payload and isinstance(payload[key], bool):
                self.day_finished = self.day_finished or payload[key]
        status_val = str(payload.get("status", "")).lower()
        if status_val in {"finished", "completed", "done", "ended", "closed"}:
            self.day_finished = True

    def sync_rooms(self, payload: Any) -> None:
        if isinstance(payload, dict):
            self.update_hotel_time(payload.get("hotel_time"))
            raw_rooms = payload.get("rooms", [])
        elif isinstance(payload, list):
            raw_rooms = payload
        else:
            return

        for item in raw_rooms:
            if not isinstance(item, dict):
                continue
            raw_id = item.get("room") or item.get("room_number") or item.get("id")
            if isinstance(raw_id, int):
                self.room_id_is_int = True
            room_id = self.normalize_room_id(raw_id)
            if not room_id:
                continue

            floor = int(item.get("floor") or self.infer_floor(room_id))
            rtype = str(item.get("type") or self.infer_room_type(room_id)).lower()
            occupied_by = item.get("occupied_by")
            if occupied_by is not None:
                occupied_by = str(occupied_by)
            clean = bool(item.get("clean", True))
            cleaner_inside = bool(item.get("cleaner_inside", False))

            existing = self.rooms.get(room_id)
            if existing is None:
                room = Room(
                    room=room_id,
                    floor=floor,
                    type=rtype,
                    occupied_by=occupied_by,
                    clean=clean,
                    cleaner_inside=cleaner_inside,
                    dirty_since=None if clean else self.hotel_minutes,
                    blocked=room_id in self.blocked_rooms or floor in self.blocked_floors,
                )
                self.rooms[room_id] = room
            else:
                was_clean = existing.clean
                existing.floor = floor
                existing.type = rtype
                existing.occupied_by = occupied_by
                existing.clean = clean
                existing.cleaner_inside = cleaner_inside
                if clean:
                    existing.dirty_since = None
                    existing.cleaning_requested_at_wall = None
                    existing.cleaning_requested_at_hotel = None
                elif was_clean and not clean and existing.dirty_since is None:
                    existing.dirty_since = self.hotel_minutes

                if cleaner_inside:
                    existing.cleaning_requested_at_wall = None

            if occupied_by and occupied_by in self.bookings:
                b = self.bookings[occupied_by]
                b.room = room_id
                b.checked_in = True
                b.waiting_for_room = False

        # Reconcile ghost checked_in bookings where server did not record/keep occupancy
        now_wall = time.monotonic()
        occupied_booking_ids = {r.occupied_by for r in self.rooms.values() if r.occupied_by}
        for b in self.bookings.values():
            if b.checked_in and not b.checked_out and b.room and b.booking_id not in occupied_booking_ids:
                r = self.rooms.get(b.room)
                if r is not None and r.occupied_by != b.booking_id:
                    if b.assigned_at_wall is not None and (now_wall - b.assigned_at_wall) >= 12.0:
                        b.checked_in = False
                        b.room = None
                        if b.arrived_at is not None and (self.hotel_minutes - b.arrived_at) >= 30:
                            b.cancelled = True
                            b.status = "walked_out"

    def seed_bookings(self, payload: Any) -> None:
        if isinstance(payload, dict):
            self.update_hotel_time(payload.get("hotel_time"))
            raw_bookings = payload.get("bookings", [])
        elif isinstance(payload, list):
            raw_bookings = payload
        else:
            return

        for item in raw_bookings:
            if not isinstance(item, dict):
                continue
            bid = str(item.get("booking_id") or item.get("id") or "").strip()
            if not bid:
                continue

            room_id = self.normalize_room_id(item.get("room"))
            status = str(item.get("status", "confirmed")).lower()
            is_cancelled = (bid in self.cancelled_booking_ids) or (status in {"cancelled", "canceled"})
            is_checked_out = status in {"checked_out", "departed"}
            is_checked_in = status in {"checked_in", "staying", "in_house", "occupied"}

            existing = self.bookings.get(bid)
            if existing is None:
                comment = str(item.get("comment") or "")
                rtype = str(item.get("room_type", "single")).lower()
                booking = Booking(
                    booking_id=bid,
                    guest=str(item.get("guest", "")),
                    room_type=rtype,
                    children=int(item.get("children", 0) or 0),
                    step_free=bool(item.get("step_free", False)),
                    nights=int(item.get("nights", 1) or 1),
                    status="cancelled" if is_cancelled else status,
                    room=None if (is_cancelled or is_checked_out) else room_id,
                    comment=comment,
                    arrival_time=item.get("arrival_time"),
                    checkout_due=item.get("checkout_due"),
                    checked_in=is_checked_in and not is_cancelled and not is_checked_out,
                    checked_out=is_checked_out,
                    cancelled=is_cancelled,
                    preferences=parse_comment_deterministic(comment, booking_room_type=rtype) if comment else None,  # type: ignore[arg-type]
                ) if comment else Booking(
                    booking_id=bid,
                    guest=str(item.get("guest", "")),
                    room_type=rtype,
                    children=int(item.get("children", 0) or 0),
                    step_free=bool(item.get("step_free", False)),
                    nights=int(item.get("nights", 1) or 1),
                    status="cancelled" if is_cancelled else status,
                    room=None if (is_cancelled or is_checked_out) else room_id,
                    comment="",
                    arrival_time=item.get("arrival_time"),
                    checkout_due=item.get("checkout_due"),
                    checked_in=is_checked_in and not is_cancelled and not is_checked_out,
                    checked_out=is_checked_out,
                    cancelled=is_cancelled,
                )
                self.bookings[bid] = booking
            else:
                if is_cancelled:
                    existing.cancelled = True
                    existing.status = "cancelled"
                    existing.waiting_for_room = False
                    if not existing.checked_in:
                        existing.room = None
                if not existing.guest and item.get("guest"):
                    existing.guest = str(item["guest"])
                if item.get("room_type"):
                    existing.room_type = str(item["room_type"]).lower()
                if "children" in item and item.get("children") is not None:
                    existing.children = int(item.get("children") or 0)
                if "step_free" in item and item.get("step_free") is not None:
                    existing.step_free = bool(item.get("step_free"))
                if "nights" in item and item.get("nights") is not None:
                    existing.nights = int(item.get("nights") or 1)
                if not existing.comment and item.get("comment"):
                    existing.comment = str(item["comment"])
                    if existing.comment_parsed_for is None:
                        existing.preferences = parse_comment_deterministic(
                            existing.comment, booking_room_type=existing.room_type
                        )
                if existing.room is None and room_id is not None and not existing.cancelled and not existing.checked_out:
                    existing.room = room_id
                if existing.arrival_time is None and item.get("arrival_time"):
                    existing.arrival_time = item["arrival_time"]
                if existing.checkout_due is None and item.get("checkout_due"):
                    existing.checkout_due = item["checkout_due"]

        for room in self.rooms.values():
            if room.occupied_by and room.occupied_by in self.bookings:
                b = self.bookings[room.occupied_by]
                b.room = room.room
                b.checked_in = True
                b.waiting_for_room = False

    def is_room_reserved(self, room_str: str, exclude_booking_id: str | None = None) -> bool:
        room = self.rooms.get(room_str)
        if room and room.occupied_by and room.occupied_by != exclude_booking_id:
            return True
        for b in self.bookings.values():
            if b.booking_id == exclude_booking_id:
                continue
            if b.cancelled or b.checked_out:
                continue
            if b.room == room_str:
                return True
        return False

    def busy_cleaners_count(self, now_wall: float | None = None) -> int:
        if now_wall is None:
            now_wall = time.monotonic()
        count = 0
        for room in self.rooms.values():
            if room.cleaner_inside:
                count += 1
            elif (
                not room.clean
                and room.cleaning_requested_at_wall is not None
                and (now_wall - room.cleaning_requested_at_wall) < 8.0
            ):
                count += 1
        return count

    def is_repair_busy(self) -> bool:
        for room in self.rooms.values():
            if room.repair_in_progress:
                if (
                    room.repair_started_at_hotel is not None
                    and self.hotel_minutes - room.repair_started_at_hotel > 65
                ):
                    room.repair_in_progress = False
                    if self.active_repair_room == room.room:
                        self.active_repair_room = None
                    continue
                return True
        return False

    def apply_notice_plan(self, plan: NoticeActionPlan) -> None:
        until_mins = parse_hotel_time(plan.block_until_time)
        deadline_mins = parse_hotel_time(plan.deadline_time)

        for fl in sorted(set(plan.evacuate_floors) | set(plan.block_floors)):
            self.blocked_floors.add(fl)
            if until_mins is not None:
                self.blocked_floor_until[fl] = until_mins
            for r in self.rooms.values():
                if r.floor == fl:
                    r.blocked = True
                    r.blocked_until = until_mins
                    r.block_reason = plan.summary or "Notice block"
                    if fl in plan.evacuate_floors and "clean" in (plan.summary or "").lower():
                        r.must_be_clean_by = deadline_mins or self.hotel_minutes

        for fl in plan.evacuate_floors:
            for b in self.bookings.values():
                if not b.cancelled and not b.checked_out and b.room and b.room in self.rooms:
                    if self.rooms[b.room].floor == fl:
                        if b.checked_in:
                            b.needs_move = True
                            b.move_reason = plan.summary or "Notice floor evacuation"
                        else:
                            b.room = None

        for rid in sorted(set(plan.evacuate_rooms) | set(plan.block_rooms)):
            self.blocked_rooms.add(rid)
            if rid in self.rooms:
                r = self.rooms[rid]
                r.blocked = True
                r.blocked_until = until_mins
                r.block_reason = plan.summary or "Notice block"

        for rid in plan.evacuate_rooms:
            for b in self.bookings.values():
                if not b.cancelled and not b.checked_out and b.room == rid:
                    if b.checked_in:
                        b.needs_move = True
                        b.move_reason = plan.summary or f"Notice evacuate {rid}"
                    else:
                        b.room = None

        for rid in plan.must_be_clean_rooms:
            if rid in self.rooms:
                self.rooms[rid].must_be_clean_by = deadline_mins or self.hotel_minutes

        for rid in plan.repair_rooms:
            if rid in self.rooms:
                r = self.rooms[rid]
                r.repair_needed = True
                if r.repair_reported_at is None:
                    r.repair_reported_at = self.hotel_minutes

        if plan.max_cleaners is not None:
            self.max_cleaners = max(0, plan.max_cleaners)

        self.add_action_log(f"Applied notice plan: {plan.summary}")

    def apply_event(self, event: dict[str, Any]) -> str | None:
        event_id = str(event.get("event_id", ""))
        if event_id and event_id in self.seen_event_ids:
            return None
        if event_id:
            self.seen_event_ids.add(event_id)

        self.update_hotel_time(event.get("occurred_at"))
        occurred_mins = parse_hotel_time(event.get("occurred_at"))
        etype = str(event.get("type", "")).strip()
        data = event.get("data") or {}
        if not isinstance(data, dict):
            data = {}

        summary: str | None = None

        if etype == "booking.created":
            b_data = data.get("booking") if isinstance(data.get("booking"), dict) else data
            bid = str(b_data.get("booking_id") or data.get("booking_id") or "").strip()
            if bid:
                room_id = self.normalize_room_id(b_data.get("room"))
                rtype = str(b_data.get("room_type", "single")).lower()
                comment = str(b_data.get("comment") or "")
                is_cancelled = bid in self.cancelled_booking_ids
                existing = self.bookings.get(bid)
                if existing is None:
                    b = Booking(
                        booking_id=bid,
                        guest=str(b_data.get("guest", "")),
                        room_type=rtype,
                        children=int(b_data.get("children", 0) or 0),
                        step_free=bool(b_data.get("step_free", False)),
                        nights=int(b_data.get("nights", 1) or 1),
                        status="cancelled" if is_cancelled else str(b_data.get("status", "confirmed")).lower(),
                        room=None if is_cancelled else room_id,
                        comment=comment,
                        arrival_time=b_data.get("arrival_time"),
                        checkout_due=b_data.get("checkout_due"),
                        cancelled=is_cancelled,
                    )
                    if comment:
                        b.preferences = parse_comment_deterministic(comment, booking_room_type=rtype)
                    self.bookings[bid] = b
                else:
                    existing.guest = str(b_data.get("guest") or existing.guest)
                    existing.room_type = rtype or existing.room_type
                    existing.children = int(b_data.get("children", existing.children) or 0)
                    existing.step_free = bool(b_data.get("step_free", existing.step_free))
                    existing.nights = int(b_data.get("nights", existing.nights) or 1)
                    if comment and not existing.comment:
                        existing.comment = comment
                        existing.preferences = parse_comment_deterministic(comment, booking_room_type=existing.room_type)
                    if b_data.get("arrival_time"):
                        existing.arrival_time = b_data.get("arrival_time")
                    if is_cancelled:
                        existing.cancelled = True
                        existing.status = "cancelled"
                        existing.room = None
                summary = f"New booking {bid} ({self.bookings[bid].guest}, {self.bookings[bid].room_type})"

        elif etype == "booking.changed":
            bid = str(data.get("booking_id") or "").strip()
            changes = data.get("changes") if isinstance(data.get("changes"), dict) else data
            b = self.bookings.get(bid)
            if b is None and bid:
                b = Booking(booking_id=bid, cancelled=(bid in self.cancelled_booking_ids))
                self.bookings[bid] = b
            if b is not None:
                old_comment = b.comment
                for field in (
                    "guest",
                    "room_type",
                    "children",
                    "step_free",
                    "nights",
                    "status",
                    "comment",
                    "arrival_time",
                    "checkout_due",
                ):
                    if field in changes and changes[field] is not None:
                        val = changes[field]
                        if field == "room_type":
                            val = str(val).lower()
                        elif field in ("children", "nights"):
                            val = int(val or 0)
                        elif field == "step_free":
                            val = bool(val)
                        elif field == "status":
                            val = str(val).lower()
                        setattr(b, field, val)
                if "room" in changes:
                    b.room = self.normalize_room_id(changes["room"])
                if bid in self.cancelled_booking_ids or b.status in {"cancelled", "canceled"}:
                    b.cancelled = True
                    b.room = None
                if b.comment != old_comment:
                    b.comment_parsed_for = None
                    b.preferences = parse_comment_deterministic(b.comment, booking_room_type=b.room_type)

                if b.room and not b.checked_in:
                    r = self.rooms.get(b.room)
                    from hotel_agent.scheduler import is_room_valid_hard

                    if r is None or not is_room_valid_hard(self, b, r):
                        b.room = None
                summary = f"Booking changed {bid}: {list(changes.keys())}"

        elif etype == "booking.cancelled":
            bid = str(data.get("booking_id") or "").strip()
            if bid:
                self.cancelled_booking_ids.add(bid)
            b = self.bookings.get(bid)
            if b is not None:
                b.cancelled = True
                b.status = "cancelled"
                b.waiting_for_room = False
                if not b.checked_in:
                    b.room = None
            summary = f"Booking cancelled {bid}"

        elif etype == "guest.arrived":
            bid = str(data.get("booking_id") or "").strip()
            b = self.bookings.get(bid)
            if b is None and bid:
                b = Booking(booking_id=bid)
                self.bookings[bid] = b
            if b is not None:
                b.arrived_at = occurred_mins if occurred_mins is not None else self.hotel_minutes
                if b.room and b.room in self.rooms:
                    r = self.rooms[b.room]
                    from hotel_agent.scheduler import is_room_valid_hard

                    if is_room_valid_hard(self, b, r):
                        r.occupied_by = b.booking_id
                        b.checked_in = True
                        b.waiting_for_room = False
                        b.status = "checked_in"
                    else:
                        b.room = None
                        b.waiting_for_room = True
                else:
                    b.waiting_for_room = True
                summary = f"Guest arrived {bid} ({b.guest})"

        elif etype == "guest.checked_out":
            bid = str(data.get("booking_id") or "").strip()
            room_id = self.normalize_room_id(data.get("room"))
            b = self.bookings.get(bid)
            if b is not None:
                if room_id is None:
                    room_id = b.room
                b.checked_out = True
                b.checked_in = False
                b.waiting_for_room = False
                b.status = "checked_out"
                b.room = None
            if room_id and room_id in self.rooms:
                r = self.rooms[room_id]
                if r.occupied_by in (None, bid):
                    r.occupied_by = None
                already_cleaned_after = (
                    r.last_cleaned_at is not None
                    and occurred_mins is not None
                    and occurred_mins <= r.last_cleaned_at
                )
                if r.occupied_by is None and not already_cleaned_after:
                    r.clean = False
                    if r.dirty_since is None:
                        r.dirty_since = occurred_mins if occurred_mins is not None else self.hotel_minutes
            summary = f"Checked out {bid} from room {room_id}"

        elif etype == "message.received":
            mid = str(data.get("message_id") or "").strip()
            bid = data.get("booking_id")
            text = str(data.get("text") or "")
            if mid and mid not in self.messages:
                self.messages[mid] = GuestMessage(
                    message_id=mid,
                    booking_id=str(bid) if bid else None,
                    text=text,
                    received_at=occurred_mins if occurred_mins is not None else self.hotel_minutes,
                )
            summary = f"Message {mid} (booking {bid}): {text[:70]}"

        elif etype == "cleaning.finished":
            room_id = self.normalize_room_id(data.get("room"))
            if room_id and room_id in self.rooms:
                r = self.rooms[room_id]
                r.clean = True
                r.cleaner_inside = False
                r.dirty_since = None
                r.last_cleaned_at = occurred_mins if occurred_mins is not None else self.hotel_minutes
                r.cleaning_requested_at_wall = None
                r.cleaning_requested_at_hotel = None
            summary = f"Cleaning finished room {room_id}"

        elif etype == "repair.finished":
            room_id = self.normalize_room_id(data.get("room"))
            if room_id and room_id in self.rooms:
                r = self.rooms[room_id]
                r.repair_needed = False
                r.repair_in_progress = False
                r.repair_started_at_hotel = None
                r.repair_reported_at = None
                r.repair_is_safety = False
                r.repair_reason = ""
            if self.active_repair_room == room_id:
                self.active_repair_room = None
            summary = f"Repair finished room {room_id}"

        elif etype == "notice":
            text = str(data.get("text") or event.get("text") or "")
            self.notices.append(
                Notice(
                    event_id=event_id or str(len(self.notices) + 1),
                    occurred_at=str(event.get("occurred_at") or self.hotel_time),
                    text=text,
                )
            )
            summary = f"NOTICE: {text}"

        if summary:
            self.add_event_log(summary)
        return summary
