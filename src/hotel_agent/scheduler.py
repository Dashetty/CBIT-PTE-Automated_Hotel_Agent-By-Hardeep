from __future__ import annotations

import time
from typing import TYPE_CHECKING

from hotel_agent.models import ROOM_RANK, Booking, Room
from hotel_agent.time_utils import parse_hotel_time

if TYPE_CHECKING:
    from hotel_agent.state import HotelState


def effective_min_room_type(booking: Booking) -> str:
    base = booking.room_type if booking.room_type in ROOM_RANK else "single"
    pref = booking.preferences.min_room_type
    if pref and pref in ROOM_RANK and ROOM_RANK[pref] > ROOM_RANK[base]:
        return pref
    return base


def effective_needs_step_free(booking: Booking) -> bool:
    return bool(booking.step_free or booking.preferences.needs_step_free)


def effective_arrival_minutes(booking: Booking) -> int:
    base = parse_hotel_time(booking.arrival_time)
    early = parse_hotel_time(booking.preferences.early_checkin_time)
    late = parse_hotel_time(booking.preferences.late_arrival_time)
    candidates = [t for t in (base, early) if t is not None]
    if candidates:
        return min(candidates)
    if late is not None:
        return late
    return 360


def is_room_valid_hard(state: HotelState, booking: Booking, room: Room) -> bool:
    if room.blocked or room.room in state.blocked_rooms or room.floor in state.blocked_floors:
        return False
    if not room.clean or room.cleaner_inside:
        return False
    if room.repair_needed or room.repair_in_progress:
        return False
    if room.occupied_by not in (None, booking.booking_id):
        return False
    if state.is_room_reserved(room.room, exclude_booking_id=booking.booking_id):
        return False

    min_type = effective_min_room_type(booking)
    if ROOM_RANK.get(room.type, 1) < ROOM_RANK.get(min_type, 1):
        return False

    if effective_needs_step_free(booking) and room.floor != 1:
        return False

    return True


def _floor_has_children(state: HotelState, floor: int, exclude_booking_id: str) -> bool:
    for b in state.bookings.values():
        if b.booking_id == exclude_booking_id or b.cancelled or b.checked_out:
            continue
        if b.children > 0 and b.room and b.room in state.rooms:
            if state.rooms[b.room].floor == floor:
                return True
    return False


def _find_near_target_room(state: HotelState, booking: Booking) -> Room | None:
    prefs = booking.preferences
    if prefs.near_booking_id and prefs.near_booking_id in state.bookings:
        tb = state.bookings[prefs.near_booking_id]
        if tb.room and tb.room in state.rooms:
            return state.rooms[tb.room]

    if prefs.near_guest_name:
        target_name = prefs.near_guest_name.strip().lower()
        for b in state.bookings.values():
            if b.booking_id == booking.booking_id or b.cancelled or b.checked_out:
                continue
            if b.guest and target_name in b.guest.lower() and b.room and b.room in state.rooms:
                return state.rooms[b.room]
    return None


def score_room(state: HotelState, booking: Booking, room: Room) -> float:
    score = 0.0
    prefs = booking.preferences
    min_type = effective_min_room_type(booking)
    rank_diff = ROOM_RANK.get(room.type, 1) - ROOM_RANK.get(min_type, 1)

    if rank_diff == 0:
        score += 40.0
    elif rank_diff == 1:
        score -= 25.0
    else:
        score -= 60.0

    if room.type == "family" and min_type != "family":
        score -= 20.0

    needs_sf = effective_needs_step_free(booking)
    wants_floor_1 = prefs.preferred_floor == 1 or prefs.max_floor == 1
    if not needs_sf and not wants_floor_1 and room.floor == 1:
        score -= 45.0
    if is_floor1_protected_for_step_free(state, booking, room):
        score -= 500.0

    if room.room in prefs.preferred_rooms:
        score += 100.0
    if room.room in prefs.avoid_rooms:
        score -= 200.0

    if prefs.preferred_floor is not None:
        if room.floor == prefs.preferred_floor:
            score += 80.0
        else:
            score -= 40.0 * abs(room.floor - prefs.preferred_floor)

    if prefs.min_floor is not None:
        if room.floor >= prefs.min_floor:
            score += 70.0 + (5.0 * room.floor if prefs.min_floor >= 3 else 0.0)
        else:
            score -= 160.0

    if prefs.max_floor is not None:
        if room.floor <= prefs.max_floor:
            score += 70.0
        else:
            score -= 160.0

    near_room = _find_near_target_room(state, booking)
    if near_room is not None:
        if room.floor == near_room.floor:
            score += 50.0
            if room.room.isdigit() and near_room.room.isdigit():
                if abs(int(room.room) - int(near_room.room)) == 1:
                    score += 35.0
        else:
            score -= 30.0
    elif prefs.near_guest_name or prefs.near_booking_id:
        free_on_floor = sum(
            1
            for r in state.rooms.values()
            if r.floor == room.floor
            and r.clean
            and not r.cleaner_inside
            and r.occupied_by is None
            and not state.is_room_reserved(r.room, exclude_booking_id=booking.booking_id)
            and not r.blocked
        )
        if free_on_floor >= 2:
            score += 15.0

    if prefs.quiet or prefs.away_from_children:
        if not _floor_has_children(state, room.floor, booking.booking_id):
            score += 30.0
        else:
            score -= 35.0
        if not room.room.endswith(("5", "4")):
            score += 20.0
        if room.floor >= 3:
            score += 10.0

    if not needs_sf:
        score += room.floor * 0.5

    return score


def satisfies_soft_floor_prefs(booking: Booking, room: Room) -> bool:
    prefs = booking.preferences
    if prefs.min_floor is not None and room.floor < prefs.min_floor:
        return False
    if prefs.max_floor is not None and room.floor > prefs.max_floor:
        return False
    if prefs.preferred_floor is not None and room.floor != prefs.preferred_floor:
        return False
    if room.room in prefs.avoid_rooms:
        return False
    return True


def is_floor1_protected_for_step_free(
    state: HotelState, booking: Booking, candidate_room: Room
) -> bool:
    if candidate_room.floor != 1 or effective_needs_step_free(booking):
        return False

    upcoming_sf = [
        u
        for u in state.bookings.values()
        if u.booking_id != booking.booking_id
        and not u.cancelled
        and not u.checked_out
        and not u.checked_in
        and u.room is None
        and effective_needs_step_free(u)
    ]
    if not upcoming_sf:
        return False

    other_f1_rooms = [
        r
        for r in state.rooms.values()
        if r.floor == 1
        and r.room != candidate_room.room
        and r.occupied_by is None
        and not state.is_room_reserved(r.room)
        and not r.blocked
        and r.room not in state.blocked_rooms
        and r.floor not in state.blocked_floors
        and not r.repair_needed
        and not r.repair_in_progress
    ]

    for k in (3, 2, 1):
        demand_k = sum(
            1 for u in upcoming_sf if ROOM_RANK.get(effective_min_room_type(u), 1) >= k
        )
        supply_k = sum(1 for r in other_f1_rooms if ROOM_RANK.get(r.type, 1) >= k)
        if supply_k < demand_k:
            return True
    return False


def _matching_room_opening_soon(state: HotelState, booking: Booking, horizon_mins: int = 10) -> bool:
    min_type = effective_min_room_type(booking)
    for r in state.rooms.values():
        if ROOM_RANK.get(r.type, 1) < ROOM_RANK.get(min_type, 1):
            continue
        if effective_needs_step_free(booking) and r.floor != 1:
            continue
        if not satisfies_soft_floor_prefs(booking, r):
            continue
        if r.occupied_by is not None or state.is_room_reserved(r.room, exclude_booking_id=booking.booking_id):
            continue
        if r.cleaner_inside and not r.blocked and r.floor not in state.blocked_floors:
            return True
        if (
            r.blocked_until is not None
            and r.clean
            and not r.repair_needed
            and not r.repair_in_progress
            and 0 < (r.blocked_until - state.hotel_minutes) <= horizon_mins
        ):
            return True
    return False


def choose_best_room(state: HotelState, booking: Booking) -> Room | None:
    valid = [r for r in state.rooms.values() if is_room_valid_hard(state, booking, r)]
    if not valid:
        return None

    def pick(pool: list[Room]) -> Room:
        return max(
            pool,
            key=lambda r: (score_room(state, booking, r), -int(r.room) if r.room.isdigit() else 0),
        )

    is_arrived = booking.waiting_for_room or booking.arrived_at is not None or booking.checked_in
    good = [
        r
        for r in valid
        if satisfies_soft_floor_prefs(booking, r)
        and not is_floor1_protected_for_step_free(state, booking, r)
    ]

    if not is_arrived:
        if not good:
            return None
        return pick(good)

    if booking.arrived_at is not None and not booking.checked_in:
        if good:
            return pick(good)
        waited = max(0, state.hotel_minutes - booking.arrived_at)
        if waited < 10 and _matching_room_opening_soon(state, booking, horizon_mins=10):
            return None
        return pick(valid)

    return pick(valid)


def pending_assignments(state: HotelState, preassign_lead_minutes: int = 15) -> list[Booking]:
    result: list[Booking] = []
    for b in state.bookings.values():
        if b.cancelled or b.checked_out:
            continue

        # Skip incomplete stub bookings until /bookings populates real metadata
        if not b.guest and b.arrival_time is None and not b.checked_in:
            continue

        # Never assign guests who already waited >= 30 hotel minutes and walked out
        if b.arrived_at is not None and not b.checked_in and (state.hotel_minutes - b.arrived_at) >= 30:
            continue

        if b.checked_in:
            current_room = state.rooms.get(b.room) if b.room else None
            room_blocked = (
                current_room is None
                or current_room.blocked
                or current_room.room in state.blocked_rooms
                or current_room.floor in state.blocked_floors
            )
            if b.needs_move or room_blocked:
                result.append(b)
            continue

        if b.room and b.room in state.rooms:
            if is_room_valid_hard(state, b, state.rooms[b.room]):
                continue
            b.room = None

        is_arrived = b.waiting_for_room or b.arrived_at is not None
        arr_min = effective_arrival_minutes(b)
        is_soon = (arr_min - state.hotel_minutes) <= preassign_lead_minutes
        if is_arrived or is_soon:
            result.append(b)

    def sort_key(b: Booking) -> tuple[int, int, int, int]:
        is_arrived = b.waiting_for_room or b.arrived_at is not None
        tier = 0 if is_arrived else (1 if b.needs_move else 2)
        sf = 0 if effective_needs_step_free(b) else 1
        size = -ROOM_RANK.get(effective_min_room_type(b), 1)
        arr = b.arrived_at if b.arrived_at is not None else effective_arrival_minutes(b)
        return (tier, sf, size, arr)

    result.sort(key=sort_key)
    return result


def _clean_room_satisfies_booking(room: Room, booking: Booking) -> bool:
    if room.blocked or room.repair_needed or room.repair_in_progress:
        return False
    min_type = effective_min_room_type(booking)
    if ROOM_RANK.get(room.type, 1) < ROOM_RANK.get(min_type, 1):
        return False
    if effective_needs_step_free(booking) and room.floor != 1:
        return False
    return True


def choose_rooms_to_clean(state: HotelState, now_wall: float | None = None) -> list[Room]:
    if now_wall is None:
        now_wall = time.monotonic()

    slots = max(0, state.max_cleaners - state.busy_cleaners_count(now_wall))
    if slots <= 0:
        return []

    occupied_booking_rooms = {
        b.room
        for b in state.bookings.values()
        if not b.cancelled and not b.checked_out and b.checked_in and b.room
    }

    candidates: list[Room] = []
    for room in state.rooms.values():
        if room.clean or room.cleaner_inside:
            continue
        if room.occupied_by is not None or room.room in occupied_booking_rooms:
            continue
        # Note: blocked/inspection rooms MUST still be cleaned when empty!
        if (
            room.cleaning_requested_at_wall is not None
            and (now_wall - room.cleaning_requested_at_wall) < 8.0
        ):
            continue
        candidates.append(room)

    if not candidates:
        return []

    urgent_bookings = [
        b
        for b in state.bookings.values()
        if not b.cancelled
        and not b.checked_out
        and not b.checked_in
        and b.room is None
        and (
            b.waiting_for_room
            or b.arrived_at is not None
            or (effective_arrival_minutes(b) - state.hotel_minutes) <= 90
        )
    ]
    clean_free_rooms = [
        r
        for r in state.rooms.values()
        if r.clean
        and not r.cleaner_inside
        and r.occupied_by is None
        and not state.is_room_reserved(r.room)
        and not r.blocked
        and r.floor not in state.blocked_floors
    ]

    def clean_score(room: Room) -> float:
        dirty_age = (
            max(0, state.hotel_minutes - room.dirty_since)
            if room.dirty_since is not None
            else 0
        )
        s = dirty_age * 2.0
        if room.must_be_clean_by is not None:
            s += 1500.0
        if dirty_age >= 180:
            s += 2000.0
        elif dirty_age >= 150:
            s += 1000.0

        for b in urgent_bookings:
            if _clean_room_satisfies_booking(room, b):
                has_clean_alternative = any(
                    _clean_room_satisfies_booking(cr, b) for cr in clean_free_rooms
                )
                if not has_clean_alternative:
                    s += 500.0
                    break

        if room.floor == 1:
            s += 80.0
        if room.type == "family":
            s += 50.0
        return s

    candidates.sort(key=lambda r: (-clean_score(r), r.room))
    return candidates[:slots]


def choose_room_to_repair(state: HotelState) -> Room | None:
    if state.is_repair_busy():
        return None
    candidates = [
        r
        for r in state.rooms.values()
        if r.repair_needed and not r.repair_in_progress
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda r: (
            0 if r.repair_is_safety else 1,
            r.repair_reported_at if r.repair_reported_at is not None else 999999,
            r.room,
        )
    )
    return candidates[0]
