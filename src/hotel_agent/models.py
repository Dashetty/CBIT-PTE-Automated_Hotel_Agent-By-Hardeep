from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ROOM_RANK: dict[str, int] = {
    "single": 1,
    "double": 2,
    "family": 3,
}

VALID_TOPICS: tuple[str, ...] = (
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
)

TopicType = Literal[
    "room_problem",
    "noise",
    "late_arrival",
    "early_checkin",
    "refund",
    "lost_property",
    "safety",
    "question",
]


class RoomPreferences(BaseModel):
    needs_step_free: bool = False
    min_floor: int | None = None
    max_floor: int | None = None
    preferred_floor: int | None = None
    preferred_rooms: list[str] = Field(default_factory=list)
    avoid_rooms: list[str] = Field(default_factory=list)
    min_room_type: Literal["single", "double", "family"] | None = None
    quiet: bool = False
    away_from_children: bool = False
    near_guest_name: str | None = None
    near_booking_id: str | None = None
    early_checkin_time: str | None = None
    late_arrival_time: str | None = None
    notes: str = ""


class MessageAnalysis(BaseModel):
    topics: list[TopicType] = Field(default_factory=lambda: ["question"])
    escalate: bool = False
    needs_repair: bool = False
    repair_summary: str = ""
    needs_room_move: bool = False
    move_reason: str = ""
    updated_arrival_time: str | None = None
    reply_text: str


class NoticeActionPlan(BaseModel):
    evacuate_rooms: list[str] = Field(default_factory=list)
    evacuate_floors: list[int] = Field(default_factory=list)
    block_rooms: list[str] = Field(default_factory=list)
    block_floors: list[int] = Field(default_factory=list)
    must_be_clean_rooms: list[str] = Field(default_factory=list)
    repair_rooms: list[str] = Field(default_factory=list)
    deadline_time: str | None = None
    block_until_time: str | None = None
    max_cleaners: int | None = None
    summary: str = ""
    auto_executable: bool = False


class Room(BaseModel):
    room: str
    floor: int
    type: str
    occupied_by: str | None = None
    clean: bool = True
    cleaner_inside: bool = False

    # Local tracking
    dirty_since: int | None = None
    last_cleaned_at: int | None = None
    cleaning_requested_at_wall: float | None = None
    cleaning_requested_at_hotel: int | None = None
    repair_needed: bool = False
    repair_reported_at: int | None = None
    repair_in_progress: bool = False
    repair_started_at_hotel: int | None = None
    repair_is_safety: bool = False
    repair_reason: str = ""
    blocked: bool = False
    blocked_until: int | None = None
    must_be_clean_by: int | None = None
    block_reason: str = ""


class Booking(BaseModel):
    booking_id: str
    guest: str = ""
    room_type: str = "single"
    children: int = 0
    step_free: bool = False
    nights: int = 1
    status: str = "confirmed"
    room: str | None = None
    comment: str = ""
    arrival_time: str | None = None
    checkout_due: str | None = None

    # Local tracking
    arrived_at: int | None = None
    waiting_for_room: bool = False
    checked_in: bool = False
    checked_out: bool = False
    cancelled: bool = False
    preferences: RoomPreferences = Field(default_factory=RoomPreferences)
    comment_parsed_for: str | None = None
    needs_move: bool = False
    move_reason: str = ""
    assigned_by_us: bool = False
    assigned_at_wall: float | None = None


class GuestMessage(BaseModel):
    message_id: str
    booking_id: str | None = None
    text: str
    received_at: int | None = None
    replied: bool = False
    in_flight: bool = False
    reply_payload: dict[str, Any] | None = None


class Notice(BaseModel):
    event_id: str
    occurred_at: str | None = None
    text: str
    ai_summary: str | None = None
