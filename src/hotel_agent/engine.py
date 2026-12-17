from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live

from hotel_agent.client import APIError, DayFinishedError, HotelAPIClient
from hotel_agent.config import Settings
from hotel_agent.control import ControlReader
from hotel_agent.dashboard import render_dashboard
from hotel_agent.models import Booking, GuestMessage, MessageAnalysis, Notice, Room
from hotel_agent.nlp import HotelNLP
from hotel_agent.scheduler import (
    choose_best_room,
    choose_room_to_repair,
    choose_rooms_to_clean,
    pending_assignments,
)
from hotel_agent.state import HotelState


class HotelEngine:
    def __init__(self, settings: Settings, use_ui: bool = True) -> None:
        self.settings = settings
        self.use_ui = use_ui
        self.state = HotelState()
        self.nlp = HotelNLP(settings)
        self.control_reader = ControlReader(settings.control_file, reset_existing=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir: Path = settings.runs_dir / stamp
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.client = HotelAPIClient(settings, run_dir=self.run_dir)
        self._nlp_sem = asyncio.Semaphore(5)
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._comment_in_flight: set[str] = set()
        self._start_wall = time.monotonic()
        self._last_rooms_sync = 0.0
        self._last_status_sync = 0.0
        self._last_bookings_hour = -1
        self._console = Console()

    def _append_jsonl(self, filename: str, payload: dict[str, Any]) -> None:
        path = self.run_dir / filename
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")

    def _spawn(self, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def refresh_bookings(self) -> None:
        bookings_data = await self.client.get_all_bookings()
        self.state.seed_bookings(bookings_data)
        self._last_bookings_hour = self.state.hotel_minutes // 60

    async def bootstrap(self) -> None:
        status_data = await self.client.get_status()
        self.state.sync_status(status_data)

        rooms_data = await self.client.get_rooms()
        self.state.sync_rooms(rooms_data)

        await self.refresh_bookings()

        await self.poll_events()
        self._last_rooms_sync = time.monotonic()
        self._last_status_sync = time.monotonic()
        self.state.add_action_log(
            f"Bootstrapped ({len(self.state.bookings)} bookings). Logs: {self.run_dir}"
        )

    async def poll_events(self) -> None:
        while True:
            resp = await self.client.get_events(after=self.state.event_cursor)
            self.state.update_hotel_time(resp.get("hotel_time"))
            events = resp.get("events", [])
            next_cursor = resp.get("next", resp.get("after", self.state.event_cursor))

            for ev in events:
                if not isinstance(ev, dict):
                    continue
                self._append_jsonl("events.jsonl", ev)
                etype = str(ev.get("type", ""))
                self.state.apply_event(ev)
                if etype == "notice" and self.state.notices:
                    self._handle_new_notice(self.state.notices[-1])

            if next_cursor is not None and int(next_cursor) > self.state.event_cursor:
                self.state.event_cursor = int(next_cursor)
            elif events:
                last_id = events[-1].get("event_id")
                if isinstance(last_id, int):
                    self.state.event_cursor = last_id

            if len(events) < 50:
                break

    def _handle_new_notice(self, notice: Notice) -> None:
        self._append_jsonl("notices.jsonl", notice.model_dump())
        if not self.use_ui:
            print(f"\a\n[URGENT NOTICE @ {notice.occurred_at}] {notice.text}\n", flush=True)
        else:
            print("\a", end="", flush=True)
        self._spawn(self._analyze_notice_task(notice))

    async def _analyze_notice_task(self, notice: Notice) -> None:
        occupied = [
            f"{b.booking_id}({b.guest})->room {b.room}"
            for b in self.state.bookings.values()
            if b.checked_in and not b.checked_out and b.room
        ]
        summary_ctx = (
            f"hotel_time={self.state.hotel_time}, "
            f"occupied={len(occupied)}: {', '.join(occupied[:20])}, "
            f"blocked_floors={sorted(self.state.blocked_floors)}, "
            f"blocked_rooms={sorted(self.state.blocked_rooms)}"
        )
        async with self._nlp_sem:
            plan = await self.nlp.plan_notice(notice.text, summary_ctx)
        notice.ai_summary = plan.summary or notice.text
        self._append_jsonl(
            "notices.jsonl",
            {"event_id": notice.event_id, "plan": plan.model_dump()},
        )
        if plan.auto_executable:
            self.state.apply_notice_plan(plan)
            self._append_jsonl("actions.jsonl", {"type": "notice_plan", "plan": plan.model_dump()})
        if not self.use_ui:
            print(f"[NOTICE PLAN] {notice.ai_summary} (auto={plan.auto_executable})\n", flush=True)

    async def _parse_comments_step(self) -> None:
        for b in list(self.state.bookings.values()):
            if b.cancelled or b.checked_out:
                continue
            comment = (b.comment or "").strip()
            if not comment or b.comment_parsed_for == comment:
                continue
            if b.booking_id in self._comment_in_flight:
                continue
            self._comment_in_flight.add(b.booking_id)
            self._spawn(self._parse_single_comment(b, comment))

    async def _parse_single_comment(self, booking: Booking, comment: str) -> None:
        try:
            async with self._nlp_sem:
                prefs = await self.nlp.parse_comment(booking)
            booking.preferences = prefs
            booking.comment_parsed_for = comment
            self._append_jsonl(
                "actions.jsonl",
                {"type": "comment_parsed", "booking_id": booking.booking_id, "prefs": prefs.model_dump()},
            )
        finally:
            self._comment_in_flight.discard(booking.booking_id)

    async def _process_messages_step(self) -> None:
        pending = [
            m
            for m in self.state.messages.values()
            if not m.replied and not m.in_flight
        ]
        pending.sort(
            key=lambda m: (
                0 if any(w in m.text.lower() for w in ("fire", "smoke", "gas", "spark", "hurt", "unsafe", "medical", "flood")) else 1,
                m.received_at or 0,
            )
        )
        for msg in pending:
            msg.in_flight = True
            self._spawn(self._handle_message(msg))

    def _apply_message_effects(
        self,
        msg: GuestMessage,
        booking: Booking | None,
        room: Room | None,
        analysis: MessageAnalysis,
    ) -> None:
        if analysis.needs_repair and room is not None:
            room.repair_needed = True
            room.repair_is_safety = "safety" in analysis.topics
            room.repair_reason = analysis.repair_summary or msg.text[:100]
            if room.repair_reported_at is None:
                room.repair_reported_at = msg.received_at or self.state.hotel_minutes
            self.state.add_action_log(f"Flagged repair for room {room.room}")

        if analysis.needs_room_move and booking is not None and not booking.checked_out:
            booking.needs_move = True
            booking.move_reason = analysis.move_reason or "Guest issue"
            self.state.add_action_log(f"Flagged room move for {booking.booking_id}")

        if analysis.updated_arrival_time and booking is not None:
            if "late_arrival" in analysis.topics:
                booking.preferences.late_arrival_time = analysis.updated_arrival_time
            elif "early_checkin" in analysis.topics:
                booking.preferences.early_checkin_time = analysis.updated_arrival_time

    async def _handle_message(self, msg: GuestMessage) -> None:
        booking = self.state.bookings.get(msg.booking_id) if msg.booking_id else None
        room = self.state.rooms.get(booking.room) if (booking and booking.room) else None
        analysis: MessageAnalysis | None = None
        try:
            async with self._nlp_sem:
                analysis = await self.nlp.analyze_message(msg, booking, room, self.state.hotel_time)

            await self.client.reply(
                message_id=msg.message_id,
                text=analysis.reply_text,
                topics=list(analysis.topics),
                escalate=analysis.escalate,
            )
            msg.replied = True
            msg.reply_payload = analysis.model_dump()
            self.state.add_action_log(
                f"Replied {msg.message_id} topics={analysis.topics} esc={analysis.escalate}"
            )
            self._append_jsonl(
                "actions.jsonl",
                {"type": "reply", "message_id": msg.message_id, "analysis": analysis.model_dump()},
            )
            self._apply_message_effects(msg, booking, room, analysis)
        except DayFinishedError:
            self.state.day_finished = True
        except APIError as exc:
            if exc.status_code in (400, 409, 422) and "already" in exc.response_text.lower():
                if not msg.replied and analysis is not None:
                    self._apply_message_effects(msg, booking, room, analysis)
                msg.replied = True
            self.state.add_action_log(f"Reply error {msg.message_id}: {exc.status_code}")
        except Exception as exc:
            self.state.add_action_log(f"Message handler error {msg.message_id}: {exc}")
        finally:
            msg.in_flight = False

    async def _apply_control_commands(self) -> None:
        cmds = self.control_reader.read_new_commands()
        for c in cmds:
            cmd = c.get("cmd")
            try:
                if cmd == "block-room":
                    rid = str(c["room"])
                    self.state.blocked_rooms.add(rid)
                    if rid in self.state.rooms:
                        self.state.rooms[rid].blocked = True
                        self.state.rooms[rid].block_reason = str(c.get("reason", ""))
                    self.state.add_action_log(f"CTL blocked room {rid}")
                elif cmd == "unblock-room":
                    rid = str(c["room"])
                    self.state.blocked_rooms.discard(rid)
                    if rid in self.state.rooms:
                        self.state.rooms[rid].blocked = False
                        self.state.rooms[rid].blocked_until = None
                        self.state.rooms[rid].block_reason = ""
                    self.state.add_action_log(f"CTL unblocked room {rid}")
                elif cmd == "block-floor":
                    fl = int(c["floor"])
                    self.state.blocked_floors.add(fl)
                    for r in self.state.rooms.values():
                        if r.floor == fl:
                            r.blocked = True
                            r.block_reason = str(c.get("reason", ""))
                    self.state.add_action_log(f"CTL blocked floor {fl}")
                elif cmd == "unblock-floor":
                    fl = int(c["floor"])
                    self.state.blocked_floors.discard(fl)
                    self.state.blocked_floor_until.pop(fl, None)
                    for r in self.state.rooms.values():
                        if r.floor == fl and r.room not in self.state.blocked_rooms:
                            r.blocked = False
                            r.blocked_until = None
                            r.block_reason = ""
                    self.state.add_action_log(f"CTL unblocked floor {fl}")
                elif cmd == "evacuate-floor":
                    fl = int(c["floor"])
                    self.state.blocked_floors.add(fl)
                    for r in self.state.rooms.values():
                        if r.floor == fl:
                            r.blocked = True
                    for b in self.state.bookings.values():
                        if not b.cancelled and not b.checked_out and b.room and b.room in self.state.rooms:
                            if self.state.rooms[b.room].floor == fl:
                                if b.checked_in:
                                    b.needs_move = True
                                    b.move_reason = str(c.get("reason", "Floor evacuation"))
                                else:
                                    b.room = None
                    self.state.add_action_log(f"CTL evacuated floor {fl}")
                elif cmd == "evacuate-room":
                    rid = str(c["room"])
                    self.state.blocked_rooms.add(rid)
                    if rid in self.state.rooms:
                        self.state.rooms[rid].blocked = True
                    for b in self.state.bookings.values():
                        if not b.cancelled and not b.checked_out and b.room == rid:
                            if b.checked_in:
                                b.needs_move = True
                                b.move_reason = str(c.get("reason", "Room evacuation"))
                            else:
                                b.room = None
                    self.state.add_action_log(f"CTL evacuated room {rid}")
                elif cmd == "move":
                    bid = str(c["booking_id"])
                    rid = str(c["room"])
                    await self._execute_assign(bid, rid, reason="CTL move")
                elif cmd == "clean":
                    rid = str(c["room"])
                    await self.client.clean(self.state.api_room_id(rid))
                    if rid in self.state.rooms:
                        self.state.rooms[rid].cleaning_requested_at_wall = time.monotonic()
                        self.state.rooms[rid].cleaning_requested_at_hotel = self.state.hotel_minutes
                    self.state.add_action_log(f"CTL clean {rid}")
                elif cmd == "repair":
                    rid = str(c["room"])
                    await self.client.repair(self.state.api_room_id(rid))
                    if rid in self.state.rooms:
                        self.state.rooms[rid].repair_in_progress = True
                        self.state.rooms[rid].repair_started_at_hotel = self.state.hotel_minutes
                    self.state.active_repair_room = rid
                    self.state.add_action_log(f"CTL repair {rid}")
                elif cmd == "reply":
                    mid = str(c["message_id"])
                    await self.client.reply(mid, str(c["text"]), list(c["topics"]), bool(c["escalate"]))
                    if mid in self.state.messages:
                        self.state.messages[mid].replied = True
                    self.state.add_action_log(f"CTL reply {mid}")
                elif cmd == "pause-assign":
                    self.state.auto_assign_paused = True
                    self.state.add_action_log("CTL paused auto-assign")
                elif cmd == "resume-assign":
                    self.state.auto_assign_paused = False
                    self.state.add_action_log("CTL resumed auto-assign")
                elif cmd == "set-cleaners":
                    self.state.max_cleaners = max(0, int(c["count"]))
                    self.state.add_action_log(f"CTL max_cleaners={self.state.max_cleaners}")
            except DayFinishedError:
                self.state.day_finished = True
                return
            except Exception as exc:
                self.state.add_action_log(f"CTL error ({cmd}): {exc}")

    async def _execute_assign(self, booking_id: str, room_id: str, reason: str = "") -> None:
        booking = self.state.bookings.get(booking_id)
        old_room_id = booking.room if booking else None

        await self.client.assign(booking_id, self.state.api_room_id(room_id))

        if old_room_id and old_room_id != room_id and old_room_id in self.state.rooms:
            old_room = self.state.rooms[old_room_id]
            if old_room.occupied_by == booking_id:
                old_room.occupied_by = None
                old_room.clean = False
                if old_room.dirty_since is None:
                    old_room.dirty_since = self.state.hotel_minutes

        if booking is not None:
            booking.room = room_id
            booking.assigned_by_us = True
            booking.assigned_at_wall = time.monotonic()
            booking.needs_move = False
            booking.move_reason = ""
            if booking.waiting_for_room or booking.arrived_at is not None or booking.checked_in:
                booking.waiting_for_room = False
                booking.checked_in = True
                booking.status = "checked_in"
                if room_id in self.state.rooms:
                    self.state.rooms[room_id].occupied_by = booking_id

        label = f"Assigned {booking_id} -> {room_id}" + (f" ({reason})" if reason else "")
        self.state.add_action_log(label)
        self._append_jsonl(
            "actions.jsonl",
            {"type": "assign", "booking_id": booking_id, "room": room_id, "reason": reason},
        )

    async def _run_schedulers(self) -> None:
        repair_room = choose_room_to_repair(self.state)
        if repair_room is not None:
            try:
                await self.client.repair(self.state.api_room_id(repair_room.room))
                repair_room.repair_in_progress = True
                repair_room.repair_started_at_hotel = self.state.hotel_minutes
                self.state.active_repair_room = repair_room.room
                self.state.add_action_log(f"Dispatched repair -> {repair_room.room}")
                self._append_jsonl("actions.jsonl", {"type": "repair", "room": repair_room.room})
            except DayFinishedError:
                self.state.day_finished = True
                return
            except APIError as exc:
                self.state.add_action_log(f"Repair error {repair_room.room}: {exc.status_code}")

        now_wall = time.monotonic()
        for room in choose_rooms_to_clean(self.state, now_wall):
            try:
                await self.client.clean(self.state.api_room_id(room.room))
                room.cleaning_requested_at_wall = now_wall
                room.cleaning_requested_at_hotel = self.state.hotel_minutes
                self.state.add_action_log(f"Dispatched cleaner -> {room.room}")
                self._append_jsonl("actions.jsonl", {"type": "clean", "room": room.room})
            except DayFinishedError:
                self.state.day_finished = True
                return
            except APIError as exc:
                self.state.add_action_log(f"Clean error {room.room}: {exc.status_code}")

        if self.state.auto_assign_paused:
            return

        for booking in pending_assignments(self.state, self.settings.preassign_lead_minutes):
            comment = (booking.comment or "").strip()
            if comment and booking.comment_parsed_for != comment:
                if booking.arrived_at is None or (self.state.hotel_minutes - booking.arrived_at) < 5:
                    continue

            best = choose_best_room(self.state, booking)
            if best is None:
                continue
            try:
                reason = booking.move_reason if booking.needs_move else ("arrival" if booking.waiting_for_room else "preassign")
                await self._execute_assign(booking.booking_id, best.room, reason=reason)
            except DayFinishedError:
                self.state.day_finished = True
                return
            except APIError as exc:
                self.state.add_action_log(f"Assign error {booking.booking_id}->{best.room}: {exc.status_code}")

    async def step_once(self) -> None:
        try:
            await self.poll_events()

            self.state.expire_timed_blocks()
            self.state.expire_departed_guests()

            now = time.monotonic()
            if (now - self._last_rooms_sync) >= self.settings.rooms_sync_interval_sec:
                self.state.sync_rooms(await self.client.get_rooms())
                self._last_rooms_sync = now

            if (now - self._last_status_sync) >= self.settings.status_sync_interval_sec:
                self.state.sync_status(await self.client.get_status())
                self._last_status_sync = now

            if self.state.day_finished:
                return

            has_unknown_arrived = any(
                not b.cancelled and not b.checked_out and not b.guest and (b.waiting_for_room or b.arrived_at is not None)
                for b in self.state.bookings.values()
            )
            current_hour = self.state.hotel_minutes // 60
            if current_hour > self._last_bookings_hour or has_unknown_arrived:
                await self.refresh_bookings()

            await self._apply_control_commands()
            await self._parse_comments_step()
            await self._process_messages_step()
            await self._run_schedulers()
        except DayFinishedError:
            self.state.day_finished = True
            self.state.add_action_log("Hotel day finished (410)")

    async def run(self) -> None:
        try:
            await self.bootstrap()
            if self.use_ui:
                with Live(
                    render_dashboard(self.state, self.client, self._start_wall, self.nlp.llm_disabled_reason),
                    console=self._console,
                    refresh_per_second=2,
                ) as live:
                    while not self.state.day_finished:
                        try:
                            await self.step_once()
                        except DayFinishedError:
                            self.state.day_finished = True
                        except Exception as exc:
                            self.state.add_action_log(f"Loop error: {exc}")
                        live.update(render_dashboard(self.state, self.client, self._start_wall, self.nlp.llm_disabled_reason))
                        if not self.state.day_finished:
                            await asyncio.sleep(self.settings.poll_interval_sec)
            else:
                while not self.state.day_finished:
                    try:
                        await self.step_once()
                    except DayFinishedError:
                        self.state.day_finished = True
                    except Exception as exc:
                        self.state.add_action_log(f"Loop error: {exc}")
                        print(f"[ERROR] {exc}", flush=True)
                    if not self.state.day_finished:
                        await asyncio.sleep(self.settings.poll_interval_sec)
        except DayFinishedError:
            self.state.day_finished = True
        finally:
            if self._bg_tasks:
                await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            await self.client.close()
            self._console.print(
                f"[bold green]Run finished at hotel_time={self.state.hotel_time}. Logs saved in {self.run_dir}[/bold green]"
            )
