from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from hotel_agent.client import HotelAPIClient
    from hotel_agent.state import HotelState


def render_dashboard(
    state: HotelState,
    client: HotelAPIClient,
    start_wall: float,
    llm_disabled_reason: str | None = None,
) -> Group:
    elapsed = int(time.monotonic() - start_wall)
    mins, secs = divmod(elapsed, 60)

    cleaners_busy = state.busy_cleaners_count()
    repair_room = state.active_repair_room or ("busy" if state.is_repair_busy() else "idle")
    waiting_count = sum(
        1
        for b in state.bookings.values()
        if not b.cancelled and not b.checked_out and not b.checked_in and b.waiting_for_room
    )
    unreplied_count = sum(1 for m in state.messages.values() if not m.replied)

    header = Text()
    header.append(f"Hotel Time: {state.hotel_time} ", style="bold cyan")
    header.append(f"| Wall: {mins:02d}:{secs:02d} ", style="white")
    header.append(f"| Cleaners: {cleaners_busy}/{state.max_cleaners} ", style="yellow")
    header.append(f"| Repair: {repair_room} ", style="magenta")
    header.append(f"| Waiting: {waiting_count} ", style="bold red" if waiting_count else "green")
    header.append(f"| Unreplied: {unreplied_count} ", style="bold red" if unreplied_count else "green")
    header.append(
        f"| API: {client.total_requests} reqs / {client.total_errors} errs",
        style="dim",
    )
    if llm_disabled_reason:
        header.append(" | LLM: FALLBACK", style="bold yellow")
    if state.auto_assign_paused:
        header.append(" | AUTO-ASSIGN PAUSED", style="bold red on white")

    grid = Table(title="Hotel Rooms (Floor 4 -> Floor 1)", expand=True)
    for col in ("Floor", "01 (Single)", "02 (Single)", "03 (Double)", "04 (Double)", "05 (Family)"):
        grid.add_column(col, justify="center")

    for floor in (4, 3, 2, 1):
        row_cells = [f"F{floor}" + (" [BLOCKED]" if floor in state.blocked_floors else "")]
        for suffix in ("01", "02", "03", "04", "05"):
            rid = f"{floor}{suffix}"
            r = state.rooms.get(rid)
            if r is None:
                row_cells.append(f"{rid} ?")
                continue
            if r.blocked or r.floor in state.blocked_floors or r.room in state.blocked_rooms:
                row_cells.append(f"[bold red]{rid} BLK[/bold red]")
            elif r.repair_in_progress:
                row_cells.append(f"[bold magenta]{rid} REP[/bold magenta]")
            elif r.repair_needed:
                row_cells.append(f"[magenta]{rid} BRK[/magenta]")
            elif r.cleaner_inside:
                row_cells.append(f"[bold cyan]{rid} CLN[/bold cyan]")
            elif r.occupied_by:
                row_cells.append(f"[blue]{rid} OCC:{r.occupied_by[:6]}[/blue]")
            elif not r.clean:
                row_cells.append(f"[yellow]{rid} DIRTY[/yellow]")
            else:
                row_cells.append(f"[green]{rid} FREE[/green]")
        grid.add_row(*row_cells)

    renderables: list[object] = [Panel(header, title="Azzurro Hotel Operations Agent"), grid]

    if state.notices:
        notice_lines: list[str] = []
        for n in state.notices[-3:]:
            notice_lines.append(f"[{n.occurred_at}] {n.text}")
            if n.ai_summary:
                notice_lines.append(f"Plan: {n.ai_summary}")
        renderables.append(
            Panel(
                "\n".join(notice_lines),
                title="[bold red]ACTIVE NOTICES[/bold red]",
                border_style="red",
            )
        )

    actions_text = "\n".join(list(state.recent_actions)[-10:]) or "No actions yet."
    events_text = "\n".join(list(state.recent_events)[-10:]) or "No events yet."

    logs_table = Table(expand=True, show_header=True)
    logs_table.add_column("Recent Events", ratio=1)
    logs_table.add_column("Recent Actions", ratio=1)
    logs_table.add_row(events_text, actions_text)
    renderables.append(logs_table)

    return Group(*renderables)
