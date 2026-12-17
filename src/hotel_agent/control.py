from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from hotel_agent.config import Settings
from hotel_agent.models import VALID_TOPICS


def append_control_command(control_file: Path, payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with control_file.open("a", encoding="utf-8") as f:
        f.write(line)


class ControlReader:
    def __init__(self, control_file: Path, reset_existing: bool = True) -> None:
        self.control_file = control_file
        if reset_existing and self.control_file.exists():
            self._offset = self.control_file.stat().st_size
        else:
            self._offset = 0

    def read_new_commands(self) -> list[dict[str, Any]]:
        if not self.control_file.exists():
            return []
        size = self.control_file.stat().st_size
        if size < self._offset:
            self._offset = 0
        if size == self._offset:
            return []

        commands: list[dict[str, Any]] = []
        with self.control_file.open("r", encoding="utf-8") as f:
            f.seek(self._offset)
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    data = json.loads(s)
                    if isinstance(data, dict):
                        commands.append(data)
                except json.JSONDecodeError:
                    continue
            self._offset = f.tell()
        return commands


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotel-ctl",
        description="Send live operator commands to the running hotel agent.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("block-room", help="Block a room from new assignments")
    p.add_argument("room")
    p.add_argument("--reason", default="Operator blocked")

    p = sub.add_parser("unblock-room", help="Unblock a room")
    p.add_argument("room")

    p = sub.add_parser("block-floor", help="Block an entire floor from new assignments")
    p.add_argument("floor", type=int)
    p.add_argument("--reason", default="Operator blocked floor")

    p = sub.add_parser("unblock-floor", help="Unblock a floor")
    p.add_argument("floor", type=int)

    p = sub.add_parser("evacuate-floor", help="Block floor and mark all guests on it for move")
    p.add_argument("floor", type=int)
    p.add_argument("--reason", default="Floor evacuation")

    p = sub.add_parser("evacuate-room", help="Block room and mark guest inside for move")
    p.add_argument("room")
    p.add_argument("--reason", default="Room evacuation")

    p = sub.add_parser("move", help="Move a booking to a specific room immediately")
    p.add_argument("booking_id")
    p.add_argument("room")

    p = sub.add_parser("clean", help="Request cleaning for a specific room immediately")
    p.add_argument("room")

    p = sub.add_parser("repair", help="Request repair for a specific room immediately")
    p.add_argument("room")

    p = sub.add_parser("reply", help="Manually reply to a guest message")
    p.add_argument("message_id")
    p.add_argument("--topics", required=True, help="Comma-separated topics")
    p.add_argument("--escalate", required=True, choices=["true", "false"])
    p.add_argument("--text", required=True)

    sub.add_parser("pause-assign", help="Pause automatic room assignment")
    sub.add_parser("resume-assign", help="Resume automatic room assignment")

    p = sub.add_parser("set-cleaners", help="Override active cleaner count limit")
    p.add_argument("count", type=int)

    return parser


def cli(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    payload: dict[str, Any] = {"cmd": args.cmd}
    if args.cmd in ("block-room", "evacuate-room"):
        payload["room"] = str(args.room)
        payload["reason"] = args.reason
    elif args.cmd in ("unblock-room", "clean", "repair"):
        payload["room"] = str(args.room)
    elif args.cmd in ("block-floor", "evacuate-floor"):
        payload["floor"] = args.floor
        payload["reason"] = args.reason
    elif args.cmd == "unblock-floor":
        payload["floor"] = args.floor
    elif args.cmd == "move":
        payload["booking_id"] = str(args.booking_id)
        payload["room"] = str(args.room)
    elif args.cmd == "reply":
        topics = [t.strip() for t in args.topics.split(",") if t.strip()]
        invalid = [t for t in topics if t not in VALID_TOPICS]
        if invalid:
            print(f"Invalid topics: {invalid}. Valid: {VALID_TOPICS}", file=sys.stderr)
            return 2
        payload["message_id"] = args.message_id
        payload["topics"] = topics
        payload["escalate"] = args.escalate == "true"
        payload["text"] = args.text
    elif args.cmd == "set-cleaners":
        payload["count"] = args.count

    append_control_command(settings.control_file, payload)
    print(f"Queued command: {payload}")
    return 0
