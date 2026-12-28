#!/usr/bin/env python3

from pathlib import Path

BUS_BLUETOOTH = "0005"


def xbox_layout(input_dir="/sys/class/input"):
    """Config name for the connected Xbox controller: xbox (USB) or xbox_bt."""
    for device in sorted(Path(input_dir).glob("js*/device")):
        try:
            name = (device / "name").read_text()
            bus = (device / "id" / "bustype").read_text().strip()
        except OSError:  # unplugged while reading
            continue
        if "xbox" in name.lower() or "x-box" in name.lower():
            return "xbox_bt" if bus == BUS_BLUETOOTH else "xbox"
    return "xbox"
