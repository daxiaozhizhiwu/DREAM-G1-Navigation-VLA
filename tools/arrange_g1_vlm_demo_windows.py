#!/usr/bin/env python3
"""Arrange the live RGB-D/VLM dashboard and OmniGibson for recording."""

from __future__ import annotations

import argparse
import time
from typing import Any


def title(window: Any, display: Any) -> str:
    value = window.get_wm_name()
    if value:
        return str(value)
    atom = display.intern_atom("_NET_WM_NAME")
    utf8 = display.intern_atom("UTF8_STRING")
    prop = window.get_full_property(atom, utf8)
    if prop is None:
        return ""
    return (
        prop.value.decode("utf-8", errors="replace")
        if isinstance(prop.value, bytes)
        else str(prop.value)
    )


def find_windows(display: Any) -> dict[str, Any]:
    roles = {
        "dashboard": ("g1 rgb-d live",),
        "simulation": ("omnigibson",),
    }
    found: dict[str, Any] = {}
    scores: dict[str, int] = {}
    pending = list(display.screen().root.query_tree().children)
    while pending:
        window = pending.pop()
        try:
            name = title(window, display).lower()
            pending.extend(window.query_tree().children)
            geometry = window.get_geometry()
            score = int(geometry.width) * int(geometry.height)
        except Exception:
            continue
        for role, tokens in roles.items():
            if any(token in name for token in tokens) and score > scores.get(role, -1):
                found[role] = window
                scores[role] = score
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-sec", type=float, default=90.0)
    parser.add_argument("--dashboard-width", type=int, default=700)
    args = parser.parse_args()
    from Xlib import X, display as xdisplay, protocol

    display = xdisplay.Display()
    screen = display.screen()
    width, height = int(screen.width_in_pixels), int(screen.height_in_pixels)
    dashboard_width = min(max(560, args.dashboard_width), width - 640)
    deadline = time.monotonic() + args.timeout_sec
    found: dict[str, Any] = {}
    while time.monotonic() < deadline:
        found = find_windows(display)
        if set(found) == {"dashboard", "simulation"}:
            break
        time.sleep(0.2)
    if set(found) != {"dashboard", "simulation"}:
        display.close()
        raise RuntimeError(
            "missing demo windows: "
            + ",".join(sorted({"dashboard", "simulation"} - set(found)))
        )

    top = 28
    usable_height = height - top
    state_type = display.intern_atom("_NET_WM_STATE")
    move_type = display.intern_atom("_NET_MOVERESIZE_WINDOW")

    def place(window: Any, x: int, target_width: int) -> None:
        for first, second in (
            (
                display.intern_atom("_NET_WM_STATE_MAXIMIZED_VERT"),
                display.intern_atom("_NET_WM_STATE_MAXIMIZED_HORZ"),
            ),
            (display.intern_atom("_NET_WM_STATE_FULLSCREEN"), 0),
        ):
            event = protocol.event.ClientMessage(
                window=window,
                client_type=state_type,
                data=(32, [0, first, second, 1, 0]),
            )
            screen.root.send_event(
                event,
                event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
            )
        flags = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12)
        event = protocol.event.ClientMessage(
            window=window,
            client_type=move_type,
            data=(32, [flags, x, top, target_width, usable_height]),
        )
        screen.root.send_event(
            event,
            event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
        )
        window.map()

    place(found["dashboard"], 0, dashboard_width)
    place(found["simulation"], dashboard_width, width - dashboard_width)
    display.sync()
    time.sleep(0.8)
    # Dismiss the transient clipboard/window-ready toast seen in the first
    # recording. Restrict this to small, explicitly titled notification
    # windows; never touch either demo application.
    protected = {found["dashboard"].id, found["simulation"].id}
    pending = list(screen.root.query_tree().children)
    while pending:
        window = pending.pop()
        try:
            name = title(window, display).strip().lower()
            geometry = window.get_geometry()
            pending.extend(window.query_tree().children)
        except Exception:
            continue
        if window.id in protected:
            continue
        if name in {"未知", "unknown"} and int(geometry.height) < 260:
            try:
                window.unmap()
            except Exception:
                pass
    for role in ("dashboard", "simulation"):
        found[role].configure(stack_mode=X.Above)
    # Keep the pointer away from the left hot edge so the desktop dock stays
    # hidden throughout a full-screen capture.
    screen.root.warp_pointer(width // 2, height // 2)
    display.sync()
    print(
        f"arranged dashboard={dashboard_width}x{usable_height}, "
        f"simulation={width-dashboard_width}x{usable_height}"
    )
    display.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
