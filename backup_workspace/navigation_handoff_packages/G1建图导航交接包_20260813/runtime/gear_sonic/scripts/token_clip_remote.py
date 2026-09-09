#!/usr/bin/env python3
"""Responsive keyboard remote built from recorded SONIC v1.1 motion tokens."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import select
import signal
import sys
import time
import tkinter as tk

import numpy as np
import zmq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gear_sonic.navigation.token_remote import (  # noqa: E402
    LoopPlan,
    TokenClip,
    load_clips,
    select_best_clip,
    select_best_loop_clip,
    select_best_phase_matched_loop_clip,
    select_best_real_loop_clip,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (  # noqa: E402
    build_command_message,
    build_planner_message,
    pack_pose_message,
)


HELP = """
SONIC continuous token remote
  1 / 2 / 3   Forward mode: SLOW / NORMAL / RUN
  4 / 5       Turn mode: SLOW / NORMAL
  W / S       Hold to move forward / backward; release to stop
  A / D       Hold to strafe left / right; release to stop
  Q / E       Hold to turn left / right; release to stop
  Space       Stop the active motion
  H           Show this help
  X           Play stand transition, close stream, and exit
  O           Send STOP immediately and exit
""".strip()


class KeyboardWindow:
    """Focused Tk window with real key-down/key-up state (no repeat guessing)."""

    def __init__(self, *, real_robot: bool = False) -> None:
        self.root = tk.Tk()
        target = "REAL G1" if real_robot else "MuJoCo"
        self.root.title(f"SONIC Continuous Remote - {target}")
        self.root.geometry("700x390")
        self.root.configure(bg="#172235")
        self.held: set[str] = set()
        self.events: list[str] = []
        self.release_jobs: dict[str, str] = {}
        self.closed = False
        label = tk.Label(
            self.root,
            text=(
                f"SONIC Continuous Token Remote ({target})\n\n"
                "Hold W/S/A/D/Q/E to move; release to stop\n"
                "Forward: 1 SLOW (default) | 2 NORMAL | 3 RUN\n"
                "Turning: 4 SLOW | 5 NORMAL (default)\n"
                "Space: stop    X: stand/close stream    O: emergency STOP\n\n"
                "Keep this window focused for keyboard control"
            ),
            fg="#f1f5f9",
            bg="#172235",
            font=("Sans", 15),
            justify="center",
        )
        label.pack(expand=True, fill="both", padx=18, pady=18)
        self.label = label
        self.root.bind_all("<KeyPress>", self._press)
        self.root.bind_all("<KeyRelease>", self._release)
        self.root.bind("<FocusOut>", self._focus_out)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(150, self.root.focus_force)
        self.root.update()

    @staticmethod
    def _key(event) -> str:
        key = str(event.keysym).lower()
        return " " if key == "space" else key

    def _press(self, event) -> None:
        key = self._key(event)
        pending = self.release_jobs.pop(key, None)
        if pending is not None:
            self.root.after_cancel(pending)
        if key not in self.held:
            self.held.add(key)
            self.events.append(key)

    def _release(self, event) -> None:
        key = self._key(event)
        pending = self.release_jobs.pop(key, None)
        if pending is not None:
            self.root.after_cancel(pending)
        # X11 key auto-repeat is emitted as a synthetic release immediately
        # followed by a press. Delay finalization so the paired press can
        # cancel it; a real physical release has no following press.
        self.release_jobs[key] = self.root.after(
            40, lambda released=key: self._finish_release(released)
        )

    def _finish_release(self, key: str) -> None:
        self.release_jobs.pop(key, None)
        self.held.discard(key)

    def _close(self) -> None:
        self.closed = True
        # Closing an operator window is not an explicit low-level emergency
        # stop. Let the normal X path play stand and then close the stream; an
        # abrupt desktop/process loss is covered by the NX-local watchdog.
        self.events.append("x")

    def _focus_out(self, _event) -> None:
        # A direction must never remain latched when the operator switches
        # windows or the desktop steals keyboard focus.
        self.held.clear()

    def set_status(self, text: str) -> None:
        self.label.configure(text=text)
        self.root.update()

    def read(self, timeout: float) -> str | None:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self.closed:
                return "o"
            try:
                self.root.update()
            except tk.TclError:
                self.closed = True
                return "x"
            if self.events:
                return self.events.pop(0)
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return None
            time.sleep(min(0.005, remaining))

    def is_held(self, key: str) -> bool:
        return key in self.held

    def close(self) -> None:
        if not self.closed:
            self.root.destroy()
        self.closed = True


class Publisher:
    def __init__(self, host: str, port: int, dry_run: bool) -> None:
        self.context = None
        self.socket = None
        self.frame = 0
        self.subscriptions: set[str] = set()
        if not dry_run:
            self.context = zmq.Context()
            # XPUB is wire-compatible with SUB clients, but also exposes their
            # topic subscriptions.  A plain PUB socket cannot distinguish a
            # healthy NX connection from a completely disconnected one; that
            # previously allowed the two-stage real-robot gate to be offered
            # even though command/planner/pose had no receiver.
            self.socket = self.context.socket(zmq.XPUB)
            self.socket.setsockopt(zmq.XPUB_VERBOSE, 1)
            self.socket.setsockopt(zmq.LINGER, 0)
            self.socket.bind(f"tcp://{host}:{port}")

    def poll_subscriptions(self) -> set[str]:
        if self.socket is None:
            return set()
        while self.socket.poll(timeout=0, flags=zmq.POLLIN):
            event = self.socket.recv(zmq.NOBLOCK)
            if not event:
                continue
            topic = event[1:].decode("utf-8", errors="replace")
            if event[0] == 1:
                self.subscriptions.add(topic)
            else:
                self.subscriptions.discard(topic)
        return set(self.subscriptions)

    def wait_for_subscriptions(
        self, required: set[str], timeout_s: float
    ) -> None:
        deadline = time.monotonic() + timeout_s
        missing = set(required)
        while missing and time.monotonic() < deadline:
            missing = required - self.poll_subscriptions()
            if missing:
                time.sleep(0.05)
        if missing:
            raise RuntimeError(
                "NX did not subscribe to required ZMQ topics: "
                + ", ".join(sorted(missing))
            )
        print(
            "[TokenRemote] NX ZMQ subscriptions verified: "
            + ", ".join(sorted(required))
        )

    def pose(self, token: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
        if self.socket is not None:
            self.socket.send(
                pack_pose_message(
                    {
                        "token_state": np.asarray(token, dtype=np.float32).reshape(1, 64),
                        "frame_index": np.asarray([self.frame], dtype=np.int64),
                        "left_hand_joints": left.reshape(1, 7),
                        "right_hand_joints": right.reshape(1, 7),
                    },
                    topic="pose",
                    version=4,
                )
            )
        self.frame += 1

    def command(self, *, start: bool, stop: bool, planner: bool = False) -> None:
        if self.socket is not None:
            self.socket.send(build_command_message(start=start, stop=stop, planner=planner))

    def planner_idle(self) -> None:
        if self.socket is not None:
            self.socket.send(
                build_planner_message(
                    mode=0,
                    movement=(0.0, 0.0, 0.0),
                    facing=(1.0, 0.0, 0.0),
                    speed=-1.0,
                    height=-1.0,
                )
            )

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
        if self.context is not None:
            self.context.term()


class FeedbackMonitor:
    """Require fresh g1_debug feedback before and during real control."""

    def __init__(self, host: str, port: int) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{host}:{port}")
        self.last_seen: float | None = None

    def poll(self) -> bool:
        received = False
        while self.socket.poll(timeout=0):
            self.socket.recv(zmq.NOBLOCK)
            self.last_seen = time.monotonic()
            received = True
        return received

    def require_fresh(self, maximum_age_s: float = 1.0) -> None:
        self.poll()
        if self.last_seen is None:
            raise RuntimeError("NX g1_debug feedback has not been received")
        age = time.monotonic() - self.last_seen
        if age > maximum_age_s:
            raise RuntimeError(f"NX g1_debug feedback is stale ({age:.2f}s)")

    def close(self) -> None:
        self.socket.close()
        self.context.term()


class Remote:
    def __init__(
        self,
        clips: list[TokenClip],
        publisher: Publisher,
        rate: float,
        watchdog=None,
        prefer_real_metrics: bool = False,
        run_loop_override: tuple[int, int] | None = None,
        forward_loop_override: tuple[str, int, int] | None = None,
    ) -> None:
        self.publisher = publisher
        self.period = 1.0 / rate
        self.watchdog = watchdog
        self.stand = select_best_clip(clips, "stand")
        selector = (
            select_best_real_loop_clip if prefer_real_metrics else select_best_loop_clip
        )
        self.selection_profile = "real_g1_metrics" if prefer_real_metrics else "generic"
        self.motion_loops = {
            ("w", "slow"): selector(clips, "forward_slow"),
            ("w", "normal"): selector(clips, "forward_normal"),
            ("w", "run"): select_best_phase_matched_loop_clip(
                clips, "forward_run"
            ),
            ("s", "continuous"): selector(
                clips, "backward_continuous"
            ),
            ("a", "continuous"): selector(
                clips, "strafe_left_continuous"
            ),
            ("d", "continuous"): selector(
                clips, "strafe_right_continuous"
            ),
            ("q", "slow"): selector(
                clips, "turn_left_continuous"
            ),
            ("e", "slow"): selector(
                clips, "turn_right_continuous"
            ),
            ("q", "normal"): selector(clips, "turn_left_normal"),
            ("e", "normal"): selector(clips, "turn_right_normal"),
        }
        if run_loop_override is not None:
            clip, plan = self.motion_loops[("w", "run")]
            loop_start, loop_end = run_loop_override
            override_plan = LoopPlan(
                enter_start=plan.enter_start,
                loop_start=loop_start,
                loop_end=loop_end,
                exit_start=max(plan.exit_start, loop_end + 1),
                phase_error=-1.0,
                exit_phase_error=plan.exit_phase_error,
            )
            override_plan.validate(clip.frame_count)
            self.motion_loops[("w", "run")] = clip, override_plan
        if forward_loop_override is not None:
            variant, loop_start, loop_end = forward_loop_override
            key = ("w", variant)
            if key not in self.motion_loops:
                raise ValueError(f"unsupported forward loop variant: {variant}")
            clip, plan = self.motion_loops[key]
            override_plan = LoopPlan(
                enter_start=plan.enter_start,
                loop_start=loop_start,
                loop_end=loop_end,
                exit_start=max(plan.exit_start, loop_end + 1),
                phase_error=-1.0,
                exit_phase_error=plan.exit_phase_error,
            )
            override_plan.validate(clip.frame_count)
            self.motion_loops[key] = clip, override_plan
        self.motion_keys = frozenset(key for key, _variant in self.motion_loops)
        self.left_hand, self.right_hand = self.stand.fixed_hands()
        self.hold = self.stand.tokens[0]

    def describe(self) -> None:
        print(f"[TokenRemote] selection profile: {self.selection_profile}")
        print(f"[TokenRemote] stand: {self.stand.path.name}")
        for (key, variant), (clip, plan) in self.motion_loops.items():
            print(
                f"[TokenRemote] {key}-{variant}: {clip.path.name}, "
                f"enter={plan.enter_start}:{plan.loop_start}, "
                f"loop={plan.loop_start}:{plan.loop_end}, exit={plan.exit_start}:end, "
                f"phase={plan.phase_error:.3f}/{plan.exit_phase_error:.3f}"
            )

    def send(self, token: np.ndarray) -> None:
        if self.watchdog is not None:
            self.watchdog()
        self.publisher.pose(token, self.left_hand, self.right_hand)
        self.hold = token

    def play_range(self, clip: TokenClip, start: int, end: int) -> None:
        deadline = time.monotonic()
        for token in clip.tokens[start:end]:
            self.send(token)
            deadline += self.period
            time.sleep(max(0.0, deadline - time.monotonic()))

    def blend_to(self, target: np.ndarray, duration_s: float) -> None:
        """Continuously blend the current latent command to ``target``."""
        start = self.hold.copy()
        steps = max(1, int(round(duration_s / self.period)))
        deadline = time.monotonic()
        for step in range(steps):
            alpha = float(step + 1) / float(steps)
            token = ((1.0 - alpha) * start + alpha * target).astype(np.float32)
            self.send(token)
            deadline += self.period
            time.sleep(max(0.0, deadline - time.monotonic()))

    def play_stand(self) -> None:
        self.play_range(self.stand, 0, self.stand.frame_count)

    @staticmethod
    def _is_switch_key(key: str) -> bool:
        return key in (" ", "w", "s", "a", "d", "q", "e", "x", "o")

    def play_range_keyboard(
        self,
        clip: TokenClip,
        start: int,
        end: int,
        terminal: KeyboardWindow,
        active_key: str,
    ) -> str | None:
        """Play frames while sampling stop/direction changes every control tick.

        Return immediately when the key is released.  The previous behavior
        remembered the release but completed the whole gait range first; a
        short tap could therefore command several unwanted steps.
        """
        deadline = time.monotonic()
        queued = None
        for token in clip.tokens[start:end]:
            key = terminal.read(0.0)
            if key:
                key = key.lower()
                # Ignore OS key-repeat for the currently latched direction.
                if key != active_key and self._is_switch_key(key):
                    queued = key
            if not terminal.is_held(active_key):
                queued = queued or " "
            self.send(token)
            deadline += self.period
            time.sleep(max(0.0, deadline - time.monotonic()))
            if queued is not None:
                break
        return queued

    def forward_for(self, speed: str, duration: float) -> None:
        self.motion_for("w", speed, duration)

    def motion_for(self, key: str, variant: str, duration: float) -> None:
        clip, plan = self.motion_loops[(key, variant)]
        print(f"[TokenRemote] Entering {key}-{variant}")
        end_time = time.monotonic() + duration
        for token in clip.tokens[plan.enter_start : plan.loop_start]:
            if time.monotonic() >= end_time:
                break
            self.send(token)
            time.sleep(self.period)
        while time.monotonic() < end_time:
            for token in clip.tokens[plan.loop_start : plan.loop_end]:
                if time.monotonic() >= end_time:
                    break
                self.send(token)
                time.sleep(self.period)
        print(f"[TokenRemote] Responsive stop for {key}-{variant}")
        self.blend_to(self.stand.tokens[-1], 0.30)

    def motion_keyboard(
        self, key: str, variant: str, terminal: KeyboardWindow
    ) -> str | None:
        clip, plan = self.motion_loops[(key, variant)]
        print(
            f"[TokenRemote] Entering {key}-{variant}; "
            f"release {key.upper()} to stop"
        )
        queued = self.play_range_keyboard(
            clip, plan.enter_start, plan.loop_start, terminal, key
        )
        while queued is None:
            queued = self.play_range_keyboard(
                clip, plan.loop_start, plan.loop_end, terminal, key
            )
        if queued != "o":
            # A latent blend is already used by SONIC's VLA sender when
            # returning to its initial pose.  It gives key-up proportional
            # response without forcing the remainder of a recorded clip.
            self.blend_to(self.stand.tokens[-1], 0.30)
        print(f"[TokenRemote] {key}-{variant} stopped; stable token is held")
        return queued


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5756)
    parser.add_argument("--rate", type=float, default=50.0)
    parser.add_argument("--release-file", type=Path)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--feedback-host", default="192.168.5.240")
    parser.add_argument("--feedback-port", type=int, default=5557)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--stop-controller-on-exit",
        action="store_true",
        help=(
            "send the low-level STOP when the remote exits; disabled by "
            "default in real mode so the NX-local watchdog remains enabled"
        ),
    )
    parser.add_argument(
        "--demo",
        choices=(
            "stand",
            "forward_slow",
            "forward_normal",
            "forward_run",
            "backward",
            "strafe_left",
            "strafe_right",
            "turn_left_slow",
            "turn_right_slow",
            "turn_left_normal",
            "turn_right_normal",
        ),
    )
    parser.add_argument("--demo-duration", type=float, default=4.0)
    parser.add_argument(
        "--run-loop",
        metavar="START:END",
        help="MuJoCo evaluation override for the forward-run loop frames",
    )
    parser.add_argument(
        "--forward-loop",
        metavar="MODE:START:END",
        help="MuJoCo evaluation override for a slow/normal/run forward loop",
    )
    return parser.parse_args()


def should_send_stop_on_exit(*, real: bool, explicitly_requested: bool) -> bool:
    """Keep real SONIC enabled on ordinary publisher loss.

    Simulation retains its historical STOP cleanup.  On the real robot, an
    ordinary exception, Ctrl+C, terminal loss, or stale return channel closes
    the Token stream and lets the NX-local watchdog blend to validated stand.
    """

    return bool(explicitly_requested or not real)


class EmergencyStopRequested(BaseException):
    """Explicit operator request for the low-level STOP command."""


def main() -> int:
    args = parse_args()
    if args.real:
        if args.bind_host != "192.168.5.194" or args.port != 5556:
            raise SystemExit("Real mode only permits workstation 192.168.5.194:5556")
    elif args.bind_host not in ("127.0.0.1", "localhost"):
        raise SystemExit("Safety refusal: simulation remote must bind to localhost")

    def interrupt_handler(_signum, _frame):
        raise KeyboardInterrupt

    def emergency_stop_handler(_signum, _frame):
        raise EmergencyStopRequested

    signal.signal(signal.SIGTERM, interrupt_handler)
    signal.signal(signal.SIGINT, interrupt_handler)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, emergency_stop_handler)
    clips = load_clips(args.dataset)
    run_loop_override = None
    forward_loop_override = None
    if args.run_loop is not None:
        if args.real:
            raise SystemExit("--run-loop is restricted to MuJoCo evaluation")
        parts = args.run_loop.split(":")
        if len(parts) != 2:
            raise SystemExit("--run-loop expects START:END")
        run_loop_override = int(parts[0]), int(parts[1])
    if args.forward_loop is not None:
        if args.real:
            raise SystemExit("--forward-loop is restricted to MuJoCo evaluation")
        parts = args.forward_loop.split(":")
        if len(parts) != 3 or parts[0] not in ("slow", "normal", "run"):
            raise SystemExit("--forward-loop expects MODE:START:END")
        forward_loop_override = parts[0], int(parts[1]), int(parts[2])
    publisher = Publisher(args.bind_host, args.port, args.dry_run)
    remote = Remote(
        clips,
        publisher,
        args.rate,
        prefer_real_metrics=args.real,
        run_loop_override=run_loop_override,
        forward_loop_override=forward_loop_override,
    )
    terminal = None
    feedback = None
    remote.describe()
    if args.dry_run:
        publisher.close()
        return 0
    try:
        if args.real:
            # NX model loading can take several minutes.  Do not expose the
            # first Enter gate until all three independent SUB sockets have
            # completed their handshakes with this publisher.
            publisher.wait_for_subscriptions(
                {"command", "planner", "pose"}, timeout_s=300.0
            )

        def wait_terminal_enter(prompt: str, keepalive=None) -> None:
            print(prompt, end="", flush=True)
            while True:
                readable, _, _ = select.select([sys.stdin], [], [], remote.period)
                if readable:
                    if sys.stdin.readline() == "":
                        raise EOFError("operator terminal closed before Enter")
                    print()
                    return
                if keepalive is not None:
                    keepalive()

        if args.real:
            feedback = FeedbackMonitor(args.feedback_host, args.feedback_port)
            print("\n[TokenRemote] After NX reports Init Done, confirm the physical E-stop and support rig are ready.")
            wait_terminal_enter(
                "[TokenRemote] First Enter: initial takeover "
                "(A+X+B+Y equivalent); Ctrl+C cancels > "
            )
            print(
                "[TokenRemote] REAL stage 1 confirmed: "
                "initial takeover (A+X+B+Y equivalent)"
            )

        # First establish the same planner-IDLE closed loop used by the proven
        # navigation simulation.  Switching a frozen MuJoCo state directly to
        # a real-robot token is not a valid POSE entry condition.
        for frame in range(int(args.rate * 1.5)):
            publisher.planner_idle()
            remote.send(remote.hold)
            if frame >= int(args.rate * 0.5) and frame % 10 == 0:
                publisher.command(start=True, stop=False, planner=True)
            time.sleep(remote.period)
        publisher.command(start=True, stop=False, planner=True)
        if args.release_file:
            args.release_file.touch()
        print("[TokenRemote] Planner IDLE pre-stabilization: 4.0 s")
        for _ in range(int(args.rate * 4.0)):
            publisher.planner_idle()
            remote.send(remote.hold)
            time.sleep(remote.period)
        if args.real:
            # Some NX builds begin continuous g1_debug only after operator
            # control starts, so pre-start feedback cannot gate stage 1.
            # It must, however, become fresh before POSE/stage 2 is offered.
            feedback_deadline = time.monotonic() + 5.0
            while feedback.last_seen is None and time.monotonic() < feedback_deadline:
                publisher.planner_idle()
                remote.send(remote.hold)
                feedback.poll()
                time.sleep(remote.period)
            feedback.require_fresh()
            remote.watchdog = feedback.require_fresh
            print(
                "[TokenRemote] REAL stage 1 stable; waiting for second Enter "
                "(A+X equivalent)"
            )
            wait_terminal_enter(
                "[TokenRemote] After stage 1 is stable, second Enter: "
                "enter POSE (A+X equivalent); Ctrl+C cancels > ",
                keepalive=lambda: (
                    publisher.planner_idle(),
                    remote.send(remote.hold),
                ),
            )
            print(
                "[TokenRemote] REAL stage 2 confirmed: "
                "entering POSE (A+X equivalent)"
            )
        print("[TokenRemote] Switching planner -> POSE token")
        for _ in range(5):
            publisher.command(start=True, stop=False, planner=False)
            time.sleep(0.04)
        # The stand recording is an entry transition, not a static pose.  It
        # must be replayed from frame zero after physics starts before any
        # locomotion clip whose first frames assume the final POSE posture.
        print("[TokenRemote] Playing the POSE stand-entry transition")
        remote.play_stand()
        print("[TokenRemote] POSE stand-entry transition complete")
        if args.demo == "stand":
            for _ in range(int(args.rate * args.demo_duration)):
                remote.send(remote.hold)
                time.sleep(remote.period)
            print("[TokenRemote] DEMO_DONE")
            return 0
        if args.demo:
            demo_motion = {
                "forward_slow": ("w", "slow"),
                "forward_normal": ("w", "normal"),
                "forward_run": ("w", "run"),
                "backward": ("s", "continuous"),
                "strafe_left": ("a", "continuous"),
                "strafe_right": ("d", "continuous"),
                "turn_left_slow": ("q", "slow"),
                "turn_right_slow": ("e", "slow"),
                "turn_left_normal": ("q", "normal"),
                "turn_right_normal": ("e", "normal"),
            }[args.demo]
            remote.motion_for(*demo_motion, args.demo_duration)
            time.sleep(1.0)
            print("[TokenRemote] DEMO_DONE")
            return 0

        forward_mode = "slow"
        turn_mode = "normal"
        print(HELP)
        if terminal is None:
            terminal = KeyboardWindow(real_robot=args.real)
        try:
            queued = None
            while True:
                key = queued or terminal.read(remote.period)
                queued = None
                if key is None:
                    remote.send(remote.hold)
                    continue
                key = key.lower()
                if key == "1":
                    forward_mode = "slow"
                    print("[TokenRemote] Forward mode: SLOW")
                elif key == "2":
                    forward_mode = "normal"
                    print("[TokenRemote] Forward mode: NORMAL")
                elif key == "3":
                    forward_mode = "run"
                    print("[TokenRemote] Forward mode: RUN")
                elif key == "4":
                    turn_mode = "slow"
                    print("[TokenRemote] Turn mode: SLOW")
                elif key == "5":
                    turn_mode = "normal"
                    print("[TokenRemote] Turn mode: NORMAL")
                elif key in remote.motion_keys:
                    if key == "w":
                        variant = forward_mode
                    elif key in ("q", "e"):
                        variant = turn_mode
                    else:
                        variant = "continuous"
                    queued = remote.motion_keyboard(key, variant, terminal)
                elif key == " ":
                    print("[TokenRemote] Motion stopped; holding stable token")
                elif key == "h":
                    print(HELP)
                elif key == "x":
                    print(
                        "[TokenRemote] Playing stand transition, then closing "
                        "the stream; NX watchdog keeps stand enabled"
                    )
                    remote.play_stand()
                    if should_send_stop_on_exit(
                        real=args.real,
                        explicitly_requested=args.stop_controller_on_exit,
                    ):
                        for _ in range(3):
                            publisher.command(start=False, stop=True)
                            time.sleep(0.02)
                    return 0
                elif key == "o":
                    for _ in range(3):
                        publisher.command(start=False, stop=True)
                        time.sleep(0.02)
                    return 2
        finally:
            terminal.close()
    except EmergencyStopRequested:
        print("[TokenRemote] Explicit emergency STOP requested", flush=True)
        for _ in range(3):
            publisher.command(start=False, stop=True)
            time.sleep(0.02)
        return 2
    except KeyboardInterrupt:
        print(
            "[TokenRemote] Interrupted; closing Token stream so the NX-local "
            "watchdog can hold stand",
            flush=True,
        )
        return 0
    except BaseException:
        if should_send_stop_on_exit(
            real=args.real,
            explicitly_requested=args.stop_controller_on_exit,
        ):
            for _ in range(3):
                publisher.command(start=False, stop=True)
                time.sleep(0.02)
        else:
            print(
                "[TokenRemote] Publisher/feedback failure; closing Token "
                "stream without low-level STOP so the NX-local watchdog can "
                "hold stand",
                flush=True,
            )
        raise
    finally:
        if terminal is not None:
            terminal.close()
        if feedback is not None:
            feedback.close()
        publisher.close()


if __name__ == "__main__":
    raise SystemExit(main())
