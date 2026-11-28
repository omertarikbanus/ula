"""Read-only observation GUI for the Go2 MuJoCo simulator path.

Run it inside the dev container; the default source is the controller log of a
Unitree MuJoCo loopback run.  The app only opens exported files for reading:
it never talks to DDS, shared memory, a joystick, a motor or the driver, and it
sends no commands.  See OBSERVER.md for the record contract and launch lines.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import List, Optional, Sequence, Tuple

from . import demo, records as R
from .sources import CsvTelemetrySource, PollResult, StatusStreamSource
from .x11 import COLORS, X11Canvas, tkinter_available

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..",
                                    ".."))
DEFAULT_CSV = os.path.join(ROOT, "src", "controller", "data", "current",
                          "logs_go2.csv")
WIDTH, HEIGHT = 1280, 760
CHART_COLORS = {
    "cmd_x": COLORS["blue"],
    "cmd_y": COLORS["purple"],
    "body_x": COLORS["green"],
    "body_y": COLORS["cyan"],
}


def _ago(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "-"
    if seconds < 1.0:
        return f"{seconds * 1000.0:.0f} ms"
    return f"{seconds:.1f} s"


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else "..." + text[-(limit - 1):]


class Observer:
    def __init__(self, csv_path: Optional[str], status_path: Optional[str],
                 probe_path: Optional[str], demo_static: bool,
                 duration: Optional[float]):
        self.canvas = X11Canvas(WIDTH, HEIGHT,
                                "ULA Go2 observer - SIMULATION ONLY")
        self.started = time.monotonic()
        self.duration = duration
        self.now = time.time()
        self.frames: List[R.Frame] = []
        self.latest_status: Optional[R.Frame] = None
        self.paused = False
        self.window_idx = 2
        self.windows: List[Optional[float]] = [10.0, 20.0, 60.0, None]
        self.filter = R.HistoryFilter(last_s=self.windows[self.window_idx])
        self.source_label = ""
        self.source_detail = ""
        self.error: Optional[str] = None
        self._chips: List[Tuple[float, float, float, float, str]] = []
        self._csv: Optional[CsvTelemetrySource] = None
        self._status: Optional[StatusStreamSource] = None
        self._replay = False
        self._demo_static = demo_static

        if probe_path:
            self.frames = demo.load_probe(probe_path)
            self.source_label = "REPLAY | loopback probe log"
            self.source_detail = probe_path
            self._replay = True
        elif demo_static:
            self.frames = [R.frame_from_status(demo.scenario(i / 25.0))[0]
                           for i in range(int(26 * 25) + 1)]
            self.source_label = "DEMO | synthetic scenario"
            self.source_detail = "generated in memory, not telemetry"
            self._replay = True
        else:
            if status_path:
                self._status = StatusStreamSource(status_path)
            if csv_path:
                self._csv = CsvTelemetrySource(csv_path)
            self.source_label = ("SIM TELEMETRY | controller CSV" if csv_path
                                 else "OPERATOR STATUS | JSONL")
            self.source_detail = csv_path or status_path or ""

    # ------------------------------------------------------------- polling
    def poll(self) -> None:
        if self.paused or self._replay:
            return
        self.now = time.time()
        if self._csv is not None:
            result = self._csv.poll(self.now)
            self._consume(result)
        if self._status is not None:
            result = self._status.poll(self.now)
            if self._csv is None:
                self._consume(result)
            elif result.frames:
                self.latest_status = result.frames[-1]
        errors = [source.health.error for source in (self._csv, self._status)
                  if source is not None and source.health.error]
        self.error = errors[0] if errors else None

    def _consume(self, result: PollResult) -> None:
        if result.reset:
            self.frames = []
        self.frames.extend(result.frames)
        # Keep enough history for charts without unbounded growth.
        if len(self.frames) > 30000:
            self.frames = self.frames[-30000:]

    def health(self) -> Tuple[str, int, Optional[float]]:
        """(label, colour, arrival age) for the source banner."""
        if self._replay:
            colour = COLORS["purple"] if self.frames and self.frames[0].demo \
                else COLORS["cyan"]
            return ("DEMO | not telemetry" if self.frames and
                    self.frames[0].demo else "REPLAY | complete",
                    colour, None)
        source = self._status if self._csv is None else self._csv
        if source is None:
            return "NO SOURCE", COLORS["red"], None
        if not source.health.ok:
            return "UNAVAILABLE", COLORS["red"], None
        if not self.frames:
            return "NO DATA", COLORS["amber"], None
        arrival = source.health.last_arrival
        age = None if arrival is None else self.now - arrival
        label = R.freshness(self.now, arrival, stale_after_s=2.0)
        if label == "LIVE":
            # A demo stream is live but never presented as robot evidence.
            if self.frames[-1].demo:
                return "LIVE | mock demo file", COLORS["purple"], age
            return "LIVE", COLORS["green"], age
        if label == "STALE":
            return "STALE | file not advancing", COLORS["amber"], age
        return label, COLORS["amber"], age

    # -------------------------------------------------------------- drawing
    def draw(self) -> None:
        c = self.canvas
        c.clear()
        frames = self.filter.apply(self.frames)
        latest = frames[-1] if frames else (self.frames[-1] if self.frames
                                            else None)
        self._draw_header(latest)
        self._draw_left(latest, frames)
        self._draw_velocity_chart(frames)
        self._draw_height_chart(frames)
        self._draw_footer(frames)
        c.present()

    def _draw_header(self, latest: Optional[R.Frame]) -> None:
        c = self.canvas
        label, colour, age = self.health()
        c.text(16, 8, "Go2 SIM OBSERVER", COLORS["text"], bold=True)
        c.text(178, 10, "read-only | exported records only | no commands",
               COLORS["muted"])
        badge_x, badge_y, badge_w = 904, 8, 360
        c.rect(badge_x, badge_y, badge_w, 40, 0x3A2A08)
        c.rect(badge_x, badge_y, 4, 40, COLORS["amber"])
        c.text(badge_x + 12, badge_y + 2, "SIMULATION ONLY", COLORS["amber"],
               bold=True)
        c.text(badge_x + 12, badge_y + 20,
               "no physical readiness | MuJoCo loopback", COLORS["text"])
        c.text(16, 30, label, colour, bold=True)
        detail = self.source_label
        if self.paused:
            detail += " | PAUSED"
        c.text(170, 32, detail, COLORS["muted"])
        c.text(16, 50, _truncate(self.source_detail or "", 86),
               COLORS["dim"])
        if latest is not None:
            c.text(560, 50,
                   f"t={latest.t:.2f} s  |  {len(self.frames)} exported samples",
                   COLORS["dim"])
        if self.error:
            c.rect(16, 66, WIDTH - 32, 18, 0x3A1214)
            c.text(24, 69, _truncate("ERROR  " + self.error, 168),
                   COLORS["red"], bold=True)
        else:
            c.line(16, 74, WIDTH - 16, 74, COLORS["line"])

    def _row(self, x: float, y: float, name: str, value: str,
             color: int = COLORS["text"], name_width: float = 168) -> None:
        self.canvas.text(x, y, name, COLORS["muted"])
        self.canvas.text(x + name_width, y, value, color, bold=True)

    def _missing(self, latest: R.Frame, field: str) -> bool:
        return field in latest.missing

    def _draw_left(self, latest: Optional[R.Frame],
                   frames: Sequence[R.Frame]) -> None:
        c = self.canvas
        x, w = 16, 540
        # --- observed control --------------------------------------------
        y = 84
        c.panel(x, y, w, 154, "OBSERVED CONTROL (from exported status)")
        if latest is None:
            c.text(x + 12, y + 34, "no samples to display", COLORS["amber"])
        else:
            controller = latest.controller
            arb = latest.arbiter
            c.text(x + 12, y + 34,
                   controller or "no gait controller observed",
                   COLORS["text"] if controller else COLORS["muted"], bold=True)
            c.text(x + 330, y + 34,
                   "observed state | not assumed",
                   COLORS["dim"])
            self._row(x + 12, y + 56, "supervisor state",
                      latest.supervisor_state or "-")
            self._row(x + 12, y + 74, "control mode",
                      latest.control_mode or "-")
            self._row(x + 12, y + 92, "operator enabled",
                      R.flag_text(arb.enabled))
            self._row(x + 12, y + 110, "arbiter mode",
                      arb.mode or ("not exported" if self._missing(
                          latest, "arbiter") else "-"))
            self._row(x + 300, y + 56, "arbiter latch", arb.latch or "-",
                      COLORS["red"] if arb.latched else COLORS["text"])
            self._row(x + 300, y + 74, "latched", R.flag_text(arb.latched),
                      COLORS["red"] if arb.latched else COLORS["text"])
            self._row(x + 300, y + 92, "armed", R.flag_text(arb.armed))
            owner = arb.owner or ("not exported"
                                  if ("arbiter" in latest.missing or
                                      "arbiter_owner" in latest.missing)
                                  else "-")
            self._row(x + 300, y + 110, "owner", owner, name_width=76)
            c.text(x + 12, y + 132,
                   "no owner claim unless the source exports it",
                   COLORS["dim"])

        # --- operator input ---------------------------------------------
        y = 246
        c.panel(x, y, w, 126, "OPERATOR INPUT (session / freshness)")
        if latest is None:
            c.text(x + 12, y + 34, "unavailable", COLORS["amber"])
        else:
            op = latest.operator
            status = latest if self.latest_status is not None else None
            if status is not None:
                op = status.operator
            if op.present is None and op.session is None:
                c.text(x + 12, y + 32,
                       "not exported by this telemetry build",
                       COLORS["amber"], bold=True)
                c.text(x + 12, y + 50,
                       "no session/levels columns in the CSV log",
                       COLORS["muted"])
            else:
                self._row(x + 12, y + 32, "present / reader",
                          f"{R.flag_text(op.present)} / "
                          f"{R.flag_text(op.reader_alive)}")
                self._row(x + 12, y + 50, "levels valid / fresh",
                          R.flag_text(op.fresh),
                          COLORS["green"] if op.fresh else COLORS["amber"])
                self._row(x + 300, y + 32, "session / sequence",
                          f"{op.session if op.session is not None else '-'} / "
                          f"{op.sequence if op.sequence is not None else '-'}")
                self._row(x + 300, y + 50, "sample age",
                          _ago(op.sample_age_s))
            samples = [f for f in frames if f.operator.new_frame is True][-3:]
            if not samples:
                samples = list(frames[-3:])
            c.text(x + 12, y + 74, "last samples", COLORS["muted"])
            for i, frame in enumerate(samples):
                yy = y + 92 + i * 11 if len(samples) <= 2 else y + 88 + i * 11
                buttons = ("-" if frame.operator.buttons is None
                           else f"0x{frame.operator.buttons:04x}")
                c.text(x + 100, yy,
                       f"t={frame.t:7.2f}s  buttons={buttons}  "
                       f"age={_ago(frame.operator.sample_age_s)}  "
                       f"{frame.supervisor_state or '-'}",
                       COLORS["dim"])

        # --- plant / driver ---------------------------------------------
        y = 380
        c.panel(x, y, w, 120, "PLANT / DRIVER HEALTH")
        if latest is None:
            c.text(x + 12, y + 34, "unavailable", COLORS["amber"])
        else:
            plant = latest.plant
            estop = plant.estop_flags
            names = None if estop is None else R.estop_bit_names(estop)
            self._row(x + 12, y + 32, "plant healthy",
                      R.flag_text(plant.healthy),
                      COLORS["green"] if plant.healthy else COLORS["amber"])
            self._row(x + 12, y + 50, "driver fresh",
                      R.flag_text(plant.driver_fresh),
                      COLORS["green"] if plant.driver_fresh else COLORS["amber"])
            self._row(x + 300, y + 32, "estop flags",
                      "-" if estop is None else f"0x{estop:x}",
                      COLORS["red"] if estop else COLORS["text"],
                      name_width=90)
            self._row(x + 300, y + 50, "latched bits",
                      "not exported" if names is None
                      else (", ".join(names) if names else "none"),
                      COLORS["red"] if names else COLORS["muted"],
                      name_width=90)
            self._row(x + 12, y + 68, "height",
                      R.fnum(plant.height, 3, "m"))
            self._row(x + 300, y + 68, "lowcmd / state age",
                      f"{R.fnum(plant.lowcmd_hz, 0, 'Hz')} / "
                      f"{R.fnum(None if plant.state_age_us is None else
                               plant.state_age_us / 1000.0, 1, 'ms')}",
                      name_width=110)
            self._row(x + 12, y + 86, "roll / pitch",
                      f"{R.fnum(plant.roll, 2)} / {R.fnum(plant.pitch, 2)}")
            self._row(x + 300, y + 86, "gap / overruns",
                      f"{R.fnum(plant.max_gap_ms, 1, 'ms')} / "
                      f"{plant.overrun_count if plant.overrun_count is not None else '-'}",
                      name_width=110)

        # --- motor ------------------------------------------------------
        y = 508
        c.panel(x, y, w, 170, "MOTOR OUTPUT / FAULT")
        if latest is None:
            c.text(x + 12, y + 34, "unavailable", COLORS["amber"])
        else:
            motor = latest.motor
            c.text(x + 12, y + 30,
                   f"torque source: {motor.tau_source or 'not exported'}",
                   COLORS["muted"])
            if motor.tau is None:
                c.text(x + 12, y + 52,
                       "no motor torque columns in this source",
                       COLORS["amber"])
            else:
                peak = max(1.0, max(abs(v) for v in motor.tau))
                for i, tau in enumerate(motor.tau):
                    row, col = divmod(i, 6)
                    bx = x + 12 + col * 88
                    by = y + 52 + row * 30
                    c.text(bx, by, f"{i:02d}", COLORS["dim"])
                    c.bar(bx + 22, by + 1, 46, 9,
                          abs(tau) / max(6.0, peak),
                          COLORS["red"] if abs(tau) > 20.0
                          else COLORS["blue"])
                    c.text(bx + 22, by + 12, f"{tau:+.1f}", COLORS["muted"])
                if motor.faults is None:
                    # The record carries no estop state at all: this is not
                    # evidence of health, so never paint it green.
                    fault_text = "not exported"
                    fault_colour = COLORS["muted"]
                elif motor.faults:
                    fault_text = ", ".join(motor.faults)
                    fault_colour = COLORS["red"]
                else:
                    fault_text = "none observed"
                    fault_colour = COLORS["green"]
                c.text(x + 12, y + 132,
                       f"fault: {fault_text}", fault_colour)
                c.text(x + 12, y + 148,
                       f"peak |tau| {peak:.1f} N*m (bar scale)"
                       " | estop bit = driver latch",
                       COLORS["dim"])

    # -------------------------------------------------------------- charts
    def _chart_box(self, x: float, y: float, w: float, h: float,
                   ymin: float, ymax: float, unit: str) -> Tuple[float, float,
                                                               float, float]:
        c = self.canvas
        left, right = x + 44, x + w - 12
        top, bottom = y + 10, y + h - 18
        c.line(left, top, left, bottom, COLORS["line"])
        c.line(left, bottom, right, bottom, COLORS["line"])
        for value in (ymin, (ymin + ymax) / 2.0, ymax):
            py = bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
            c.line(left - 4, py, right, py, COLORS["line"])
            c.text(x + 2, py - 6, f"{value:+.2f}", COLORS["dim"])
        c.text(left + 4, top - 8, unit, COLORS["dim"])
        return left, top, right, bottom

    def _xscale(self, frames: Sequence[R.Frame], left: float, right: float):
        t0, t1 = frames[0].t, frames[-1].t
        if t1 <= t0:
            t1 = t0 + 1.0
        span = t1 - t0

        def px(t: float) -> float:
            return left + (t - t0) / span * (right - left)
        return px, t0, t1

    def _draw_velocity_chart(self, frames: Sequence[R.Frame]) -> None:
        c = self.canvas
        x, y, w, h = 572, 84, 692, 232
        c.panel(x, y, w, h, "COMMAND vs BODY VELOCITY (body frame, m/s)")
        if not frames:
            c.text(x + 12, y + 34, "no samples after filter", COLORS["amber"])
            return
        values = [v for f in frames for v in
                  ((f.command_vel or ()) + (f.body_vel or ()))]
        bound = max(0.3, min(2.0, max(abs(v) for v in values) * 1.15
                            if values else 0.3))
        left, top, right, bottom = self._chart_box(
            x, y + 18, w, h - 26, -bound, bound, "m/s")
        px, t0, t1 = self._xscale(frames, left, right)

        def draw(axis: int, key: str, color: int, dashed: bool = False) -> None:
            last: Optional[Tuple[float, float]] = None
            segment = 0
            for frame in frames:
                vec = frame.command_vel if key.startswith("cmd") else \
                    frame.body_vel
                if vec is None or axis >= len(vec):
                    last = None
                    continue
                value = vec[axis]
                py = bottom - (value + bound) / (2 * bound) * (bottom - top)
                point = (px(frame.t), py)
                if last is not None:
                    segment += 1
                    # A command line is dashed so it stays visible when the
                    # measured velocity tracks it closely.
                    if not dashed or segment % 2 == 0:
                        c.line(last[0], last[1], point[0], point[1], color)
                last = point

        draw(0, "cmd_x", CHART_COLORS["cmd_x"], dashed=True)
        draw(1, "cmd_y", CHART_COLORS["cmd_y"], dashed=True)
        draw(0, "body_x", CHART_COLORS["body_x"])
        draw(1, "body_y", CHART_COLORS["body_y"])
        latest = frames[-1]
        c.text(left + 4, bottom + 4, f"t={t0:.1f}s", COLORS["dim"])
        c.text(right - 44, bottom + 4, f"{t1:.1f}s", COLORS["dim"])
        legend = [("cmd vx (dash)", CHART_COLORS["cmd_x"]),
                  ("cmd vy (dash)", CHART_COLORS["cmd_y"]),
                  ("body vx", CHART_COLORS["body_x"]),
                  ("body vy", CHART_COLORS["body_y"])]
        lx = left
        for name, color in legend:
            c.rect(lx, y + 30, 10, 3, color)
            c.text(lx + 14, y + 25, name, COLORS["muted"])
            lx += 112
        c.text(x + w - 360, y + 4,
               f"latest cmd={R.fvec(latest.command_vel)}  "
               f"body={R.fvec(latest.body_vel)} m/s", COLORS["dim"])
    def _draw_height_chart(self, frames: Sequence[R.Frame]) -> None:
        c = self.canvas
        x, y, w, h = 572, 324, 692, 354
        c.panel(x, y, w, h, "VERTICAL POSITION + CONTACT STRIPS")
        if not frames:
            c.text(x + 12, y + 34, "no samples after filter", COLORS["amber"])
            return
        heights = [f.plant.height for f in frames if f.plant.height is not None]
        lo = 0.0
        hi = max(0.40, (max(heights) * 1.1) if heights else 0.40)
        left, top, right, bottom = self._chart_box(
            x, y + 18, w, 200, lo, hi, "base height m")
        px, t0, t1 = self._xscale(frames, left, right)
        py = lambda value: bottom - (value - lo) / (hi - lo) * (bottom - top)
        # 0.17 m upright bar used by the loopback harness (evidence, not control).
        c.line(left, py(0.17), right, py(0.17), COLORS["amber"])
        c.text(right - 202, py(0.17) + 3, "0.17 m stand-up evidence bar",
               COLORS["amber"])
        last: Optional[Tuple[float, float]] = None
        for frame in frames:
            if frame.plant.height is None:
                last = None
                continue
            point = (px(frame.t), py(frame.plant.height))
            if last is not None:
                c.line(last[0], last[1], point[0], point[1], COLORS["orange"])
            last = point
        c.text(right - 96, top + 2, f"height {R.fnum(frames[-1].plant.height, 3, 'm')}",
               COLORS["orange"])

        strip_y = y + 238
        c.text(x + 12, strip_y, "contact phase", COLORS["muted"])
        c.text(x + 12, strip_y + 14,
               "1=stance, 0=lifted (0.5 = estimator default in PASSIVE)",
               COLORS["dim"])
        labels = ("FR", "FL", "RR", "RL")
        for leg in range(4):
            ry = strip_y + 34 + leg * 16
            c.text(x + 12, ry + 2, labels[leg], COLORS["muted"])
            c.rect(left, ry, right - left, 12, COLORS["line"])
            for frame in frames:
                if frame.contacts is None:
                    continue
                value = max(0.0, min(1.0, frame.contacts[leg]))
                shade = 0.18 + 0.82 * value
                color = (int(0x20 + (COLORS["blue"] >> 16 & 0xFF) * shade),
                         int(0x28 + (COLORS["blue"] >> 8 & 0xFF) * shade),
                         int(0x32 + (COLORS["blue"] & 0xFF) * shade))
                color = (min(color[0], 255) << 16) | (min(color[1], 255) << 8) \
                    | min(color[2], 255)
                c.rect(px(frame.t), ry, 2, 12, color)
        if frames and frames[-1].contacts is None:
            c.text(left + 4, strip_y + 100,
                   "contact not exported by this source", COLORS["amber"])
        c.text(left, y + h - 14, f"window {t0:.1f}..{t1:.1f} s",
               COLORS["dim"])

    # -------------------------------------------------------------- footer
    def _draw_footer(self, frames: Sequence[R.Frame]) -> None:
        c = self.canvas
        y = 688
        c.line(16, y - 6, WIDTH - 16, y - 6, COLORS["line"])
        c.text(16, y, "FILTER", COLORS["muted"], bold=True)
        chips = [("ALL", "a", not self.filter.modes and not self.filter.faults_only),
                 ("PASSIVE", "1", self.filter.modes == ("PASSIVE",)),
                 ("STAND", "2", self.filter.modes == ("STAND_UP",)),
                 ("BALANCE", "3", self.filter.modes == ("BALANCE_STAND",)),
                 ("LOCO", "4", self.filter.modes == ("LOCOMOTION",)),
                 ("RL", "5", self.filter.modes == ("RL_LOCOMOTION",)),
                 ("FAULTS", "f", self.filter.faults_only)]
        self._chips = []
        x = 66
        for name, key, active in chips:
            tw = c.text_width(name) + 16
            c.rect(x, y - 3, tw, 18, 0x2E3A48 if active else COLORS["panel2"])
            c.text(x + 8, y, name,
                   COLORS["text"] if active else COLORS["muted"], bold=active)
            self._chips.append((x, y - 3, tw, 18, key))
            x += tw + 6
        window = self.windows[self.window_idx]
        win_text = "all" if window is None else f"{window:.0f}s"
        c.text(640, y, f"history {win_text}  |  [ ] window", COLORS["muted"])
        shown = len(frames)
        total = len(self.frames)
        c.text(820, y, f"showing {shown}/{total} samples", COLORS["text"])
        c.text(16, y + 22,
               "keys 1-5 mode | a all | f faults | [ ] window | "
               "space pause | q quit", COLORS["dim"])
        c.text(650, y + 22,
               "no commands | no shared memory | no hardware | "
               "read-only files", COLORS["dim"], bold=True)
        if self.paused:
            c.text(1050, y, "PAUSED", COLORS["amber"], bold=True)

    # -------------------------------------------------------------- events
    def handle(self, kind: str, payload) -> bool:
        """Apply one input event; returns False to quit."""
        if kind == "close":
            return False
        if kind == "key":
            keycode = payload
            if keycode == self.canvas.key("q") or \
                    keycode == self.canvas.key("Escape"):
                return False
            if keycode == self.canvas.key("space") or \
                    keycode == self.canvas.key("p"):
                self.paused = not self.paused
                if not self.paused:
                    self.poll()
            modes = [("1", "PASSIVE"), ("2", "STAND_UP"),
                     ("3", "BALANCE_STAND"), ("4", "LOCOMOTION"),
                     ("5", "RL_LOCOMOTION")]
            for number, mode in modes:
                if keycode == self.canvas.key(number):
                    self.filter = R.HistoryFilter(
                        modes=(mode,), faults_only=False,
                        last_s=self.windows[self.window_idx])
            if keycode == self.canvas.key("a"):
                self.filter = R.HistoryFilter(
                    last_s=self.windows[self.window_idx])
            if keycode == self.canvas.key("f"):
                self.filter = R.HistoryFilter(
                    modes=self.filter.modes, faults_only=True,
                    last_s=self.windows[self.window_idx])
            if keycode == self.canvas.key("bracketleft"):
                self.window_idx = max(0, self.window_idx - 1)
                self.filter = R.HistoryFilter(
                    modes=self.filter.modes,
                    faults_only=self.filter.faults_only,
                    last_s=self.windows[self.window_idx])
            if keycode == self.canvas.key("bracketright"):
                self.window_idx = min(len(self.windows) - 1,
                                      self.window_idx + 1)
                self.filter = R.HistoryFilter(
                    modes=self.filter.modes,
                    faults_only=self.filter.faults_only,
                    last_s=self.windows[self.window_idx])
        elif kind == "click":
            cx, cy = payload
            for x, y, w, h, action in self._chips:
                if x <= cx <= x + w and y <= cy <= y + h:
                    self.handle("key", self.canvas.key(action) or 0)
        return True

    # ---------------------------------------------------------------- loop
    def run(self) -> int:
        self.poll()
        self.draw()
        while True:
            if self.duration is not None and \
                    time.monotonic() - self.started >= self.duration:
                break
            for kind, payload in self.canvas.poll_events(0.15):
                if not self.handle(kind, payload):
                    self.canvas.close()
                    return 0
            if not self.paused and not self._replay:
                self.poll()
            self.draw()
        self.canvas.close()
        return 0


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="observer",
        description="Read-only Go2 simulator observation GUI (SIMULATION ONLY)")
    parser.add_argument(
        "--csv", nargs="?", const=DEFAULT_CSV, default=None,
        help=f"follow the controller CSV log (default when no source: "
             f"{DEFAULT_CSV})")
    parser.add_argument("--status", help="follow an operator-status JSONL export")
    parser.add_argument("--probe", help="replay a loopback *_probe.log (demo)")
    parser.add_argument("--demo", action="store_true",
                        help="render the synthetic demo scenario (demo)")
    parser.add_argument("--duration", type=float, default=None,
                        help="exit after N seconds (automated capture)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if not tkinter_available():
        # Informational only: this image has no python3-tk; the app uses the
        # stdlib ctypes X11 canvas instead.
        pass
    csv_path = args.csv
    if not any((args.csv, args.status, args.probe, args.demo)):
        csv_path = DEFAULT_CSV
    if args.probe and not os.path.exists(args.probe):
        print(f"observer: probe log not found: {args.probe}", file=sys.stderr)
        return 2
    observer = Observer(csv_path, args.status, args.probe, args.demo,
                        args.duration)
    return observer.run()


if __name__ == "__main__":
    sys.exit(main())
