"""Fuse audio pops, ball-track direction changes and player wrists into contacts, then rallies.

Each cue fails differently:
- the ball track's direction changes are where the ball is, but can't tell a low dink hit from a
  bounce and also fire on a rolling or carried dead ball;
- audio pops pin the moment to milliseconds, but neighbouring courts pop too;
- wrists (from pose) say whether a paddle could be there.

Rules (all thresholds are parameters, to be tuned against labelled rallies):
- direction change near a wrist, with a pop                   -> hit (credited to that player);
  without audio in the recording, a vision "hit" near a wrist is accepted instead
- direction change away from wrists, low and falling           -> bounce (court position exact)
- contact from a solved 3D path (`BallEvent.solved`): its bounce / hit answer is kept; a hit still
  needs a wrist nearby, but no pop
- pop with no direction change, the ball at a wrist, and the ball in flight (on a fitted arc)
  just before -> hit (contact hidden from the camera). "In flight" rules out a ball held in a hand
  between points while a neighbouring court pops.
- anything else -> dropped (dead ball, other court, noise)

A rally is a run of hits with gaps under `gap_s`; it closes once no hit has followed for `gap_s`.
Everything here is causal with a short settle delay, so it also works live.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import court
from .audio import Onset
from .ball import BallEvent


def _side(xy: np.ndarray | None) -> int | None:
    return None if xy is None else (0 if xy[1] < court.NET_Y else 1)


def _rank(source: str) -> int:
    return 2 if source == "audio+vision" else (1 if source == "vision" else 0)


@dataclass
class PlayerSnapshot:
    box: np.ndarray  # x1, y1, x2, y2
    wrists: np.ndarray  # (k, 2) confident wrist pixels, k in 0..2
    court_xy: np.ndarray


@dataclass
class Contact:
    t: float
    kind: str  # "hit" | "bounce"
    source: str  # "audio+vision" | "vision" | "audio"
    slot: str | None = None
    court_xy: np.ndarray | None = None
    uv: np.ndarray | None = None
    speed_kmh: float | None = None


@dataclass
class Rally:
    start: float
    end: float
    hits: int
    bounces: int
    last_hit_t: float = 0.0
    events: list[Contact] = field(default_factory=list)


@dataclass
class _Frame:
    t: float
    ball_uv: np.ndarray | None
    players: dict[str, PlayerSnapshot]
    in_flight: bool = False
    ball_xy: np.ndarray | None = None


class ContactFusion:
    def __init__(self, window_s: float = 0.12, settle_s: float = 0.45, reach: float = 0.5,
                 min_hit_gap_s: float = 0.15, same_side_gap_s: float = 0.75, max_court_dist_ft: float = 13.5,
                 history_s: float = 1.2, require_audio: bool = True, flight_lookback_s: float = 0.35):
        self.require_audio = require_audio  # set False when the recording has no usable audio
        self.flight_lookback_s = flight_lookback_s
        self.window_s = window_s
        self.settle_s = settle_s
        self.reach = reach  # paddle reach from the wrist, as a fraction of the player's box height
        self.min_hit_gap_s = min_hit_gap_s
        self.same_side_gap_s = same_side_gap_s  # minimum round-trip flight time before the same end hits again
        self.max_court_dist_ft = max_court_dist_ft  # rejects 2D sightline crossings when 3D ball_xy is far away
        self._frames: deque[_Frame] = deque()
        self._history_s = history_s
        self._onsets: list[Onset] = []
        self._vision: list[BallEvent] = []
        self._pending: list[Contact] = []
        self._last_hit_t = -1e9
        self._last_side_t = [-1e9, -1e9]

    def add_frame(self, t: float, ball_uv: np.ndarray | None, players: dict[str, PlayerSnapshot],
                  in_flight: bool = False, ball_xy: np.ndarray | None = None) -> None:
        self._frames.append(_Frame(t, ball_uv, players, in_flight, ball_xy))
        while self._frames and self._frames[0].t < t - self._history_s:
            self._frames.popleft()

    def add_onsets(self, onsets: list[Onset]) -> None:
        self._onsets.extend(onsets)

    def add_vision(self, events: list[BallEvent]) -> None:
        self._vision.extend(events)

    def _frame_at(self, t: float) -> _Frame | None:
        if not self._frames:
            return None
        return min(self._frames, key=lambda f: abs(f.t - t))

    def _nearest_wrist(self, uv: np.ndarray, players: dict[str, PlayerSnapshot],
                       ball_xy: np.ndarray | None = None) -> tuple[str | None, float]:
        """Owner of the wrist (or upper-body fallback when far-court wrists are missing) nearest to uv,
        in units of the owner's box height (scaled slightly for small far-court players)."""
        best, best_d = None, np.inf
        for slot, p in players.items():
            if ball_xy is not None and np.linalg.norm(p.court_xy - ball_xy) > self.max_court_dist_ft:
                continue
            h = max(float(p.box[3] - p.box[1]), 1.0)
            scale = 1.25 if h < 120.0 else 1.0  # paddle extends further relative to small far-court boxes
            if len(p.wrists) > 0:
                d = float(np.min(np.linalg.norm(p.wrists - uv, axis=1))) / (h * scale)
            else:
                # Far-court pose fallback: upper-body midpoint of the player box.
                body = np.array([(p.box[0] + p.box[2]) * 0.5, p.box[1] + 0.42 * h], dtype=np.float64)
                d = float(np.linalg.norm(body - uv)) / (h * scale) * 1.15
            if d < best_d:
                best, best_d = slot, d
        return best, best_d

    def resolve(self, t: float) -> list[Contact]:
        """Contacts whose evidence is complete (older than the settle delay), in time order."""
        v_horizon = t - min(self.window_s, self.settle_s)
        a_horizon = t - min(self.window_s + 0.10, self.settle_s)
        emit_horizon = t - self.settle_s

        ready = [e for e in self._vision if e.t <= v_horizon]
        self._vision = [e for e in self._vision if e.t > v_horizon]

        for e in ready:
            onset = self._match_onset(e.t)
            frame = self._frame_at(e.t)
            players = frame.players if frame else {}
            ball_xy = frame.ball_xy if (frame and frame.ball_xy is not None) else (
                e.court_xy if e.kind == "hit" else None)
            slot, d = self._nearest_wrist(e.uv, players, ball_xy)
            near = d <= self.reach
            when = onset.t if onset else e.t
            if e.solved and e.kind == "bounce":
                near = False  # the 3D path put the ball on the ground there, at a player's feet or not
            if near and (onset is not None or (e.kind == "hit" and (e.solved or not self.require_audio))):
                if onset is not None:
                    self._onsets.remove(onset)
                self._pending.append(Contact(when, "hit", "audio+vision" if onset else "vision", slot,
                                             players[slot].court_xy if slot else None, e.uv, e.speed_kmh))
            elif not near and e.kind == "bounce":
                if onset is not None:
                    self._onsets.remove(onset)
                self._pending.append(Contact(when, "bounce", "audio+vision" if onset else "vision", None,
                                             e.court_xy, e.uv, e.speed_kmh))

        # Pops with no direction change: a hit the camera didn't see, if the ball was at a paddle.
        for o in self._onsets:
            if o.t > a_horizon:
                continue
            frame = self._frame_at(o.t)
            if frame is None or frame.ball_uv is None:
                continue
            slot, d = self._nearest_wrist(frame.ball_uv, frame.players, frame.ball_xy)
            flying = any(f.in_flight for f in self._frames if o.t - self.flight_lookback_s <= f.t <= o.t)
            if d <= self.reach and flying:
                self._pending.append(Contact(o.t, "hit", "audio", slot, frame.players[slot].court_xy, frame.ball_uv))
        self._onsets = [o for o in self._onsets if o.t > a_horizon]

        self._pending.sort(key=lambda c: c.t)
        # Drop weak audio-only hits when a vision-corroborated hit on the same side lands in the same exchange.
        self._pending = [
            c for c in self._pending
            if c.kind != "hit" or not any(
                o is not c and o.kind == "hit" and _rank(o.source) > _rank(c.source)
                and _side(o.court_xy) == _side(c.court_xy) and abs(o.t - c.t) < self.same_side_gap_s
                for o in self._pending
            )
        ]

        due = [c for c in self._pending if c.t <= emit_horizon]
        self._pending = [c for c in self._pending if c.t > emit_horizon]
        kept = []
        for c in due:  # one hit per stroke / side exchange
            if c.kind == "hit":
                side = _side(c.court_xy)
                if c.t - self._last_hit_t < self.min_hit_gap_s:
                    continue
                if side is not None and c.t - self._last_side_t[side] < self.same_side_gap_s:
                    continue
                self._last_hit_t = c.t
                if side is not None:
                    self._last_side_t[side] = c.t
            kept.append(c)
        return kept

    def flush(self) -> list[Contact]:
        """Emit any remaining contacts at end of stream."""
        return self.resolve(float("inf"))

    def _match_onset(self, t: float) -> Onset | None:
        best, best_dt = None, self.window_s
        for o in self._onsets:
            dt = abs(o.t - t)
            if dt <= best_dt:
                best, best_dt = o, dt
        return best


@dataclass
class RallyTracker:
    gap_s: float = 3.0
    max_trailing_bounce_s: float = 1.6
    current: Rally | None = None
    rallies: list[Rally] = field(default_factory=list)
    _trailing_bounces: int = 0

    def on_contact(self, c: Contact) -> Rally | None:
        """Feed contacts in time order. Returns a rally if this contact closed the previous one."""
        closed = self.step(c.t)
        if c.kind == "hit":
            if self.current is None:
                self.current = Rally(c.t, c.t, 0, 0, last_hit_t=c.t)
            self.current.hits += 1
            self.current.end = c.t
            self.current.last_hit_t = c.t
            self.current.events.append(c)
            self._trailing_bounces = 0
        elif self.current is not None:
            # Count bounces that belong to the last shot (up to 2 within 1.6 s) without letting
            # dead-ball bouncing chains extend the rally or merge it into the next point.
            if (c.t - self.current.last_hit_t) <= self.max_trailing_bounce_s and self._trailing_bounces < 2:
                self.current.bounces += 1
                self.current.end = c.t
                self.current.events.append(c)
                self._trailing_bounces += 1
        return closed

    def step(self, t: float) -> Rally | None:
        if self.current is not None and (t - self.current.last_hit_t > self.gap_s or t - self.current.end > self.gap_s):
            done, self.current = self.current, None
            self._trailing_bounces = 0
            self.rallies.append(done)
            return done
        return None

    def flush(self) -> Rally | None:
        """Close any open rally at end of stream."""
        return self.step(float("inf"))
