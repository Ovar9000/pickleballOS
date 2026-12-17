"""Phase 5: rally shot reconstruction and derived pickleball stats over the event log.

Pure functions (`segment_rallies`, `build_shots`, `compute_stats`) take plain dataclasses so they can
be unit-tested on synthetic rallies without video or SQLite; `analyze_db` loads a session from an
`EventLog`, rebuilds its `shots` rows idempotently, and returns a JSON-ready report.

Geometry stays in court feet internally (`court.py`); reported distances and depths are in metres and
speeds are in km/h. Depth is measured past the net (`0` at net, `7 ft` / `2.13 m` at the kitchen line,
`22 ft` / `6.71 m` at the baseline), matching `court.KITCHEN_DEPTH_FT`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import hypot
from pathlib import Path
from statistics import median

from . import court
from .eventlog import EventLog
from .scoring import DoublesScorekeeper, estimate_rally_outcome
from .tracking import DistanceMeter


@dataclass
class RallyRow:
    id: int
    start_ts: float
    end_ts: float
    winner_team: str | None = None  # 'A' (P1/P2) | 'B' (P3/P4) when scorer-confirmed


@dataclass
class EventRow:
    id: int
    ts: float
    type: str  # 'contact' | 'bounce' | 'ball_break'
    slot: str | None = None
    court_x: float | None = None
    court_y: float | None = None
    speed_kmh_est: float | None = None
    rally_id: int | None = None


@dataclass
class PositionRow:
    ts: float
    slot: str
    court_x: float
    court_y: float


@dataclass
class Shot:
    rally_id: int
    shot_no: int
    ts: float
    hitter_slot: str | None
    hitter_xy: tuple[float, float] | None
    contact_event: int
    bounce_event: int | None
    bounce_xy: tuple[float, float] | None
    shot_type: str
    speed_kmh_est: float | None
    depth_ft: float | None
    is_volley: bool
    possible_nvz_fault: bool
    result: str


def segment_rallies(events: list[EventRow], gap_s: float = 3.0) -> list[RallyRow]:
    """Group sorted contact/bounce events into rallies separated by > gap_s."""
    out: list[RallyRow] = []
    cur: list[float] | None = None
    for e in sorted(events, key=lambda x: (x.ts, x.id)):
        if e.type not in ("contact", "bounce"):
            continue
        if cur is not None and e.ts - cur[1] > gap_s:
            out.append(RallyRow(len(out) + 1, cur[0], cur[1]))
            cur = None
        if e.type == "contact":
            cur = [e.ts, e.ts] if cur is None else [cur[0], e.ts]
        elif cur is not None:
            cur[1] = e.ts
    if cur is not None:
        out.append(RallyRow(len(out) + 1, cur[0], cur[1]))
    return out


def _at_nvz_zone(x: float, y: float, margin_ft: float = 3.0) -> bool:
    return 0.0 <= x <= court.WIDTH_FT and abs(y - court.NET_Y) <= court.KITCHEN_DEPTH_FT + margin_ft


def _classify_shot(shot_no: int, prev_type: str | None, hitter_xy: tuple[float, float] | None,
                   next_xy: tuple[float, float] | None, depth_ft: float | None,
                   speed_kmh: float | None, flight_dt: float | None, is_volley: bool) -> str:
    if shot_no == 1:
        return "serve"
    if shot_no == 2:
        return "return"
    if shot_no == 3:
        if speed_kmh is not None and speed_kmh >= 40.0:
            return "third_drive"
        if depth_ft is not None and depth_ft <= 11.0:
            return "third_drop"
        if speed_kmh is not None:
            return "third_drop" if speed_kmh < 32.0 else "third_drive"
        return "third_drop" if (flight_dt is not None and flight_dt >= 0.95) else "third_drive"

    at_nvz = hitter_xy is not None and abs(hitter_xy[1] - court.NET_Y) <= 11.0
    next_at_nvz = next_xy is not None and abs(next_xy[1] - court.NET_Y) <= 11.0
    if prev_type in ("dink", "third_drop") and (
        (speed_kmh is not None and speed_kmh >= 40.0)
        or (speed_kmh is None and flight_dt is not None and flight_dt <= 0.50)
    ):
        return "speedup"
    if at_nvz and depth_ft is not None and depth_ft >= 14.0 and flight_dt is not None and flight_dt >= 1.15:
        return "lob"
    if at_nvz and not is_volley and (speed_kmh is None or speed_kmh < 36.0) and (
        (depth_ft is not None and depth_ft <= 10.0)
        or (depth_ft is None and next_at_nvz and (flight_dt is None or 0.65 <= flight_dt <= 1.8))
    ):
        return "dink"
    if is_volley:
        return "volley"
    return "other"


def build_shots(events: list[EventRow], rallies: list[RallyRow] | None = None,
                max_flight_s: float = 2.5, max_volley_dt_s: float = 0.95) -> list[Shot]:
    """Pair rally contacts with outgoing flights and bounces, and classify each shot."""
    events = sorted(events, key=lambda e: (e.ts, e.id))
    if rallies is None:
        rallies = segment_rallies(events)
    shots: list[Shot] = []

    for idx, r in enumerate(rallies):
        upper = min(r.end_ts + 1.5, rallies[idx + 1].start_ts - 1e-6) if idx + 1 < len(rallies) else r.end_ts + 1.5
        evs = [e for e in events if (e.rally_id == r.id if e.rally_id is not None
                                     else r.start_ts - 1e-6 <= e.ts <= upper)]
        contacts = [e for e in evs if e.type == "contact"]
        prev_bounced = False
        prev_type: str | None = None

        for k, c in enumerate(contacts):
            shot_no = k + 1
            next_c = contacts[k + 1] if k + 1 < len(contacts) else None
            win_end = min(next_c.ts, c.ts + max_flight_s) if next_c else c.ts + max_flight_s
            bounces = [e for e in evs if e.type == "bounce" and c.ts < e.ts <= win_end]
            bounce = bounces[0] if bounces else None

            # BallTracker attaches horizontal_kmh to the event where a flight ENDS, so the outgoing
            # speed of shot k lives on its bounce, the opponent's volley contact, or a ball_break between.
            speed = bounce.speed_kmh_est if (bounce and bounce.speed_kmh_est is not None) else None
            if speed is None and next_c is not None and bounce is None and next_c.speed_kmh_est is not None:
                speed = next_c.speed_kmh_est
            if speed is None:
                breaks = [e.speed_kmh_est for e in evs
                          if e.type == "ball_break" and c.ts + 0.04 < e.ts <= win_end and e.speed_kmh_est is not None]
                speed = breaks[0] if breaks else None

            hitter_xy = (c.court_x, c.court_y) if c.court_x is not None and c.court_y is not None else None
            bounce_xy = (bounce.court_x, bounce.court_y) if (
                bounce and bounce.court_x is not None and bounce.court_y is not None) else None
            own_side = (hitter_xy is not None and bounce_xy is not None
                        and (hitter_xy[1] < court.NET_Y) == (bounce_xy[1] < court.NET_Y))
            depth_ft = abs(bounce_xy[1] - court.NET_Y) if (bounce_xy is not None and not own_side) else None

            in_dt = (c.ts - contacts[k - 1].ts) if k > 0 else None
            is_volley = bool(shot_no >= 2 and not prev_bounced and in_dt is not None and in_dt <= max_volley_dt_s)
            nvz_fault = bool(is_volley and hitter_xy is not None and court.in_kitchen(*hitter_xy))

            flight_dt = (bounce.ts - c.ts) if bounce else ((next_c.ts - c.ts) if next_c else None)
            next_xy = (next_c.court_x, next_c.court_y) if (
                next_c and next_c.court_x is not None and next_c.court_y is not None) else None
            shot_type = _classify_shot(shot_no, prev_type, hitter_xy, next_xy, depth_ft, speed, flight_dt, is_volley)

            if next_c is not None:
                result = "in_play"
            elif own_side:
                result = "own_side_est"
            elif bounce_xy is not None and not court.in_court(*bounce_xy):
                result = "out_est"
            elif len(bounces) >= 2:
                result = "double_bounce_est"
            elif r.winner_team in ("A", "B") and c.slot in ("P1", "P2", "P3", "P4"):
                team = "A" if c.slot in ("P1", "P2") else "B"
                result = "winner" if r.winner_team == team else "error"
            else:
                result = "last_shot"

            shots.append(Shot(
                rally_id=r.id, shot_no=shot_no, ts=c.ts, hitter_slot=c.slot, hitter_xy=hitter_xy,
                contact_event=c.id, bounce_event=bounce.id if bounce else None, bounce_xy=bounce_xy,
                shot_type=shot_type, speed_kmh_est=speed, depth_ft=depth_ft,
                is_volley=is_volley, possible_nvz_fault=nvz_fault, result=result,
            ))
            prev_bounced = bounce is not None
            prev_type = shot_type
    return shots


def _in_any_rally(ts: float, rallies: list[RallyRow]) -> bool:
    return any(r.start_ts <= ts <= r.end_ts for r in rallies)


def compute_stats(rallies: list[RallyRow], shots: list[Shot], positions: list[PositionRow]) -> dict:
    """Compute the DESIGN.md §13 Q4 minimum viable stat set from rallies, shots and 10 Hz positions."""
    positions = sorted(positions, key=lambda p: (p.ts, p.slot))
    meters: dict[str, DistanceMeter] = defaultdict(DistanceMeter)
    pos_by_slot: dict[str, list[PositionRow]] = defaultdict(list)
    active_pos = [p for p in positions if _in_any_rally(p.ts, rallies)] if rallies else positions
    active_by_slot: dict[str, list[PositionRow]] = defaultdict(list)
    by_ts: dict[float, dict[str, tuple[float, float]]] = defaultdict(dict)

    for p in positions:
        meters[p.slot].add((p.court_x, p.court_y), p.ts, in_rally=_in_any_rally(p.ts, rallies))
        pos_by_slot[p.slot].append(p)
    for p in active_pos:
        active_by_slot[p.slot].append(p)
        by_ts[round(p.ts, 3)][p.slot] = (p.court_x, p.court_y)

    kitchen_occ = {
        slot: round(sum(_at_nvz_zone(p.court_x, p.court_y) for p in ps) / len(ps), 3)
        for slot, ps in sorted(active_by_slot.items()) if ps
    }

    near_gaps = [hypot(d["P1"][0] - d["P2"][0], d["P1"][1] - d["P2"][1]) * court.FT_TO_M
                 for d in by_ts.values() if "P1" in d and "P2" in d]
    far_gaps = [hypot(d["P3"][0] - d["P4"][0], d["P3"][1] - d["P4"][1]) * court.FT_TO_M
                for d in by_ts.values() if "P3" in d and "P4" in d]

    rally_map = {r.id: r for r in rallies}
    shots_by_rally: dict[int, list[Shot]] = defaultdict(list)
    for s in shots:
        shots_by_rally[s.rally_id].append(s)

    arrivals_all: list[float] = []
    arrivals_slot: dict[str, list[float]] = defaultdict(list)
    return_count = 0
    for s in shots:
        if s.shot_type != "return" or not s.hitter_slot or s.rally_id not in rally_map:
            continue
        return_count += 1
        r_end = rally_map[s.rally_id].end_ts
        hit_ps = [p for p in pos_by_slot[s.hitter_slot] if s.ts - 0.05 <= p.ts <= r_end + 0.1]
        for p in hit_ps:
            if _at_nvz_zone(p.court_x, p.court_y):
                dt = max(0.0, p.ts - s.ts)
                arrivals_all.append(dt)
                arrivals_slot[s.hitter_slot].append(dt)
                break

    serves = [s.depth_ft * court.FT_TO_M for s in shots if s.shot_type == "serve" and s.depth_ft is not None]
    returns = [s.depth_ft * court.FT_TO_M for s in shots if s.shot_type == "return" and s.depth_ft is not None]

    thirds = {k: {"count": 0, "in_play": 0, "survived_4th": 0} for k in ("third_drop", "third_drive")}
    dink_runs: list[int] = []
    dink_broken_by: Counter = Counter()
    speedup_slot: dict[str, dict[str, int]] = defaultdict(lambda: {"attempts": 0, "in_play": 0, "ended_rally": 0})
    last_by_slot: Counter = Counter()
    out_by_slot: Counter = Counter()
    winners_by_slot: Counter = Counter()
    errors_by_slot: Counter = Counter()

    for r_shots in shots_by_rally.values():
        n_r = len(r_shots)
        run = 0
        for s in r_shots:
            if s.shot_type in thirds:
                thirds[s.shot_type]["count"] += 1
                thirds[s.shot_type]["in_play"] += int(s.result == "in_play")
                thirds[s.shot_type]["survived_4th"] += int(n_r >= 5)
            if s.shot_type == "dink":
                run += 1
            elif run > 0:
                dink_runs.append(run)
                if s.hitter_slot:
                    dink_broken_by[s.hitter_slot] += 1
                run = 0
            if s.shot_type == "speedup":
                key = s.hitter_slot or "unknown"
                speedup_slot[key]["attempts"] += 1
                speedup_slot[key]["in_play"] += int(s.result == "in_play")
                speedup_slot[key]["ended_rally"] += int(s.shot_no >= n_r - 1)
        if run > 0:
            dink_runs.append(run)
        last = r_shots[-1]
        if last.hitter_slot:
            last_by_slot[last.hitter_slot] += 1
            if last.result == "out_est":
                out_by_slot[last.hitter_slot] += 1
            elif last.result == "winner":
                winners_by_slot[last.hitter_slot] += 1
            elif last.result == "error":
                errors_by_slot[last.hitter_slot] += 1

    speeds = [s.speed_kmh_est for s in shots if s.speed_kmh_est is not None]
    shots_by_slot = Counter(s.hitter_slot for s in shots if s.hitter_slot)
    scorekeeper = DoublesScorekeeper()
    for r in rallies:
        r_shots = shots_by_rally.get(r.id, [])
        srv = r_shots[0].hitter_slot if r_shots else None
        if r.winner_team in ("A", "B"):
            scorekeeper.on_rally_end(r.winner_team, server_slot=srv, end_reason="confirmed", source="scorer")
        elif r_shots:
            last = r_shots[-1]
            bounces = [last.bounce_xy] if last.bounce_xy is not None else []
            if last.result == "double_bounce_est" and last.bounce_xy is not None:
                bounces = [last.bounce_xy, last.bounce_xy]
            out_est = estimate_rally_outcome(last.hitter_slot, last.hitter_xy, bounces, last.possible_nvz_fault)
            scorekeeper.on_rally_end(out_est.winner_team, server_slot=srv, end_reason=out_est.end_reason,
                                     source="auto")
    player_effort = {
        s: {**m.effort_summary(shots=shots_by_slot.get(s, 0)), "shots": shots_by_slot.get(s, 0)}
        for s, m in sorted(meters.items())
    }
    return {
        "rallies": len(rallies),
        "shots": len(shots),
        "shot_types": dict(Counter(s.shot_type for s in shots)),
        "score_est": scorekeeper.state_dict(),
        "distance_m_est": {s: round(m.total_ft * court.FT_TO_M, 1) for s, m in sorted(meters.items())},
        "player_effort": player_effort,
        "kitchen_occupancy": kitchen_occ,
        "kitchen_arrival_s": {
            "returns": return_count,
            "reached": len(arrivals_all),
            "median_s": round(median(arrivals_all), 2) if arrivals_all else None,
            "by_slot": {s: round(median(v), 2) for s, v in sorted(arrivals_slot.items()) if v},
        },
        "partner_spacing_m": {
            "near_P1_P2": round(median(near_gaps), 2) if near_gaps else None,
            "far_P3_P4": round(median(far_gaps), 2) if far_gaps else None,
        },
        "serve_depth_m": {"count": len(serves), "median_m": round(median(serves), 2) if serves else None},
        "return_depth_m": {"count": len(returns), "median_m": round(median(returns), 2) if returns else None},
        "third_shots": thirds,
        "dinks": {
            "total": sum(s.shot_type == "dink" for s in shots),
            "runs": len(dink_runs),
            "max_run": max(dink_runs, default=0),
            "broken_by": dict(dink_broken_by),
        },
        "speedups": {
            "attempts": sum(v["attempts"] for v in speedup_slot.values()),
            "by_slot": dict(sorted(speedup_slot.items())),
        },
        "speed_kmh_est": {
            "count": len(speeds),
            "median": round(median(speeds), 1) if speeds else None,
            "max": round(max(speeds), 1) if speeds else None,
        },
        "possible_nvz_faults": [
            {"rally_id": s.rally_id, "shot_no": s.shot_no, "ts": round(s.ts, 2), "slot": s.hitter_slot}
            for s in shots if s.possible_nvz_fault
        ],
        "rally_endings": {
            "last_shot_by_slot": dict(last_by_slot),
            "out_est_by_slot": dict(out_by_slot),
            "winners_by_slot": dict(winners_by_slot),
            "errors_by_slot": dict(errors_by_slot),
        },
    }


def _speed_from_extra(raw: str | None) -> float | None:
    if not raw:
        return None
    d = json.loads(raw)
    if d.get("speed_kmh_est") is not None:
        return float(d["speed_kmh_est"])
    if d.get("speed_mph_est") is not None:
        return float(d["speed_mph_est"]) * 1.609344
    return None


def analyze_db(db_path: str | Path, session_id: str | None = None, write_shots: bool = True) -> dict:
    """Load a session from SQLite, rebuild its `shots` table, and return the stats report."""
    log = EventLog(db_path)
    try:
        conn = log.conn
        if session_id is None:
            row = conn.execute("SELECT id FROM sessions ORDER BY rowid DESC LIMIT 1").fetchone()
            if row is None:
                raise ValueError(f"no sessions in {db_path}")
            session_id = row[0]

        rallies = [
            RallyRow(r[0], r[1], r[2], r[3])
            for r in conn.execute(
                "SELECT id, start_ts, end_ts, winner_team FROM rallies WHERE session_id=? ORDER BY start_ts",
                (session_id,),
            )
        ]
        events = [
            EventRow(r[0], r[1], r[2], r[3], r[4], r[5], _speed_from_extra(r[6]), r[7])
            for r in conn.execute(
                "SELECT id, ts, type, slot, court_x, court_y, extra, rally_id FROM events "
                "WHERE session_id=? AND type IN ('contact','bounce','ball_break') ORDER BY ts, id",
                (session_id,),
            )
        ]
        positions = [
            PositionRow(r[0], r[1], r[2], r[3])
            for r in conn.execute(
                "SELECT ts, slot, court_x, court_y FROM positions WHERE session_id=? ORDER BY ts, slot",
                (session_id,),
            )
            if r[2] is not None and r[3] is not None
        ]
        if not rallies and events:
            rallies = segment_rallies(events)
        shots = build_shots(events, rallies)
        if write_shots:
            conn.execute("DELETE FROM shots WHERE session_id=?", (session_id,))
            conn.executemany(
                "INSERT INTO shots (session_id, rally_id, shot_no, hitter_slot, contact_event, bounce_event,"
                " shot_type, speed_kmh_est, depth_ft, result) VALUES (?,?,?,?,?,?,?,?,?,?)",
                [(session_id, s.rally_id, s.shot_no, s.hitter_slot, s.contact_event, s.bounce_event,
                  s.shot_type, s.speed_kmh_est, s.depth_ft, s.result) for s in shots],
            )
            conn.commit()
        return {"session_id": session_id, **compute_stats(rallies, shots, positions)}
    finally:
        log.close()
