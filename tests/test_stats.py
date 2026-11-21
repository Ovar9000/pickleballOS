import json

import pytest

from pbos.cli import main
from pbos.eventlog import EventLog
from pbos.stats import EventRow, PositionRow, RallyRow, analyze_db, build_shots, compute_stats, segment_rallies


def test_shot_reconstruction_dink_speedup_and_outgoing_speeds():
    # Rally 1: P1 serves -> P4 returns deep -> P1 hits 3rd-shot drop -> 3 dinks -> P4 speed-up -> P2 counters out.
    events = [
        EventRow(1, 10.0, "contact", "P1", 15.0, -1.0, speed_kmh_est=None),
        EventRow(2, 10.7, "bounce", None, 4.0, 40.0, speed_kmh_est=48.0),   # serve lands 18 ft past net @ 48 km/h
        EventRow(3, 11.1, "contact", "P4", 4.0, 43.0, speed_kmh_est=22.0),  # 22 km/h was post-bounce incoming arc
        EventRow(4, 11.9, "bounce", None, 14.0, 3.0, speed_kmh_est=44.0),   # return lands 19 ft past net @ 44 km/h
        EventRow(5, 12.3, "contact", "P1", 14.0, 1.5, speed_kmh_est=19.0),  # 3rd shot: soft drop
        EventRow(6, 13.4, "bounce", None, 6.0, 27.0, speed_kmh_est=26.0),   # lands in far kitchen (depth 5 ft)
        EventRow(7, 13.8, "contact", "P4", 6.0, 29.5, speed_kmh_est=14.0),  # dink 1
        EventRow(8, 14.6, "bounce", None, 6.0, 17.0, speed_kmh_est=21.0),
        EventRow(9, 15.0, "contact", "P2", 6.0, 14.5, speed_kmh_est=12.0),  # dink 2
        EventRow(10, 15.8, "bounce", None, 7.0, 26.5, speed_kmh_est=20.0),
        EventRow(11, 16.2, "contact", "P4", 7.0, 29.2, speed_kmh_est=11.0), # dink 3
        EventRow(12, 17.0, "bounce", None, 7.0, 16.5, speed_kmh_est=22.0),
        EventRow(13, 17.3, "contact", "P2", 7.0, 14.6, speed_kmh_est=12.0), # speedup (no bounce, volleyed @ 52 km/h)
        EventRow(14, 17.7, "contact", "P4", 7.0, 28.0, speed_kmh_est=52.0), # volley while inside kitchen (y=28 <= 29)!
        EventRow(15, 18.3, "bounce", None, 8.0, -2.0, speed_kmh_est=46.0),  # lands long beyond near baseline -> out
    ]
    rallies = segment_rallies(events)
    assert len(rallies) == 1
    shots = build_shots(events, rallies)

    assert [s.shot_type for s in shots] == [
        "serve", "return", "third_drop", "dink", "dink", "dink", "speedup", "volley",
    ]
    # Outgoing speed comes from the flight AFTER the contact, never the contact's incoming speed!
    assert [s.speed_kmh_est for s in shots] == [48.0, 44.0, 26.0, 21.0, 20.0, 22.0, 52.0, 46.0]
    assert shots[0].depth_ft == pytest.approx(18.0)
    assert shots[1].depth_ft == pytest.approx(19.0)
    assert shots[2].depth_ft == pytest.approx(5.0)
    assert shots[-2].is_volley is False
    assert shots[-1].is_volley is True and shots[-1].possible_nvz_fault is True
    assert shots[-1].result == "out_est"


def test_third_drive_and_session_aggregates_with_positions():
    rallies = [RallyRow(1, 0.0, 5.0, winner_team="A")]
    events = [
        EventRow(1, 0.0, "contact", "P3", 5.0, 45.0),
        EventRow(2, 0.6, "bounce", None, 15.0, 4.0, speed_kmh_est=50.0),
        EventRow(3, 1.0, "contact", "P1", 15.0, 1.0),
        EventRow(4, 1.7, "bounce", None, 6.0, 40.0, speed_kmh_est=45.0),
        EventRow(5, 2.1, "contact", "P3", 6.0, 42.0),  # 3rd-shot drive @ 58 km/h, volleyed by P2
        EventRow(6, 2.6, "contact", "P2", 6.0, 14.2, speed_kmh_est=58.0),
    ]
    # P1 runs from baseline (y=1) after returning at t=1.0 and reaches NVZ zone (y=12) at t=2.8 -> 1.8 s arrival.
    positions = []
    for k in range(51):
        t = round(k * 0.1, 3)
        y_p1 = min(14.5, 1.0 + max(0.0, t - 1.0) * 6.2)
        positions += [
            PositionRow(t, "P1", 14.0, y_p1),
            PositionRow(t, "P2", 6.0, 14.2),   # stays at NVZ line; 8 ft = 2.44 m from P1 once P1 arrives
            PositionRow(t, "P3", 6.0, 42.0),
            PositionRow(t, "P4", 15.0, 42.0),  # 9 ft = 2.74 m apart on far baseline
        ]
    shots = build_shots(events, rallies)
    assert [s.shot_type for s in shots] == ["serve", "return", "third_drive", "volley"]
    assert shots[-1].result == "winner" and shots[-1].possible_nvz_fault is False  # y=14.2 is behind near kitchen (15)

    st = compute_stats(rallies, shots, positions)
    assert st["third_shots"]["third_drive"] == {"count": 1, "in_play": 1, "survived_4th": 0}
    assert st["kitchen_arrival_s"]["by_slot"] == {"P1": pytest.approx(1.8, abs=0.1)}
    assert st["kitchen_occupancy"]["P2"] == 1.0 and st["kitchen_occupancy"]["P3"] == 0.0
    assert st["partner_spacing_m"]["far_P3_P4"] == pytest.approx(9.0 * 0.3048, abs=0.02)
    assert st["rally_endings"]["winners_by_slot"] == {"P2": 1}


def test_eventlog_and_cli_stats_rebuild_shots_idempotently(tmp_path):
    db = tmp_path / "match.db"
    log = EventLog(db)
    sid = log.start_session("court1", 30.0)
    log.add_position(sid, 1.0, "P1", 4.0, 14.5)
    log.add_position(sid, 1.0, "P2", 14.0, 14.5)
    log.add_event(sid, 1.0, "contact", slot="P1", court_xy=(15.0, -0.5), source="audio+vision")
    log.add_event(sid, 1.7, "bounce", court_xy=(5.0, 39.0), source="vision", extra={"speed_kmh_est": 47.0})
    log.add_event(sid, 2.1, "contact", slot="P4", court_xy=(5.0, 42.0), source="audio+vision")
    log.add_event(sid, 2.9, "bounce", court_xy=(12.0, 4.0), source="vision", extra={"speed_kmh_est": 41.0})
    rid = log.add_rally(sid, 1.0, 2.9, hits=2, bounces=2)
    log.end_session(sid)
    log.close()

    r1 = analyze_db(db)
    r2 = analyze_db(db)  # second run must replace, not duplicate, shots
    assert r1 == r2
    assert r1["rallies"] == 1 and r1["shots"] == 2

    check = EventLog(db)
    rows = check.conn.execute("SELECT rally_id, shot_no, shot_type, speed_kmh_est FROM shots ORDER BY shot_no").fetchall()
    srv = check.conn.execute("SELECT server_slot FROM rallies WHERE id=?", (rid,)).fetchone()[0]
    linked = check.conn.execute("SELECT COUNT(*) FROM events WHERE rally_id=?", (rid,)).fetchone()[0]
    check.close()
    assert srv == "P1" and linked == 4
    assert rows == [(rid, 1, "serve", 47.0), (rid, 2, "return", 41.0)]

    out_json = tmp_path / "stats.json"
    assert main(["stats", "--db", str(db), "--out", str(out_json)]) == 0
    assert json.loads(out_json.read_text())["shots"] == 2
