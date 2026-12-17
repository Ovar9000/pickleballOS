"""Overlay drawing for the tracking video: floor rings, P1-P4 tags, court map, distance panel.

Styled after the reference badminton HUD (dark translucent cards, small caps labels, `~` on every
estimate). Phase 6 replaces this with the full HUD renderer driven by HudState; this module draws
straight from tracker state.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import court
from .calibration import Calibration

# BGR. P1 lime, P2 teal, P3 violet, P4 pink, as in the reference.
SLOT_COLORS = {"P1": (50, 240, 200), "P2": (200, 200, 40), "P3": (255, 140, 170), "P4": (150, 110, 255)}
PANEL_BG = (24, 22, 20)
TEXT = (235, 235, 235)
MUTED = (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _panel(img: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.78) -> None:
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(np.full_like(roi, PANEL_BG), alpha, roi, 1 - alpha, 0)
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (70, 70, 70), 1, cv2.LINE_AA)


def _text(img, s, org, scale=0.45, color=TEXT, thick=1) -> None:
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def draw_floor_ring(img: np.ndarray, calib: Calibration, xy, color, radius_ft: float = 1.4) -> None:
    """A circle on the court plane, drawn in perspective (the ellipses under players' feet)."""
    a = np.linspace(0, 2 * np.pi, 48)
    pts, ok = calib.court_to_image(np.stack([xy[0] + radius_ft * np.cos(a), xy[1] + radius_ft * np.sin(a)], 1))
    if not ok.all():
        return
    poly = [np.round(pts).astype(np.int32)]
    glow = img.copy()
    cv2.polylines(glow, poly, True, color, 6, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, img, 0.65, 0, dst=img)
    cv2.polylines(img, poly, True, color, 2, cv2.LINE_AA)


def draw_tag(img: np.ndarray, box: np.ndarray, label: str, color) -> None:
    x1, y1 = int(box[0]), int(box[1])
    w, h = 40, 22
    x, y = max(x1, 0), max(y1 - h - 6, 0)
    _panel(img, x, y, w, h, alpha=0.85)
    cv2.line(img, (x + 4, y + 4), (x + 4, y + h - 4), color, 2)
    _text(img, label, (x + 10, y + 16), 0.5, TEXT, 1)


BALL = (40, 235, 255)  # optic yellow (BGR)


def draw_ball(img: np.ndarray, uv, trail, predicted_uv=None) -> None:
    """Fading trail of recent detections, a ring on the current one, and a thin dim ring where the
    fitted arc says the ball is while it isn't detected (occluded, blurred)."""
    pts = [np.round(p).astype(int) for p in trail]
    for k in range(1, len(pts)):
        a = k / len(pts)
        cv2.line(img, tuple(pts[k - 1]), tuple(pts[k]), tuple(int(c * a) for c in BALL), 2, cv2.LINE_AA)
    if uv is not None:
        cv2.circle(img, tuple(np.round(uv).astype(int)), 9, BALL, 2, cv2.LINE_AA)
    elif predicted_uv is not None and np.all(np.abs(predicted_uv) < 1e4):
        cv2.circle(img, tuple(np.round(predicted_uv).astype(int)), 9, tuple(int(c * 0.6) for c in BALL), 1,
                   cv2.LINE_AA)


def draw_speed_card(img: np.ndarray, kmh: float | None, x: int, y: int) -> None:
    w, h = 250, 92
    _panel(img, x, y, w, h)
    cv2.line(img, (x + 6, y + 10), (x + 6, y + 30), BALL, 3)
    _text(img, "BALL SPEED", (x + 16, y + 26), 0.55, TEXT, 1)
    val = f"~{kmh:.0f}" if kmh is not None else "--"
    _text(img, val, (x + 16, y + 64), 1.1, TEXT, 2)
    _text(img, "KM/H", (x + 180, y + 62), 0.55, BALL, 2)
    _text(img, "AVG HORIZONTAL - EST.", (x + 16, y + 84), 0.36, MUTED)


def draw_rally_card(img: np.ndarray, rally: dict | None, x: int, y: int) -> None:
    w, h = 250, 92
    _panel(img, x, y, w, h)
    live = bool(rally and rally.get("live"))
    _text(img, "RALLY TOTAL" if live or not rally else "LAST RALLY", (x + 16, y + 26), 0.55, TEXT, 1)
    _text(img, str(rally["hits"]) if rally else "--", (x + 16, y + 66), 1.2, TEXT, 2)
    _text(img, "OBSERVED CONTACTS", (x + 16, y + 84), 0.36, MUTED)


COURT_FILL = (92, 60, 40)  # BGR, muted court blue
KITCHEN_FILL = (78, 92, 52)  # non-volley zones, muted teal
APRON_FILL = (52, 44, 38)  # run-off around the court
MAP_LINE = (225, 225, 225)
MAP_MARGIN_FT = (4.0, 7.0)  # run-off shown beside the sidelines and behind the baselines


def map_size(px_per_ft: float) -> tuple[int, int]:
    mx, my = MAP_MARGIN_FT
    return (int(round((court.WIDTH_FT + 2 * mx) * px_per_ft)) + 16,
            int(round((court.LENGTH_FT + 2 * my) * px_per_ft)) + 26 + 18)


def _fade(color, alpha: float, base=APRON_FILL):
    return tuple(int(c * alpha + b * (1 - alpha)) for c, b in zip(color, base))


def draw_court_map(img: np.ndarray, players: dict[str, np.ndarray], x: int, y: int, px_per_ft: float = 5.0,
                   ball_xy=None, bounces=(), ball_z: float | None = None, ball_trail=(),
                   player_trails: dict[str, list] | None = None, coasting_slots: set[str] | None = None,
                   ball_coasted: bool = False, hitter_pulses: dict[str, float] | None = None) -> None:
    """Top-down court, camera side at the bottom. Players are slot-coloured dots with a short
    fading trail (hollow while coasting/occluded); the ball's ground track is a yellow dot (larger
    the higher it is, with a ground shadow when high, hollow when coasted/interpolated) with its
    recent path; bounces are fading rings. Points beyond the run-off are pinned to the edge."""
    mx, my = MAP_MARGIN_FT
    coasting_slots = coasting_slots or set()
    hitter_pulses = hitter_pulses or {}
    w, h = map_size(px_per_ft)
    _panel(img, x, y, w, h)
    _text(img, "COURT MAP", (x + 10, y + 17), 0.42, TEXT)
    ox, oy = x + 8, y + 26

    def p(cx, cy):  # far baseline at the top
        cx = float(np.clip(cx, -mx, court.WIDTH_FT + mx))
        cy = float(np.clip(cy, -my, court.LENGTH_FT + my))
        return int(round(ox + (cx + mx) * px_per_ft)), int(round(oy + (court.LENGTH_FT + my - cy) * px_per_ft))

    cv2.rectangle(img, p(-mx, court.LENGTH_FT + my), p(court.WIDTH_FT + mx, -my), APRON_FILL, -1)
    cv2.rectangle(img, p(0, court.LENGTH_FT), p(court.WIDTH_FT, 0), COURT_FILL, -1)
    cv2.rectangle(img, p(0, court.FAR_KITCHEN_Y), p(court.WIDTH_FT, court.NEAR_KITCHEN_Y), KITCHEN_FILL, -1)
    for a, b in court.LINES:
        cv2.line(img, p(*a), p(*b), MAP_LINE, 1, cv2.LINE_AA)
    (n0, n1), post = court.NET, 1.0
    cv2.line(img, p(n0[0] - post, n0[1]), p(n1[0] + post, n1[1]), (245, 245, 245), 2, cv2.LINE_AA)
    for px_ in (p(n0[0] - post, n0[1]), p(n1[0] + post, n1[1])):
        cv2.circle(img, px_, 2, (245, 245, 245), -1, cv2.LINE_AA)

    for bxy, alpha in bounces:  # recent bounces: exact ground points
        q = p(*bxy)
        cv2.circle(img, q, 5, _fade(BALL, alpha, COURT_FILL), 1, cv2.LINE_AA)
        cv2.circle(img, q, 1, _fade(BALL, alpha, COURT_FILL), -1, cv2.LINE_AA)

    for slot, trail in (player_trails or {}).items():
        pts = [p(*xy) for xy in trail]
        for k in range(1, len(pts)):
            cv2.line(img, pts[k - 1], pts[k], _fade(SLOT_COLORS[slot], 0.15 + 0.6 * k / len(pts), COURT_FILL), 2,
                     cv2.LINE_AA)

    def on_map(xy):  # the ball is not pinned to the edge like players: off the map is just off the map
        return -mx <= xy[0] <= court.WIDTH_FT + mx and -my <= xy[1] <= court.LENGTH_FT + my

    for k in range(1, len(ball_trail)):
        if on_map(ball_trail[k - 1]) and on_map(ball_trail[k]):
            cv2.line(img, p(*ball_trail[k - 1]), p(*ball_trail[k]),
                     _fade(BALL, 0.2 + 0.8 * k / len(ball_trail), COURT_FILL), 1, cv2.LINE_AA)
    if ball_xy is not None and on_map(ball_xy):
        z_val = float(ball_z or 0.0)
        r = 3 + int(round(3 * np.clip(z_val / 10.0, 0.0, 1.0)))  # 3 px on the floor, 6 px at 10 ft up
        q = p(*ball_xy)
        if z_val > 2.0:
            # Subtle ground shadow slightly offset from the elevated ball dot.
            sh = (q[0] + int(round(min(z_val * 0.4, 5.0))), q[1] + int(round(min(z_val * 0.4, 5.0))))
            cv2.circle(img, sh, 2, (25, 25, 25), -1, cv2.LINE_AA)
        if ball_coasted:
            cv2.circle(img, q, r, _fade(BALL, 0.75, COURT_FILL), 1, cv2.LINE_AA)
        else:
            cv2.circle(img, q, r + 1, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, q, r, BALL, -1, cv2.LINE_AA)

    for slot, xy in players.items():
        q = p(*xy)
        pulse = float(hitter_pulses.get(slot, 0.0))
        if pulse > 0.0:
            pr = 9 + int(round((1.0 - pulse) * 8))
            cv2.circle(img, q, pr, _fade(BALL, pulse, COURT_FILL), 2, cv2.LINE_AA)
        if slot in coasting_slots:
            cv2.circle(img, q, 7, _fade(SLOT_COLORS[slot], 0.55, COURT_FILL), 2, cv2.LINE_AA)
            _text(img, slot[1], (q[0] - 4, q[1] + 4), 0.36, _fade(SLOT_COLORS[slot], 0.7, COURT_FILL), 1)
        else:
            cv2.circle(img, q, 8, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, q, 7, SLOT_COLORS[slot], -1, cv2.LINE_AA)
            _text(img, slot[1], (q[0] - 4, q[1] + 4), 0.36, (20, 20, 20), 1)
    _text(img, "CAMERA SIDE", (x + w // 2 - 32, y + h - 6), 0.32, MUTED)


def draw_score_card(img: np.ndarray, score: dict | None, x: int, y: int) -> None:
    """Compact estimated doubles scoreboard (Team A = P1/P2 near, Team B = P3/P4 far)."""
    w, h = 250, 72
    _panel(img, x, y, w, h)
    tag = "SCORE - EST." if (not score or score.get("estimated", True)) else "SCORE"
    callout = score.get("callout", "0-0-2") if score else "0-0-2"
    _text(img, tag, (x + 12, y + 17), 0.42, TEXT, 1)
    _text(img, callout, (x + 172, y + 18), 0.46, BALL, 1)
    srv = score.get("serving_team", "A") if score else "A"
    sa = score.get("score_a", 0) if score else 0
    sb = score.get("score_b", 0) if score else 0
    # Team A (near P1/P2)
    if srv == "A":
        cv2.circle(img, (x + 14, y + 38), 3, BALL, -1, cv2.LINE_AA)
    _text(img, "TEAM A (P1/P2)", (x + 24, y + 42), 0.44, SLOT_COLORS["P1"])
    _text(img, str(sa), (x + 214, y + 43), 0.56, TEXT, 2)
    # Team B (far P3/P4)
    if srv == "B":
        cv2.circle(img, (x + 14, y + 60), 3, BALL, -1, cv2.LINE_AA)
    _text(img, "TEAM B (P3/P4)", (x + 24, y + 64), 0.44, SLOT_COLORS["P3"])
    _text(img, str(sb), (x + 214, y + 65), 0.56, TEXT, 2)


def draw_distance_panel(img: np.ndarray, distances: dict[str, float], x: int, y: int,
                        effort: dict[str, dict] | None = None) -> None:
    """distances: slot -> metres; optional effort: slot -> {effort_index, sprints, peak_speed_kmh}."""
    w, h = 250, 38 + 27 * 4 + 8
    _panel(img, x, y, w, h)
    _text(img, "PLAYER EFFORT", (x + 12, y + 18), 0.48, TEXT, 1)
    _text(img, "DIST  |  SPRINTS  |  HUSTLE", (x + 12, y + 32), 0.31, MUTED)
    for i, slot in enumerate(("P1", "P2", "P3", "P4")):
        yy = y + 56 + 27 * i
        col = SLOT_COLORS[slot] if slot in distances else MUTED
        cv2.circle(img, (x + 16, yy - 5), 4, SLOT_COLORS[slot], -1, cv2.LINE_AA)
        _text(img, slot, (x + 26, yy), 0.46, TEXT)
        val = f"~{distances[slot]:.0f}m" if slot in distances else "--"
        _text(img, val, (x + 62, yy), 0.48, col, 1)
        ef = (effort or {}).get(slot)
        if ef is not None:
            sp = f"{ef.get('sprints', 0)}sp"
            _text(img, sp, (x + 124, yy), 0.40, MUTED)
            idx = int(ef.get("effort_index", 0))
            bx0, by0, bw, bh = x + 166, yy - 10, 50, 8
            cv2.rectangle(img, (bx0, by0), (bx0 + bw, by0 + bh), (55, 55, 55), -1)
            fill = max(1, int(round(bw * min(max(idx, 0), 100) / 100.0)))
            cv2.rectangle(img, (bx0, by0), (bx0 + fill, by0 + bh), SLOT_COLORS[slot], -1)
            _text(img, f"{idx}", (x + 222, yy), 0.40, TEXT)
        else:
            _text(img, "--", (x + 180, yy), 0.42, MUTED)


def render_frame(frame: np.ndarray, calib: Calibration, players: dict[str, dict], distances: dict[str, float],
                 camera_status: str = "steady", ball: dict | None = None,
                 rally: dict | None = None, score: dict | None = None,
                 effort: dict[str, dict] | None = None) -> np.ndarray:
    """players: slot -> {"xy": court ft, "box": px box or None, "trail": recent court ft positions}.
    distances: slot -> metres covered.
    ball: {"uv", "trail", "xy" (estimated ground track or None), "z" (height ft), "map_trail" (recent
    ground track), "kmh", "bounces": [(xy, alpha)]}."""
    img = frame.copy()
    coasting_slots = {s for s, p in players.items() if p.get("coasting")}
    if camera_status != "lost":
        for slot, p in players.items():
            color = _fade(SLOT_COLORS[slot], 0.45, (40, 40, 40)) if slot in coasting_slots else SLOT_COLORS[slot]
            draw_floor_ring(img, calib, p["xy"], color)
        for slot, p in players.items():
            if p.get("box") is not None and slot not in coasting_slots:
                draw_tag(img, p["box"], slot, SLOT_COLORS[slot])
    H, W = img.shape[:2]
    ball = ball or {}
    if ball and camera_status != "lost":
        draw_ball(img, ball.get("uv"), ball.get("trail", []), ball.get("predicted_uv"))
    draw_speed_card(img, ball.get("kmh"), W - 16 - 250, 170)
    draw_rally_card(img, rally, W - 16 - 250, 272)
    draw_score_card(img, score, 16, H - 246)
    draw_distance_panel(img, distances, 16, H - 168, effort=effort)
    # Fill the space under the cards: 4.5 px/ft on 720p (fits expanded run-off margins), scaled with frame height.
    px_per_ft = 4.5 * H / 720
    mw, mh = map_size(px_per_ft)
    map_players = {} if camera_status == "lost" else {s: p["xy"] for s, p in players.items()}
    draw_court_map(img, map_players, W - 16 - mw, H - 16 - mh, px_per_ft,
                   ball_xy=None if camera_status == "lost" else ball.get("xy"),
                   bounces=() if camera_status == "lost" else ball.get("bounces", ()),
                   ball_z=None if camera_status == "lost" else ball.get("z"),
                   ball_trail=() if camera_status == "lost" else ball.get("map_trail", ()),
                   player_trails={} if camera_status == "lost" else {s: p["trail"] for s, p in players.items() if p.get("trail")},
                   coasting_slots=set() if camera_status == "lost" else coasting_slots,
                   ball_coasted=bool(ball.get("coasted")),
                   hitter_pulses={} if camera_status == "lost" else ball.get("hitter_pulses"))
    footer = "ESTIMATED MOTION - pickleballOS"
    if camera_status == "rebased":
        footer = "CAMERA MOVED - CALIBRATION RE-ALIGNED - " + footer
    elif camera_status == "lost":
        footer = "CAMERA VIEW LOST - POSITIONS PAUSED"
    _text(img, footer, (16, H - 6), 0.36, (200, 200, 200))
    return img
