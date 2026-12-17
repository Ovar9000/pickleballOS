"""Pickleball doubles scorekeeper & automatic rally-outcome estimation.

Implements official USAP side-out doubles scoring (0-0-2 opening serve, game to 11 win by 2) plus
optional rally scoring. Every automatically inferred point is marked `source="auto"` so live phone
scorer taps (`source="scorer"`) can supersede it cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import court

TEAM_A_SLOTS = ("P1", "P2")
TEAM_B_SLOTS = ("P3", "P4")


def slot_to_team(slot: str | None) -> str | None:
    if slot in TEAM_A_SLOTS:
        return "A"
    if slot in TEAM_B_SLOTS:
        return "B"
    return None


def other_team(team: str) -> str:
    return "B" if team == "A" else "A"


@dataclass
class RallyOutcome:
    winner_team: str | None  # "A" | "B" | None (uncertain)
    end_reason: str  # "out_est" | "own_side_est" | "double_bounce_est" | "unreturned_in_est" | "nvz_fault_est" | "unknown"
    confidence: float  # 0.0..1.0
    source: str = "auto"


@dataclass
class ScoreSnapshot:
    rally_no: int
    score_a: int
    score_b: int
    serving_team: str
    server_num: int  # 1 or 2
    callout: str
    winner_team: str | None
    end_reason: str
    source: str


def estimate_rally_outcome(
    last_hitter_slot: str | None,
    last_hitter_xy: tuple[float, float] | None,
    trailing_bounces: list[tuple[float, float]],
    possible_nvz_fault: bool = False,
) -> RallyOutcome:
    """Estimate which team won a rally from the final shot's bounces and court geometry."""
    team = slot_to_team(last_hitter_slot)
    if team is None:
        return RallyOutcome(None, "unknown", 0.0)
    opp = other_team(team)

    if possible_nvz_fault:
        return RallyOutcome(opp, "nvz_fault_est", 0.55)

    if not trailing_bounces:
        return RallyOutcome(None, "unknown", 0.0)

    b0 = trailing_bounces[0]
    hitter_near = (last_hitter_xy[1] < court.NET_Y) if last_hitter_xy is not None else (team == "A")
    bounce_near = b0[1] < court.NET_Y

    # First bounce after contact fell on the hitter's own half -> net / mishit error.
    if bounce_near == hitter_near:
        return RallyOutcome(opp, "own_side_est", 0.72)

    # First bounce landed clearly outside the opponent's court lines -> out error.
    # Add a small 0.5 ft tolerance for line-clipping balls given calibration/arc uncertainty.
    margin = 0.5
    clearly_out = (
        b0[0] < -margin
        or b0[0] > court.WIDTH_FT + margin
        or b0[1] < -margin
        or b0[1] > court.LENGTH_FT + margin
    )
    if clearly_out:
        return RallyOutcome(opp, "out_est", 0.75)

    # First bounce landed inside the opponent's court and was never returned.
    if court.in_court(b0[0], b0[1]):
        if len(trailing_bounces) >= 2:
            return RallyOutcome(team, "double_bounce_est", 0.80)
        return RallyOutcome(team, "unreturned_in_est", 0.65)

    return RallyOutcome(None, "unknown", 0.0)


@dataclass
class DoublesScorekeeper:
    """Official USAP doubles side-out (or rally) scorekeeper."""

    target_score: int = 11
    win_by: int = 2
    rally_scoring: bool = False
    serving_team: str = "A"
    server_num: int = 2  # Opening serve in doubles starts as Server 2 (0-0-2).
    score_a: int = 0
    score_b: int = 0
    rally_no: int = 0
    _initialized_server: bool = False
    history: list[ScoreSnapshot] = field(default_factory=list)

    @property
    def game_over(self) -> bool:
        hi = max(self.score_a, self.score_b)
        lo = min(self.score_a, self.score_b)
        return hi >= self.target_score and (hi - lo) >= self.win_by

    @property
    def game_winner(self) -> str | None:
        if not self.game_over:
            return None
        return "A" if self.score_a > self.score_b else "B"

    def callout(self) -> str:
        """Standard pickleball score callout: serving_score-receiving_score-server_num."""
        if self.serving_team == "A":
            s_srv, s_rcv = self.score_a, self.score_b
        else:
            s_srv, s_rcv = self.score_b, self.score_a
        if self.rally_scoring:
            return f"{self.score_a}-{self.score_b}"
        return f"{s_srv}-{s_rcv}-{self.server_num}"

    def on_rally_end(
        self,
        winner_team: str | None,
        server_slot: str | None = None,
        end_reason: str = "unknown",
        source: str = "auto",
    ) -> ScoreSnapshot:
        """Record a completed rally and advance score/server state when winner_team is known."""
        self.rally_no += 1
        if not self._initialized_server:
            srv_team = slot_to_team(server_slot)
            if srv_team is not None:
                self.serving_team = srv_team
            self._initialized_server = True

        if winner_team in ("A", "B") and not self.game_over:
            if self.rally_scoring:
                if winner_team == "A":
                    self.score_a += 1
                else:
                    self.score_b += 1
                self.serving_team = winner_team
                self.server_num = 1
            else:
                if winner_team == self.serving_team:
                    if self.serving_team == "A":
                        self.score_a += 1
                    else:
                        self.score_b += 1
                else:
                    if self.server_num == 1:
                        self.server_num = 2
                    else:
                        self.serving_team = other_team(self.serving_team)
                        self.server_num = 1

        snap = ScoreSnapshot(
            rally_no=self.rally_no,
            score_a=self.score_a,
            score_b=self.score_b,
            serving_team=self.serving_team,
            server_num=self.server_num,
            callout=self.callout(),
            winner_team=winner_team,
            end_reason=end_reason,
            source=source,
        )
        self.history.append(snap)
        return snap

    def state_dict(self) -> dict:
        return {
            "team_a": list(TEAM_A_SLOTS),
            "team_b": list(TEAM_B_SLOTS),
            "score_a": self.score_a,
            "score_b": self.score_b,
            "serving_team": self.serving_team,
            "server_num": self.server_num,
            "callout": self.callout(),
            "rallies_scored": sum(1 for h in self.history if h.winner_team is not None),
            "rallies_uncertain": sum(1 for h in self.history if h.winner_team is None),
            "game_over": self.game_over,
            "game_winner": self.game_winner,
            "estimated": all(h.source == "auto" for h in self.history) if self.history else True,
        }
