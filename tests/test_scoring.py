from pbos.scoring import DoublesScorekeeper, estimate_rally_outcome


def test_doubles_sideout_scoring_rules():
    sk = DoublesScorekeeper(target_score=11, win_by=2)
    # Official opening serve is 0-0-2
    assert sk.callout() == "0-0-2"
    # Team A serves and wins -> 1-0-2
    s1 = sk.on_rally_end("A", server_slot="P1", end_reason="unreturned_in_est")
    assert (s1.score_a, s1.score_b, s1.serving_team, s1.server_num, s1.callout) == (1, 0, "A", 2, "1-0-2")
    # Team A loses on server 2 -> side out to Team B server 1 -> 0-1-1
    s2 = sk.on_rally_end("B", end_reason="out_est")
    assert (s2.score_a, s2.score_b, s2.serving_team, s2.server_num, s2.callout) == (1, 0, "B", 1, "0-1-1")
    # Team B loses on server 1 -> switches to Team B server 2 -> 0-1-2
    s3 = sk.on_rally_end("A", end_reason="own_side_est")
    assert (s3.score_a, s3.score_b, s3.serving_team, s3.server_num, s3.callout) == (1, 0, "B", 2, "0-1-2")
    # Team B wins on server 2 -> 1-1-2
    s4 = sk.on_rally_end("B", end_reason="double_bounce_est")
    assert (s4.score_a, s4.score_b, s4.serving_team, s4.server_num, s4.callout) == (1, 1, "B", 2, "1-1-2")
    # Uncertain rally does not mutate score
    s5 = sk.on_rally_end(None, end_reason="unknown")
    assert (s5.score_a, s5.score_b, s5.serving_team, s5.server_num) == (1, 1, "B", 2)


def test_doubles_scorekeeper_win_by_two():
    sk = DoublesScorekeeper(target_score=3, win_by=2, rally_scoring=True)
    sk.on_rally_end("A")
    sk.on_rally_end("A")
    sk.on_rally_end("B")
    sk.on_rally_end("B")
    assert not sk.game_over
    sk.on_rally_end("A")  # 3-2: not win by 2 yet
    assert not sk.game_over
    sk.on_rally_end("A")  # 4-2: Team A wins!
    assert sk.game_over and sk.game_winner == "A"


def test_estimate_rally_outcome_cases():
    # Hit out beyond far baseline by P1 -> Team B wins
    o_out = estimate_rally_outcome("P1", (10.0, 14.0), [(10.0, 46.0)])
    assert o_out.winner_team == "B" and o_out.end_reason == "out_est"
    # Hit into net / fell on own side by P1 -> Team B wins
    o_net = estimate_rally_outcome("P1", (10.0, 14.0), [(10.0, 19.0)])
    assert o_net.winner_team == "B" and o_net.end_reason == "own_side_est"
    # Clean bounce inside opponent court by P1, bounced twice -> Team A wins
    o_dbl = estimate_rally_outcome("P1", (10.0, 14.0), [(8.0, 35.0), (8.0, 38.0)])
    assert o_dbl.winner_team == "A" and o_dbl.end_reason == "double_bounce_est"
    # Clean unreturned bounce inside opponent court by P3 -> Team B wins
    o_win = estimate_rally_outcome("P3", (8.0, 32.0), [(14.0, 8.0)])
    assert o_win.winner_team == "B" and o_win.end_reason == "unreturned_in_est"
    # No trailing bounce -> uncertain
    o_unk = estimate_rally_outcome("P1", (10.0, 14.0), [])
    assert o_unk.winner_team is None and o_unk.end_reason == "unknown"
