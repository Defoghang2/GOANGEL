import sys
sys.path[:0] = [".", "tests"]
from lineups import analyse, adjust_lambdas, display_fields, classify_status, parse_lineups


def team(prefix, n=11):
    return [{"name": f"{prefix}{i}", "position": "M", "is_starter": True, "ai_score": 60} for i in range(n)]


def payload(home_out=(), away_out=(), confirmed=True, n=11):
    return {"confirmed": confirmed,
            "home": {"starters": team("H", n), "missing": list(home_out)},
            "away": {"starters": team("A", n), "missing": list(away_out)}}


def test_status_classification():
    assert classify_status("Suspended") == "suspended"
    assert classify_status("Knee injury") == "injured"
    assert classify_status("doubtful") == "doubtful"
    assert classify_status("", "suspensions") == "suspended"
    assert classify_status("") == "available"


def test_no_data_means_no_adjustment_and_empty_fields():
    assert analyse({}) is None and analyse(None) is None
    assert adjust_lambdas(1.4, 1.1, None) == (1.4, 1.1)
    assert display_fields(None, "A", "B") == {"suspended": "", "injured": "", "absent": "", "lineup": ""}


def test_missing_striker_lowers_own_attack_and_barely_helps_the_opponent():
    base = analyse(payload())
    hit = analyse(payload(home_out=[{"name": "Star", "position": "Forward", "status": "injured", "ai_score": 90}]))
    assert base["xg_multipliers"] == (1.0, 1.0)
    lh, la = adjust_lambdas(1.5, 1.2, hit)
    assert lh < 1.5 * 0.9 and 1.2 <= la < 1.2 * 1.03
    assert "Star" in display_fields(hit, "H", "A")["injured"]


def test_missing_goalkeeper_raises_opponent_xg_not_own():
    hit = analyse(payload(away_out=[{"name": "Keeper", "position": "Goalkeeper", "status": "suspended", "ai_score": 80}]))
    lh, la = adjust_lambdas(1.5, 1.2, hit)
    assert lh > 1.5 and la == 1.2
    assert "Keeper" in display_fields(hit, "H", "A")["suspended"]


def test_doubtful_counts_half_of_a_certain_absence():
    p = {"name": "X", "position": "Forward", "ai_score": 80}
    sure = analyse(payload(home_out=[dict(p, status="injured")]))
    half = analyse(payload(home_out=[dict(p, status="doubtful")]))
    gain_sure, gain_half = 1 - sure["xg_multipliers"][0], 1 - half["xg_multipliers"][0]
    assert abs(gain_half - gain_sure / 2) < 1e-9


def test_adjustment_is_capped():
    many = [{"name": f"F{i}", "position": "Forward", "status": "injured", "ai_score": 100} for i in range(8)]
    lh, _ = adjust_lambdas(1.5, 1.2, analyse(payload(home_out=many)))
    assert lh >= 1.5 * 0.8 - 1e-9


def test_confirmed_vs_predicted_label():
    assert analyse(payload(confirmed=True))["lineup_state"] == "confirmée"
    assert analyse(payload(confirmed=False))["lineup_state"] == "probable"
    assert analyse(payload(confirmed=True, n=9))["lineup_state"] == "probable"


def test_garbage_payloads_do_not_crash():
    for bad in ([], "x", {"home": 3}, {"home": [None, 1, {"x": 1}]}):
        parse_lineups(bad)
