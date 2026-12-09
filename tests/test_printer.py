import os, sys, io, contextlib, re
os.environ["BZZOIRO_TOKENS"] = "tok_aaaaaaaaaaaa"
sys.path[:0] = ["tests/stubs", "."]
import numpy as np
import pandas as pd
import predict as P
from odds import extract_markets
from corners import LINES

EXPECTED_PREFIXES = [
    "⚽ {H} VS {A}", "🤔 XG :", "🎯 SCORES PROBABLES :", "⚽ {H} :", "🤝 NUL :", "⚽ {A} :",
    "🏆 +1.5 buts :", "🏆 -1.5 buts :", "🏆 +2.5 buts :", "🏆 -2.5 buts :", "🎯 BTTS (Oui) :", "🎯 BTTS (Non) :",
    "🚫 SUSPENDU :", "🤕 BLESSÉS :", "😭 ABSENT :", "🏟️ COMPOSITION :",
    "💰 COTE :", "🔔 CORNERS :", "💎 EV :", "💼 MISE KELLY :", "🚨 CONSEILLER :", "🤖 STATUT DU PARI :",
]


def corners_info(total=10.3):
    lines = {l: {"p_over": float(np.clip(0.5 + (total - l) * 0.12, 0.05, 0.95)), "p_fast": 0.55, "p_slow": 0.5} for l in LINES}
    return {"available": True, "home": total * 0.55, "away": total * 0.45, "total": total, "alpha": 0.1, "lines": lines}


def make_markets(odds=None, corners=True, n_models=(5, 5), fallback=False):
    m = P._build_output_from_lambdas(1.8, 1.1)
    m["bookmaker_odds"] = odds if odds is not None else {}
    m["model_count_ml"], m["model_count_pb"] = n_models
    m["model_count_total"] = sum(n_models)
    m["fallback"] = fallback
    h = m["home_draw_away"]
    rng = np.random.default_rng(1)
    m["model_hda"] = [list(np.clip(np.array(h) + rng.normal(0, 0.015, 3), 0.01, 0.98)) for _ in range(sum(n_models))]
    m["pb_probs"] = {"over_1_5": [m["over15"]] * 4, "over_2_5": [m["over25"]] * 4, "btts_yes": [m["btts_yes"]] * 4}
    m["corners"] = corners_info() if corners else {"available": False}
    return m


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def render_raw(markets, home="Grêmio", away="Bahia"):
    row = pd.Series({"home_raw": home, "away_raw": away})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        P._print_match_prediction(row, markets, None, None)
    return [l for l in buf.getvalue().split("\n") if l.strip()]


def render(markets, home="Grêmio", away="Bahia"):
    return [ANSI.sub("", l) for l in render_raw(markets, home, away)]


def check_structure(lines, home="GRÊMIO", away="BAHIA"):
    assert len(lines) == len(EXPECTED_PREFIXES), lines
    for line, prefix in zip(lines, EXPECTED_PREFIXES):
        assert line.startswith(prefix.format(H=home, A=away)), (line, prefix)


def test_exact_structure_with_odds():
    odds = extract_markets({"odds_home": 1.95, "odds_draw": 3.6, "odds_away": 4.4, "odds_over_15": 1.3, "odds_under_15": 3.5,
                            "corners_over_9_5": 1.85, "corners_under_9_5": 1.95})
    lines = render(make_markets(odds))
    check_structure(lines)
    print("\n".join(lines))


def test_exact_structure_without_any_odds():
    lines = render(make_markets({}))
    check_structure(lines)
    assert "cote indisponible" in lines[-1] and lines[-1].startswith("🤖 STATUT DU PARI : ⛔ Aucun pari")


def test_exact_structure_when_corner_data_is_missing_and_when_data_is_insufficient():
    check_structure(render(make_markets({}, corners=False)))
    insufficient = P._build_insufficient_output("Aucune donnée historique exploitable")
    lines = render(insufficient)
    check_structure(lines)
    assert "⛔ Aucun pari" in lines[-1] and "Aucune donnée" in lines[-1]


def test_status_line_always_uses_one_of_the_three_categories():
    for odds in ({}, {"home": 1.4, "draw": 4.8, "away": 8.0}, {"home": 3.5, "draw": 3.3, "away": 2.0}):
        for fallback in (False, True):
            last = render(make_markets(odds, fallback=fallback))[-1]
            assert re.match(r"^🤖 STATUT DU PARI : (✅ Pari fiable|⚠️ Pari peu fiable|⛔ Aucun pari) — .+", last), last


def test_no_alternative_lines_and_no_three_and_a_half_lines_are_printed():
    text = "\n".join(render(make_markets({"home": 1.9, "draw": 3.5, "away": 4.5})))
    assert "alternative" not in text.lower() and "3.5" not in text and "cotes disponibles" not in text


def test_corner_line_shows_only_the_expected_total():
    line = [l for l in render(make_markets({})) if l.startswith("🔔 CORNERS")][0]
    assert line == "🔔 CORNERS : 10.3 attendues"
    unavailable = [l for l in render(make_markets({}, corners=False)) if l.startswith("🔔 CORNERS")][0]
    assert unavailable == "🔔 CORNERS : indisponible"


def test_corners_are_never_the_main_advice():
    for odds in ({}, {"corners_over_9_5": 3.0, "corners_under_9_5": 3.0, "corners_over_10_5": 4.0},
                 {"home": 1.9, "draw": 3.5, "away": 4.5, "corners_over_10_5": 9.0, "corners_under_10_5": 9.0}):
        for total in (7.0, 10.3, 13.0):
            m = make_markets(odds)
            m["corners"] = corners_info(total)
            advice = [l for l in render(m) if l.startswith("🚨 CONSEILLER")][0]
            assert "corner" not in advice.lower(), advice


def test_two_matches_have_identical_layout():
    a = render(make_markets({}), "Alpha FC", "Beta FC")
    b = render(make_markets({"home": 1.6, "draw": 4.0, "away": 6.0}), "Gamma", "Delta")
    check_structure(a, "ALPHA FC", "BETA FC")
    check_structure(b, "GAMMA", "DELTA")


C = P._PALETTE


def line_starting(lines, prefix):
    return [l for l in lines if ANSI.sub("", l).startswith(prefix)][0]


def test_multicolor_layout_matches_the_reference_screenshot():
    odds = {"home": 1.9, "draw": 3.6, "away": 4.4}
    raw = render_raw(make_markets(odds))
    assert C["gold"] in raw[0] and "GRÊMIO VS BAHIA" in ANSI.sub("", raw[0])
    assert C["white"] in line_starting(raw, "🤔 XG") and C["cyan"] in line_starting(raw, "🤔 XG")
    assert C["lime"] in line_starting(raw, "🎯 SCORES")
    home_line, draw_line, away_line = raw[3], raw[4], raw[5]
    assert C["lime"] in home_line and C["yellow"] in draw_line and C["sky"] in away_line
    assert C["lime"] in line_starting(raw, "🏆 +1.5 buts") and C["pink"] in line_starting(raw, "🏆 -1.5 buts")
    assert C["lime"] in line_starting(raw, "🎯 BTTS (Oui)") and C["pink"] in line_starting(raw, "🎯 BTTS (Non)")
    for label in ("🚫 SUSPENDU", "🤕 BLESSÉS", "😭 ABSENT", "🏟️ COMPOSITION"):
        assert C["gold"] in line_starting(raw, label) and C["grey"] in line_starting(raw, label)
    plain = [ANSI.sub("", l) for l in raw]
    assert not any("MI-TEMPS" in l for l in plain)
    assert C["gold"] in line_starting(raw, "💰 COTE") and C["white"] in line_starting(raw, "💰 COTE")
    assert C["gold"] in line_starting(raw, "🔔 CORNERS") and C["teal"] in line_starting(raw, "🔔 CORNERS")
    assert C["gold"] in line_starting(raw, "🚨 CONSEILLER") and C["green"] in line_starting(raw, "🚨 CONSEILLER")
    assert C["gold"] in line_starting(raw, "🤖 STATUT")


def test_ev_color_follows_its_sign():
    negative = render_raw(make_markets({"home": 1.2, "draw": 6.0, "away": 12.0}))
    ev_line = line_starting(negative, "💎 EV")
    assert "-" in ANSI.sub("", ev_line) and C["red"] in ev_line
    positive = render_raw(make_markets({"home": 3.2, "draw": 3.5, "away": 3.0, "over_2_5": 2.4, "under_2_5": 1.6}))
    ev_text = ANSI.sub("", line_starting(positive, "💎 EV"))
    if "+" in ev_text:
        assert C["green"] in line_starting(positive, "💎 EV") or C["yellow"] in line_starting(positive, "💎 EV")


def test_status_color_matches_the_category():
    for odds in ({}, {"home": 1.9, "draw": 3.6, "away": 4.4}):
        for fallback in (False, True):
            line = line_starting(render_raw(make_markets(odds, fallback=fallback)), "🤖 STATUT")
            plain = ANSI.sub("", line)
            expected = C["green"] if "✅" in plain else (C["yellow"] if "⚠️" in plain else C["red"])
            assert expected in line


def test_plain_text_is_identical_with_and_without_color():
    odds = {"home": 1.9, "draw": 3.6, "away": 4.4}
    colored = render(make_markets(odds))
    os.environ["NO_COLOR"] = "1"
    try:
        raw = render_raw(make_markets(odds))
    finally:
        del os.environ["NO_COLOR"]
    assert not any("\x1b" in l for l in raw)
    assert raw == colored


def test_missing_values_are_grey_and_layout_is_unchanged():
    lines = render_raw(P._build_insufficient_output("Aucune donnée"))
    assert len(lines) == len(EXPECTED_PREFIXES)
    assert C["grey"] in line_starting(lines, "🤔 XG") and C["grey"] in line_starting(lines, "💰 COTE")
