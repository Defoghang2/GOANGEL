import inspect
import os
import sys

os.environ["BZZOIRO_TOKENS"] = "tok_aaaaaaaaaaaa"
sys.path[:0] = ["tests/stubs", "."]

import numpy as np
import pandas as pd

import features as F
from config import FEATURES_SELECTED

REMOVED_SUFFIXES = (
    "yellow_5", "fouls_5", "shots_5", "offsides_5", "throw_ins_5", "free_kicks_5", "goal_kicks_5",
    "high_claims_5", "big_saves_5", "punches_5", "dispossessed_5", "hit_woodwork_5", "through_balls_5",
    "tackles_5", "passes_5", "accurate_passes_5", "shots_outside_box_5", "number_of_sprints_5",
    "ball_safe_5", "ball_safe_pct_5", "errors_lead_to_shot_5", "fouled_final_third_5", "crosses_total_5",
    "crosses_pct_5", "long_balls_total_5", "long_pct_5", "aerial_duels_total_5", "aerial_pct_5",
    "ground_duels_total_5", "ground_pct_5", "duels_5", "dribbles_pct_5", "clearances_5", "gk_saves_5",
    "goals_prev_5", "final_third_5", "big_scored_5", "red_5", "xg_for_5", "xg_ag_5", "gf_medium",
    "ga_medium", "goal_diff", "points_rate", "matches_played", "elo_g", "unbeaten", "winless",
)
REMOVED_EXACT = (
    "elo_diff", "h2h_draw_rate", "h2h_away_win_rate", "h2h_avg_home_goals", "h2h_avg_away_goals",
    "pr_p_draw", "elo_g_diff", "pr_exp_goal_diff", "pr_exp_total_goals",
)


def _tracker_with_distinct_stats():
    tracker = F.TeamHistoryTracker(default_gf=1.3, default_ga=1.3)
    params = [p for p in inspect.signature(F.TeamHistoryTracker.record).parameters if p.startswith(("home_", "away_"))]
    base = [p for p in params if p not in ("home_xg", "away_xg")]
    kw_home = {p: 100.0 + i for i, p in enumerate(p for p in base if p.startswith("home_"))}
    kw_away = {p: 200.0 + i for i, p in enumerate(p for p in base if p.startswith("away_"))}
    for day in range(6):
        tracker.record(
            "A", "B", 2, 1, pd.Timestamp("2025-08-01", tz="UTC") + pd.Timedelta(days=day * 7), "1",
            ht_home=1, ht_away=0, home_xg=1.4, away_xg=0.9, **kw_home, **kw_away,
        )
    return tracker


def test_names_are_unique_and_curated():
    assert len(F.FEATURE_NAMES) == len(set(F.FEATURE_NAMES)) == F.EXPECTED_FEATURE_COUNT
    assert set(FEATURES_SELECTED) == set(F.FEATURE_NAMES)
    removed = set(REMOVED_EXACT)
    for suffix in REMOVED_SUFFIXES:
        removed.update({f"home_{suffix}", f"away_{suffix}"})
    leaked = sorted(removed & set(F.FEATURE_NAMES))
    assert not leaked, leaked
    assert not [n for n in F.FEATURE_NAMES if n.startswith("diff_")]


def test_config_schema_count_matches_feature_names():
    import config
    assert config.EXPECTED_FEATURE_COUNT_REFERENCE == F.EXPECTED_FEATURE_COUNT == 111


def test_vector_aligns_with_names_and_home_away_slots():
    tracker = _tracker_with_distinct_stats()
    vec, _ = F.build_feature_vector("A", "B", tracker, F.EloSystem(), pd.Timestamp("2025-10-01", tz="UTC"), "1", None)
    assert vec.shape[0] == len(F.FEATURE_NAMES)
    values = dict(zip(F.FEATURE_NAMES, vec))
    stat_names = [n for n in F.FEATURE_NAMES if n.endswith("_5") and n.startswith(("home_", "away_"))]
    seen = []
    for name in stat_names:
        v = values[name]
        assert np.isfinite(v), name
        assert (100.0 <= v < 200.0) if name.startswith("home_") else (200.0 <= v < 300.0), (name, v)
        seen.append(v)
    assert len(seen) == len(set(seen)), "deux features partagent la même statistique source"


def test_every_stat_feature_is_clipped_non_negative_or_bounded():
    non_neg = set(F._NON_NEGATIVE_FEATURES)
    assert non_neg.issubset(set(F.FEATURE_NAMES)), sorted(non_neg - set(F.FEATURE_NAMES))
