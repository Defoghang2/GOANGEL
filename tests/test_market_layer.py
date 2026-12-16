import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

from betting import build_candidates, recommend
from footballdata import parse_mmz
from goangel_core import GoPreprocessor
from market_layer import CoherentScoreSolver, MarketLayerTrainer

NAMES = ["strength", "noise", "mkt_p_home", "mkt_p_draw", "mkt_p_away", "mkt_p_over_2_5", "mkt_p_over_1_5", "mkt_p_btts"]


def _world(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    lh, la = np.exp(0.35 + 0.3 * s), np.exp(0.15 - 0.3 * s)
    gh, ga = rng.poisson(lh), rng.poisson(la)
    y = np.where(gh > ga, 0, np.where(gh == ga, 1, 2))
    X = np.full((n, len(NAMES)), np.nan)
    X[:, 0], X[:, 1] = s, rng.normal(size=n)
    solver = CoherentScoreSolver()
    grid = np.linspace(s.min(), s.max(), 60)
    table = []
    for g in grid:
        m = solver.matrix(np.exp(0.35 + 0.3 * g), np.exp(0.15 - 0.3 * g), 0.0)
        table.append([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])
    truth = np.column_stack([np.interp(s, grid, np.array(table)[:, k]) for k in range(3)])
    X[:, 2:5] = truth
    return X, y, gh, ga, truth


def test_solver_reproduces_coherent_targets():
    solver = CoherentScoreSolver()
    m = solver.matrix(1.7, 1.1, -0.06)
    hda = [np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]
    goals = {"over15": m[solver.over15].sum(), "over25": m[solver.over25].sum(), "btts_yes": m[solver.btts].sum()}
    lh, la, _ = solver.solve(hda, goals, 2.6)
    assert abs(lh - 1.7) < 0.08 and abs(la - 1.1) < 0.08


def test_layer_fits_predicts_and_pickles():
    X, y, gh, ga, truth = _world()
    cuts = (3600, 4200, 5100)
    trainer = MarketLayerTrainer(NAMES)
    layer = trainer.fit(X, y, gh, ga, cuts, truth[4200:5100], truth[5100:])
    layer = pickle.loads(pickle.dumps(layer))
    p = layer.apply_hda(truth[0], {"home": 2.0, "draw": 3.4, "away": 3.8})
    assert abs(p.sum() - 1.0) < 1e-9
    goals = layer.goal_probs(X[:1], {"over_2_5": 1.9, "under_2_5": 1.9})
    assert goals["over25"] <= goals["over15"] and 0.0 < goals["btts_yes"] < 1.0
    assert abs(layer.base_rates["over_2_5"] + layer.base_rates["under_2_5"] - 1.0) < 1e-9


def test_constant_training_column_is_neutralised_at_inference():
    X = np.random.default_rng(0).normal(size=(100, 3))
    X[:, 2] = np.nan
    prep = GoPreprocessor().fit(X)
    assert prep.transform(np.array([[0.1, 0.2, 0.55]]))[0, 2] == 0.0


def test_unpriced_half_time_markets_are_not_recommended():
    p = [0.53, 0.28, 0.19]
    cands = build_candidates(p, "H", "A", 0.72, 0.47, 0.49, ht_hda=[0.38, 0.44, 0.18])
    assert not recommend(cands, p, {})["pick"]["key"].startswith("ht_")


def test_over_under_odds_are_parsed():
    csv = b"Date,HomeTeam,AwayTeam,FTHG,FTAG,PSH,PSD,PSA,P>2.5,P<2.5\n12/12/2025,A,B,2,1,2.0,3.4,3.8,1.9,1.95\n"
    row = parse_mmz(csv).iloc[0]
    assert row["over"] == 1.9 and row["under"] == 1.95
