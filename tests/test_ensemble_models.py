import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]
import numpy as np

from goangel_core import optimize_blend_weights, pb_hda_batch, shrink_to_retained
from intensity_models import CopulaModel, MonteCarloSimulator, SkellamModel


def _league(n=6000, teams=20, seed=3):
    rng = np.random.default_rng(seed)
    strength = np.linspace(-0.6, 0.6, teams)
    home = rng.integers(0, teams, n)
    away = (home + rng.integers(1, teams, n)) % teams
    gh = rng.poisson(np.exp(0.35 + strength[home] - strength[away]))
    ga = rng.poisson(np.exp(0.10 + strength[away] - strength[home]))
    names = np.array([f"T{i:02d}" for i in range(teams)])
    return gh, ga, names[home], names[away]


def test_intensity_models_depend_on_the_teams():
    gh, ga, th, ta = _league()
    dates = np.datetime64("2020-01-01") + np.arange(len(gh)) // 10
    for cls in (SkellamModel, CopulaModel, MonteCarloSimulator):
        model = pickle.loads(pickle.dumps(cls().fit(gh, ga, th, ta, dates)))
        strong = model.predict_proba_1x2("T19", "T00")
        weak = model.predict_proba_1x2("T00", "T19")
        assert abs(strong.sum() - 1.0) < 1e-9
        assert strong[0] > 0.7 and weak[0] < 0.15, (cls.__name__, strong, weak)
        P, ok = pb_hda_batch(model, ["T19", "inconnu"], ["T00", "T00"])
        assert ok.all()


def test_every_retained_model_keeps_a_weight():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    good = np.full((2000, 3), 0.25)
    good[np.arange(2000), y] = 0.5
    probas = {"good": good, **{f"weak{i}": np.full((2000, 3), 1.0 / 3.0) for i in range(22)}}
    optimal = optimize_blend_weights(probas, y)
    weights, share = shrink_to_retained(optimal, probas, y)
    assert len(weights) == 23 and min(weights.values()) >= 0.25 / 23 - 1e-9
    assert abs(sum(weights.values()) - 1.0) < 1e-9 and share >= 0.25


def test_build_line_identifies_the_running_code():
    import build_info
    line = build_info.build_line()
    assert "all-retained-v1" in line and "team-intensity-v1" in line and len(build_info.fingerprint()) == 10
