import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]
import numpy as np

import penaltyblog_method_patch as patch
from pb_convergence import apply_filter, min_matches_for_team_cap


def _world(n_core=40, n_minnows=3000, matches=6000, seed=0):
    rng = np.random.default_rng(seed)
    core = [f"C{i}" for i in range(n_core)]
    minnows = [f"M{i}" for i in range(n_minnows)]
    th, ta = [], []
    for _ in range(matches):
        th.append(core[rng.integers(n_core)])
        ta.append(core[rng.integers(n_core)] if rng.random() < 0.6 else minnows[rng.integers(n_minnows)])
    return th, ta


def test_team_cap_removes_minnows_but_keeps_core_teams():
    th, ta = _world()
    assert len(set(th) | set(ta)) > 1000
    floor = min_matches_for_team_cap(th, ta, 900)
    gh = list(np.ones(len(th), dtype=int))
    _, _, th_f, ta_f, _, n_kept = apply_filter(gh, gh, th, ta, floor, 100)
    teams = set(th_f) | set(ta_f)
    assert len(teams) <= 900 and n_kept > 0
    assert all(f"C{i}" in teams for i in range(40))


def test_cap_is_neutral_when_team_count_is_small():
    th, ta = _world(n_core=30, n_minnows=20, matches=500)
    assert min_matches_for_team_cap(th, ta, 900) == 0


def test_time_budget_stops_a_slow_objective_immediately():
    guarded = patch._guard(lambda x: float(np.sum(x)), time.monotonic() - 1.0)
    try:
        guarded(np.zeros(3))
    except patch.PBTimeBudgetExceeded:
        return
    raise AssertionError("le délai aurait dû interrompre l'appel")


def test_guard_leaves_non_callables_untouched():
    assert patch._guard("2-point", time.monotonic() + 100) == "2-point"
    assert patch._guard(None, time.monotonic() + 100) is None


def test_patched_cascade_gives_up_within_the_time_budget():
    import types
    base = types.ModuleType("penaltyblog.models.base_model")

    class BaseGoalsModel:
        def _fit(self, *args, **kwargs):
            raise AssertionError("l'original ne doit pas être appelé")

    base.BaseGoalsModel = BaseGoalsModel
    package = types.ModuleType("penaltyblog.models")
    package.__path__ = []
    package.base_model = base
    saved = {k: sys.modules.get(k) for k in ("penaltyblog.models", "penaltyblog.models.base_model")}
    sys.modules["penaltyblog.models"], sys.modules["penaltyblog.models.base_model"] = package, base
    patch._fit_time_budget = lambda: 0.4
    try:
        assert patch._patch_base_goals_model_fit()

        def slow_loss(x):
            time.sleep(0.01)
            return float(np.sum(np.square(x - 1.0)))

        started = time.monotonic()
        try:
            BaseGoalsModel()._fit(slow_loss, np.zeros(400), (), None, None)
        except ValueError:
            pass
        else:
            raise AssertionError("l'ajustement lent aurait dû être abandonné")
        assert time.monotonic() - started < 20.0
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


_SEEN = {}


class Recorder:
    def __init__(self, gh, ga, th, ta, weights=None):
        _SEEN["teams"] = len(set(th) | set(ta))
        _SEEN["matches"] = len(gh)

    def fit(self, minimizer_options=None):
        return self


def test_fit_pb_attempt_receives_at_most_the_team_cap_when_a_cap_is_configured():
    import pb_convergence
    from pb_convergence import clear_pb_state, fit_pb_attempt
    seen = _SEEN
    previous = pb_convergence.PB_MAX_TEAMS
    pb_convergence.PB_MAX_TEAMS = 900
    try:
        th, ta = _world(n_core=40, n_minnows=3000, matches=9000, seed=2)
        gh = list(np.random.default_rng(1).poisson(1.4, len(th)))
        ga = list(np.random.default_rng(2).poisson(1.1, len(th)))
        clear_pb_state("RecorderModel")
        status, model, meta = fit_pb_attempt("RecorderModel", Recorder, gh, ga, th, ta)
        assert status == "ok" and seen["teams"] <= 900 < len(set(th) | set(ta))
        assert meta["n_teams_kept"] == seen["teams"] and seen["matches"] >= 100
    finally:
        pb_convergence.PB_MAX_TEAMS = previous
        clear_pb_state("RecorderModel")


def test_no_team_cap_by_default_so_every_team_reaches_the_model():
    import pb_convergence
    from pb_convergence import clear_pb_state, fit_pb_attempt
    seen = _SEEN
    assert pb_convergence.PB_MAX_TEAMS == 0
    th, ta = _world(n_core=40, n_minnows=3000, matches=9000, seed=2)
    gh = list(np.random.default_rng(1).poisson(1.4, len(th)))
    ga = list(np.random.default_rng(2).poisson(1.1, len(th)))
    clear_pb_state("RecorderModel")
    try:
        status, model, meta = fit_pb_attempt("RecorderModel", Recorder, gh, ga, th, ta)
    finally:
        clear_pb_state("RecorderModel")
    assert status == "ok" and seen["teams"] == len(set(th) | set(ta)) and meta["n_dropped"] == 0
