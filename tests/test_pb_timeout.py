import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]
import numpy as np

import pb_convergence as pbc


class QuickModel:
    def __init__(self, gh, ga, th, ta, weights=None):
        self.n = len(gh)
        self.fitted = False

    def fit(self, minimizer_options=None):
        self.fitted = True


class SlowModel(QuickModel):
    def fit(self, minimizer_options=None):
        time.sleep(30)


class BrokenModel(QuickModel):
    def fit(self, minimizer_options=None):
        raise ValueError("pas de convergence")


def _data(n=400, teams=20):
    r = np.random.default_rng(0)
    h = r.integers(0, teams, n)
    a = (h + r.integers(1, teams, n)) % teams
    return list(r.poisson(1.4, n)), list(r.poisson(1.1, n)), [f"T{i}" for i in h], [f"T{i}" for i in a]


def test_fit_runs_in_a_child_process_and_returns_the_fitted_model():
    gh, ga, th, ta = _data()
    model = pbc.fit_in_subprocess(QuickModel(gh, ga, th, ta), {}, 30)
    assert model.fitted and model.n == len(gh)


def test_hung_fit_is_killed_at_the_deadline():
    gh, ga, th, ta = _data()
    start = time.monotonic()
    try:
        pbc.fit_in_subprocess(SlowModel(gh, ga, th, ta), {}, 2)
        raise AssertionError("le délai aurait dû être dépassé")
    except pbc.PBHardTimeout:
        pass
    assert time.monotonic() - start < 20


def test_child_errors_are_reported_without_hanging():
    gh, ga, th, ta = _data()
    try:
        pbc.fit_in_subprocess(BrokenModel(gh, ga, th, ta), {}, 30)
        raise AssertionError("l'erreur aurait dû remonter")
    except pbc.PBConvergenceError as exc:
        assert "pas de convergence" in str(exc)


def test_attempt_with_timeout_is_reported_incomplete_not_blocked():
    gh, ga, th, ta = _data(600)
    pbc.clear_pb_state("PoissonTimeoutProbe")
    pbc.PB_HARD_TIMEOUT_S = 2
    try:
        status, model, meta = pbc.fit_pb_attempt("PoissonTimeoutProbe", SlowModel, gh, ga, th, ta)
    finally:
        pbc.PB_HARD_TIMEOUT_S = 1800
        pbc.clear_pb_state("PoissonTimeoutProbe")
    assert status == "incomplete" and model is None and "interrompu" in meta["error"]


class RecordingModel(QuickModel):
    def __init__(self, gh, ga, th, ta, weights=None):
        super().__init__(gh, ga, th, ta, weights)
        self.teams = set(th) | set(ta)

    def fit(self, minimizer_options=None):
        self.fitted = True


def _run_recording_probe(core_only):
    import pickle
    import main as M
    r = np.random.default_rng(5)
    n = 3000
    clubs = [f"club{i}" for i in range(24)]
    nations = [f"nation{i}" for i in range(60)]
    comps, home, away = [], [], []
    for i in range(n):
        if i % 5 == 0:
            comps.append("31")
            h, a = r.choice(nations, 2, replace=False)
        elif i % 5 == 1:
            comps.append("39")
            h, a = r.choice(clubs, 2, replace=False)
        else:
            comps.append("1")
            h, a = r.choice(clubs, 2, replace=False)
        home.append(str(h))
        away.append(str(a))
    payload = {"X": np.zeros((n, 3)), "gh_all": list(r.poisson(1.4, n)), "ga_all": list(r.poisson(1.1, n)),
               "home_keys": home, "away_keys": away, "comps": comps, "dates": None}
    M._stage_load_features = lambda: payload
    M._PB_MODEL_CLASSES["RecordingProbe"] = RecordingModel
    pbc.clear_pb_state("RecordingProbe")
    if core_only:
        os.environ["GOANGEL_PB_CORE_ONLY"] = "1"
    else:
        os.environ.pop("GOANGEL_PB_CORE_ONLY", None)
    try:
        M._stage_train_pb_model("RecordingProbe")
        saved = pickle.loads((M.MODELS_DIR / "pb_RecordingProbe.pkl").read_bytes())["model"]
    finally:
        os.environ.pop("GOANGEL_PB_CORE_ONLY", None)
        pbc.clear_pb_state("RecordingProbe")
        (M.MODELS_DIR / "pb_RecordingProbe.pkl").unlink(missing_ok=True)
        M._PB_MODEL_CLASSES.pop("RecordingProbe", None)
    return saved, clubs, nations, n


def test_penaltyblog_models_see_every_training_match_and_team_by_default():
    saved, clubs, nations, n = _run_recording_probe(False)
    cut = int(n * 0.65)
    assert saved.n == min(cut, saved.n) and saved.n >= cut - 1
    assert set(clubs) <= saved.teams
    assert len(saved.teams & set(nations)) > 30


def test_core_only_mode_still_restricts_to_club_teams_when_requested():
    saved, clubs, nations, n = _run_recording_probe(True)
    assert saved.teams == set(clubs)
    assert saved.n > 0.75 * int(n * 0.65) * 0.8


def test_resource_interruption_refunds_the_pb_attempt_a_bounded_number_of_times():
    gh, ga, th, ta = _data(600)
    pbc.clear_pb_state("RefundProbe")
    pbc.PB_HARD_TIMEOUT_S = 1
    try:
        counts = []
        for _ in range(pbc.PB_MAX_REFUNDS + 2):
            status, model, meta = pbc.fit_pb_attempt("RefundProbe", SlowModel, gh, ga, th, ta)
            counts.append((pbc.get_pb_attempt("RefundProbe"), meta["attempt_refunded"]))
    finally:
        pbc.PB_HARD_TIMEOUT_S = 1800
        pbc.clear_pb_state("RefundProbe")
    assert [c for c, _ in counts[:pbc.PB_MAX_REFUNDS]] == [0] * pbc.PB_MAX_REFUNDS
    assert counts[pbc.PB_MAX_REFUNDS][1] is False and counts[pbc.PB_MAX_REFUNDS][0] == 1


def test_time_limits_grow_with_the_number_of_matches_and_never_shrink():
    small = pbc.scaled_time_limits(1000)
    large = pbc.scaled_time_limits(150000)
    assert small == (pbc.PB_FIT_TIME_BUDGET_S, pbc.PB_HARD_TIMEOUT_S)
    assert large[0] > small[0] and large[1] > small[1]
    assert large[1] <= max(pbc.PB_HARD_TIMEOUT_S, pbc.PB_TIME_CAP_S)


def test_first_attempt_excludes_no_match_and_no_team_even_with_many_minnows():
    r = np.random.default_rng(2)
    n = 4000
    th = [f"T{int(i)}" for i in r.integers(0, 1500, n)]
    ta = [f"T{int(i)}" for i in r.integers(0, 1500, n)]
    gh = [int(x) for x in r.poisson(1.4, n)]
    ga = [int(x) for x in r.poisson(1.1, n)]
    gh[0] = 12
    pbc.clear_pb_state("FullDataProbe")
    try:
        status, model, meta = pbc.fit_pb_attempt("FullDataProbe", QuickModel, gh, ga, th, ta)
    finally:
        pbc.clear_pb_state("FullDataProbe")
    assert status == "ok" and meta["attempt"] == 1
    assert meta["n_kept"] == n and meta["n_dropped"] == 0 and model.n == n
