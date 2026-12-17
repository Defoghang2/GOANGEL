import os
import pickle
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
os.environ.setdefault("GOANGEL_CACHE_DIR", tempfile.mkdtemp())
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]
import numpy as np

import main
import finalize_split


class _Grid:
    def __init__(self, p):
        self.home_draw_away = p


class _FakeModel:
    def __init__(self, teams):
        self.teams = set(teams)

    def predict(self, home, away):
        if home not in self.teams or away not in self.teams:
            raise ValueError("équipe inconnue")
        strength = (hash(home) % 7 - hash(away) % 7) / 40.0
        p = np.array([0.40 + strength, 0.28, 0.32 - strength])
        return _Grid(list(p / p.sum()))


def _splits(unseen_share, n_train=900, n_part=500, seed=0):
    r = np.random.default_rng(seed)
    known = [f"T{i}" for i in range(12)]
    new = [f"U{i}" for i in range(8)]

    def part(n):
        h, a = [], []
        for _ in range(n):
            pool = new if r.random() < unseen_share else known
            x, y = r.choice(pool, 2, replace=False)
            h.append(str(x))
            a.append(str(y))
        return h, a

    train_home, train_away = [], []
    for _ in range(n_train):
        x, y = r.choice(known, 2, replace=False)
        train_home.append(str(x))
        train_away.append(str(y))
    sp = {"y_train": r.integers(0, 3, n_train), "hk_train": train_home, "ak_train": train_away, "selection_id": "t"}
    for name in ("calib", "val", "test"):
        h, a = part(n_part)
        sp[f"hk_{name}"], sp[f"ak_{name}"] = h, a
        sp[f"y_{name}"] = r.integers(0, 3, n_part)
    return sp, known


def _run(class_name, unseen_share):
    sp, known = _splits(unseen_share)
    main._build_splits = lambda: sp
    main.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (main.MODELS_DIR / f"pb_{class_name}.pkl").write_bytes(pickle.dumps({"model": _FakeModel(known), "type": class_name}))
    finalize_split.partial_path(class_name).unlink(missing_ok=True)
    main._partial_is_current = lambda path: False
    main._finalize_pb_one(class_name)
    return finalize_split.list_partials()[class_name]


def test_unseen_teams_do_not_exclude_a_healthy_penaltyblog_model():
    partial = _run("ProbeHealthy", 0.30)
    assert not partial.get("skipped"), partial
    assert partial["P_val"].shape == (500, 3) and np.isfinite(partial["val_ll"])


def test_a_model_that_fails_on_known_teams_is_excluded_with_a_readable_reason():
    sp, known = _splits(0.0)
    main._build_splits = lambda: sp
    (main.MODELS_DIR / "pb_ProbeBroken.pkl").write_bytes(pickle.dumps({"model": _FakeModel(known[:3]), "type": "x"}))
    finalize_split.partial_path("ProbeBroken").unlink(missing_ok=True)
    main._partial_is_current = lambda path: False
    main._finalize_pb_one("ProbeBroken")
    partial = finalize_split.list_partials()["ProbeBroken"]
    assert partial["skipped"] and "couverture" in partial["detail"]
