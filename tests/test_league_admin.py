import os
import pickle
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]
import pandas as pd

import league_admin as L


def _read(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _write(path, obj):
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def _admin(leagues=None):
    cache = Path(tempfile.mkdtemp())
    for rel in ("stages/finalize", "stages/models", "stages/done", "stages/attempts", "footballdata"):
        (cache / rel).mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"competition_code": ["1", "1", "3", "3", "3", "94"], "x": range(6)})
    _write(cache / "historical.pkl", frame)
    for rel in ("models.pkl", "scaler.pkl", "weights.pkl", "stages/features.pkl", "stages/metadata.pkl",
                "stages/finalize/XGB.pkl", "stages/models/ml_XGB.pkl", "stages/done/train_xgb.done",
                "stages/attempts/train_xgb.json", "footballdata/mmz_2425_SP1.csv", "footballdata/mmz_2425_E0.csv"):
        (cache / rel).write_bytes(b"data")
    return cache, L.LeagueAdmin(cache, leagues or {1: "Premier League", 3: "La Liga", 94: "2. Bundesliga"}, _read, _write)


def test_add_league_persists_and_is_applied_by_config_loader():
    cache, admin = _admin()
    admin.add(777, "  Ligue   Test ")
    merged = L.apply_overrides({1: "Premier League"}, cache / L.OVERRIDES_NAME)
    assert merged == {1: "Premier League", 777: "Ligue Test"}
    for bad in ((1, "doublon"), (-4, "x"), (800, "   ")):
        try:
            admin.add(*bad)
            raise AssertionError("l'ajout invalide aurait dû échouer")
        except ValueError:
            pass


def test_remove_league_purges_history_artifacts_and_football_data_everywhere():
    cache, admin = _admin()
    report = admin.remove(3)
    assert report["rows_removed"] == 3
    assert set(_read(cache / "historical.pkl")["competition_code"]) == {"1", "94"}
    for rel in ("models.pkl", "scaler.pkl", "weights.pkl", "stages/features.pkl", "stages/metadata.pkl"):
        assert not (cache / rel).exists()
    for rel in ("stages/finalize", "stages/models", "stages/done", "stages/attempts"):
        assert (cache / rel).is_dir() and not any((cache / rel).iterdir())
    assert not (cache / "footballdata/mmz_2425_SP1.csv").exists()
    assert (cache / "footballdata/mmz_2425_E0.csv").exists()
    merged = L.apply_overrides({1: "a", 3: "b", 94: "c"}, cache / L.OVERRIDES_NAME)
    assert 3 not in merged and set(merged) == {1, 94}


def test_removing_an_added_league_leaves_no_trace_and_unknown_ids_are_refused():
    cache, admin = _admin()
    admin.add(555, "Temporaire")
    admin2 = L.LeagueAdmin(cache, {1: "a", 555: "Temporaire"}, _read, _write)
    admin2.remove(555)
    assert L.apply_overrides({1: "a"}, cache / L.OVERRIDES_NAME) == {1: "a"}
    try:
        admin2.remove(999)
        raise AssertionError("une ligue inconnue doit être refusée")
    except ValueError:
        pass


def test_config_excludes_removed_leagues_from_every_group():
    import config
    for ids in config.COMPETITION_GROUPS.values():
        assert all(int(i) in config.TOP_30_LEAGUES for i in ids)
