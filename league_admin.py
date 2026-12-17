import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("goangel.league_admin")

OVERRIDES_NAME: str = "league_overrides.json"


def _read_overrides(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {"added": {}, "removed": []}
    if not isinstance(data, dict):
        return {"added": {}, "removed": []}
    added = data.get("added", {})
    removed = data.get("removed", [])
    return {
        "added": {str(k): str(v) for k, v in added.items()} if isinstance(added, dict) else {},
        "removed": sorted({int(x) for x in removed if str(x).lstrip("-").isdigit()}) if isinstance(removed, list) else [],
    }


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def apply_overrides(base: Dict[int, str], path: Path) -> Dict[int, str]:
    data = _read_overrides(Path(path))
    leagues = {int(k): str(v) for k, v in base.items()}
    for lid in data["removed"]:
        leagues.pop(int(lid), None)
    for key, name in data["added"].items():
        if key.lstrip("-").isdigit():
            leagues[int(key)] = name
    return leagues


class LeagueAdmin:

    DERIVED_FILES: tuple = ("models.pkl", "scaler.pkl", "weights.pkl",
                            "stages/features.pkl", "stages/metadata.pkl")
    DERIVED_DIRS: tuple = ("stages/finalize", "stages/models", "stages/done",
                           "stages/attempts", "stages/pb_convergence")

    def __init__(self, cache_dir: Path, current_leagues: Dict[int, str],
                 read_pickle: Callable[[Path], Any], write_pickle: Callable[[Path, Any], None]):
        self.cache_dir = Path(cache_dir)
        self.current = dict(current_leagues)
        self.read_pickle = read_pickle
        self.write_pickle = write_pickle
        self.path = self.cache_dir / OVERRIDES_NAME

    def add(self, league_id: int, name: str) -> str:
        league_id = int(league_id)
        name = " ".join(str(name).split())
        if not name:
            raise ValueError("le nom de la ligue est obligatoire")
        if league_id <= 0:
            raise ValueError("l'identifiant doit être un entier positif")
        if league_id in self.current:
            raise ValueError(f"la ligue {league_id} existe déjà : {self.current[league_id]}")
        data = _read_overrides(self.path)
        data["added"][str(league_id)] = name
        data["removed"] = [x for x in data["removed"] if x != league_id]
        _write_json_atomic(self.path, data)
        return (f"Ligue {league_id} « {name} » ajoutée. Lancer prepare (historique + features) puis tous les stages "
                f"train_* / finalize_* : elle sera prédite dès que l'entraînement l'inclut.")

    def remove(self, league_id: int) -> Dict[str, Any]:
        league_id = int(league_id)
        if league_id not in self.current:
            raise ValueError(f"la ligue {league_id} n'est pas suivie")
        name = self.current[league_id]
        data = _read_overrides(self.path)
        if str(league_id) in data["added"]:
            del data["added"][str(league_id)]
        else:
            data["removed"] = sorted({*data["removed"], league_id})
        _write_json_atomic(self.path, data)
        report: Dict[str, Any] = {"id": league_id, "name": name, "rows_removed": 0,
                                  "files_removed": [], "footballdata_removed": 0}
        report["rows_removed"] = self._purge_history(league_id)
        report["files_removed"] = self._purge_derived()
        report["footballdata_removed"] = self._purge_footballdata(league_id)
        return report

    def _purge_history(self, league_id: int) -> int:
        path = self.cache_dir / "historical.pkl"
        if not path.exists():
            return 0
        frame = self.read_pickle(path)
        if not hasattr(frame, "columns") or "competition_code" not in frame.columns:
            return 0
        mask = frame["competition_code"].astype(str) == str(league_id)
        removed = int(mask.sum())
        if removed:
            self.write_pickle(path, frame[~mask].reset_index(drop=True))
        return removed

    def _purge_derived(self) -> List[str]:
        removed: List[str] = []
        for rel in self.DERIVED_FILES:
            target = self.cache_dir / rel
            if target.exists():
                target.unlink()
                removed.append(rel)
        for rel in self.DERIVED_DIRS:
            target = self.cache_dir / rel
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
                target.mkdir(parents=True, exist_ok=True)
                removed.append(rel + "/")
        return removed

    def _purge_footballdata(self, league_id: int) -> int:
        try:
            from footballdata import MMZ_CODES, NEW_CODES
        except Exception:
            return 0
        folder = self.cache_dir / "footballdata"
        if not folder.exists():
            return 0
        removed = 0
        key = str(league_id)
        if key in MMZ_CODES:
            for item in folder.glob(f"mmz_*_{MMZ_CODES[key]}.csv*"):
                item.unlink()
                removed += 1
        if key in NEW_CODES:
            country = NEW_CODES[key][0]
            shared = any(other != key and codes[0] == country and int(other) in self.current
                         for other, codes in NEW_CODES.items())
            if not shared:
                for item in folder.glob(f"new_{country}.csv*"):
                    item.unlink()
                    removed += 1
        return removed
