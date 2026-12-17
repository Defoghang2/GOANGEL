import json
import logging
import os
import pickle
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from config import CACHE_DIR as _CONFIG_CACHE_DIR
    _CACHE_DIR: Path = Path(_CONFIG_CACHE_DIR)
except Exception:
    _CACHE_DIR = Path("./cache")


logger = logging.getLogger("goangel.pb_convergence")


__all__ = [
    "PBConvergenceError",
    "PBIncompleteError",
    "PBValidationError",
    "PBResourceInterruption",
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_MAX_GOALS_FILTER",
    "DEFAULT_HALF_LIFE",
    "DEFAULT_HALF_LIFE_SOFT",
    "MIN_MATCHES_HARD_FLOOR",
    "MAX_GOALS_CEILING",
    "MIN_MATCHES_CEILING",
    "PB_MAX_ATTEMPTS",
    "PB_MAX_GOALS_FILTER",
    "PB_HALF_LIFE_DEFAULT",
    "PB_HALF_LIFE_SOFT",
    "PB_MIN_MATCHES_HARD_FLOOR",
    "FILTER_PLAN",
    "get_pb_attempt",
    "increment_pb_attempt",
    "refund_pb_attempt",
    "scaled_time_limits",
    "reset_pb_attempt",
    "resolve_filter",
    "get_best_filter",
    "update_best_filter",
    "save_checkpoint",
    "load_checkpoint",
    "clear_checkpoints",
    "clear_pb_state",
    "compute_time_weights",
    "validate_pb_inputs",
    "apply_filter",
    "fit_pb_attempt",
    "get_pb_status",
    "list_pb_status",
    "get_pb_runtime_config",
    "get_pb_filter_for_attempt",
]


class PBConvergenceError(Exception):
    pass


class PBIncompleteError(PBConvergenceError):
    pass


class PBValidationError(PBConvergenceError):
    pass


class PBResourceInterruption(PBConvergenceError):
    pass


_SCHEMA_VERSION: str = "goangel-pb-convergence-1.0"
_LOCK: threading.RLock = threading.RLock()
_DAYS_PER_SECOND: float = 86400.0
_MAX_HISTORY_ENTRIES: int = 50
_MAX_CHECKPOINTS_KEPT: int = 3
_MIN_WEIGHT: float = 1e-8
_MAX_WEIGHT: float = 1e6

DEFAULT_MAX_ATTEMPTS: int = 15
DEFAULT_MAX_GOALS_FILTER: int = 8
DEFAULT_HALF_LIFE: float = 180.0
DEFAULT_HALF_LIFE_SOFT: float = 365.0
MIN_MATCHES_HARD_FLOOR: int = 100
MAX_GOALS_CEILING: int = 200
MIN_MATCHES_CEILING: int = 200


FILTER_PLAN: Dict[int, Dict[str, Any]] = {
    1:  {"min_matches": 0,  "max_goals": 100, "half_life": 180.0},
    2:  {"min_matches": 0,  "max_goals": 8,   "half_life": 180.0},
    3:  {"min_matches": 4,  "max_goals": 8,   "half_life": 365.0},
    4:  {"min_matches": 6,  "max_goals": 8,   "half_life": 365.0},
    5:  {"min_matches": 8,  "max_goals": 8,   "half_life": 365.0},
    6:  {"min_matches": 10, "max_goals": 8,   "half_life": 365.0},
    7:  {"min_matches": 12, "max_goals": 8,   "half_life": 365.0},
    8:  {"min_matches": 15, "max_goals": 8,   "half_life": 365.0},
    15: {"min_matches": 20, "max_goals": 8,   "half_life": 365.0},
}


def _load_pb_const(name: str, default: Any) -> Any:
    try:
        import config as _cfg
        return getattr(_cfg, name, default)
    except Exception:
        return default


PB_MAX_ATTEMPTS: int = int(_load_pb_const("PB_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS))
PB_MAX_GOALS_FILTER: int = int(_load_pb_const("PB_MAX_GOALS_FILTER", DEFAULT_MAX_GOALS_FILTER))
PB_HALF_LIFE_DEFAULT: float = float(_load_pb_const("PB_HALF_LIFE_DEFAULT", DEFAULT_HALF_LIFE))
PB_HALF_LIFE_SOFT: float = float(_load_pb_const("PB_HALF_LIFE_SOFT", DEFAULT_HALF_LIFE_SOFT))
PB_MIN_MATCHES_HARD_FLOOR: int = int(_load_pb_const("PB_MIN_MATCHES_HARD_FLOOR", MIN_MATCHES_HARD_FLOOR))


def _env_number(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        return float(default)


PB_MAX_TEAMS: int = int(_env_number("GOANGEL_PB_MAX_TEAMS", _load_pb_const("PB_MAX_TEAMS", 0)))
PB_FIT_TIME_BUDGET_S: float = _env_number("GOANGEL_PB_FIT_TIME_BUDGET_S", _load_pb_const("PB_FIT_TIME_BUDGET_S", 1500.0))
PB_HARD_TIMEOUT_S: float = float(_load_pb_const("PB_HARD_TIMEOUT_S", 1800))
PB_TIME_REF_ROWS: int = max(1, int(_env_number("GOANGEL_PB_TIME_REF_ROWS", 20000)))
PB_TIME_CAP_S: float = _env_number("GOANGEL_PB_TIME_CAP_S", 19000.0)
PB_MAX_REFUNDS: int = int(_env_number("GOANGEL_PB_MAX_REFUNDS", 3))
ACTIVE_BUDGET_ENV: str = "GOANGEL_PB_ACTIVE_BUDGET_S"
PB_WEIGHT_MIN: float = float(_load_pb_const("PB_WEIGHT_MIN", _MIN_WEIGHT))
PB_WEIGHT_MAX: float = float(_load_pb_const("PB_WEIGHT_MAX", _MAX_WEIGHT))
PB_HISTORY_MAX_ENTRIES: int = int(_load_pb_const("PB_HISTORY_MAX_ENTRIES", _MAX_HISTORY_ENTRIES))
PB_CHECKPOINTS_KEPT: int = int(_load_pb_const("PB_CHECKPOINTS_KEPT", _MAX_CHECKPOINTS_KEPT))


_PB_ROOT: Path = _CACHE_DIR / "stages" / "pb_convergence"
_ATTEMPT_DIR: Path = _PB_ROOT / "attempts"
_CKPT_DIR: Path = _PB_ROOT / "checkpoints"
_FILTER_DIR: Path = _PB_ROOT / "best_filters"
_META_DIR: Path = _PB_ROOT / "meta"


def _ensure_dirs() -> None:
    for d in (_PB_ROOT, _ATTEMPT_DIR, _CKPT_DIR, _FILTER_DIR, _META_DIR):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("mkdir %s échoué : %s", d, exc)


_ensure_dirs()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Any) -> None:
    data = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
    _atomic_write_bytes(path, data)


def _atomic_write_pickle(path: Path, payload: Any) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    _atomic_write_bytes(path, data)


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        logger.warning("JSON illisible %s : %s", path, exc)
        return None
    if not isinstance(data, dict):
        return None
    return data


def _safe_read_pickle(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        logger.warning("Pickle illisible %s : %s", path, exc)
        return None


def _sanitize_class_name(class_name: Any) -> str:
    if not isinstance(class_name, str):
        raise PBValidationError("class_name doit être une chaîne non vide")
    stripped = class_name.strip()
    if not stripped:
        raise PBValidationError("class_name vide")
    cleaned = "".join(ch for ch in stripped if ch.isalnum() or ch in ("_", "-"))
    if not cleaned:
        raise PBValidationError("class_name ne contient aucun caractère valide")
    return cleaned


def _attempt_file(class_name: str) -> Path:
    return _ATTEMPT_DIR / f"{_sanitize_class_name(class_name)}.json"


def _filter_file(class_name: str) -> Path:
    return _FILTER_DIR / f"{_sanitize_class_name(class_name)}.json"


def _meta_file(class_name: str) -> Path:
    return _META_DIR / f"{_sanitize_class_name(class_name)}.json"


def _ckpt_dir(class_name: str) -> Path:
    d = _CKPT_DIR / _sanitize_class_name(class_name)
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("mkdir %s échoué : %s", d, exc)
    return d


def _ckpt_path(class_name: str, attempt: int) -> Path:
    return _ckpt_dir(class_name) / f"attempt_{int(attempt):02d}.pkl"


def _empty_attempt_state(class_name: str) -> Dict[str, Any]:
    return {
        "schema": _SCHEMA_VERSION,
        "class": class_name,
        "count": 0,
        "history": [],
    }


def _validate_attempt_state(state: Any, class_name: str) -> Dict[str, Any]:
    if not isinstance(state, dict):
        return _empty_attempt_state(class_name)
    if state.get("class") != class_name:
        return _empty_attempt_state(class_name)
    count_raw = state.get("count", 0)
    try:
        count = int(count_raw)
    except (TypeError, ValueError):
        count = 0
    if count < 0:
        count = 0
    history_raw = state.get("history", [])
    clean_history: List[Dict[str, Any]] = []
    if isinstance(history_raw, list):
        for entry in history_raw[-PB_HISTORY_MAX_ENTRIES:]:
            if isinstance(entry, dict):
                clean_history.append(entry)
    out: Dict[str, Any] = {
        "schema": _SCHEMA_VERSION,
        "class": class_name,
        "count": count,
        "history": clean_history,
    }
    try:
        out["refunds"] = max(0, int(state.get("refunds", 0)))
    except (TypeError, ValueError):
        out["refunds"] = 0
    return out


def get_pb_attempt(class_name: str) -> int:
    with _LOCK:
        state = _safe_read_json(_attempt_file(class_name))
        state = _validate_attempt_state(state, class_name)
        return int(state["count"])


def increment_pb_attempt(class_name: str, meta: Optional[Dict[str, Any]] = None) -> int:
    with _LOCK:
        state = _safe_read_json(_attempt_file(class_name))
        state = _validate_attempt_state(state, class_name)
        state["count"] = int(state["count"]) + 1
        entry: Dict[str, Any] = {
            "attempt": int(state["count"]),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if isinstance(meta, dict):
            for k, v in meta.items():
                entry[str(k)] = v
        history = list(state.get("history", []))
        history.append(entry)
        state["history"] = history[-PB_HISTORY_MAX_ENTRIES:]
        try:
            _atomic_write_json(_attempt_file(class_name), state)
        except Exception as exc:
            logger.error("Écriture attempt state %s échouée : %s", class_name, exc)
        return int(state["count"])


def refund_pb_attempt(class_name: str) -> bool:
    with _LOCK:
        state = _safe_read_json(_attempt_file(class_name))
        state = _validate_attempt_state(state, class_name)
        refunds = int(state.get("refunds", 0))
        if refunds >= PB_MAX_REFUNDS or int(state["count"]) < 1:
            return False
        state["count"] = int(state["count"]) - 1
        state["history"] = list(state.get("history", []))[:-1]
        state["refunds"] = refunds + 1
        try:
            _atomic_write_json(_attempt_file(class_name), state)
        except Exception as exc:
            logger.error("Restitution attempt %s échouée : %s", class_name, exc)
            return False
        return True


def scaled_time_limits(n_rows: int) -> Tuple[float, float]:
    factor = max(1.0, float(n_rows) / float(PB_TIME_REF_ROWS))
    budget = min(PB_FIT_TIME_BUDGET_S * factor, max(PB_FIT_TIME_BUDGET_S, PB_TIME_CAP_S - 300.0))
    hard = min(PB_HARD_TIMEOUT_S * factor, max(PB_HARD_TIMEOUT_S, PB_TIME_CAP_S))
    return float(budget), float(hard)


def reset_pb_attempt(class_name: str) -> None:
    with _LOCK:
        try:
            p = _attempt_file(class_name)
            if p.exists():
                p.unlink()
        except OSError as exc:
            logger.warning("Reset attempt %s échoué : %s", class_name, exc)


def _validate_filter_spec(spec: Any) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        raise PBValidationError("spec filtre doit être un dict")
    mm_raw = spec.get("min_matches", 0)
    mg_raw = spec.get("max_goals", 100)
    hl_raw = spec.get("half_life", PB_HALF_LIFE_DEFAULT)
    try:
        mm = int(mm_raw)
    except (TypeError, ValueError):
        mm = 0
    try:
        mg = int(mg_raw)
    except (TypeError, ValueError):
        mg = 100
    try:
        hl = float(hl_raw)
    except (TypeError, ValueError):
        hl = PB_HALF_LIFE_DEFAULT
    mm = max(0, min(mm, MIN_MATCHES_CEILING))
    mg = max(1, min(mg, MAX_GOALS_CEILING))
    if not np.isfinite(hl) or hl <= 0:
        hl = PB_HALF_LIFE_DEFAULT
    return {"min_matches": mm, "max_goals": mg, "half_life": hl}


def resolve_filter(
    attempt: int,
    best_so_far: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    try:
        a = int(attempt)
    except (TypeError, ValueError):
        a = 1
    if a < 1:
        a = 1
    if a in FILTER_PLAN:
        return _validate_filter_spec(FILTER_PLAN[a])
    if best_so_far is not None and a < PB_MAX_ATTEMPTS:
        try:
            return _validate_filter_spec(best_so_far)
        except PBValidationError:
            pass
    last_key = max(FILTER_PLAN.keys())
    return _validate_filter_spec(FILTER_PLAN[last_key])


def get_best_filter(class_name: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        data = _safe_read_json(_filter_file(class_name))
        if not isinstance(data, dict):
            return None
        spec = data.get("filter")
        n_raw = data.get("n_kept", 0)
        try:
            n_kept = int(n_raw)
        except (TypeError, ValueError):
            n_kept = 0
        if n_kept < 0:
            n_kept = 0
        try:
            spec_v = _validate_filter_spec(spec)
        except PBValidationError:
            return None
        spec_v["n_kept"] = n_kept
        return spec_v


def update_best_filter(class_name: str, filt: Dict[str, Any], n_kept: int) -> None:
    try:
        filt_v = _validate_filter_spec(filt)
    except PBValidationError:
        return
    try:
        n_kept_i = int(n_kept)
    except (TypeError, ValueError):
        return
    if n_kept_i < 0:
        return
    with _LOCK:
        current = get_best_filter(class_name)
        if current is not None:
            try:
                current_n = int(current.get("n_kept", 0))
            except (TypeError, ValueError):
                current_n = 0
            if current_n >= n_kept_i:
                return
        payload = {
            "schema": _SCHEMA_VERSION,
            "class": class_name,
            "filter": filt_v,
            "n_kept": n_kept_i,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        try:
            _atomic_write_json(_filter_file(class_name), payload)
        except Exception as exc:
            logger.warning("Best filter save %s échoué : %s", class_name, exc)


def _prune_checkpoints(class_name: str) -> None:
    d = _ckpt_dir(class_name)
    try:
        entries = sorted(d.glob("attempt_*.pkl"))
    except OSError:
        return
    if len(entries) <= PB_CHECKPOINTS_KEPT:
        return
    for old in entries[:-PB_CHECKPOINTS_KEPT]:
        try:
            old.unlink()
        except OSError:
            pass


def save_checkpoint(
    class_name: str,
    attempt: int,
    state: Dict[str, Any],
) -> Optional[Path]:
    try:
        a = int(attempt)
    except (TypeError, ValueError):
        return None
    payload = {
        "schema": _SCHEMA_VERSION,
        "class": class_name,
        "attempt": a,
        "state": state,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    p = _ckpt_path(class_name, a)
    try:
        _atomic_write_pickle(p, payload)
    except Exception as exc:
        logger.warning("Checkpoint save %s échoué : %s", p, exc)
        return None
    _prune_checkpoints(class_name)
    return p


def load_checkpoint(class_name: str, attempt: int) -> Optional[Dict[str, Any]]:
    try:
        a = int(attempt)
    except (TypeError, ValueError):
        return None
    p = _ckpt_path(class_name, a)
    data = _safe_read_pickle(p)
    if not isinstance(data, dict):
        return None
    if data.get("class") != class_name:
        return None
    return data


def clear_checkpoints(class_name: str) -> None:
    d = _ckpt_dir(class_name)
    try:
        for p in d.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
    except OSError:
        pass


def clear_pb_state(class_name: Optional[str] = None) -> None:
    if class_name is None:
        for d in (_ATTEMPT_DIR, _CKPT_DIR, _FILTER_DIR, _META_DIR):
            try:
                for p in d.rglob("*"):
                    if p.is_file():
                        try:
                            p.unlink()
                        except OSError:
                            pass
            except OSError:
                pass
        return
    with _LOCK:
        for p in (_attempt_file(class_name), _filter_file(class_name), _meta_file(class_name)):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        clear_checkpoints(class_name)


def compute_time_weights(
    dates: Optional[List[Any]],
    half_life_days: float,
) -> Optional[np.ndarray]:
    if dates is None:
        return None
    n = len(dates)
    if n == 0:
        return None
    try:
        hl = float(half_life_days)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(hl) or hl <= 0:
        return None
    try:
        parsed = pd.to_datetime(pd.Series(list(dates), dtype="object"), errors="coerce", utc=True)
    except Exception:
        return None
    valid_mask = parsed.notna().to_numpy()
    if not valid_mask.any():
        return None
    ref = parsed[valid_mask].max()
    delta_days = ((ref - parsed).dt.total_seconds() / _DAYS_PER_SECOND).to_numpy(dtype=np.float64, na_value=np.nan)
    delta_days = np.where(np.isfinite(delta_days), np.maximum(delta_days, 0.0), 0.0)
    xi = float(np.log(2.0) / hl)
    with np.errstate(over="ignore", under="ignore"):
        w = np.exp(-xi * delta_days)
    w = np.where(valid_mask, w, 1.0)
    w = np.where(np.isfinite(w), w, 0.0)
    mean_w = float(w.mean())
    if mean_w <= 0.0 or not np.isfinite(mean_w):
        return None
    w = w / mean_w
    return np.clip(w, PB_WEIGHT_MIN, PB_WEIGHT_MAX)


def validate_pb_inputs(
    gh: List[int],
    ga: List[int],
    th: List[str],
    ta: List[str],
) -> None:
    if not isinstance(gh, list) or not isinstance(ga, list):
        raise PBValidationError("gh et ga doivent être des listes")
    if not isinstance(th, list) or not isinstance(ta, list):
        raise PBValidationError("th et ta doivent être des listes")
    n = len(gh)
    if n == 0:
        raise PBValidationError("aucun match fourni")
    if not (len(ga) == len(th) == len(ta) == n):
        raise PBValidationError("longueurs gh/ga/th/ta incohérentes")
    for i in range(n):
        if not isinstance(th[i], str) or not th[i]:
            raise PBValidationError(f"th[{i}] invalide")
        if not isinstance(ta[i], str) or not ta[i]:
            raise PBValidationError(f"ta[{i}] invalide")
        if not isinstance(gh[i], (int, np.integer)) or gh[i] < 0:
            raise PBValidationError(f"gh[{i}] invalide")
        if not isinstance(ga[i], (int, np.integer)) or ga[i] < 0:
            raise PBValidationError(f"ga[{i}] invalide")


def min_matches_for_team_cap(th: List[str], ta: List[str], max_teams: int) -> int:
    if max_teams is None or int(max_teams) <= 0:
        return 0
    counts: Dict[str, int] = {}
    for team in list(th) + list(ta):
        counts[team] = counts.get(team, 0) + 1
    if len(counts) <= max_teams:
        return 0
    threshold = sorted(counts.values(), reverse=True)[max_teams - 1]
    while sum(1 for c in counts.values() if c >= threshold) > max_teams:
        threshold += 1
    return int(min(threshold, MIN_MATCHES_CEILING))


def apply_filter(
    gh: List[int],
    ga: List[int],
    th: List[str],
    ta: List[str],
    min_matches: int = 0,
    max_goals: int = 100,
) -> Tuple[List[int], List[int], List[str], List[str], List[int], int]:
    n = len(gh)
    if n == 0:
        return [], [], [], [], [], 0
    if not (len(ga) == len(th) == len(ta) == n):
        raise PBValidationError("apply_filter : longueurs incohérentes")
    try:
        mm = int(min_matches)
    except (TypeError, ValueError):
        mm = 0
    try:
        mg = int(max_goals)
    except (TypeError, ValueError):
        mg = 100
    mm = max(0, min(mm, MIN_MATCHES_CEILING))
    mg = max(1, min(mg, MAX_GOALS_CEILING))
    counts: Dict[str, int] = {}
    for h in th:
        counts[h] = counts.get(h, 0) + 1
    for a in ta:
        counts[a] = counts.get(a, 0) + 1
    keep: List[int] = []
    for i in range(n):
        try:
            gh_i = int(gh[i])
            ga_i = int(ga[i])
        except (TypeError, ValueError):
            continue
        if gh_i < 0 or ga_i < 0:
            continue
        if gh_i > mg or ga_i > mg:
            continue
        if mm > 0:
            if counts.get(th[i], 0) < mm:
                continue
            if counts.get(ta[i], 0) < mm:
                continue
        keep.append(i)
    gh_f = [int(gh[i]) for i in keep]
    ga_f = [int(ga[i]) for i in keep]
    th_f = [th[i] for i in keep]
    ta_f = [ta[i] for i in keep]
    return gh_f, ga_f, th_f, ta_f, keep, len(keep)


def _extract_dates_for_kept(
    dates: Optional[List[Any]],
    keep_idx: List[int],
    total: int,
) -> Optional[List[Any]]:
    if dates is None:
        return None
    if not isinstance(dates, list):
        return None
    if len(dates) == total:
        return [dates[i] for i in keep_idx]
    if len(dates) == len(keep_idx):
        return list(dates)
    return None


class PBHardTimeout(Exception):
    pass


def fit_in_subprocess(model: Any, options: Dict[str, Any], timeout_s: float) -> Any:
    import multiprocessing

    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)

    def worker(connection: Any) -> None:
        try:
            model.fit(minimizer_options=options)
            connection.send_bytes(pickle.dumps(("ok", model), protocol=pickle.HIGHEST_PROTOCOL))
        except BaseException as exc:
            connection.send_bytes(pickle.dumps(("error", f"{type(exc).__name__}: {exc}")))
        finally:
            connection.close()

    process = context.Process(target=worker, args=(sender,), daemon=True)
    process.start()
    sender.close()
    outcome: Tuple[str, Any] = ("timeout", None)
    try:
        if receiver.poll(timeout_s):
            try:
                outcome = pickle.loads(receiver.recv_bytes())
            except EOFError:
                outcome = ("error", "processus d'ajustement interrompu")
    finally:
        if process.is_alive():
            process.kill()
        process.join(10)
        receiver.close()
    status, value = outcome
    if status == "ok":
        return value
    if status == "timeout":
        raise PBHardTimeout(f"ajustement interrompu après {int(timeout_s)} s")
    raise PBConvergenceError(str(value))


def fit_pb_attempt(
    class_name: str,
    model_class: Any,
    gh: List[int],
    ga: List[int],
    th: List[str],
    ta: List[str],
    dates: Optional[List[Any]] = None,
    minimizer_options: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Any, Dict[str, Any]]:
    start_ts = time.monotonic()
    validate_pb_inputs(gh, ga, th, ta)

    attempt = increment_pb_attempt(class_name)
    best = get_best_filter(class_name)
    best_spec: Optional[Dict[str, Any]] = None
    if isinstance(best, dict):
        best_spec = {
            "min_matches": best.get("min_matches", 0),
            "max_goals": best.get("max_goals", 100),
            "half_life": best.get("half_life", PB_HALF_LIFE_DEFAULT),
        }
    filt = dict(resolve_filter(attempt, best_spec))
    cap_mm = min_matches_for_team_cap(th, ta, PB_MAX_TEAMS)
    mm = max(int(filt["min_matches"]), cap_mm)
    filt["min_matches"] = mm
    mg = int(filt["max_goals"])
    hl = float(filt["half_life"])

    gh_f, ga_f, th_f, ta_f, keep_idx, n_kept = apply_filter(
        gh, ga, th, ta, mm, mg,
    )

    meta: Dict[str, Any] = {
        "class": class_name,
        "attempt": attempt,
        "filter": dict(filt),
        "n_input": int(len(gh)),
        "n_dropped": int(len(gh) - n_kept),
        "n_kept": int(n_kept),
        "n_teams_kept": int(len(set(th_f) | set(ta_f))),
        "team_cap": int(PB_MAX_TEAMS),
        "ts": datetime.now(timezone.utc).isoformat(),
    }

    if n_kept < PB_MIN_MATCHES_HARD_FLOOR:
        msg = f"filtre trop strict : {n_kept} < {PB_MIN_MATCHES_HARD_FLOOR}"
        meta["error"] = msg
        meta["status"] = "incomplete"
        meta["duration_s"] = float(time.monotonic() - start_ts)
        save_checkpoint(class_name, attempt, {"meta": meta, "status": "incomplete"})
        logger.warning("%s : %s", class_name, msg)
        return "incomplete", None, meta

    dates_f = _extract_dates_for_kept(dates, keep_idx, len(gh))
    weights = compute_time_weights(dates_f, hl)
    meta["weights_applied"] = weights is not None
    if weights is not None:
        meta["half_life"] = float(hl)
        meta["weights_mean"] = float(np.mean(weights))
        meta["weights_max"] = float(np.max(weights))
        meta["weights_min"] = float(np.min(weights))

    def _instantiate():
        if weights is not None:
            try:
                return model_class(gh_f, ga_f, th_f, ta_f, weights=weights)
            except TypeError:
                pass
            except Exception as exc:
                logger.debug(
                    "%s : weights rejetés (%s), fallback sans poids",
                    class_name, exc,
                )
        return model_class(gh_f, ga_f, th_f, ta_f)


    try:
        m = _instantiate()
        opts: Dict[str, Any] = {"maxiter": 5000}
        if isinstance(minimizer_options, dict):
            for k, v in minimizer_options.items():
                opts[str(k)] = v
        budget_s, hard_s = scaled_time_limits(n_kept)
        meta["time_budget_s"] = float(budget_s)
        meta["hard_timeout_s"] = float(hard_s)
        os.environ[ACTIVE_BUDGET_ENV] = repr(float(budget_s))
        try:
            m = fit_in_subprocess(m, opts, hard_s)
        finally:
            os.environ.pop(ACTIVE_BUDGET_ENV, None)
        meta["status"] = "ok"
        meta["optimizer"] = "auto-slsqp-trust"
        meta["duration_s"] = float(time.monotonic() - start_ts)
        meta["minimizer_options"] = dict(opts)
        update_best_filter(class_name, filt, n_kept)
        save_checkpoint(class_name, attempt, {"meta": meta, "status": "ok"})
        return "ok", m, meta
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        meta["error"] = msg
        meta["status"] = "incomplete"
        meta["duration_s"] = float(time.monotonic() - start_ts)
        resource_failure = isinstance(exc, PBHardTimeout) or "interrompu" in str(exc) or isinstance(exc, MemoryError)
        meta["resource_failure"] = bool(resource_failure)
        meta["attempt_refunded"] = bool(resource_failure and refund_pb_attempt(class_name))
        save_checkpoint(class_name, attempt, {"meta": meta, "status": "incomplete"})
        logger.warning("%s : non convergé (%s)", class_name, msg)
        return "incomplete", None, meta


def get_pb_status(class_name: str) -> Dict[str, Any]:
    with _LOCK:
        state = _safe_read_json(_attempt_file(class_name))
        state = _validate_attempt_state(state, class_name)
        best = get_best_filter(class_name)
        ckpts: List[Dict[str, Any]] = []
        d = _ckpt_dir(class_name)
        try:
            for p in sorted(d.glob("attempt_*.pkl")):
                try:
                    size_mb = p.stat().st_size / (1024.0 * 1024.0)
                except OSError:
                    size_mb = 0.0
                ckpts.append({"name": p.name, "size_mb": round(size_mb, 3)})
        except OSError:
            pass
        return {
            "class": class_name,
            "attempt_count": int(state["count"]),
            "history": list(state["history"]),
            "best_filter": best,
            "checkpoints": ckpts,
            "max_attempts": int(PB_MAX_ATTEMPTS),
        }


def list_pb_status() -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    try:
        for p in sorted(_ATTEMPT_DIR.glob("*.json")):
            cn = p.stem
            try:
                result[cn] = get_pb_status(cn)
            except PBValidationError:
                continue
    except OSError:
        pass
    return result


def get_pb_runtime_config() -> Dict[str, Any]:
    return {
        "max_attempts": int(PB_MAX_ATTEMPTS),
        "max_goals_filter": int(PB_MAX_GOALS_FILTER),
        "half_life_default": float(PB_HALF_LIFE_DEFAULT),
        "half_life_soft": float(PB_HALF_LIFE_SOFT),
        "min_matches_hard_floor": int(PB_MIN_MATCHES_HARD_FLOOR),
        "weights": {
            "min": float(PB_WEIGHT_MIN),
            "max": float(PB_WEIGHT_MAX),
        },
        "history_max_entries": int(PB_HISTORY_MAX_ENTRIES),
        "checkpoints_kept": int(PB_CHECKPOINTS_KEPT),
    }


def get_pb_filter_for_attempt(attempt: int) -> Dict[str, Any]:
    try:
        a = int(attempt)
    except (TypeError, ValueError):
        a = 1
    if a < 1:
        a = 1
    if a in FILTER_PLAN:
        spec = FILTER_PLAN[a]
        return {
            "min_matches": int(spec["min_matches"]),
            "max_goals": int(spec["max_goals"]),
            "half_life": float(spec["half_life"]),
        }
    last_key = max(FILTER_PLAN.keys())
    spec = FILTER_PLAN[last_key]
    return {
        "min_matches": int(spec["min_matches"]),
        "max_goals": int(spec["max_goals"]),
        "half_life": float(spec["half_life"]),
    }
