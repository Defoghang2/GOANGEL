import os
import pickle
import logging
from datetime import datetime as dt, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson

try:
    import torch
except ImportError:
    torch = None

from features import process_matches, process_future_matches, build_feature_vector, build_tracking_state, TeamHistoryTracker, EloSystem, EXPECTED_FEATURE_COUNT, EXPECTED_FEATURE_COUNT_FULL, FEATURE_NAMES, _extract_model_probabilities
from api import (
    get_all_matches_for_date,
    get_historical_matches,
    get_event_odds,
    get_event_odds_comparison,
    CheckpointManager,
)
from config import COMPETITIONS as _CONF_COMPETITIONS
from config import HISTORICAL_FILE, MODELS_FILE, SCALER_FILE, WEIGHTS_FILE, GH_PAT, MIN_MATCHES_FOR_TRAINING, DIXON_COLES_RHO, MAX_GOALS_GRID, TEMPERATURE_SCALING_ENABLED, TEMPERATURE_SCALING_DEFAULT, TEMPERATURE_SCALING_MIN, TEMPERATURE_SCALING_MAX, REALISTIC_HOME_LAMBDA_BY_GROUP, REALISTIC_AWAY_LAMBDA_BY_GROUP, get_competition_group, stage_print

logger = logging.getLogger("goangel.predict")

try:
    from config import USE_DIFF_FEATURES as _USE_DIFF
except ImportError:
    _USE_DIFF = True
_MODEL_INPUT_DIM: int = EXPECTED_FEATURE_COUNT_FULL if _USE_DIFF else EXPECTED_FEATURE_COUNT

from betting import expected_value, sanitize_odds, STATUS_NONE, STATUS_RELIABLE, assess, build_candidates, recommend
from audit import PredictionAudit
from odds import extract_markets, sample_paths
from palette import RESET, BOLD, GREEN, YELLOW, CYAN, GREY, ORANGE, LIME, PINK, VIOLET, SKY, GOLD, PEACH, MINT, AQUA, BLUE, MAGENTA, LAVENDER, paint, prob_color
from goangel_core import pb_hda as _core_pb_hda, fit_lambdas_to_hda
from market_layer import CoherentScoreSolver
from env_sync import SklearnEnvironmentSync


def _pb_markets(model: Any, home_key: str, away_key: str) -> Dict[str, Any]:
    if hasattr(model, "predict"):
        try:
            m = _extract_model_probabilities(model.predict(home_key, away_key))
            if m.get("home_draw_away") is not None:
                return m
        except Exception:
            pass
    p = _core_pb_hda(model, home_key, away_key)
    return {"home_draw_away": p.tolist()} if p is not None else {}

_SCORE_GRID_SIZE: int = MAX_GOALS_GRID
_HT_SCORE_GRID_SIZE: int = 8
_TOP_EXACT_SCORES: int = 5
_TOP_SCORE_BANDS: int = 3

_PLAYABLE_STATUSES: frozenset = frozenset({
    "SCHEDULED",
    "TIMED",
    "NOT_STARTED",
    "NS",
    "UPCOMING",
    "TBD",
})

_REQUIRED_MATCH_COLUMNS: Tuple[str, ...] = (
    "home_raw",
    "away_raw",
    "home_key",
    "away_key",
)

_XG_SOURCE_TAG: str = "ensemble_model_estimate"


_MAX_ACCEPTED_ENSEMBLE_STD: float = 0.25

_PROBA_SUM_TOLERANCE: float = 0.005
_EPS: float = 1e-9


_ODDS_CACHE: Dict[str, Dict[str, float]] = {}
_ODDS_DEBUG: Dict[int, List[str]] = {}
_ODDS_CACHE_TIMESTAMP: Dict[str, float] = {}
_ODDS_CACHE_TTL: float = 1800.0

_HT_LAMBDA_RATIO_MIN: float = 0.30
_HT_LAMBDA_RATIO_MAX: float = 0.60
_HT_LAMBDA_RATIO_DEFAULT: float = 0.45

_NAN: float = float("nan")

_LAMBDA_MIN: float = 0.05
_LAMBDA_MAX: float = 6.0


_XZ_PICKLE_THRESHOLD_MB: float = 10.0


def _atomic_write_pickle(path: Path, obj: Any) -> None:
    import lzma
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    raw_mb = len(raw) / (1024 * 1024)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        if raw_mb >= _XZ_PICKLE_THRESHOLD_MB:
            compressed = lzma.compress(raw, preset=6)
            comp_mb = len(compressed) / (1024 * 1024)
            with open(tmp_path, "wb") as f:
                f.write(compressed)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, path)
            logger.info(
                "💾 %s : xz %.1f MB → %.1f MB (ratio %.1fx)",
                path.name, raw_mb, comp_mb, raw_mb / max(comp_mb, 0.001),
            )
        else:
            with open(tmp_path, "wb") as f:
                f.write(raw)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, path)
    except Exception as exc:
        logger.error("Échec écriture atomique %s : %s", path, exc)
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _atomic_read_pickle(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Fichier pickle introuvable : {path}")

    with open(path, "rb") as f:
        magic = f.read(6)

    if magic.startswith(b"version https://git-lfs"):
        import os
        token = os.environ.get("GH_PAT") or os.environ.get("GITHUB_TOKEN") or ""
        repo = os.environ.get("GITHUB_REPOSITORY", "")
        if token and repo:
            try:
                with open(path, "r", encoding="utf-8") as _f:
                    _pointer = _f.read()
                _oid = None
                _size = None
                for _line in _pointer.splitlines():
                    if _line.startswith("oid sha256:"):
                        _oid = _line.split(":", 1)[1].strip()
                    elif _line.startswith("size "):
                        _size = int(_line.split()[1])
                if _oid and _size:
                    import json as _json
                    import urllib.request as _ur
                    _batch_url = f"https://github.com/{repo}.git/info/lfs/objects/batch"
                    _payload = _json.dumps({
                        "operation": "download",
                        "transfers": ["basic"],
                        "objects": [{"oid": _oid, "size": _size}],
                    }).encode()
                    _req = _ur.Request(
                        _batch_url, data=_payload, method="POST",
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Accept": "application/vnd.git-lfs+json",
                            "Content-Type": "application/vnd.git-lfs+json",
                        },
                    )
                    with _ur.urlopen(_req, timeout=60) as _resp:
                        _data = _json.loads(_resp.read())
                    _href = None
                    for _o in _data.get("objects", []):
                        _dl = _o.get("actions", {}).get("download", {})
                        if "href" in _dl:
                            _href = _dl["href"]
                            break
                    if _href:
                        _req2 = _ur.Request(_href)
                        with _ur.urlopen(_req2, timeout=300) as _resp2:
                            _blob = _resp2.read()
                        if len(_blob) == _size:
                            with open(path, "wb") as _f:
                                _f.write(_blob)
                            logger.info(
                                "✅ %s : téléchargé via API LFS (%d bytes)",
                                path.name, _size,
                            )
                            with open(path, "rb") as _f:
                                magic = _f.read(6)
            except Exception as _exc:
                logger.warning("Download LFS auto échoué pour %s : %s", path.name, _exc)

        if magic.startswith(b"version https://git-lfs"):
            raise RuntimeError(
                f"❌ {path} est un POINTEUR LFS, pas le vrai fichier. "
                f"Taille : {path.stat().st_size} bytes. "
                f"Auto-download échoué."
            )

    if magic[:6] == b"\xfd7zXZ\x00":
        import lzma
        with open(path, "rb") as f:
            data = f.read()
        try:
            raw = lzma.decompress(data)
        except Exception as exc:
            raise ValueError(f"xz corrompu pour {path} : {exc}") from exc
        return pickle.loads(raw)

    if magic[:2] == b"\x1f\x8b":
        import gzip
        with open(path, "rb") as f:
            data = f.read()
        try:
            raw = gzip.decompress(data)
        except Exception as exc:
            raise ValueError(f"gzip corrompu pour {path} : {exc}") from exc
        return pickle.loads(raw)

    with open(path, "rb") as f:
        return pickle.load(f)


def _safe_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    try:
        text = str(value).strip()
    except Exception:
        return default
    if not text or text.lower() in ("nan", "none", "null", "nat"):
        return default
    return text


def _safe_int(value: Any, default: Optional[int] = None) -> Optional[int]:
    if isinstance(value, bool):
        return default
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_probability(value: Any, fallback: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(fallback)
    if not np.isfinite(v):
        v = float(fallback)
    return float(np.clip(v, 0.0, 1.0))


def _safe_xg(value: Any, fallback: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(fallback)
    if not np.isfinite(v) or v <= 0.0:
        v = float(fallback)
    return float(np.clip(v, _LAMBDA_MIN, _LAMBDA_MAX))


def _safe_goals_mean(df: pd.DataFrame, column: str) -> Optional[float]:
    if df is None or df.empty or column not in df.columns:
        return None
    try:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
    except Exception:
        return None
    series = series[np.isfinite(series)]
    if series.empty:
        return None
    m = float(series.mean())
    if not np.isfinite(m) or m <= 0.0:
        return None
    return m


def _validate_hda(proba: Any) -> Optional[np.ndarray]:
    if proba is None:
        return None
    try:
        arr = np.asarray(proba, dtype=np.float64)
    except Exception:
        return None
    if arr.ndim == 2 and arr.shape[0] >= 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.shape[0] != 3:
        return None
    if not np.all(np.isfinite(arr)):
        return None
    if np.any(arr < 0.0):
        return None
    if np.any(arr > 1.0 + 1e-6):
        return None
    total = float(arr.sum())
    if total <= 0.0:
        return None
    return arr / total


def _fetch_bookmaker_odds(event_id: Optional[int], odds_raw: Any = None) -> Dict[str, float]:
    if not isinstance(event_id, int) or event_id <= 0:
        return {}
    cache_key = f"bzz:{event_id}"
    now_ts = dt.now(timezone.utc).timestamp()
    if cache_key in _ODDS_CACHE and now_ts - _ODDS_CACHE_TIMESTAMP.get(cache_key, 0.0) < _ODDS_CACHE_TTL:
        return _ODDS_CACHE[cache_key]
    markets = extract_markets(odds_raw)
    payloads: List[Any] = []
    for getter in (get_event_odds, get_event_odds_comparison):
        if all(k in markets for k in ("home", "draw", "away")) and len(markets) >= 6:
            break
        try:
            payload = getter(event_id)
        except Exception as exc:
            logger.debug("odds %s échec pour %s : %s", getter.__name__, event_id, exc)
            continue
        if payload:
            payloads.append(payload)
            markets.update({k: v for k, v in extract_markets(payload).items() if k not in markets or v > markets[k]})
    markets = sanitize_odds(markets)
    if not markets:
        _ODDS_DEBUG[event_id] = sample_paths(payloads[0]) if payloads else sample_paths(odds_raw)
    _ODDS_CACHE[cache_key] = markets
    _ODDS_CACHE_TIMESTAMP[cache_key] = now_ts
    return markets


def _prefetch_odds(df_future: pd.DataFrame) -> Dict[int, Dict[str, float]]:
    from concurrent.futures import ThreadPoolExecutor
    jobs = []
    for _, row in df_future.iterrows():
        eid = _safe_int(row.get("match_id"))
        if eid is not None:
            jobs.append((eid, row.get("odds_raw")))
    if not jobs:
        return {}
    stage_print(f"💰 Récupération des cotes ({len(jobs)} matchs)…")
    with ThreadPoolExecutor(max_workers=max(1, min(8, len(jobs)))) as pool:
        results = list(pool.map(lambda j: _fetch_bookmaker_odds(j[0], j[1]), jobs))
    odds_map = {eid: res for (eid, _), res in zip(jobs, results)}
    with_odds = sum(1 for v in odds_map.values() if v)
    stage_print(f"💰 Cotes récupérées : {with_odds}/{len(jobs)} matchs, "
                f"{sum(len(v) for v in odds_map.values())} cotes au total")
    if with_odds < len(jobs):
        for eid, paths in list(_ODDS_DEBUG.items())[:1]:
            stage_print(f"   ⚠️ aucune cote reconnue pour l'événement {eid}. Champs numériques vus : {paths[:12] or 'aucun'}")
    return odds_map


def _load_full_history(checkpoint_mgr: Optional[CheckpointManager] = None) -> pd.DataFrame:
    stage_print("♻️ RÉCUPÉRATION DE L'HISTORIQUE COMPLET DES MATCHS")
    logger.info("Récupération de l'historique complet via Bzzoiro...")
    try:
        historical = get_historical_matches(checkpoint_manager=checkpoint_mgr)
    except Exception as exc:
        logger.error("Erreur lors de la récupération historique : %s", exc)
        return pd.DataFrame()
    if not historical:
        logger.error("Aucun match historique récupéré")
        stage_print("🏆 TOTAL MATCHS HISTORIQUES RÉCUPÉRÉS : 0")
        return pd.DataFrame()
    df_hist = process_matches(
        historical,
        allowed_statuses=("FINISHED",),
        include_awarded=False,
    )
    if df_hist.empty:
        logger.error("Le traitement a produit un DataFrame vide")
        return df_hist
    df_past = df_hist.dropna(subset=["goals_home", "goals_away"]).copy()
    if "match_id" in df_past.columns:
        df_past = df_past.drop_duplicates(subset=["match_id"], keep="first")
    if "date_parsed" in df_past.columns:
        df_past = (
            df_past.dropna(subset=["date_parsed"])
            .sort_values("date_parsed", kind="mergesort")
            .reset_index(drop=True)
        )
    logger.info(
        "%d matchs terminés valides retenus sur %d matchs bruts",
        len(df_past), len(df_hist),
    )
    return df_past


def _validate_cached_payload(
    df_past: Any,
    ml_models: Any,
    pb_models: Any,
    pipeline: Any,
    weights: Any,
) -> bool:
    if not isinstance(df_past, pd.DataFrame) or df_past.empty:
        return False
    if "home_key" not in df_past.columns or "away_key" not in df_past.columns:
        return False
    if pipeline is None or not hasattr(pipeline, "transform"):
        return False
    n_features_in = getattr(pipeline, "n_features_in_", None)
    if n_features_in is None:
        try:
            scaler_step = pipeline.named_steps.get("scaler")
            if scaler_step is not None:
                n_features_in = getattr(scaler_step, "n_features_in_", None)
        except Exception:
            n_features_in = None
    if n_features_in is not None:
        try:
            if int(n_features_in) != _MODEL_INPUT_DIM:
                logger.warning("Pipeline obsolète : %d features (attendu %d)", int(n_features_in), _MODEL_INPUT_DIM)
                return False
        except Exception:
            return False
    if ml_models is not None and not isinstance(ml_models, dict):
        return False
    if pb_models is not None and not isinstance(pb_models, list):
        return False
    if weights is not None and not isinstance(weights, dict):
        return False
    n_ml = len(ml_models) if isinstance(ml_models, dict) else 0
    n_pb = len(pb_models) if isinstance(pb_models, list) else 0
    if n_ml == 0 and n_pb == 0:
        logger.warning("Cache : aucun modèle utilisable")
        return False
    if isinstance(weights, dict):
        cached_feature_count = weights.get("__feature_count__")
        if cached_feature_count is not None:
            try:
                if int(cached_feature_count) != EXPECTED_FEATURE_COUNT:
                    logger.warning("Cache : features %s != %d", cached_feature_count, EXPECTED_FEATURE_COUNT)
                    return False
            except (TypeError, ValueError):
                return False
        cached_features = weights.get("__feature_names__")
        if isinstance(cached_features, list):
            try:
                if list(cached_features) != list(FEATURE_NAMES):
                    logger.warning("Cache : liste features différente")
                    return False
            except Exception:
                pass
        cached_schema = weights.get("__score_grid_size__")
        if cached_schema is not None:
            try:
                if int(cached_schema) != _SCORE_GRID_SIZE:
                    logger.warning("Cache : score_grid différent")
                    return False
            except (TypeError, ValueError):
                pass
        cached_version = weights.get("__cache_version__")
        if cached_version is not None:
            try:
                if str(cached_version) != "v10":
                    logger.warning("Cache obsolète (%s)", cached_version)
                    return False
            except Exception:
                return False
        cached_last_date = weights.get("__last_match_date__")
        if cached_last_date is not None and "date_parsed" in df_past.columns:
            try:
                last_series = pd.to_datetime(df_past["date_parsed"], errors="coerce").dropna()
                if not last_series.empty:
                    actual_last = last_series.max()
                    cached_dt = pd.to_datetime(cached_last_date, errors="coerce")
                    if pd.notna(cached_dt) and actual_last < cached_dt:
                        logger.warning("Cache antérieur")
                        return False
            except Exception:
                pass
    return True


def load_data_and_models() -> Tuple[
    Optional[Dict[str, Any]],
    Optional[List[Tuple[str, Any]]],
    Any,
    pd.DataFrame,
    Dict[str, float],
]:
    cache_files = [HISTORICAL_FILE, MODELS_FILE, SCALER_FILE, WEIGHTS_FILE]
    missing = [f.name for f in cache_files if not f.exists()]
    df_past = pd.DataFrame()
    if HISTORICAL_FILE.exists():
        try:
            df_past = _atomic_read_pickle(HISTORICAL_FILE)
            if isinstance(df_past, pd.DataFrame) and "competition_code" in df_past.columns:
                df_past = df_past[df_past["competition_code"].isin(set(_CONF_COMPETITIONS))].reset_index(drop=True)
        except Exception as exc:
            logger.error("Lecture historique échouée : %s", exc)
            df_past = pd.DataFrame()
    if missing:
        stage_print(f"❌ Cache incomplet (manquants : {', '.join(missing)}) — lancer le workflow d'entraînement.")
        return None, None, None, df_past, {}
    try:
        ml_models, pb_models = _atomic_read_pickle(MODELS_FILE)
        pipeline = _atomic_read_pickle(SCALER_FILE)
        weights = _atomic_read_pickle(WEIGHTS_FILE)
    except Exception as exc:
        logger.error("Erreur chargement cache : %s", exc)
        stage_print(f"❌ Cache illisible : {exc}")
        try:
            gap = SklearnEnvironmentSync(Path(MODELS_FILE).parent).mismatch()
        except Exception as scan_exc:
            logger.debug("Lecture de la version des modèles échouée : %s", scan_exc)
            gap = None
        if gap:
            stage_print(f"👉 Modèles entraînés avec scikit-learn {gap[0]}, installé {gap[1]} → python3 env_sync.py")
        return None, None, None, df_past, {}
    if not _validate_cached_payload(df_past, ml_models, pb_models, pipeline, weights):
        stage_print("❌ Cache invalide ou d'une ancienne version — relancer refresh puis les stages train_* / finalize_*.")
        return None, None, None, df_past, {}
    n_ml = len(ml_models) if isinstance(ml_models, dict) else 0
    n_pb = len(pb_models) if isinstance(pb_models, list) else 0
    stage_print(f"✅ Historique chargé : {len(df_past)} matchs")
    stage_print(f"✅ Modèles actifs : {n_ml} ML + {n_pb} Penaltyblog")
    return ml_models, pb_models, pipeline, df_past, weights


def _dixon_coles_tau(i: int, j: int, lh: float, la: float, rho: float) -> float:
    if rho == 0.0:
        return 1.0
    if i == 0 and j == 0:
        tau = 1.0 - lh * la * rho
    elif i == 0 and j == 1:
        tau = 1.0 + lh * rho
    elif i == 1 and j == 0:
        tau = 1.0 + la * rho
    elif i == 1 and j == 1:
        tau = 1.0 - rho
    else:
        tau = 1.0
    if tau < 0.01:
        tau = 0.01
    return tau


def _poisson_matrix(
    lambda_home: float,
    lambda_away: float,
    rho: float = DIXON_COLES_RHO,
    grid_size: int = _SCORE_GRID_SIZE,
) -> np.ndarray:
    lh = float(np.clip(lambda_home, _LAMBDA_MIN, _LAMBDA_MAX))
    la = float(np.clip(lambda_away, _LAMBDA_MIN, _LAMBDA_MAX))
    grid = max(5, int(grid_size))
    mat = np.zeros((grid, grid), dtype=np.float64)
    for i in range(grid):
        pi = poisson.pmf(i, lh)
        for j in range(grid):
            pj = poisson.pmf(j, la)
            tau = _dixon_coles_tau(i, j, lh, la, rho)
            mat[i, j] = pi * pj * tau
    total = mat.sum()
    if total > 0:
        mat = mat / total
    else:
        mat[0, 0] = 1.0
    return mat


def _markets_from_matrix(mat: np.ndarray) -> Dict[str, Any]:
    n = mat.shape[0]
    prob_home = float(np.sum(np.tril(mat, k=-1)))
    prob_draw = float(np.trace(mat))
    prob_away = float(np.sum(np.triu(mat, k=1)))
    total = prob_home + prob_draw + prob_away
    if total > 0:
        prob_home /= total
        prob_draw /= total
        prob_away /= total
    over15 = float(sum(mat[i, j] for i in range(n) for j in range(n) if i + j > 1))
    over25 = float(sum(mat[i, j] for i in range(n) for j in range(n) if i + j > 2))
    btts_yes = float(sum(mat[i, j] for i in range(n) for j in range(n) if i > 0 and j > 0))
    return {
        "home_draw_away": [prob_home, prob_draw, prob_away],
        "over15": float(np.clip(over15, 0.0, 1.0)),
        "over25": float(np.clip(over25, 0.0, 1.0)),
        "btts_yes": float(np.clip(btts_yes, 0.0, 1.0)),
    }


def _ht_poisson_matrix(
    lambda_home_ht: float,
    lambda_away_ht: float,
    grid_size: int = _HT_SCORE_GRID_SIZE,
) -> np.ndarray:
    lh = float(np.clip(lambda_home_ht, 0.02, 4.0))
    la = float(np.clip(lambda_away_ht, 0.02, 4.0))
    grid = max(4, int(grid_size))
    mat = np.zeros((grid, grid), dtype=np.float64)
    for i in range(grid):
        pi = poisson.pmf(i, lh)
        for j in range(grid):
            pj = poisson.pmf(j, la)
            mat[i, j] = pi * pj
    total = mat.sum()
    if total > 0:
        mat = mat / total
    else:
        mat[0, 0] = 1.0
    return mat


def _ht_markets_from_matrix(mat: np.ndarray) -> Dict[str, float]:
    n = mat.shape[0]
    prob_home = float(np.sum(np.tril(mat, k=-1)))
    prob_draw = float(np.trace(mat))
    prob_away = float(np.sum(np.triu(mat, k=1)))
    total = prob_home + prob_draw + prob_away
    if total > 0:
        prob_home /= total
        prob_draw /= total
        prob_away /= total
    over05 = 1.0 - float(mat[0, 0])
    over15 = float(sum(mat[i, j] for i in range(n) for j in range(n) if i + j > 1))
    over25 = float(sum(mat[i, j] for i in range(n) for j in range(n) if i + j > 2))
    return {
        "ht_home_draw_away": [prob_home, prob_draw, prob_away],
        "ht_over05": float(np.clip(over05, 0.0, 1.0)),
        "ht_over15": float(np.clip(over15, 0.0, 1.0)),
        "ht_over25": float(np.clip(over25, 0.0, 1.0)),
    }


def _compute_ht_markets(
    lambda_home: float,
    lambda_away: float,
    ht_ratio: float = _HT_LAMBDA_RATIO_DEFAULT,
) -> Dict[str, Any]:
    lh = float(np.clip(lambda_home, _LAMBDA_MIN, _LAMBDA_MAX))
    la = float(np.clip(lambda_away, _LAMBDA_MIN, _LAMBDA_MAX))
    ratio = float(np.clip(ht_ratio, _HT_LAMBDA_RATIO_MIN, _HT_LAMBDA_RATIO_MAX))
    lh_ht = float(np.clip(lh * ratio, 0.02, 4.0))
    la_ht = float(np.clip(la * ratio, 0.02, 4.0))
    mat = _ht_poisson_matrix(lh_ht, la_ht)
    markets = _ht_markets_from_matrix(mat)
    markets["ht_home_xg"] = lh_ht
    markets["ht_away_xg"] = la_ht
    return markets


def _estimate_ht_lambda_ratio(df_past: pd.DataFrame) -> float:
    if df_past is None or df_past.empty:
        return _HT_LAMBDA_RATIO_DEFAULT
    required = {"ht_home", "ht_away", "goals_home", "goals_away"}
    if not required.issubset(df_past.columns):
        return _HT_LAMBDA_RATIO_DEFAULT
    try:
        valid = df_past.dropna(subset=list(required))
        if len(valid) < 50:
            return _HT_LAMBDA_RATIO_DEFAULT
        ht_total = float(valid["ht_home"].sum() + valid["ht_away"].sum())
        ft_total = float(valid["goals_home"].sum() + valid["goals_away"].sum())
        if ft_total <= 0:
            return _HT_LAMBDA_RATIO_DEFAULT
        ratio = ht_total / ft_total
        if not np.isfinite(ratio) or ratio <= 0:
            return _HT_LAMBDA_RATIO_DEFAULT
        return float(np.clip(ratio, _HT_LAMBDA_RATIO_MIN, _HT_LAMBDA_RATIO_MAX))
    except Exception:
        return _HT_LAMBDA_RATIO_DEFAULT


def _top_exact_scores(
    mat: np.ndarray,
    n: int = _TOP_EXACT_SCORES,
) -> List[Tuple[str, float]]:
    scores: List[Tuple[float, int, int]] = []
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            scores.append((float(mat[i, j]), i, j))
    scores.sort(reverse=True)
    top = scores[: max(1, n)]
    return [(f"{i}-{j}", prob) for prob, i, j in top]


def _score_bands(mat: np.ndarray) -> List[Tuple[str, float]]:
    bands = [
        ("0-0", 0, 0),
        ("1-0", 1, 0),
        ("0-1", 0, 1),
        ("1-1", 1, 1),
        ("2-0", 2, 0),
        ("0-2", 0, 2),
        ("2-1", 2, 1),
        ("1-2", 1, 2),
        ("2-2", 2, 2),
    ]
    result: List[Tuple[str, float]] = []
    for label, i, j in bands:
        if i < mat.shape[0] and j < mat.shape[1]:
            result.append((label, float(mat[i, j])))
    result.sort(key=lambda x: -x[1])
    return result[:_TOP_SCORE_BANDS]


def _resolve_prior_lambdas(
    tracker: TeamHistoryTracker,
    avg_h: Optional[float],
    avg_a: Optional[float],
) -> Optional[Tuple[float, float]]:
    prior_home = tracker.default_gf
    prior_away = tracker.default_ga
    if not np.isfinite(prior_home) or prior_home <= 0:
        if avg_h is not None and np.isfinite(avg_h) and avg_h > 0:
            prior_home = float(avg_h)
    if not np.isfinite(prior_away) or prior_away <= 0:
        if avg_a is not None and np.isfinite(avg_a) and avg_a > 0:
            prior_away = float(avg_a)
    if (
        not np.isfinite(prior_home) or prior_home <= 0
        or not np.isfinite(prior_away) or prior_away <= 0
    ):
        return None
    return float(prior_home), float(prior_away)


def _estimate_lambdas_from_history(
    home_key: str,
    away_key: str,
    tracker: TeamHistoryTracker,
    elo_system: EloSystem,
    competition_code: Optional[str],
    avg_h: Optional[float],
    avg_a: Optional[float],
) -> Optional[Tuple[float, float]]:
    priors = _resolve_prior_lambdas(tracker, avg_h, avg_a)
    if priors is None:
        return None
    prior_home, prior_away = priors
    group = get_competition_group(competition_code)
    group_home = REALISTIC_HOME_LAMBDA_BY_GROUP.get(group, prior_home)
    group_away = REALISTIC_AWAY_LAMBDA_BY_GROUP.get(group, prior_away)
    if not np.isfinite(group_home) or group_home <= 0:
        group_home = prior_home
    if not np.isfinite(group_away) or group_away <= 0:
        group_away = prior_away
    prior_home = 0.5 * float(prior_home) + 0.5 * float(group_home)
    prior_away = 0.5 * float(prior_away) + 0.5 * float(group_away)
    league_avg = max(0.5, (prior_home + prior_away) / 2.0)
    home_hist = tracker.snapshot(home_key, competition_code)
    away_hist = tracker.snapshot(away_key, competition_code)

    def _mean(values: List[float]) -> Optional[float]:
        if not values:
            return None
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return None
        return float(arr.mean())

    home_gf = _mean(home_hist["gf"])
    home_ga = _mean(home_hist["ga"])
    away_gf = _mean(away_hist["gf"])
    away_ga = _mean(away_hist["ga"])
    home_home_gf = _mean(home_hist["home_gf"])
    home_home_ga = _mean(home_hist["home_ga"])
    away_away_gf = _mean(away_hist["away_gf"])
    away_away_ga = _mean(away_hist["away_ga"])

    home_attack_values = [v for v in (home_gf, home_home_gf) if v is not None]
    home_attack = float(np.mean(home_attack_values)) if home_attack_values else league_avg
    home_defense_values = [v for v in (home_ga, home_home_ga) if v is not None]
    home_defense = float(np.mean(home_defense_values)) if home_defense_values else league_avg
    away_attack_values = [v for v in (away_gf, away_away_gf) if v is not None]
    away_attack = float(np.mean(away_attack_values)) if away_attack_values else league_avg
    away_defense_values = [v for v in (away_ga, away_away_ga) if v is not None]
    away_defense = float(np.mean(away_defense_values)) if away_defense_values else league_avg

    home_attack_ratio = float(np.clip(home_attack / league_avg if league_avg > 0 else 1.0, 0.3, 3.0))
    home_defense_ratio = float(np.clip(home_defense / league_avg if league_avg > 0 else 1.0, 0.3, 3.0))
    away_attack_ratio = float(np.clip(away_attack / league_avg if league_avg > 0 else 1.0, 0.3, 3.0))
    away_defense_ratio = float(np.clip(away_defense / league_avg if league_avg > 0 else 1.0, 0.3, 3.0))

    base_home = prior_home * home_attack_ratio * away_defense_ratio
    base_away = prior_away * away_attack_ratio * home_defense_ratio
    base_home = 0.6 * base_home + 0.4 * prior_home
    base_away = 0.6 * base_away + 0.4 * prior_away

    home_elo = elo_system.get_rating(home_key, competition_code)
    away_elo = elo_system.get_rating(away_key, competition_code)
    elo_diff = home_elo - away_elo
    elo_scale = float(np.clip(elo_diff / 400.0, -1.5, 1.5))
    elo_factor_home = float(np.exp(0.20 * elo_scale))
    elo_factor_away = float(np.exp(-0.20 * elo_scale))

    lambda_home = base_home * elo_factor_home
    lambda_away = base_away * elo_factor_away

    matches_home = home_hist["matches_played"]
    matches_away = away_hist["matches_played"]
    reliability_home = float(np.clip(matches_home / 20.0, 0.0, 1.0))
    reliability_away = float(np.clip(matches_away / 20.0, 0.0, 1.0))
    lambda_home = reliability_home * lambda_home + (1.0 - reliability_home) * prior_home
    lambda_away = reliability_away * lambda_away + (1.0 - reliability_away) * prior_away

    lambda_home = _safe_xg(lambda_home, prior_home)
    lambda_away = _safe_xg(lambda_away, prior_away)
    return lambda_home, lambda_away


def _sanitize_weights(weights: List[float]) -> np.ndarray:
    if not weights:
        return np.array([], dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.where(arr < 0.0, 0.0, arr)
    total = arr.sum()
    if total <= 0:
        return np.ones_like(arr) / float(arr.size)
    return arr / total


def _apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    if temperature is None or temperature <= 0:
        return proba
    if abs(temperature - 1.0) < 1e-6:
        return proba
    clipped = np.clip(proba, _EPS, 1.0)
    logits = np.log(clipped) / float(temperature)
    logits -= logits.max()
    exp_logits = np.exp(logits)
    total = exp_logits.sum()
    if total <= 0:
        return proba
    return exp_logits / total


def _finalize_probabilities(proba: np.ndarray) -> np.ndarray:
    arr = np.array(proba, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    arr = np.clip(arr, 0.0, 1.0)
    total = arr.sum()
    if total <= 0:
        return np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    return arr / total


def _check_model_classes(model: Any, name: str) -> bool:
    classes = getattr(model, "classes_", None)
    if classes is None:
        return True
    try:
        classes_list = list(classes)
    except Exception:
        return True
    if classes_list != [0, 1, 2]:
        logger.error("Modèle %s : ordre classes invalide %s", name, classes_list)
        return False
    return True


def _model_predict_proba(
    model: Any,
    name: str,
    feat_scaled: np.ndarray,
    feat_raw: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    if model is None:
        return None
    if not _check_model_classes(model, name):
        return None
    if name in ("XGB", "LGBM", "CatBoost") and feat_raw is not None:
        X_input = feat_raw
    else:
        X_input = feat_scaled
    predict_proba = getattr(model, "predict_proba", None)
    if callable(predict_proba):
        try:
            proba = predict_proba(X_input)
            validated = _validate_hda(proba)
            if validated is not None:
                return validated
        except Exception as exc:
            logger.debug("predict_proba échoué pour %s : %s", name, exc)
    if torch is not None and isinstance(model, torch.nn.Module):
        try:
            model.eval()
            with torch.no_grad():
                tensor = torch.as_tensor(feat_scaled, dtype=torch.float32)
                logits = model(tensor)
                proba = torch.softmax(logits, dim=-1).cpu().numpy()
                validated = _validate_hda(proba)
                if validated is not None:
                    return validated
        except Exception as exc:
            logger.debug("forward PyTorch échoué pour %s : %s", name, exc)
    return None


def _resolve_pb_weight(
    weights: Dict[str, float],
    index: int,
    class_name: str,
    n_pb: int,
) -> float:
    if n_pb <= 0 or not isinstance(weights, dict):
        return 0.0
    for key in (class_name, f"pb_{index}"):
        raw = weights.get(key)
        if raw is None:
            continue
        try:
            w = float(raw)
        except (TypeError, ValueError):
            continue
        if np.isfinite(w) and w >= 0.0:
            return w
    return 0.0


def _build_insufficient_output(reason: str) -> Dict[str, Any]:
    return {
        "home_draw_away": None,
        "matrix_home_draw_away": None,
        "over15": None,
        "over25": None,
        "btts_yes": None,
        "home_xg": None,
        "away_xg": None,
        "xg_source": _XG_SOURCE_TAG,
        "xg_is_official": False,
        "uncertainty": None,
        "temperature": 1.0,
        "fallback": True,
        "insufficient_data": True,
        "insufficient_reason": str(reason),
        "score_matrix": None,
        "matrix_markets": None,
        "model_count_ml": 0,
        "model_count_pb": 0,
        "model_count_total": 0,
        "bookmaker_odds": None,
        "calibration_validated": False,
        "top_exact_scores": [],
        "top_score_bands": [],
        "winner": None,
        "winner_label": None,
        "winner_probability": None,
        "winner_margin": None,
        "most_likely_score": None,
        "most_likely_score_proba": None,
    }


def _build_output_from_lambdas(
    lambda_home: float,
    lambda_away: float,
    ht_ratio: float,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    lh = float(np.clip(lambda_home, _LAMBDA_MIN, _LAMBDA_MAX))
    la = float(np.clip(lambda_away, _LAMBDA_MIN, _LAMBDA_MAX))
    mat = _poisson_matrix(lh, la)
    markets = _markets_from_matrix(mat)
    base_proba = np.asarray(markets["home_draw_away"], dtype=np.float64)
    base_proba = _finalize_probabilities(base_proba)
    markets["home_draw_away"] = base_proba.tolist()
    markets["home_xg"] = float(lh)
    markets["away_xg"] = float(la)
    markets["xg_source"] = _XG_SOURCE_TAG
    markets["xg_is_official"] = False
    markets["uncertainty"] = None
    markets["temperature"] = 1.0
    markets["fallback"] = True
    markets["fallback_reason"] = reason
    markets["insufficient_data"] = False
    markets["score_matrix"] = mat
    markets["matrix_markets"] = markets["home_draw_away"]
    markets["model_count_ml"] = 0
    markets["model_count_pb"] = 0
    markets["model_count_total"] = 0
    markets["bookmaker_odds"] = None
    markets["calibration_validated"] = False

    top_scores = _top_exact_scores(mat, n=_TOP_EXACT_SCORES)
    markets["top_exact_scores"] = top_scores
    if top_scores:
        markets["most_likely_score"] = top_scores[0][0]
        markets["most_likely_score_proba"] = float(top_scores[0][1])
    else:
        markets["most_likely_score"] = None
        markets["most_likely_score_proba"] = None
    markets["top_score_bands"] = _score_bands(mat)

    winner_idx = int(np.argmax(base_proba))
    if winner_idx == 0:
        winner_label = "HOME"
    elif winner_idx == 1:
        winner_label = "DRAW"
    else:
        winner_label = "AWAY"
    sorted_proba = np.sort(base_proba)
    margin = float(sorted_proba[-1] - sorted_proba[-2]) if len(sorted_proba) >= 2 else 0.0
    markets["winner"] = winner_idx
    markets["winner_label"] = winner_label
    markets["winner_probability"] = float(base_proba[winner_idx])
    markets["winner_margin"] = margin

    ht_markets = _compute_ht_markets(lh, la, ht_ratio)
    markets.update(ht_markets)
    return _enforce_coherence(markets)


def _check_calibration_validity(
    weights: Dict[str, float],
    uncertainty: Optional[List[float]],
) -> bool:
    calibration_ll = weights.get("__calibration_logloss__")
    if calibration_ll is not None:
        try:
            ll = float(calibration_ll)
            if not np.isfinite(ll) or ll > 1.20:
                return False
        except (TypeError, ValueError):
            return False
    if uncertainty is not None:
        max_std = float(max(uncertainty))
        if max_std > _MAX_ACCEPTED_ENSEMBLE_STD:
            return False
    return True


def predict_match(
    home_key: str,
    away_key: str,
    home_raw: str,
    away_raw: str,
    competition_code: Optional[str],
    ml_models: Optional[Dict[str, Any]],
    pb_models: Optional[List[Tuple[str, Any]]],
    pipeline: Any,
    df_past: pd.DataFrame,
    tracker: TeamHistoryTracker,
    elo_system: EloSystem,
    weights: Dict[str, float],
    match_date: Optional[pd.Timestamp] = None,
    ht_ratio: float = _HT_LAMBDA_RATIO_DEFAULT,
    event_id: Optional[int] = None,
    bookmaker_odds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    if not isinstance(weights, dict):
        weights = {}
    if not isinstance(competition_code, str):
        competition_code = None
    elif competition_code:
        competition_code = competition_code.strip().upper()
    if not competition_code:
        competition_code = None

    avg_h = _safe_goals_mean(df_past, "goals_home")
    avg_a = _safe_goals_mean(df_past, "goals_away")

    history_lambdas = _estimate_lambdas_from_history(
        home_key, away_key, tracker, elo_system, competition_code, avg_h, avg_a,
    )
    if history_lambdas is None:
        return _build_insufficient_output(
            "Aucune donnée historique exploitable pour estimer un baseline lambda"
        )
    history_lambda_home, history_lambda_away = history_lambdas

    if bookmaker_odds is None:
        bookmaker_odds = _fetch_bookmaker_odds(event_id)
    feat, _h2h_source = build_feature_vector(
        home_key, away_key, tracker, elo_system, match_date, competition_code,
        odds=bookmaker_odds,
    )
    feat_arr = np.asarray(feat, dtype=np.float64)
    if feat_arr.ndim == 0:
        feat_arr = feat_arr.reshape(1, -1)
    elif feat_arr.ndim == 1:
        feat_arr = feat_arr.reshape(1, -1)
    try:
        from features import _compute_diff_features
        feat_arr = _compute_diff_features(feat_arr)
    except Exception:
        pass

    if feat_arr.ndim != 2 or feat_arr.shape[1] != _MODEL_INPUT_DIM:
        logger.warning(
            "Feature shape inattendu : %s (attendu 1x%d)",
            feat_arr.shape, _MODEL_INPUT_DIM,
        )
        return _build_output_from_lambdas(
            history_lambda_home, history_lambda_away, ht_ratio,
            reason=f"dimension des features {feat_arr.shape} != 1x{_MODEL_INPUT_DIM}",
        )

    if pipeline is None or (not ml_models and not pb_models):
        return _build_output_from_lambdas(
            history_lambda_home, history_lambda_away, ht_ratio,
            reason="aucun modèle/préprocesseur chargé depuis le cache",
        )

    try:
        feat_scaled = pipeline.transform(feat_arr)
    except Exception as exc:
        logger.error("Erreur pipeline pour %s vs %s : %s", home_raw, away_raw, exc)
        return _build_output_from_lambdas(
            history_lambda_home, history_lambda_away, ht_ratio,
            reason=f"préprocesseur en erreur : {type(exc).__name__}: {exc}",
        )

    try:
        feat_raw_sel = pipeline.transform_raw(feat_arr) if hasattr(pipeline, "transform_raw") else feat_arr
    except Exception as exc:
        logger.error("transform_raw échoué pour %s vs %s : %s", home_raw, away_raw, exc)
        return _build_output_from_lambdas(
            history_lambda_home, history_lambda_away, ht_ratio,
            reason=f"transform_raw en erreur : {type(exc).__name__}: {exc}")

    hda_probas: List[np.ndarray] = []
    hda_weights: List[float] = []
    over15_list: List[float] = []
    over15_weights: List[float] = []
    over25_list: List[float] = []
    over25_weights: List[float] = []
    btts_list: List[float] = []
    btts_weights: List[float] = []
    xg_home_list: List[float] = []
    xg_away_list: List[float] = []
    xg_weights: List[float] = []
    ml_model_count: int = 0
    pb_model_count: int = 0

    if pb_models:
        n_pb = len(pb_models)
        for i, (class_name, model) in enumerate(pb_models):
            try:
                markets_pb = _pb_markets(model, home_key, away_key)
                w = _resolve_pb_weight(weights, i, class_name, n_pb)
                hda = markets_pb.get("home_draw_away")
                if hda is not None:
                    validated = _validate_hda(hda)
                    if validated is not None:
                        hda_probas.append(validated)
                        hda_weights.append(w)
                        pb_model_count += 1
                if "over15" in markets_pb:
                    over15_list.append(_safe_probability(markets_pb["over15"], 0.5))
                    over15_weights.append(w)
                if "over25" in markets_pb:
                    over25_list.append(_safe_probability(markets_pb["over25"], 0.5))
                    over25_weights.append(w)
                if "btts_yes" in markets_pb:
                    btts_list.append(_safe_probability(markets_pb["btts_yes"], 0.5))
                    btts_weights.append(w)
                expected_home = markets_pb.get("expected_home_goals", markets_pb.get("home_xg"))
                expected_away = markets_pb.get("expected_away_goals", markets_pb.get("away_xg"))
                if expected_home is not None and expected_away is not None:
                    eh = _safe_xg(expected_home, history_lambda_home)
                    ea = _safe_xg(expected_away, history_lambda_away)
                    xg_home_list.append(eh)
                    xg_away_list.append(ea)
                    xg_weights.append(w)
            except Exception as exc:
                logger.debug("PB[%d=%s] échec : %s", i, class_name, exc)

    if ml_models:
        for name, model in ml_models.items():
            proba = _model_predict_proba(model, name, feat_scaled, feat_raw_sel)
            if proba is None:
                continue
            raw = weights.get(name, 0.0)
            try:
                w = float(raw)
            except (TypeError, ValueError):
                w = 0.0
            if not np.isfinite(w) or w < 0.0:
                w = 0.0
            hda_probas.append(proba)
            hda_weights.append(w)
            ml_model_count += 1

    total_active = ml_model_count + pb_model_count
    if not hda_probas:
        result = _build_output_from_lambdas(
            history_lambda_home, history_lambda_away, ht_ratio,
            reason="aucun modèle n'a produit de probabilité valide (voir diagnostic au démarrage)",
        )
        result["model_count_ml"] = ml_model_count
        result["model_count_pb"] = pb_model_count
        result["model_count_total"] = total_active
        return result

    probas_matrix = np.array(hda_probas, dtype=np.float64)
    uncertainty: Optional[List[float]] = None
    if probas_matrix.shape[0] > 1:
        uncertainty = probas_matrix.std(axis=0).tolist()

    if hda_weights and all(w == 0.0 for w in hda_weights):
        logger.warning("Tous les poids des modèles sont nuls pour %s vs %s", home_raw, away_raw)

    w_arr = _sanitize_weights(hda_weights)
    if w_arr.size == 0 or w_arr.size != probas_matrix.shape[0]:
        w_arr = np.ones(probas_matrix.shape[0]) / float(probas_matrix.shape[0])

    avg_hda = np.average(probas_matrix, axis=0, weights=w_arr)
    avg_hda = _finalize_probabilities(avg_hda)

    raw_temperature = weights.get("__temperature__", TEMPERATURE_SCALING_DEFAULT)
    try:
        temperature = float(raw_temperature)
    except (TypeError, ValueError):
        temperature = float(TEMPERATURE_SCALING_DEFAULT)
    if not np.isfinite(temperature):
        temperature = float(TEMPERATURE_SCALING_DEFAULT)
    if TEMPERATURE_SCALING_ENABLED:
        temperature = float(np.clip(temperature, TEMPERATURE_SCALING_MIN, TEMPERATURE_SCALING_MAX))
    else:
        temperature = 1.0
    avg_hda = _apply_temperature(avg_hda, temperature)
    avg_hda = _finalize_probabilities(avg_hda)

    if xg_home_list and xg_away_list:
        xg_weight_arr = _sanitize_weights(xg_weights)
        if xg_weight_arr.size != len(xg_home_list):
            xg_weight_arr = np.ones(len(xg_home_list)) / float(len(xg_home_list))
        lambda_home = float(np.average(xg_home_list, weights=xg_weight_arr))
        lambda_away = float(np.average(xg_away_list, weights=xg_weight_arr))
        lambda_home = 0.5 * lambda_home + 0.5 * history_lambda_home
        lambda_away = 0.5 * lambda_away + 0.5 * history_lambda_away
    else:
        lambda_home = history_lambda_home
        lambda_away = history_lambda_away

    lambda_home = _safe_xg(lambda_home, history_lambda_home)
    lambda_away = _safe_xg(lambda_away, history_lambda_away)

    layer = weights.get("__market_layer__")
    goal_probs: Dict[str, float] = {}
    if layer is not None:
        avg_hda = _finalize_probabilities(layer.apply_hda(avg_hda, bookmaker_odds))
        goal_probs = layer.goal_probs(feat_raw_sel, bookmaker_odds)

    rho = DIXON_COLES_RHO
    try:
        if goal_probs:
            lambda_home, lambda_away, rho = CoherentScoreSolver(_SCORE_GRID_SIZE).solve(
                avg_hda, goal_probs, lambda_home + lambda_away)
        else:
            lambda_home, lambda_away = fit_lambdas_to_hda(
                avg_hda, lambda_home + lambda_away, rho=DIXON_COLES_RHO, grid=_SCORE_GRID_SIZE)
    except Exception as exc:
        logger.warning("Ajustement de la matrice des scores échoué : %s", exc)
    unified_matrix = _poisson_matrix(lambda_home, lambda_away, rho=rho)
    matrix_markets = _markets_from_matrix(unified_matrix)

    avg_over15 = matrix_markets["over15"]
    avg_over25 = matrix_markets["over25"]
    avg_btts = matrix_markets["btts_yes"]

    if over15_list:
        over15_weight_arr = _sanitize_weights(over15_weights)
        if over15_weight_arr.size != len(over15_list):
            over15_weight_arr = np.ones(len(over15_list)) / float(len(over15_list))
        pb_over15 = float(np.average(over15_list, weights=over15_weight_arr))
        avg_over15 = _safe_probability(
            0.5 * pb_over15 + 0.5 * matrix_markets["over15"],
            matrix_markets["over15"],
        )
    if over25_list:
        over25_weight_arr = _sanitize_weights(over25_weights)
        if over25_weight_arr.size != len(over25_list):
            over25_weight_arr = np.ones(len(over25_list)) / float(len(over25_list))
        pb_over25 = float(np.average(over25_list, weights=over25_weight_arr))
        avg_over25 = _safe_probability(
            0.5 * pb_over25 + 0.5 * matrix_markets["over25"],
            matrix_markets["over25"],
        )
    if btts_list:
        btts_weight_arr = _sanitize_weights(btts_weights)
        if btts_weight_arr.size != len(btts_list):
            btts_weight_arr = np.ones(len(btts_list)) / float(len(btts_list))
        pb_btts = float(np.average(btts_list, weights=btts_weight_arr))
        avg_btts = _safe_probability(
            0.5 * pb_btts + 0.5 * matrix_markets["btts_yes"],
            matrix_markets["btts_yes"],
        )
    if goal_probs:
        avg_over15 = goal_probs.get("over15", avg_over15)
        avg_over25 = goal_probs.get("over25", avg_over25)
        avg_btts = goal_probs.get("btts_yes", avg_btts)
    if avg_over25 > avg_over15:
        avg_over25 = avg_over15

    hda_from_matrix = np.asarray(matrix_markets["home_draw_away"], dtype=np.float64)

    calibration_validated = layer is not None and _check_calibration_validity(weights, uncertainty)

    top_scores = _top_exact_scores(unified_matrix, n=_TOP_EXACT_SCORES)
    top_bands = _score_bands(unified_matrix)
    winner_idx = int(np.argmax(avg_hda))
    if winner_idx == 0:
        winner_label = "HOME"
    elif winner_idx == 1:
        winner_label = "DRAW"
    else:
        winner_label = "AWAY"
    sorted_proba = np.sort(avg_hda)
    winner_margin = float(sorted_proba[-1] - sorted_proba[-2]) if len(sorted_proba) >= 2 else 0.0

    markets: Dict[str, Any] = {
        "home_draw_away": avg_hda.tolist(),
        "matrix_home_draw_away": hda_from_matrix.tolist(),
        "over15": float(np.clip(avg_over15, 0.0, 1.0)),
        "over25": float(np.clip(avg_over25, 0.0, 1.0)),
        "btts_yes": float(np.clip(avg_btts, 0.0, 1.0)),
        "home_xg": lambda_home,
        "away_xg": lambda_away,
        "xg_source": _XG_SOURCE_TAG,
        "xg_is_official": False,
        "uncertainty": uncertainty,
        "temperature": temperature,
        "fallback": False,
        "insufficient_data": False,
        "score_matrix": unified_matrix,
        "matrix_markets": matrix_markets,
        "model_hda": probas_matrix.tolist(),
        "pb_probs": {"over_1_5": list(over15_list), "over_2_5": list(over25_list), "btts_yes": list(btts_list)},
        "corners": tracker.corner_forecast(home_key, away_key, competition_code),
        "model_count_ml": ml_model_count,
        "model_count_pb": pb_model_count,
        "model_count_total": total_active,
        "bookmaker_odds": bookmaker_odds,
        "calibration_validated": calibration_validated,
        "base_rates": layer.base_rates if layer is not None else None,
        "validated_goals": {k: m.validated for k, m in layer.goal_models.items()} if layer is not None else {},
        "top_exact_scores": top_scores,
        "top_score_bands": top_bands,
        "most_likely_score": top_scores[0][0] if top_scores else None,
        "most_likely_score_proba": float(top_scores[0][1]) if top_scores else None,
        "winner": winner_idx,
        "winner_label": winner_label,
        "winner_probability": float(avg_hda[winner_idx]),
        "winner_margin": winner_margin,
    }

    ht_markets = _compute_ht_markets(lambda_home, lambda_away, ht_ratio)
    markets.update(ht_markets)
    return markets


def _markets_are_valid(markets: Dict[str, Any]) -> bool:
    if markets.get("insufficient_data"):
        return False
    try:
        proba = markets.get("home_draw_away")
        if not isinstance(proba, list) or len(proba) != 3:
            return False
        values = [float(x) for x in proba]
        if not all(np.isfinite(v) for v in values):
            return False
        if any(v < 0.0 or v > 1.0 for v in values):
            return False
        total = sum(values)
        if not np.isfinite(total) or total <= 0:
            return False
        if abs(total - 1.0) > _PROBA_SUM_TOLERANCE:
            return False
        for key in ("over15", "over25", "btts_yes"):
            v = markets.get(key)
            if v is None:
                return False
            fv = float(v)
            if not np.isfinite(fv) or fv < 0.0 or fv > 1.0:
                return False
        for key in ("home_xg", "away_xg"):
            v = markets.get(key)
            if v is None:
                return False
            fv = float(v)
            if not np.isfinite(fv) or fv <= 0.0:
                return False
        score_matrix = markets.get("score_matrix")
        if score_matrix is not None:
            if not isinstance(score_matrix, np.ndarray):
                return False
            if score_matrix.ndim != 2:
                return False
            if score_matrix.shape[0] != score_matrix.shape[1]:
                return False
            if score_matrix.shape[0] < 5:
                return False
            if not np.all(np.isfinite(score_matrix)):
                return False
            if np.any(score_matrix < 0.0):
                return False
            mat_sum = float(score_matrix.sum())
            if not np.isfinite(mat_sum) or mat_sum <= 0:
                return False
            if abs(mat_sum - 1.0) > 0.01:
                return False
        ht_markets = markets.get("ht_home_draw_away")
        if ht_markets is not None:
            if not isinstance(ht_markets, list) or len(ht_markets) != 3:
                return False
            ht_vals = [float(x) for x in ht_markets]
            if not all(np.isfinite(v) for v in ht_vals):
                return False
            ht_total = sum(ht_vals)
            if ht_total <= 0 or abs(ht_total - 1.0) > _PROBA_SUM_TOLERANCE:
                return False
        return True
    except Exception:
        return False


def _pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{float(value) * 100:.1f}%"


def _corners_text(corners: Optional[Dict[str, Any]], odds: Optional[Dict[str, float]] = None) -> str:
    if not corners or not corners.get("available") or not corners.get("lines"):
        return "données insuffisantes"
    odds = odds or {}
    total = float(corners["total"])
    options = []
    for line, entry in corners["lines"].items():
        p_over = float(entry["p_over"])
        suffix = f"{float(line):.1f}".replace(".", "_")
        for sign, side, prob in (("+", "over", p_over), ("-", "under", 1.0 - p_over)):
            price = odds.get(f"corners_{side}_{suffix}")
            ev = expected_value(prob, price) if price else None
            options.append({"label": f"{sign}{line} corners", "p": prob, "price": price, "ev": ev, "dist": abs(float(line) - total)})
    valued = [o for o in options if o["ev"] is not None and o["ev"] >= 0.0 and o["p"] >= 0.50]
    if valued:
        best = max(valued, key=lambda o: (o["ev"], o["p"]))
    else:
        solid = [o for o in options if o["p"] >= 0.55]
        best = min(solid, key=lambda o: (o["dist"], -o["p"])) if solid else max(options, key=lambda o: o["p"])
    text = f"{best['label']} ({best['p'] * 100:.1f}%)"
    if best["price"] is not None:
        text += f" | cote {best['price']:.2f} | EV {best['ev'] * 100:+.2f}%"
    return text


def _enforce_coherence(markets: Dict[str, Any]) -> Dict[str, Any]:
    over15 = float(markets["over15"])
    markets["over25"] = float(min(float(markets["over25"]), over15))
    markets["btts_yes"] = float(min(float(markets["btts_yes"]), over15))
    ht_over05 = markets.get("ht_over05")
    ht_over15 = markets.get("ht_over15")
    if ht_over15 is not None:
        ceiling = over15 if ht_over05 is None else min(over15, float(ht_over05))
        markets["ht_over15"] = float(min(float(ht_over15), ceiling))
    if ht_over05 is not None:
        markets["ht_over05"] = float(min(float(ht_over05), 1.0))
    return markets


def _validate_fixtures(df: pd.DataFrame, date_str: str) -> pd.DataFrame:
    n0 = len(df)
    out = df.copy()
    id_col = "match_id" if "match_id" in out.columns else None
    if id_col:
        out = out[out[id_col].isna() | ~out.duplicated(subset=[id_col], keep="first")]
    out = out[out["home_key"].astype(str) != out["away_key"].astype(str)]
    out = out.drop_duplicates(subset=["home_key", "away_key"] + (["date_parsed"] if "date_parsed" in out.columns else []), keep="first")
    removed = n0 - len(out)
    if removed:
        logger.warning("Validation des rencontres : %d entrée(s) invalide(s) ou dupliquée(s) retirée(s)", removed)
    return out.copy()


def _print_match_prediction(
    row: pd.Series,
    markets: Dict[str, Any],
    ml_models: Optional[Dict[str, Any]] = None,
    pb_models: Optional[List[Tuple[str, Any]]] = None,
) -> None:
    home_display = _safe_str(row.get("home_raw", ""), default="Home")
    away_display = _safe_str(row.get("away_raw", ""), default="Away")
    home_up, away_up = home_display.upper(), away_display.upper()
    valid = (not markets.get("insufficient_data")) and _markets_are_valid(markets)
    odds = markets.get("bookmaker_odds") or {}

    xg = scores = "—"
    proba = [None, None, None]
    over15 = over25 = btts_yes = None
    ht_hda = [None, None, None]
    ht_over15 = None
    cote = ev_text = kelly_text = conseiller = "—"
    corners_text = _corners_text(markets.get("corners"), odds)
    if valid:
        proba = markets["home_draw_away"]
        over15, over25, btts_yes = float(markets["over15"]), float(markets["over25"]), float(markets["btts_yes"])
        xg = f"{float(markets['home_xg']):.2f} - {float(markets['away_xg']):.2f}"
        top_scores = markets.get("top_exact_scores") or []
        scores = "  |  ".join(f"{label} ({prob * 100:.1f}%)" for label, prob in top_scores[:3]) or "—"
        if isinstance(markets.get("ht_home_draw_away"), list) and len(markets["ht_home_draw_away"]) == 3:
            ht_hda = markets["ht_home_draw_away"]
            ht_over15 = float(markets.get("ht_over15", 0.0))
        ht_known = ht_hda[0] is not None
        ht_over05 = markets.get("ht_over05")
        candidates = build_candidates(
            proba, home_display, away_display, over15, over25, btts_yes,
            ht_hda=ht_hda if ht_known else None,
            ht_over05=float(ht_over05) if ht_over05 is not None else None,
            ht_over15=ht_over15,
            top_scores=top_scores,
            corners=markets.get("corners"),
        )
        pick = recommend(candidates, proba, odds, ht_hda=ht_hda if ht_known else None,
                         base_rates=markets.get("base_rates"),
                         validated_goals=markets.get("validated_goals"))["pick"]
        context = {
            "n_models": int(markets.get("model_count_total", 0)),
            "fallback": bool(markets.get("fallback", False)),
            "calibration_validated": markets.get("calibration_validated", True),
            "model_hda": markets.get("model_hda"),
            "probas": proba,
            "pb_probs": markets.get("pb_probs"),
            "corners": markets.get("corners"),
            "odds": odds,
        }
        status, reason = assess(pick, context)
        cote = f"{pick['price']:.2f}" if pick["price"] is not None else "indisponible"
        ev_text = f"{pick['ev'] * 100:+.2f}%" if pick["ev"] is not None else "—"
        kelly_text = f"{pick['kelly'] * 100:.2f}%" if pick["kelly"] > 0 and status == STATUS_RELIABLE else "—"
        conseiller = f"{pick['name']} ({pick['p'] * 100:.1f}%)"
    else:
        status = STATUS_NONE
        reason = markets.get("insufficient_reason") or "données invalides ou incohérentes"

    def row_pct(icon: str, label: str, value: Optional[float], label_color: str) -> str:
        return f"{icon} {paint(label, label_color)} : {paint(_pct(value), prob_color(value))}"

    def inv(value: Optional[float]) -> Optional[float]:
        return None if value is None else 1.0 - value

    ev_color = GREEN if ev_text.startswith("+") else (ORANGE if ev_text.startswith("-") else GREY)
    status_color = GREEN if "✅" in str(status) else (YELLOW if "⚠️" in str(status) else ORANGE)
    lines = [
        f"⚽ {paint(f'{home_up} VS {away_up}', GOLD)}",
        f"🤔 {paint('XG', CYAN)} : {paint(xg, MINT)}",
        f"🎯 {paint('SCORES PROBABLES', VIOLET)} : {paint(scores, PEACH)}",
        row_pct("⚽", home_up, proba[0], SKY),
        row_pct("🤝", "NUL", proba[1], PEACH),
        row_pct("⚽", away_up, proba[2], PINK),
        row_pct("🏆", "+1.5 buts", over15, ORANGE),
        row_pct("🏆", "-1.5 buts", inv(over15), ORANGE),
        row_pct("🏆", "+2.5 buts", over25, ORANGE),
        row_pct("🏆", "-2.5 buts", inv(over25), ORANGE),
        row_pct("🎯", "BTTS (Oui)", btts_yes, VIOLET),
        row_pct("🎯", "BTTS (Non)", inv(btts_yes), VIOLET),
        paint("MARCHÉS 1ÈRE MI-TEMPS :", GOLD),
        row_pct("⚽", home_up, ht_hda[0], SKY),
        row_pct("🤝", "NUL", ht_hda[1], PEACH),
        row_pct("⚽", away_up, ht_hda[2], PINK),
        row_pct("🏆", "+1.5", ht_over15, ORANGE),
        row_pct("🏆", "-1.5", inv(ht_over15), ORANGE),
        f"💰 {paint('COTE', MINT)} : {paint(cote, MINT)}",
        f"🔔 {paint('CORNERS', LAVENDER)} : {paint(corners_text, LAVENDER)}",
        f"💎 {paint('EV', GREEN)} : {paint(ev_text, ev_color)}",
        f"💼 {paint('MISE KELLY', BLUE)} : {paint(kelly_text, BLUE)}",
        f"🚨 {paint('CONSEILLER', MAGENTA)} : {paint(conseiller, BOLD + AQUA)}",
        f"🤖 {paint('STATUT DU PARI', status_color)} : {paint(f'{status} — {reason}', status_color)}",
    ]
    print()
    print("\n".join(lines))


def _diagnose_models(
    ml_models: Optional[Dict[str, Any]],
    pb_models: Optional[List[Tuple[str, Any]]],
    pipeline: Any,
) -> bool:
    problems: List[str] = []
    probe = np.zeros((1, _MODEL_INPUT_DIM), dtype=np.float64)
    feat_scaled = feat_raw = None
    if pipeline is None:
        problems.append("préprocesseur (scaler.pkl) absent")
    else:
        try:
            feat_scaled = pipeline.transform(probe)
            feat_raw = pipeline.transform_raw(probe) if hasattr(pipeline, "transform_raw") else probe
        except Exception as exc:
            problems.append(f"préprocesseur inutilisable ({type(exc).__name__}: {exc})")
    if feat_scaled is not None:
        for name, model in (ml_models or {}).items():
            try:
                if _model_predict_proba(model, name, feat_scaled, feat_raw) is not None:
                    continue
                detail = ""
                try:
                    model.predict_proba(feat_raw if name in ("XGB", "LGBM", "CatBoost") else feat_scaled)
                except Exception as exc:
                    detail = f" ({type(exc).__name__}: {str(exc)[:140]})"
                problems.append(f"ML {name} : aucune probabilité valide{detail} [préprocesseur -> {feat_scaled.shape[1]} colonnes]")
            except Exception as exc:
                problems.append(f"ML {name} : {type(exc).__name__}: {exc}")
    if problems:
        print("\n" + paint("⚠️  DIAGNOSTIC MODÈLES — prédictions en mode dégradé tant que ce n'est pas corrigé :", YELLOW))
        for problem in problems:
            print(f"   ❌ {paint(problem, ORANGE)}")
        print("   ➜ cause fréquente : cache créé par une ancienne version. Relancer refresh puis les stages train_* / finalize_*.")
        return False
    return True


def _check_required_columns(df: pd.DataFrame) -> bool:
    missing = [c for c in _REQUIRED_MATCH_COLUMNS if c not in df.columns]
    if missing:
        logger.error("Colonnes obligatoires manquantes : %s", missing)
        return False
    return True


def _filter_history_before_date(
    df_past: pd.DataFrame,
    match_date: pd.Timestamp,
) -> pd.DataFrame:
    if df_past is None or df_past.empty:
        return df_past
    if "date_parsed" not in df_past.columns:
        return df_past
    try:
        mask = df_past["date_parsed"] < match_date
        return df_past[mask].copy()
    except Exception:
        return df_past


def predict_for_date(
    date_str: str,
    ml_models: Optional[Dict[str, Any]],
    pb_models: Optional[List[Tuple[str, Any]]],
    pipeline: Any,
    df_past: pd.DataFrame,
    weights: Dict[str, float],
) -> None:
    if not isinstance(weights, dict):
        weights = {}
    try:
        matches, source = get_all_matches_for_date(date_str)
    except Exception as exc:
        logger.error("Erreur récupération matchs du %s : %s", date_str, exc)
        print("❌ Erreur lors de la récupération des matchs.")
        return
    if not matches:
        print("❌ Aucun match trouvé.")
        return
    df_today = process_future_matches(matches)
    if df_today.empty:
        print("❌ Aucun match exploitable trouvé.")
        return
    from config import COMPETITIONS as _CONF_COMPS
    if "competition_code" in df_today.columns:
        _n0 = len(df_today)
        df_today = df_today[df_today["competition_code"].isin(set(_CONF_COMPS))].copy()
        if len(df_today) < _n0:
            logger.info("Filtre compétitions : %d -> %d matchs", _n0, len(df_today))
        if df_today.empty:
            print("❌ Aucun match dans les compétitions suivies.")
            return
    if not _check_required_columns(df_today):
        print("❌ Colonnes obligatoires manquantes dans la réponse API.")
        return
    if "status" not in df_today.columns:
        logger.warning("Colonne 'status' absente — statut UNKNOWN")
        df_today["status"] = "UNKNOWN"
    df_today["status"] = df_today["status"].astype(str).str.strip().str.upper()
    df_future = df_today[
        df_today["status"].isin(_PLAYABLE_STATUSES)
        & df_today["home_raw"].notna()
        & df_today["away_raw"].notna()
    ].copy()
    if df_future.empty:
        print("Aucun match à venir.")
        return
    df_future = df_future[
        df_future["home_key"].notna()
        & df_future["away_key"].notna()
        & (df_future["home_key"].astype(str).str.strip() != "")
        & (df_future["away_key"].astype(str).str.strip() != "")
    ].copy()
    if df_future.empty:
        print("Aucun match à venir.")
        return

    df_future = _validate_fixtures(df_future, date_str)
    if df_future.empty:
        print("Aucun match à venir.")
        return
    print(f"✅ {len(df_future)} matchs à venir (SOURCE: @ANGELO)")

    avg_h = _safe_goals_mean(df_past, "goals_home")
    avg_a = _safe_goals_mean(df_past, "goals_away")
    ht_ratio = _estimate_ht_lambda_ratio(df_past)

    if df_past is None or df_past.empty or len(df_past) < MIN_MATCHES_FOR_TRAINING:
        logger.warning("Historique insuffisant, estimation dégradée.")
        tracker_empty = TeamHistoryTracker(
            default_gf=avg_h if avg_h is not None else _NAN,
            default_ga=avg_a if avg_a is not None else _NAN,
            default_pts=_NAN,
        )
        elo_empty = EloSystem()
        if df_past is not None and not df_past.empty:
            try:
                tracker_empty, elo_empty = build_tracking_state(df_past)
            except Exception as exc:
                logger.error("Erreur build_tracking_state dégradé : %s", exc)
        print("\n🔮 PRÉDICTIONS (mode dégradé) :")
        for _, row in df_future.iterrows():
            home_key = _safe_str(row.get("home_key", ""))
            away_key = _safe_str(row.get("away_key", ""))
            if not home_key or not away_key:
                continue
            comp_code = _safe_str(row.get("competition_code", ""), default="").upper()
            if not comp_code:
                comp_code = None
            try:
                lambdas = _estimate_lambdas_from_history(
                    home_key, away_key, tracker_empty, elo_empty,
                    comp_code, avg_h, avg_a,
                )
                if lambdas is None:
                    markets = _build_insufficient_output(
                        "Aucun baseline disponible pour ce match"
                    )
                else:
                    lh, la = lambdas
                    markets = _build_output_from_lambdas(lh, la, ht_ratio)
            except Exception as exc:
                logger.error("Erreur fallback %s vs %s : %s", home_key, away_key, exc)
                continue
            _print_match_prediction(row, markets, ml_models, pb_models)
        return

    stage_print(f"⏳ Construction de l'état (une seule fois) sur {len(df_past)} matchs…")
    _first_date = df_future["date_parsed"].min() if "date_parsed" in df_future.columns else None
    _hist = df_past
    if _first_date is not None and not pd.isna(_first_date):
        try:
            _hist = _filter_history_before_date(df_past, _first_date)
            if _hist is None or _hist.empty:
                _hist = df_past
        except Exception:
            _hist = df_past
    try:
        tracker, elo_system = build_tracking_state(_hist)
    except Exception as exc:
        logger.error("Erreur build_tracking_state : %s", exc)
        print("❌ Erreur de construction de l'état de suivi.")
        return
    stage_print(f"✅ État prêt — {len(df_future)} matchs à prédire")

    _diagnose_models(ml_models, pb_models, pipeline)
    if weights.get("__market_layer__") is None:
        stage_print("⚠️ Calibration d'ensemble et modèles de buts absents — relancer finalize_agg")
    odds_map = _prefetch_odds(df_future)
    audit = PredictionAudit()
    try:
        corrector = audit.fit(_hist)
    except Exception as exc:
        logger.warning("Recalibrage d'audit indisponible : %s", exc)
        corrector = None
    print("\n" + paint("🔮 PRÉDICTIONS :", VIOLET))
    for _, row in df_future.iterrows():
        home_display = _safe_str(row.get("home_raw", ""), default="Home")
        away_display = _safe_str(row.get("away_raw", ""), default="Away")
        home_key = _safe_str(row.get("home_key", ""))
        away_key = _safe_str(row.get("away_key", ""))
        if not home_key or not away_key:
            continue
        comp = _safe_str(row.get("competition", ""))
        comp_code = _safe_str(row.get("competition_code", ""), default="").upper()
        if not comp_code:
            comp_code = None
        match_date = row.get("date_parsed")
        event_id = _safe_int(row.get("match_id"))
        df_past_match = _hist
        try:
            markets = predict_match(
                home_key, away_key, home_display, away_display,
                comp_code, ml_models, pb_models, pipeline,
                df_past_match, tracker, elo_system, weights,
                match_date, ht_ratio, event_id,
                bookmaker_odds=odds_map.get(event_id) if event_id is not None else None,
            )
        except Exception:
            logger.exception("Erreur de prédiction %s vs %s", home_display, away_display)
            print(f"\n{home_display} vs {away_display} ({comp})")
            print(" " + paint("Erreur lors du calcul de la prédiction.", ORANGE))
            continue
        try:
            audit.log(match_date, home_key, away_key, markets)
            if corrector is not None and corrector.active():
                markets = _enforce_coherence(corrector.apply(markets))
        except Exception as exc:
            logger.warning("Audit ignoré pour %s vs %s : %s", home_display, away_display, exc)
        _print_match_prediction(row, markets, ml_models, pb_models)
