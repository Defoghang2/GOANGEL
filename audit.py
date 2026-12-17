import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from config import CACHE_DIR
from palette import paint, GOLD, GREEN, ORANGE, SKY, MINT, LAVENDER, PEACH, GREY

logger = logging.getLogger(__name__)

LOG_COLUMNS: List[str] = [
    "date", "home_key", "away_key",
    "p_home", "p_draw", "p_away", "over15", "over25", "btts",
]
TARGETS: Dict[str, str] = {
    "draw": "Nul",
    "over15": "+1.5 buts",
    "over25": "+2.5 buts",
    "btts": "BTTS (Oui)",
}
EPS: float = 1e-4


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class BinaryCorrector:
    def __init__(self, method: str = "platt") -> None:
        self.method = method
        self.model: Any = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "BinaryCorrector":
        if self.method == "isotonic":
            self.model = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        else:
            self.model = LogisticRegression(C=1.0, max_iter=500).fit(_logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "isotonic":
            out = self.model.predict(p)
        else:
            out = self.model.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        return np.clip(out, 0.01, 0.99)


class AuditCorrector:
    def __init__(self, correctors: Optional[Dict[str, BinaryCorrector]] = None, info: Optional[Dict[str, Dict[str, float]]] = None) -> None:
        self.correctors = correctors or {}
        self.info = info or {}

    def active(self) -> bool:
        return bool(self.correctors)

    def apply(self, markets: Dict[str, Any]) -> Dict[str, Any]:
        if not self.correctors or markets.get("insufficient_data"):
            return markets
        out = dict(markets)
        hda = out.get("home_draw_away")
        if "draw" in self.correctors and hda is not None and len(hda) == 3 and all(v is not None for v in hda):
            h, d, a = (float(v) for v in hda)
            d_new = float(self.correctors["draw"].transform(np.array([d]))[0])
            scale = (1.0 - d_new) / max(1.0 - d, 1e-9)
            out["home_draw_away"] = [h * scale, d_new, a * scale]
        for key in ("over15", "over25", "btts"):
            target = "btts_yes" if key == "btts" else key
            if key in self.correctors and out.get(target) is not None:
                out[target] = float(self.correctors[key].transform(np.array([float(out[target])]))[0])
        return out


class PredictionAudit:
    MIN_SETTLED: int = 200
    MIN_GAIN: float = 5e-4
    ISOTONIC_FROM: int = 1500

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else Path(CACHE_DIR) / "audit_predictions.csv"

    def _load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=LOG_COLUMNS)
        try:
            return pd.read_csv(self.path)
        except Exception as exc:
            logger.warning("Journal d'audit illisible : %s", exc)
            return pd.DataFrame(columns=LOG_COLUMNS)

    def log(self, match_date: Any, home_key: str, away_key: str, markets: Dict[str, Any]) -> bool:
        hda = markets.get("home_draw_away")
        if markets.get("insufficient_data") or hda is None or len(hda) != 3 or any(v is None for v in hda):
            return False
        try:
            day = pd.to_datetime(match_date, utc=True).strftime("%Y-%m-%d")
            row = {
                "date": day, "home_key": str(home_key), "away_key": str(away_key),
                "p_home": float(hda[0]), "p_draw": float(hda[1]), "p_away": float(hda[2]),
                "over15": float(markets["over15"]), "over25": float(markets["over25"]), "btts": float(markets["btts_yes"]),
            }
        except Exception:
            return False
        df = self._load()
        mask = (df["date"] == row["date"]) & (df["home_key"] == row["home_key"]) & (df["away_key"] == row["away_key"])
        df = pd.concat([df.loc[~mask], pd.DataFrame([row])], ignore_index=True)[LOG_COLUMNS]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, self.path)
        except OSError as exc:
            logger.warning("Écriture du journal d'audit impossible : %s", exc)
            return False
        return True

    def settled(self, df_hist: Optional[pd.DataFrame]) -> pd.DataFrame:
        log = self._load()
        if log.empty or df_hist is None or df_hist.empty:
            return pd.DataFrame()
        needed = {"home_key", "away_key", "date_parsed", "goals_home", "goals_away"}
        if not needed.issubset(df_hist.columns):
            return pd.DataFrame()
        res = df_hist[list(needed)].copy()
        res["res_date"] = pd.to_datetime(res["date_parsed"], utc=True, errors="coerce").dt.tz_localize(None).dt.normalize()
        res = res.dropna(subset=["res_date", "goals_home", "goals_away"])
        log = log.copy()
        log["log_date"] = pd.to_datetime(log["date"], errors="coerce")
        merged = log.merge(res[["home_key", "away_key", "res_date", "goals_home", "goals_away"]], on=["home_key", "away_key"], how="inner")
        merged = merged[(merged["res_date"] - merged["log_date"]).abs() <= pd.Timedelta(days=1)]
        merged = merged.drop_duplicates(subset=["date", "home_key", "away_key"], keep="first")
        if merged.empty:
            return merged
        gh, ga = merged["goals_home"].astype(float), merged["goals_away"].astype(float)
        merged["y_draw"] = (gh == ga).astype(int)
        merged["y_home"] = (gh > ga).astype(int)
        merged["y_away"] = (gh < ga).astype(int)
        merged["y_over15"] = ((gh + ga) > 1.5).astype(int)
        merged["y_over25"] = ((gh + ga) > 2.5).astype(int)
        merged["y_btts"] = ((gh > 0) & (ga > 0)).astype(int)
        return merged.sort_values("log_date", kind="mergesort").reset_index(drop=True)

    @staticmethod
    def _pair(df: pd.DataFrame, target: str):
        p_col = "p_draw" if target == "draw" else target
        return df[p_col].to_numpy(dtype=float), df[f"y_{target}"].to_numpy(dtype=int)

    def fit(self, df_hist: Optional[pd.DataFrame]) -> AuditCorrector:
        data = self.settled(df_hist)
        if len(data) < self.MIN_SETTLED:
            return AuditCorrector()
        correctors: Dict[str, BinaryCorrector] = {}
        info: Dict[str, Dict[str, float]] = {}
        cut = int(len(data) * 0.7)
        method = "isotonic" if len(data) >= self.ISOTONIC_FROM else "platt"
        for target in TARGETS:
            p, y = self._pair(data, target)
            if len(np.unique(y[:cut])) < 2 or len(np.unique(y[cut:])) < 2:
                continue
            try:
                trial = BinaryCorrector(method).fit(p[:cut], y[:cut])
                raw_ll = _log_loss(y[cut:], p[cut:])
                cal_ll = _log_loss(y[cut:], trial.transform(p[cut:]))
                gain = raw_ll - cal_ll
                if gain >= self.MIN_GAIN:
                    correctors[target] = BinaryCorrector(method).fit(p, y)
                    info[target] = {"n": float(len(data)), "gain": float(gain)}
            except Exception as exc:
                logger.debug("Correction %s ignorée : %s", target, exc)
        return AuditCorrector(correctors, info)

    def report(self, df_hist: Optional[pd.DataFrame]) -> List[str]:
        data = self.settled(df_hist)
        n_logged = len(self._load())
        lines = [paint("📊 BILAN D'AUDIT DES PRÉDICTIONS", GOLD)]
        if data.empty:
            lines.append(f"{paint('Prédictions journalisées', SKY)} : {n_logged} | {paint('résultats connus', MINT)} : 0")
            return lines
        n = len(data)
        lines.append(f"{paint('Prédictions journalisées', SKY)} : {n_logged} | {paint('résultats connus', MINT)} : {n}")
        probs = data[["p_home", "p_draw", "p_away"]].to_numpy(dtype=float)
        truth = data[["y_home", "y_draw", "y_away"]].to_numpy(dtype=int)
        hit = float((probs.argmax(axis=1) == truth.argmax(axis=1)).mean())
        brier = float(((probs - truth) ** 2).sum(axis=1).mean())
        lines.append(f"{paint('1X2 : favori correct', LAVENDER)} : {hit * 100:.1f}% | {paint('Brier', PEACH)} : {brier:.3f}")
        for target, label in TARGETS.items():
            p, y = self._pair(data, target)
            gap = float(p.mean() - y.mean())
            color = GREEN if abs(gap) < 0.05 else ORANGE
            lines.append(
                f"{paint(label, SKY)} : prédit {p.mean() * 100:.1f}% | observé {y.mean() * 100:.1f}% | "
                f"{paint(f'écart {gap * 100:+.1f} pts', color)} | log-loss {_log_loss(y, p):.3f}"
            )
        corr = self.fit(df_hist)
        if corr.active():
            active = ", ".join(TARGETS[k] for k in corr.correctors)
            lines.append(f"{paint('Recalibrage actif', GREEN)} : {active}")
        elif n < self.MIN_SETTLED:
            lines.append(f"{paint('Recalibrage inactif', GREY)} : {n}/{self.MIN_SETTLED} résultats nécessaires")
        else:
            lines.append(f"{paint('Recalibrage inactif', GREY)} : aucun gain validé hors échantillon")
        return lines
