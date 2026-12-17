from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from goangel_core import devig, fit_guarded_calibrator, normalize_probas, safe_log_loss

MARKET_LAYER_VERSION = "market-layer-v1"
GOAL_TARGETS = ("over15", "over25", "btts_yes")
ODDS_PAIRS = {
    "over15": ("over_1_5", "under_1_5"),
    "over25": ("over_2_5", "under_2_5"),
    "btts_yes": ("btts_yes", "btts_no"),
}
MARKET_COLUMNS = {"over15": "mkt_p_over_1_5", "over25": "mkt_p_over_2_5", "btts_yes": "mkt_p_btts"}
HDA_COLUMNS = ("mkt_p_home", "mkt_p_draw", "mkt_p_away")
DEFAULT_POOL_WEIGHT = 0.5
MIN_POOL_SAMPLES = 500
EPS = 1e-6


def binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def pool_binary(p: np.ndarray, q: np.ndarray, w: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(w * logit(p) + (1.0 - w) * logit(q))))


def pool_multi(p: np.ndarray, q: np.ndarray, w: float) -> np.ndarray:
    z = w * np.log(normalize_probas(p, EPS)) + (1.0 - w) * np.log(normalize_probas(q, EPS))
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def pair_probability(odds: Optional[Dict[str, float]], first: str, second: str) -> Optional[float]:
    if not odds or first not in odds or second not in odds:
        return None
    a, b = 1.0 / float(odds[first]), 1.0 / float(odds[second])
    if not 0.98 <= a + b <= 1.25:
        return None
    return a / (a + b)


class BinaryCalibrator:

    def __init__(self, method: str = "identity") -> None:
        self.method = method
        self.model: Any = None

    def fit(self, p: np.ndarray, y: np.ndarray) -> "BinaryCalibrator":
        if self.method == "isotonic":
            self.model = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p, y)
        elif self.method == "platt":
            self.model = LogisticRegression(C=1.0, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "isotonic":
            return np.clip(self.model.predict(p), 0.01, 0.99)
        if self.method == "platt":
            return self.model.predict_proba(logit(p).reshape(-1, 1))[:, 1]
        return p

    @classmethod
    def select(cls, p: np.ndarray, y: np.ndarray, n_blocks: int = 4) -> "BinaryCalibrator":
        n = len(y)
        edges = np.linspace(0, n, n_blocks + 1).astype(int)
        methods = ["platt"] + (["isotonic"] if n >= 1000 else [])
        best, best_gain = "identity", 0.0
        for method in methods:
            diffs = []
            for k in range(1, n_blocks):
                tr, te = slice(0, edges[k]), slice(edges[k], edges[k + 1])
                if len(np.unique(y[tr])) < 2 or edges[k] < 100:
                    continue
                cal = cls(method).fit(p[tr], y[tr])
                q = np.clip(cal.transform(p[te]), EPS, 1.0 - EPS)
                r = np.clip(p[te], EPS, 1.0 - EPS)
                diffs.append(y[te] * np.log(q / r) + (1 - y[te]) * np.log((1 - q) / (1 - r)))
            if not diffs:
                continue
            d = np.concatenate(diffs)
            gain = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 2 else np.inf
            if gain >= 5e-4 and se > 0 and gain / se >= 1.0 and gain > best_gain:
                best, best_gain = method, gain
        return cls(best).fit(p, y)


class GoalMarketModel:

    def __init__(self, target: str, n_folds: int = 5, seed: int = 42) -> None:
        self.target = target
        self.n_folds = n_folds
        self.seed = seed
        self.validated = False
        self.base_rate = 0.5
        self.pool_weight = DEFAULT_POOL_WEIGHT
        self.report: Dict[str, float] = {}

    def _estimator(self, n: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=max(20, min(200, n // 40)),
            l2_regularization=5.0, early_stopping=False, random_state=self.seed)

    def fit(self, X: np.ndarray, y: np.ndarray, market: Optional[np.ndarray], train_end: int, calib_end: int) -> "GoalMarketModel":
        finite = np.isfinite(X[:train_end])
        low = np.where(finite, X[:train_end], np.inf).min(axis=0)
        high = np.where(finite, X[:train_end], -np.inf).max(axis=0)
        self.columns_ = np.where(high > low)[0]
        Z = X[:, self.columns_]
        self.base_rate = float(y[:calib_end].mean())
        edges = np.linspace(train_end, calib_end, self.n_folds + 1).astype(int)
        oof = np.full(len(y), np.nan)
        base = np.full(len(y), np.nan)
        for start, stop in zip(edges[:-1], edges[1:]):
            if stop <= start or len(np.unique(y[:start])) < 2:
                continue
            oof[start:stop] = self._estimator(start).fit(Z[:start], y[:start]).predict_proba(Z[start:stop])[:, 1]
            base[start:stop] = y[:start].mean()
        mask = np.isfinite(oof)
        if mask.sum() < 200 or len(np.unique(y[:calib_end])) < 2:
            return self
        p_oof, y_oof = oof[mask], y[mask]
        self.calibrator_ = BinaryCalibrator.select(p_oof, y_oof)
        self.validated = binary_log_loss(y_oof, p_oof) < binary_log_loss(y_oof, base[mask])
        self.model_ = self._estimator(calib_end).fit(Z[:calib_end], y[:calib_end])
        if market is not None:
            q = market[mask]
            known = np.isfinite(q)
            if known.sum() >= MIN_POOL_SAMPLES:
                p_cal = self.calibrator_.transform(p_oof)[known] if self.validated else np.full(int(known.sum()), self.base_rate)
                res = minimize_scalar(lambda w: binary_log_loss(y_oof[known], pool_binary(p_cal, q[known], w)),
                                      bounds=(0.0, 1.0), method="bounded")
                self.pool_weight = float(res.x)
        if calib_end < len(y):
            p_test = self.predict(X[calib_end:])
            self.report = {
                "test_ll": binary_log_loss(y[calib_end:], p_test),
                "base_ll": binary_log_loss(y[calib_end:], np.full(len(y) - calib_end, self.base_rate)),
                "predicted": float(p_test.mean()), "observed": float(y[calib_end:].mean()),
            }
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if not self.validated:
            return np.full(len(X), self.base_rate)
        return self.calibrator_.transform(self.model_.predict_proba(X[:, self.columns_])[:, 1])


class CoherentScoreSolver:

    def __init__(self, grid: int = 12) -> None:
        self.ks = np.arange(grid)
        totals = self.ks[:, None] + self.ks[None, :]
        self.over15 = totals > 1
        self.over25 = totals > 2
        self.btts = (self.ks[:, None] > 0) & (self.ks[None, :] > 0)

    def matrix(self, lh: float, la: float, rho: float) -> np.ndarray:
        m = np.outer(poisson.pmf(self.ks, lh), poisson.pmf(self.ks, la))
        m[0, 0] *= max(0.01, 1.0 - lh * la * rho)
        m[0, 1] *= max(0.01, 1.0 + lh * rho)
        m[1, 0] *= max(0.01, 1.0 + la * rho)
        m[1, 1] *= max(0.01, 1.0 - rho)
        return m / m.sum()

    def solve(self, hda: Sequence[float], goals: Dict[str, float], total_prior: float) -> Tuple[float, float, float]:
        total_prior = float(np.clip(total_prior, 0.8, 6.0))

        def residuals(v: np.ndarray) -> np.ndarray:
            lh, la, rho = np.exp(v[0]), np.exp(v[1]), v[2]
            m = self.matrix(lh, la, rho)
            out = [np.tril(m, -1).sum() - hda[0], np.trace(m) - hda[1], np.triu(m, 1).sum() - hda[2]]
            for key, mask, weight in (("over25", self.over25, 1.0), ("over15", self.over15, 0.6), ("btts_yes", self.btts, 0.6)):
                if key in goals:
                    out.append(weight * (m[mask].sum() - goals[key]))
            out.append(0.02 * (np.log(lh + la) - np.log(total_prior)))
            out.append(0.05 * (rho + 0.05))
            return np.array(out)

        x0 = np.array([np.log(total_prior * 0.55), np.log(total_prior * 0.45), -0.05])
        lower = np.array([np.log(0.05), np.log(0.05), -0.2])
        upper = np.array([np.log(6.0), np.log(6.0), 0.2])
        res = least_squares(residuals, np.clip(x0, lower, upper), bounds=(lower, upper))
        return float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(res.x[2])


class MarketLayer:

    def __init__(self, hda_calibrator: Any, hda_pool_weight: float,
                 goal_models: Dict[str, GoalMarketModel], base_rates: Dict[str, float]) -> None:
        self.version = MARKET_LAYER_VERSION
        self.hda_calibrator = hda_calibrator
        self.hda_pool_weight = hda_pool_weight
        self.goal_models = goal_models
        self.base_rates = base_rates

    def apply_hda(self, proba: Sequence[float], odds: Optional[Dict[str, float]]) -> np.ndarray:
        p = normalize_probas(proba, EPS)
        if self.hda_calibrator is not None:
            p = self.hda_calibrator.transform(p)
        if odds and all(k in odds for k in ("home", "draw", "away")):
            q = devig([odds["home"], odds["draw"], odds["away"]])
            p = pool_multi(p, q.reshape(1, -1), self.hda_pool_weight)
        return p[0]

    def goal_probs(self, x_selected: np.ndarray, odds: Optional[Dict[str, float]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for key, model in self.goal_models.items():
            p = float(model.predict(x_selected)[0])
            q = pair_probability(odds, *ODDS_PAIRS[key])
            if q is not None:
                p = float(pool_binary(p, q, model.pool_weight))
            out[key] = p
        if "over15" in out and "over25" in out:
            out["over25"] = min(out["over25"], out["over15"])
        if "over15" in out and "btts_yes" in out:
            out["btts_yes"] = min(out["btts_yes"], out["over15"])
        return out


class MarketLayerTrainer:

    def __init__(self, names: Sequence[str]) -> None:
        self.index = {name: i for i, name in enumerate(names)}
        self.lines: List[str] = []

    def _column(self, X: np.ndarray, name: str) -> Optional[np.ndarray]:
        return X[:, self.index[name]] if name in self.index else None

    def fit(self, X: np.ndarray, y: np.ndarray, gh: np.ndarray, ga: np.ndarray, cuts: Tuple[int, int, int],
            p_calib: np.ndarray, p_test: np.ndarray) -> MarketLayer:
        c_tr, c_va, c_ca = cuts
        y = np.asarray(y).astype(int)
        gh, ga = np.asarray(gh, dtype=float), np.asarray(ga, dtype=float)
        y_calib, y_test = y[c_va:c_ca], y[c_ca:]
        calibrator, status, _ = fit_guarded_calibrator(p_calib, y_calib)
        cal_calib = calibrator.transform(p_calib) if calibrator is not None else normalize_probas(p_calib, EPS)
        cal_test = calibrator.transform(p_test) if calibrator is not None else normalize_probas(p_test, EPS)

        weight = DEFAULT_POOL_WEIGHT
        columns = [self._column(X, name) for name in HDA_COLUMNS]
        if all(c is not None for c in columns):
            q = np.column_stack(columns)
            q_calib, q_test = q[c_va:c_ca], q[c_ca:]
            known = np.isfinite(q_calib).all(axis=1)
            if known.sum() >= MIN_POOL_SAMPLES:
                res = minimize_scalar(
                    lambda w: safe_log_loss(y_calib[known], pool_multi(cal_calib[known], q_calib[known], w)),
                    bounds=(0.0, 1.0), method="bounded")
                weight = float(res.x)
                seen = np.isfinite(q_test).all(axis=1)
                if seen.any():
                    cal_test = cal_test.copy()
                    cal_test[seen] = pool_multi(cal_test[seen], q_test[seen], weight)
                    self.lines.append(f"marché seul TEST {safe_log_loss(y_test[seen], q_test[seen]):.4f} ({int(seen.sum())} matchs)")
        self.p_test_final = cal_test
        self.lines.append(f"1X2 [{status}] poids modèle {weight:.2f} | TEST {safe_log_loss(y_test, p_test):.4f} → {safe_log_loss(y_test, cal_test):.4f}")

        total = gh + ga
        targets = {
            "over15": (total > 1.5).astype(int),
            "over25": (total > 2.5).astype(int),
            "btts_yes": ((gh > 0) & (ga > 0)).astype(int),
        }
        models: Dict[str, GoalMarketModel] = {}
        for key, target in targets.items():
            model = GoalMarketModel(key).fit(X, target, self._column(X, MARKET_COLUMNS[key]), c_tr, c_ca)
            models[key] = model
            if model.report:
                r = model.report
                self.lines.append(
                    f"{key} {'validé' if model.validated else 'fréquence de base'} | TEST {r['test_ll']:.4f} "
                    f"(base {r['base_ll']:.4f}) | prédit {r['predicted'] * 100:.1f}% observé {r['observed'] * 100:.1f}%")

        h, d, a = (float((y[:c_ca] == k).mean()) for k in range(3))
        base = {"home": h, "draw": d, "away": a, "1x": h + d, "x2": d + a, "12": h + a}
        for key, under, label in (("over15", "under_1_5", "over_1_5"), ("over25", "under_2_5", "over_2_5"), ("btts_yes", "btts_no", "btts_yes")):
            rate = float(targets[key][:c_ca].mean())
            base[label], base[under] = rate, 1.0 - rate
        return MarketLayer(calibrator, weight, models, base)
