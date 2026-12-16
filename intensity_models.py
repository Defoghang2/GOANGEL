from typing import Any, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.stats import poisson, skellam
from sklearn.linear_model import PoissonRegressor

from config import MC_N_SIMULATIONS, MODEL_RANDOM_SEED

INTENSITY_VERSION = "team-intensity-v1"
INTENSITY_MODELS = ("SkellamModel", "CopulaModel", "MonteCarloSimulator")


class TeamIntensityModel:

    def __init__(self, half_life_days: float = 365.0, prior_matches: float = 5.0) -> None:
        self.half_life_days = half_life_days
        self.prior_matches = prior_matches
        self.classes_ = np.array([0, 1, 2])
        self._estimator_type = "classifier"
        self.teams_: dict = {}

    def _time_weights(self, dates: Optional[Sequence[Any]], n: int) -> np.ndarray:
        if dates is None or len(dates) != n:
            return np.ones(n)
        stamps = pd.to_datetime(pd.Series(list(dates)), errors="coerce", utc=True)
        if stamps.isna().all():
            return np.ones(n)
        age = (stamps.max() - stamps).dt.total_seconds().to_numpy() / 86400.0
        age = np.where(np.isfinite(age), age, np.nanmax(age))
        return np.exp(-np.log(2.0) * age / self.half_life_days)

    def fit(self, gh, ga, th, ta, dates=None) -> "TeamIntensityModel":
        gh, ga = np.asarray(gh, dtype=float), np.asarray(ga, dtype=float)
        n = len(gh)
        self.teams_ = {team: i for i, team in enumerate(sorted({str(t) for t in th} | {str(t) for t in ta}))}
        n_teams = len(self.teams_)
        home = np.array([self.teams_[str(t)] for t in th])
        away = np.array([self.teams_[str(t)] for t in ta])
        rows = np.arange(2 * n)
        attack = 1 + np.concatenate([home, away])
        defence = 1 + n_teams + np.concatenate([away, home])
        row_index = np.concatenate([rows, rows, np.arange(n)])
        col_index = np.concatenate([attack, defence, np.zeros(n, dtype=int)])
        design = sparse.csr_matrix((np.ones(len(row_index)), (row_index, col_index)), shape=(2 * n, 1 + 2 * n_teams))
        weight = np.tile(self._time_weights(dates, n), 2)
        model = PoissonRegressor(alpha=self.prior_matches / weight.sum(), max_iter=1000, tol=1e-7)
        model.fit(design, np.concatenate([gh, ga]), sample_weight=weight)
        self.intercept_ = float(model.intercept_)
        self.home_advantage_ = float(model.coef_[0])
        self.attack_ = model.coef_[1:1 + n_teams].copy()
        self.defence_ = model.coef_[1 + n_teams:].copy()
        lh, la = self._intensity_arrays(home, away)
        self._fit_dependence(gh, ga, lh, la, weight[:n])
        return self

    def _intensity_arrays(self, home: np.ndarray, away: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lh = np.exp(self.intercept_ + self.home_advantage_ + self.attack_[home] + self.defence_[away])
        la = np.exp(self.intercept_ + self.attack_[away] + self.defence_[home])
        return np.clip(lh, 0.05, 6.0), np.clip(la, 0.05, 6.0)

    def intensities(self, home: str, away: str) -> Tuple[float, float]:
        i, j = self.teams_.get(str(home)), self.teams_.get(str(away))
        attack_h = self.attack_[i] if i is not None else 0.0
        defence_h = self.defence_[i] if i is not None else 0.0
        attack_a = self.attack_[j] if j is not None else 0.0
        defence_a = self.defence_[j] if j is not None else 0.0
        lh = np.exp(self.intercept_ + self.home_advantage_ + attack_h + defence_a)
        la = np.exp(self.intercept_ + attack_a + defence_h)
        return float(np.clip(lh, 0.05, 6.0)), float(np.clip(la, 0.05, 6.0))

    def _fit_dependence(self, gh, ga, lh, la, weight) -> None:
        return None

    def _outcomes(self, lh: float, la: float) -> np.ndarray:
        raise NotImplementedError

    def predict_proba_1x2(self, home, away) -> np.ndarray:
        p = np.clip(self._outcomes(*self.intensities(home, away)), 1e-9, 1.0)
        return p / p.sum()

    def predict_proba(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and "home_key" in X.columns and "away_key" in X.columns:
            return np.vstack([self.predict_proba_1x2(h, a) for h, a in zip(X["home_key"], X["away_key"])])
        raise ValueError(f"{type(self).__name__}.predict_proba(X) attend un DataFrame avec home_key/away_key")

    def __sklearn_is_fitted__(self) -> bool:
        return bool(self.teams_)


class SkellamModel(TeamIntensityModel):

    def _fit_dependence(self, gh, ga, lh, la, weight) -> None:
        draw = gh == ga
        p_draw = skellam.pmf(0, lh, la)

        def loss(pi: float) -> float:
            q = np.where(draw, pi + (1.0 - pi) * p_draw, (1.0 - pi) * (1.0 - p_draw))
            return float(-np.sum(weight * np.log(np.clip(q, 1e-12, 1.0))))

        self.zero_inflation_ = float(minimize_scalar(loss, bounds=(0.0, 0.15), method="bounded").x)

    def _outcomes(self, lh: float, la: float) -> np.ndarray:
        pi = self.zero_inflation_
        draw = float(skellam.pmf(0, lh, la))
        home = float(skellam.sf(0, lh, la))
        return np.array([(1.0 - pi) * home, pi + (1.0 - pi) * draw, (1.0 - pi) * max(0.0, 1.0 - home - draw)])


class CopulaModel(TeamIntensityModel):
    GRID = 12

    @staticmethod
    def frank(u: np.ndarray, v: np.ndarray, theta: float) -> np.ndarray:
        if abs(theta) < 1e-6:
            return u * v
        return -np.log1p(np.expm1(-theta * u) * np.expm1(-theta * v) / np.expm1(-theta)) / theta

    def _fit_dependence(self, gh, ga, lh, la, weight) -> None:
        u1, u0 = poisson.cdf(gh, lh), poisson.cdf(gh - 1, lh)
        v1, v0 = poisson.cdf(ga, la), poisson.cdf(ga - 1, la)

        def loss(theta: float) -> float:
            p = (self.frank(u1, v1, theta) - self.frank(u0, v1, theta)
                 - self.frank(u1, v0, theta) + self.frank(u0, v0, theta))
            return float(-np.sum(weight * np.log(np.clip(p, 1e-12, 1.0))))

        self.theta_ = float(minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded").x)

    def _outcomes(self, lh: float, la: float) -> np.ndarray:
        ks = np.arange(-1, self.GRID)
        joint = self.frank(poisson.cdf(ks, lh)[:, None], poisson.cdf(ks, la)[None, :], self.theta_)
        m = np.clip(joint[1:, 1:] - joint[:-1, 1:] - joint[1:, :-1] + joint[:-1, :-1], 0.0, None)
        return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])


class MonteCarloSimulator(TeamIntensityModel):

    def _fit_dependence(self, gh, ga, lh, la, weight) -> None:
        mean = np.concatenate([lh, la])
        goals = np.concatenate([gh, ga])
        w = np.concatenate([weight, weight])
        excess = float(np.sum(w * ((goals - mean) ** 2 - mean)))
        shape = float(np.sum(w * mean ** 2)) / excess if excess > 0 else 500.0
        self.shape_ = float(np.clip(shape, 3.0, 500.0))

    def _outcomes(self, lh: float, la: float) -> np.ndarray:
        rng = np.random.default_rng(MODEL_RANDOM_SEED)
        gh = rng.poisson(rng.gamma(self.shape_, lh / self.shape_, MC_N_SIMULATIONS))
        ga = rng.poisson(rng.gamma(self.shape_, la / self.shape_, MC_N_SIMULATIONS))
        return np.array([(gh > ga).mean(), (gh == ga).mean(), (gh < ga).mean()])
