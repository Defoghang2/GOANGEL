import sys
sys.path[:0] = ["."]
import numpy as np
from sklearn.metrics import log_loss
from stat_models import (EloRatingModel, BayesianDynamicStrengthModel, OrdinalRegressionModel, NegativeBinomialRegressionModel,
                         SkellamModel, CopulaModel, MonteCarloSimulator)

def world(n=6000, T=20, seed=0):
    r = np.random.default_rng(seed)
    att, de = r.normal(0, .3, T), r.normal(0, .25, T)
    th, ta, gh, ga = [], [], [], []
    for _ in range(n):
        h, a = r.choice(T, 2, replace=False)
        th.append(f"t{h}"); ta.append(f"t{a}")
        gh.append(int(r.poisson(np.exp(.28 + att[h] - de[a])))); ga.append(int(r.poisson(np.exp(att[a] - de[h]))))
    return th, ta, np.array(gh), np.array(ga)

def outcome(gh, ga):
    return np.where(gh > ga, 0, np.where(gh == ga, 1, 2))

def check_team_model(model):
    th, ta, gh, ga = world()
    c = int(len(th) * .75)
    model.fit(list(gh[:c]), list(ga[:c]), th[:c], ta[:c])
    P = np.array([model.predict_proba_1x2(h, a) for h, a in zip(th[c:], ta[c:])])
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-6) and (P >= 0).all()
    y = outcome(gh[c:], ga[c:])
    prior = np.bincount(outcome(gh[:c], ga[:c]), minlength=3) / c
    ll, base = log_loss(y, P, labels=[0, 1, 2]), log_loss(y, np.tile(prior, (len(y), 1)), labels=[0, 1, 2])
    print(type(model).__name__, round(ll, 4), "vs constant", round(base, 4))
    assert ll < base - 0.01

def test_elo_model_beats_constant():
    check_team_model(EloRatingModel())

def test_bayesian_dynamic_strength_beats_constant():
    check_team_model(BayesianDynamicStrengthModel())

def test_unknown_teams_get_valid_probabilities():
    th, ta, gh, ga = world(500)
    for m in (EloRatingModel(), BayesianDynamicStrengthModel()):
        m.fit(list(gh), list(ga), th, ta)
        p = m.predict_proba_1x2("inconnu1", "inconnu2")
        assert abs(p.sum() - 1) < 1e-6 and (p > 0).all()

def feature_world(n=5000, seed=3):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, 12))
    mh, ma = np.exp(.25 + .35 * X[:, 0] - .2 * X[:, 1]), np.exp(-.05 - .3 * X[:, 0] + .25 * X[:, 2])
    gh, ga = r.poisson(mh), r.poisson(ma)
    return X, outcome(gh, ga), gh, ga

def test_ordinal_regression_beats_constant():
    X, y, _, _ = feature_world(); c = 3800
    m = OrdinalRegressionModel().fit(X[:c], y[:c])
    P = m.predict_proba(X[c:])
    assert np.allclose(P.sum(axis=1), 1) and list(m.classes_) == [0, 1, 2]
    prior = np.bincount(y[:c], minlength=3) / c
    assert log_loss(y[c:], P, labels=[0, 1, 2]) < log_loss(y[c:], np.tile(prior, (len(y) - c, 1)), labels=[0, 1, 2]) - 0.01

def test_negative_binomial_regression_beats_constant():
    X, y, gh, ga = feature_world(); c = 3800
    m = NegativeBinomialRegressionModel().fit(X[:c], y[:c], gh[:c], ga[:c])
    P = m.predict_proba(X[c:])
    assert np.allclose(P.sum(axis=1), 1) and P.shape == (len(y) - c, 3)
    prior = np.bincount(y[:c], minlength=3) / c
    ll = log_loss(y[c:], P, labels=[0, 1, 2]); base = log_loss(y[c:], np.tile(prior, (len(y) - c, 1)), labels=[0, 1, 2])
    print("NegBinReg", round(ll, 4), "vs", round(base, 4))
    assert ll < base - 0.01


def poisson_pmf(lam):
    from scipy.stats import poisson
    return poisson.pmf(np.arange(12), lam)


def team_spread(model):
    th, ta, gh, ga = world(5000, seed=9)
    model.fit(list(gh), list(ga), th, ta)
    scores = [model.predict_proba_1x2(t, "t0")[0] - model.predict_proba_1x2("t0", t)[2] for t in sorted(set(th)) if t != "t0"]
    return max(scores) - min(scores)


def test_skellam_beats_constant_and_depends_on_teams():
    check_team_model(SkellamModel())
    assert team_spread(SkellamModel()) > 0.05


def test_copula_beats_constant_and_depends_on_teams():
    check_team_model(CopulaModel())
    assert team_spread(CopulaModel()) > 0.05


def test_monte_carlo_beats_constant_and_depends_on_teams():
    check_team_model(MonteCarloSimulator(n_sim=6000))
    assert team_spread(MonteCarloSimulator(n_sim=6000)) > 0.05


def test_previous_defect_is_gone_predictions_are_not_constant():
    th, ta, gh, ga = world(3000, seed=2)
    for model in (SkellamModel(), CopulaModel(), MonteCarloSimulator(n_sim=4000)):
        model.fit(list(gh), list(ga), th, ta)
        preds = np.array([model.predict_proba_1x2(h, a) for h, a in list(zip(th, ta))[:200]])
        assert preds[:, 0].std() > 0.05, type(model).__name__


def test_monte_carlo_converges_to_the_analytic_poisson_result():
    th, ta, gh, ga = world(3000, seed=5)
    mc = MonteCarloSimulator(n_sim=60000).fit(list(gh), list(ga), th, ta)
    sk = SkellamModel().fit(list(gh), list(ga), th, ta)
    sk.draw_inflation = 0.0
    assert np.abs(mc.predict_proba_1x2("t1", "t2") - sk.predict_proba_1x2("t1", "t2")).max() < 0.012


def test_copula_probabilities_are_valid_for_any_dependence():
    cop = CopulaModel()
    for theta in cop.THETA_GRID:
        grid = cop.joint(1.6, 1.1, theta)
        assert abs(grid.sum() - 1) < 1e-9 and (grid >= 0).all()
    ref = np.outer(poisson_pmf(1.6), poisson_pmf(1.1))
    assert np.abs(cop.joint(1.6, 1.1, 1e-3) - ref / ref.sum()).max() < 5e-3
