import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
import numpy as np
import pandas as pd

from audit import PredictionAudit, AuditCorrector


def _markets(p_draw=0.25, over25=0.5):
    rest = (1.0 - p_draw) / 2
    return {"home_draw_away": [rest, p_draw, rest], "over15": 0.75, "over25": over25, "btts_yes": 0.5}


def _build(n, draw_rate, seed=0, calibrated=False):
    rng = np.random.default_rng(seed)
    audit = PredictionAudit(Path(tempfile.mkdtemp()) / "audit.csv")
    rows = []
    start = pd.Timestamp("2026-01-01")
    for i in range(n):
        day = start + pd.Timedelta(days=i)
        p_draw = float(rng.uniform(0.2, 0.3))
        audit.log(day, f"h{i}", f"a{i}", _markets(p_draw=p_draw))
        if rng.random() < (p_draw if calibrated else draw_rate):
            gh, ga = 1, 1
        else:
            gh, ga = (2, 0) if rng.random() < 0.5 else (0, 2)
        rows.append({"home_key": f"h{i}", "away_key": f"a{i}", "date_parsed": day.tz_localize("UTC"), "goals_home": gh, "goals_away": ga})
    return audit, pd.DataFrame(rows)


def test_log_is_idempotent_and_ignores_invalid_markets():
    audit = PredictionAudit(Path(tempfile.mkdtemp()) / "a.csv")
    assert audit.log("2026-03-01", "x", "y", _markets())
    assert audit.log("2026-03-01", "x", "y", _markets(0.3))
    assert len(audit._load()) == 1
    assert not audit.log("2026-03-01", "x", "z", {"insufficient_data": True})
    assert not audit.log("2026-03-01", "x", "z", {"home_draw_away": [None, None, None]})


def test_no_correction_below_minimum_sample():
    audit, hist = _build(80, 0.5)
    assert not audit.fit(hist).active()


def test_systematic_draw_underestimation_is_corrected():
    audit, hist = _build(500, 0.50)
    corrector = audit.fit(hist)
    assert "draw" in corrector.correctors
    out = corrector.apply(_markets(0.25))
    h, d, a = out["home_draw_away"]
    assert d > 0.40 and abs(h + d + a - 1.0) < 1e-9


def test_calibrated_model_is_left_untouched():
    audit, hist = _build(500, 0.0, seed=3, calibrated=True)
    assert "draw" not in audit.fit(hist).correctors


def test_report_lists_all_markets():
    audit, hist = _build(300, 0.5)
    text = "\n".join(audit.report(hist))
    assert "Nul" in text and "+2.5 buts" in text and "BTTS" in text and "résultats connus" in text


def test_empty_corrector_is_identity():
    m = _markets()
    assert AuditCorrector().apply(m) == m
