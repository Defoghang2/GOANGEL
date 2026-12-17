import json
import os
import pickle
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
os.environ.setdefault("GOANGEL_CACHE_DIR", tempfile.mkdtemp())
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]
import numpy as np

import features
import main


def test_lr_factory_uses_no_removed_argument_and_fits_quietly():
    X = np.random.default_rng(0).normal(size=(300, 4))
    y = np.arange(300) % 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model = features._make_lr_factory()().fit(X, y)
    assert model.predict_proba(X).shape == (300, 3)


def test_wrongly_skipped_model_is_scheduled_again():
    main.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = main.MODELS_DIR / "ml_LR.pkl"
    path.write_bytes(pickle.dumps({"model": None, "type": "LR", "skipped": True}))
    dependents = ("train_lr", "finalize_lr", "train_stacking", "finalize_agg")
    for stage in dependents:
        marker = main._stage_done_path(stage)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"stage": stage}))
    assert main._invalidate_recovered_models() == 1
    assert not path.exists()
    assert not any(main._stage_done_path(stage).exists() for stage in dependents)
    assert main._invalidate_recovered_models() == 0


def _prepare_files():
    from pathlib import Path
    for rel in ("historical.pkl", "stages/features.pkl"):
        p = Path(main.CACHE_DIR) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 64)
    return Path(main.CACHE_DIR)


def _reset_attempts(stage):
    main._stage_attempts_path(stage).unlink(missing_ok=True)
    main._stage_done_path(stage).unlink(missing_ok=True)


def test_invalid_environment_consumes_no_attempt_and_prepare_skips_the_guard():
    root = _prepare_files()
    stage = "train_xgb"
    _reset_attempts(stage)
    hist = root / "historical.pkl"
    hist.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    assert main._stage_run(stage) == 1
    assert main._read_attempts(stage)["count"] == 0
    hist.unlink()
    assert main._stage_run(stage) == 1
    assert main._read_attempts(stage)["count"] == 0
    calls = []
    original = main._stage_prepare
    main._stage_prepare = lambda: calls.append("prepare")
    _reset_attempts("prepare")
    try:
        main._stage_run("prepare")
    finally:
        main._stage_prepare = original
        _reset_attempts("prepare")
    assert calls == ["prepare"]
    _prepare_files()


def test_missing_dependency_gives_the_attempt_back():
    _prepare_files()
    stage = "train_xgb"
    _reset_attempts(stage)
    original = main._stage_train_ml_model

    def boom(name):
        raise ModuleNotFoundError("No module named 'xgboost'")
    main._stage_train_ml_model = boom
    try:
        assert main._stage_run(stage) == 1
    finally:
        main._stage_train_ml_model = original
    assert main._read_attempts(stage)["count"] == 0


def test_real_failures_consume_attempts_and_exhaustion_stops_without_counting_more():
    _prepare_files()
    stage = "train_xgb"
    _reset_attempts(stage)
    original = main._stage_train_ml_model

    def fail(name):
        raise RuntimeError("échec réel du modèle")
    main._stage_train_ml_model = fail
    try:
        for expected in range(1, main._MAX_ATTEMPTS_DEFAULT + 1):
            assert main._stage_run(stage) == 1
            assert main._read_attempts(stage)["count"] == expected
        assert main._stage_run(stage) == 3
        assert main._read_attempts(stage)["count"] == main._MAX_ATTEMPTS_DEFAULT
    finally:
        main._stage_train_ml_model = original
        _reset_attempts(stage)


def test_pb_resource_interruption_refunds_the_stage_attempt():
    _prepare_files()
    stage = "train_pb_poisson"
    _reset_attempts(stage)
    original = main._stage_train_pb_model

    def interrupted(name):
        raise main.PBResourceInterruption("ajustement interrompu après 10 s")
    main._stage_train_pb_model = interrupted
    try:
        assert main._stage_run(stage) == 42
    finally:
        main._stage_train_pb_model = original
    assert main._read_attempts(stage)["count"] == 0


def test_gate_keeps_every_model_with_skill_and_explains_the_others():
    from goangel_core import skill_gate, explain_gate
    val = {"A": 1.00, "B": 1.05, "C": 1.09, "D": 1.12, "E": float("inf")}
    prior = 1.10
    kept = skill_gate(val, prior, min_skill=0.0, max_gap_to_best=0.10)
    assert sorted(kept) == ["A", "B", "C"]
    reasons = explain_gate(val, prior, min_skill=0.0, max_gap_to_best=0.10)
    assert set(reasons) == {"D", "E"}
    assert "constant" in reasons["D"]
