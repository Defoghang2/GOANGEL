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
