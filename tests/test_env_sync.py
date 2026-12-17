import os
import pickle
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from env_sync import SklearnEnvironmentSync


def _cache():
    folder = Path(tempfile.mkdtemp())
    X = np.random.default_rng(0).normal(size=(60, 3))
    payload = ({"Tree": DecisionTreeClassifier().fit(X, np.arange(60) % 3), "Scaler": StandardScaler().fit(X)}, [])
    (folder / "models.pkl").write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    return folder


def test_version_is_read_without_loading_the_model():
    assert SklearnEnvironmentSync(_cache()).model_version() == sklearn.__version__


def test_aligned_environment_loads_without_installing():
    sync = SklearnEnvironmentSync(_cache())
    assert sync.mismatch() is None
    assert sync.run() == 0


def test_python_requirement_of_recent_releases():
    assert SklearnEnvironmentSync.required_python("1.10.0") == (3, 12)
