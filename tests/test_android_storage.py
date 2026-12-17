import io
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("BZZOIRO_TOKENS", "tok_aaaaaaaaaaaa")
os.environ.setdefault("GOANGEL_CACHE_DIR", tempfile.mkdtemp())
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.join(HERE, "..")]

import android_storage as A


def _storage():
    root = Path(tempfile.mkdtemp()) / "IA-GOANGEL"
    return A.AndroidStorage(root=str(root), fallback_root=str(Path(tempfile.mkdtemp()) / "pending")), root


def test_first_run_creates_the_full_architecture_once():
    st, root = _storage()
    assert st.initialize() and st.initialize()
    assert (root / "GOANGEL.txt").is_file()
    for name in A.SUBDIRS:
        assert (root / name).is_dir()


def test_predictions_are_timestamped_clean_and_never_overwritten():
    st, root = _storage()
    st.initialize()
    now = datetime(2026, 12, 17, 8, 1, 2)
    first = st.save_prediction("2026-12-18", "\x1b[1;36m1X2 : 52%\x1b[0m\nBTTS : 61%\n", now=now)
    second = st.save_prediction("2026-12-18", "autre contenu", now=now)
    assert first != second and first.exists() and second.exists()
    text = first.read_text(encoding="utf-8")
    assert "1X2 : 52%" in text and "\x1b" not in text and "17/12/2026 à 08:01:02" in text
    history = (root / "HISTORIQUE" / "historique.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(history) == 2


def test_recorder_keeps_terminal_output_and_saves_the_same_text():
    st, root = _storage()
    st.initialize()
    captured = io.StringIO()
    real = sys.stdout
    sys.stdout = captured
    try:
        with A.PredictionRecorder(st, "2026-12-18") as rec:
            print("\x1b[32mMatch A - B\x1b[0m")
            print("Over 2.5 : 58%")
    finally:
        sys.stdout = real
    assert "Match A - B" in captured.getvalue()
    saved = rec.saved_path.read_text(encoding="utf-8")
    assert "Match A - B" in saved and "Over 2.5 : 58%" in saved and "\x1b" not in saved
    assert sys.stdout is real


def test_unavailable_storage_never_blocks_and_flushes_later():
    base = Path(tempfile.mkdtemp())
    blocker = base / "file_not_dir"
    blocker.write_text("x")
    st = A.AndroidStorage(root=str(blocker / "IA-GOANGEL"), fallback_root=str(base / "pending"))
    assert st.initialize() is False
    saved = st.save_prediction("2026-12-18", "texte important")
    assert saved is not None and "pending" in str(saved) and saved.exists()
    assert "termux-setup-storage" in st.storage_hint()
    blocker.unlink()
    assert st.initialize() is True
    assert not list((base / "pending").rglob("*.txt"))
    assert list((st.root / "PREDICTIONS").glob("predictions_*.txt"))


def test_errors_inside_a_recorded_block_are_reported_and_propagated():
    st, root = _storage()
    st.initialize()
    real = sys.stdout
    try:
        try:
            with A.PredictionRecorder(st, "2026-12-18"):
                print("début")
                raise RuntimeError("panne simulée")
        except RuntimeError:
            pass
    finally:
        sys.stdout = real
    reports = list((root / "RAPPORTS").glob("erreur_execution_*.txt"))
    assert reports and "panne simulée" in reports[0].read_text(encoding="utf-8")


def test_non_android_without_override_does_nothing():
    for key in ("TERMUX_VERSION", "ANDROID_ROOT", "ANDROID_DATA", "GOANGEL_ANDROID_ROOT"):
        os.environ.pop(key, None)
    prefix = os.environ.pop("PREFIX", None)
    try:
        st = A.AndroidStorage(fallback_root=tempfile.mkdtemp())
        assert st.android is False and st.initialize() is False
    finally:
        if prefix is not None:
            os.environ["PREFIX"] = prefix
