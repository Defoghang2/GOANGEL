import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [ROOT]

import storage_mode as S


def _cache(stage_markers=(), historical=True):
    cache = Path(tempfile.mkdtemp())
    (cache / "stages" / "done").mkdir(parents=True)
    if historical:
        (cache / "historical.pkl").write_bytes(b"x" * 2000)
    for marker in stage_markers:
        (cache / "stages" / "done" / f"{marker}.done").write_text("ok")
    return cache


def test_default_mode_is_sda_without_file():
    root = Path(tempfile.mkdtemp())
    assert S.read_mode(root, env={}) == "SDA"
    plan = S.plan_for("SDA")
    assert plan.push_drive and not plan.push_runner and not plan.restore_runner


def test_aliases_all_resolve():
    cases = {
        "NO SAVED RUNNER": "NSR", "nsr": "NSR", "NO_SAVED_RUNNER": "NSR",
        "NO SAVED DRIVE": "NSD", "NSD": "NSD",
        "SAVED DRIVE ALLS": "SDA", "sda": "SDA",
        "SAVED RUNNER ALLS": "SRA", "SRA": "SRA",
        "HYBRIDE SAVED": "HS", "hs": "HS",
    }
    for text, code in cases.items():
        assert S.normalize(text) == code, text
    assert S.normalize("n'importe quoi") is None


def test_write_read_roundtrip_and_env_override():
    root = Path(tempfile.mkdtemp())
    S.write_mode("NO SAVED DRIVE", root)
    assert S.read_mode(root, env={}) == "NSD"
    assert S.read_mode(root, env={"STORAGE_MODE": "HS"}) == "HS"
    assert json.loads((root / "storage_mode.json").read_text())["mode"] == "NSD"


def test_mode_semantics():
    sda, nsr, sra, nsd, hs = (S.plan_for(c) for c in ("SDA", "NSR", "SRA", "NSD", "HS"))
    assert not sda.push_runner and not sda.restore_runner and not sda.strict_drive
    assert not nsr.push_runner and nsr.restore_drive and nsr.strict_drive
    assert sra.push_runner and not sra.push_drive and not sra.restore_drive
    assert not nsd.push_drive and nsd.strict_runner and nsd.restore_runner
    assert hs.push_drive and hs.push_runner and hs.strict_drive


def test_shell_exports_parse_in_bash():
    out = subprocess.run(
        ["bash", "-c", S.shell_exports(S.plan_for("HS")) + '; echo "$GOANGEL_STORAGE_MODE $SM_PUSH_DRIVE $SM_PUSH_RUNNER $SM_STRICT_DRIVE"'],
        capture_output=True, text=True,
    ).stdout.strip()
    assert out == "HS 1 1 1", out


def test_verify_requires_prepare_marker_and_historical():
    ok, msgs = S.verify_source("train_xgb", "drive", _cache([]))
    assert not ok and any("prepare.done" in m for m in msgs) and any("ARRÊT" in m for m in msgs)
    ok, msgs = S.verify_source("train_xgb", "drive", _cache(["prepare"], historical=False))
    assert not ok and any("historical.pkl" in m for m in msgs)
    ok, _ = S.verify_source("train_xgb", "drive", _cache(["prepare"]))
    assert ok


def test_verify_prepare_stage_passes_on_empty_cache():
    ok, _ = S.verify_source("prepare", "runner", Path(tempfile.mkdtemp()))
    assert ok


def test_verify_finalize_needs_its_train_marker():
    cache = _cache(["prepare"])
    ok, msgs = S.verify_source("finalize_xgb", "runner", cache)
    assert not ok and any("train_xgb.done" in m for m in msgs)
    (cache / "stages" / "done" / "train_xgb.done").write_text("ok")
    assert S.verify_source("finalize_xgb", "runner", cache)[0]


def test_verify_rejects_lfs_pointer():
    cache = _cache(["prepare"], historical=False)
    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\n" + b"p" * 1200
    (cache / "historical.pkl").write_bytes(pointer)
    assert not S.verify_source("train_xgb", "drive", cache)[0]


def test_cli_verify_exit_code_and_shell_output():
    cwd = tempfile.mkdtemp()
    env = dict(os.environ, GOANGEL_CACHE_DIR="cache")
    bad = subprocess.run([sys.executable, os.path.join(ROOT, "storage_mode.py"), "verify", "train_xgb", "drive"],
                         cwd=cwd, env=env, capture_output=True, text=True)
    assert bad.returncode == 4 and "ARRÊT" in bad.stdout
    env["STORAGE_MODE"] = "NSR"
    shell = subprocess.run([sys.executable, os.path.join(ROOT, "storage_mode.py"), "shell"],
                           cwd=cwd, env=env, capture_output=True, text=True)
    assert "GOANGEL_STORAGE_MODE=NSR" in shell.stdout and "SM_STRICT_DRIVE=1" in shell.stdout


def test_run_stage_uses_mode_plan():
    text = Path(ROOT, ".github", "scripts", "run_stage.sh").read_text(encoding="utf-8")
    for token in ("storage_mode.py shell", "SM_PUSH_RUNNER", "SM_PUSH_DRIVE", "SM_RESTORE_DRIVE",
                  "SM_RESTORE_RUNNER", "verify \"${STAGE}\" drive", "verify \"${STAGE}\" runner", "exit 5"):
        assert token in text, token
    assert "GOANGEL_GITHUB_PUSH=${GOANGEL_GH_PUSH_VALUE}" in text
    assert "GOANGEL_GITHUB_PUSH=true" not in text


def test_folder_help_lists_every_command():
    text = S.folder_help()
    for token in ("BASE", "NSR", "NSD", "SDA", "SRA", "HS", "NO SAVED RUNNER", "HYBRIDE SAVED"):
        assert token in text, token
