import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [ROOT]

import ops as O
import storage_mode as S


class FakeRunner:
    def __init__(self, listings=None, fail_push=False):
        self.calls = []
        self.listings = listings or {}
        self.fail_push = fail_push
        self.tokens_dropped = []

    def __call__(self, args, cwd=None, drop_tokens=False):
        args = list(args)
        self.calls.append(args)
        self.tokens_dropped.append(drop_tokens)
        if args[:3] == ["git", "remote", "get-url"]:
            return 1, ""
        if args[:2] == ["git", "push"] and self.fail_push:
            return 1, "rejected"
        if args[0] == "gh":
            for key, text in self.listings.items():
                if key in args:
                    return 0, text
        return 0, ""


def _folder():
    root = Path(tempfile.mkdtemp())
    (root / "main.py").write_text("x=1")
    (root / "config.py").write_text("x=1")
    (root / ".env").write_text("SECRET=1")
    (root / ".env.local").write_text("SECRET=2")
    (root / ".github").mkdir()
    (root / ".github" / "keep.yml").write_text("a: 1")
    (root / "cache" / "stages").mkdir(parents=True)
    (root / "cache" / "historical.pkl").write_bytes(b"d")
    (root / "checkpoints").mkdir()
    (root / "training.log").write_text("log")
    (root / "model.pkl").write_bytes(b"m")
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "a.pyc").write_bytes(b"c")
    (root / "storage_mode.json").write_text('{"mode": "HS"}')
    return root


def _ops(root, runner, stable=True, answer="OUI"):
    out = []
    ops = O.FolderOps(root, runner, probe=lambda: (stable, 0.1), out=out.append,
                      ask=lambda _p: answer, sleeper=lambda _s: None)
    return ops, out


def test_local_purge_spares_secrets_and_code():
    root = _folder()
    removed = O.LocalPurge(root).run()
    assert (root / ".env").exists() and (root / ".env.local").exists()
    assert (root / "main.py").exists() and (root / ".github" / "keep.yml").exists()
    for gone in ("cache", "checkpoints", "training.log", "model.pkl", "__pycache__", "storage_mode.json"):
        assert not (root / gone).exists(), gone
    assert removed


def test_purge_refuses_foreign_folder():
    try:
        O.LocalPurge(Path(tempfile.mkdtemp())).run()
    except RuntimeError:
        return
    raise AssertionError("dossier non GOANGEL accepté")


def test_base_online_sequence_and_messages():
    root = _folder()
    runner = FakeRunner({"databaseId": "11\n12\n", "id": "5\n"})
    ops, out = _ops(root, runner)
    rc = ops.base(assume_yes=True, repo="Me/Repo")
    assert rc == 0
    text = "\n".join(out)
    assert O.MSG_STABLE in text and O.MSG_BASE_DONE in text and O.MSG_UNSTABLE not in text
    assert text.index(O.MSG_BASE_DONE) < text.index("Code poussé")
    flat = [" ".join(c) for c in runner.calls]
    assert any("workflow disable sync-drive.yml --repo Me/Repo" in c for c in flat)
    assert any("DELETE repos/Me/Repo/git/refs/heads/cache-auto" in c for c in flat)
    assert any(c.startswith("gh run cancel 11") for c in flat)
    assert any(c.startswith("gh run delete 12") for c in flat)
    assert any(c.startswith("gh cache delete 5") for c in flat)
    assert any(c.startswith("git push -f origin main") for c in flat)
    assert not any("secret" in c for c in flat)
    assert all(runner.tokens_dropped[i] for i, c in enumerate(runner.calls) if c[0] in ("gh", "git"))
    assert not (root / "cache").exists() and (root / ".env").exists()


def test_base_without_confirmation_changes_nothing():
    root = _folder()
    runner = FakeRunner()
    ops, out = _ops(root, runner, answer="non")
    assert ops.base() == 1
    assert (root / "cache").exists() and not runner.calls


def test_base_offline_cleans_local_and_prints_unstable_message():
    root = _folder()
    runner = FakeRunner()
    ops, out = _ops(root, runner, stable=False)
    assert ops.base(assume_yes=True) == 1
    text = "\n".join(out)
    assert O.MSG_UNSTABLE in text and O.MSG_STABLE not in text and O.MSG_BASE_DONE not in text
    assert not (root / "cache").exists()
    assert not any(c[0] == "gh" for c in runner.calls)


def test_base_drive_purge_only_with_flag():
    root = _folder()
    runner = FakeRunner()
    ops, _ = _ops(root, runner)
    ops.base(assume_yes=True, repo="a/b")
    assert not any(c[0] == "rclone" for c in runner.calls)
    root = _folder()
    runner = FakeRunner()
    ops, _ = _ops(root, runner)
    ops.base(assume_yes=True, drive=True, repo="a/b")
    assert any(c[:2] == ["rclone", "purge"] for c in runner.calls)


def test_base_push_failure_reports_error():
    root = _folder()
    runner = FakeRunner(fail_push=True)
    ops, out = _ops(root, runner)
    assert ops.base(assume_yes=True, repo="a/b") == 1
    assert any("Push refusé" in line for line in out)


def test_set_mode_writes_file_and_rejects_unknown():
    root = _folder()
    runner = FakeRunner()
    ops, out = _ops(root, runner)
    assert ops.set_mode("NO SAVED RUNNER") == 0
    assert S.read_mode(root, env={}) == "NSR"
    assert ops.set_mode("bidon") == 2


def test_connection_stability_rules():
    assert O.connection_is_stable(lambda: (True, 0.2))
    assert not O.connection_is_stable(lambda: (False, 0.2))
    assert not O.connection_is_stable(lambda: (True, 9.0))


def _bash(root, snippet, cwd=None):
    script = f'cd "{cwd or root}" && . "{root}/goangel_cmds.sh" && {snippet}'
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_shell_commands_and_help_distinction():
    root = Path(tempfile.mkdtemp())
    for name in ("goangel_cmds.sh", "ops.py", "storage_mode.py"):
        (root / name).write_text(Path(ROOT, name).read_text(encoding="utf-8"), encoding="utf-8")
    (root / "main.py").write_text("x=1")
    (root / "config.py").write_text("x=1")
    res = _bash(root, "NSR")
    assert res.returncode == 0 and "NSR" in res.stdout, res.stdout + res.stderr
    assert S.read_mode(root, env={}) == "NSR"
    res = _bash(root, "NO SAVED DRIVE")
    assert S.read_mode(root, env={}) == "NSD", res.stdout + res.stderr
    res = _bash(root, "HYBRIDE SAVED")
    assert S.read_mode(root, env={}) == "HS"
    res = _bash(root, "SAVED DRIVE ALLS")
    assert S.read_mode(root, env={}) == "SDA"
    res = _bash(root, "SAVED RUNNER ALLS")
    assert S.read_mode(root, env={}) == "SRA"
    res = _bash(root, "help")
    assert "COMMANDES DU DOSSIER GOANGEL" in res.stdout, res.stdout + res.stderr
    res = _bash(root, "help cd")
    assert "COMMANDES DU DOSSIER" not in res.stdout and "cd" in res.stdout
    other = Path(tempfile.mkdtemp())
    res = _bash(root, "help cd", cwd=other)
    assert "COMMANDES DU DOSSIER" not in res.stdout
    res = _bash(root, "SDA", cwd=other)
    assert res.returncode != 0 and "dossier" in res.stdout


def test_direct_execution_of_cmds_script():
    root = Path(tempfile.mkdtemp())
    for name in ("goangel_cmds.sh", "ops.py", "storage_mode.py"):
        (root / name).write_text(Path(ROOT, name).read_text(encoding="utf-8"), encoding="utf-8")
    (root / "main.py").write_text("x=1")
    (root / "config.py").write_text("x=1")
    res = subprocess.run(["bash", str(root / "goangel_cmds.sh"), "sra"], cwd=str(root), capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert S.read_mode(root, env={}) == "SRA"


def test_installer_is_idempotent():
    home = Path(tempfile.mkdtemp())
    env = dict(os.environ, HOME=str(home))
    for _ in range(2):
        subprocess.run(["bash", os.path.join(ROOT, "install_commands.sh")], env=env, capture_output=True, text=True)
    content = (home / ".bashrc").read_text()
    assert content.count("# GOANGEL commandes du dossier") == 1 and "goangel_cmds.sh" in content
