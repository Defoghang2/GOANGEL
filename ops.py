import fnmatch
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import storage_mode

ROOT_DIR: Path = Path(__file__).resolve().parent

DEFAULT_REPO: str = "Defoghang2/GOANGEL"
DEFAULT_BRANCH: str = "main"
DRIVE_REMOTE: str = "gdrive:GOANGEL/cache"

MSG_UNSTABLE: str = "😪 Désolé votre connexion est instable 🔎"
MSG_STABLE: str = "⚡ Wahou extrêmement rapide ⚡ connexion stable ⚡"
MSG_BASE_DONE: str = (
    "🎉 FÉLICITATIONS BASE PROPRE ET DÉPÔT GITHUB VIDÉ LE CODE ACTUEL DOIT ÊTRE POUSSÉ SUR GITHUB 🎉"
)

PURGE_DIRS: Tuple[str, ...] = ("cache", "checkpoints", "logs", ".cache", "build", "dist")
PURGE_FILE_PATTERNS: Tuple[str, ...] = (
    "*.pkl", "*.log", "*.tmp", "*.bak", "*.bak_*", "*.pyc", storage_mode.MODE_FILE_NAME,
)
PROTECTED_NAMES: Tuple[str, ...] = (".env", ".env.*", ".git", ".github", ".gitignore", ".gitattributes")
PROBE_HOST: str = "github.com"
PROBE_PORT: int = 443
PROBE_COUNT: int = 3
PROBE_TIMEOUT_S: float = 5.0
PROBE_MAX_LATENCY_S: float = 3.0
GH_LIST_LIMIT: str = "1000"

CommandRunner = Callable[[Sequence[str], Optional[Path], bool], Tuple[int, str]]
Probe = Callable[[], Tuple[bool, float]]
Printer = Callable[[str], None]
Asker = Callable[[str], str]


def shell_runner(args: Sequence[str], cwd: Optional[Path] = None, drop_tokens: bool = False) -> Tuple[int, str]:
    env = dict(os.environ)
    if drop_tokens:
        env.pop("GITHUB_TOKEN", None)
        env.pop("GH_TOKEN", None)
    try:
        proc = subprocess.run(
            list(args), cwd=str(cwd) if cwd else None, env=env,
            capture_output=True, text=True, timeout=900,
        )
    except FileNotFoundError:
        return 127, f"commande introuvable : {args[0]}"
    except subprocess.TimeoutExpired:
        return 124, f"délai dépassé : {' '.join(args[:3])}"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def network_probe() -> Tuple[bool, float]:
    started = time.monotonic()
    try:
        with socket.create_connection((PROBE_HOST, PROBE_PORT), timeout=PROBE_TIMEOUT_S):
            pass
    except OSError:
        return False, time.monotonic() - started
    return True, time.monotonic() - started


def connection_is_stable(probe: Probe = network_probe, count: int = PROBE_COUNT) -> bool:
    latencies: List[float] = []
    for _ in range(count):
        ok, latency = probe()
        if not ok:
            return False
        latencies.append(latency)
    latencies.sort()
    return latencies[len(latencies) // 2] <= PROBE_MAX_LATENCY_S


def _protected(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in PROTECTED_NAMES)


def is_goangel_folder(root: Path) -> bool:
    return (Path(root) / "main.py").is_file() and (Path(root) / "config.py").is_file()


class LocalPurge:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def run(self) -> List[str]:
        if not is_goangel_folder(self.root):
            raise RuntimeError(f"{self.root} n'est pas un dossier GOANGEL (main.py/config.py absents)")
        removed: List[str] = []
        for name in PURGE_DIRS:
            target = self.root / name
            if target.is_dir() and not _protected(name):
                shutil.rmtree(target, ignore_errors=True)
                removed.append(name + "/")
        for current, dirs, files in os.walk(self.root):
            current_path = Path(current)
            rel_parts = current_path.relative_to(self.root).parts
            if rel_parts and _protected(rel_parts[0]):
                dirs[:] = []
                continue
            for d in list(dirs):
                if d in ("__pycache__", ".pytest_cache") or d.endswith(".egg-info"):
                    shutil.rmtree(current_path / d, ignore_errors=True)
                    removed.append(str((current_path / d).relative_to(self.root)) + "/")
                    dirs.remove(d)
            for f in files:
                if _protected(f):
                    continue
                if any(fnmatch.fnmatch(f, pat) for pat in PURGE_FILE_PATTERNS):
                    try:
                        (current_path / f).unlink()
                        removed.append(str((current_path / f).relative_to(self.root)))
                    except OSError:
                        continue
        return sorted(removed)


class FolderOps:
    def __init__(
        self,
        root: Path = ROOT_DIR,
        runner: CommandRunner = shell_runner,
        probe: Probe = network_probe,
        out: Printer = print,
        ask: Asker = input,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.root = Path(root)
        self.runner = runner
        self.probe = probe
        self.out = out
        self.ask = ask
        self.sleeper = sleeper

    def _gh(self, args: Sequence[str]) -> Tuple[int, str]:
        return self.runner(["gh", *args], self.root, True)

    def _git(self, args: Sequence[str]) -> Tuple[int, str]:
        return self.runner(["git", *args], self.root, True)

    def resolve_repo(self, explicit: str = "") -> str:
        if explicit:
            return explicit
        env_repo = os.getenv("GOANGEL_REPO", "").strip()
        if env_repo:
            return env_repo
        rc, url = self._git(["remote", "get-url", "origin"])
        if rc == 0:
            text = url.strip().replace(".git", "")
            for marker in ("github.com/", "github.com:"):
                if marker in text:
                    return text.split(marker, 1)[1].strip("/")
        return DEFAULT_REPO

    def set_mode(self, name: str) -> int:
        code = storage_mode.normalize(name)
        if code is None:
            self.out(f"❌ Mode inconnu : {name}")
            self.out("   Modes valides : NSR, NSD, SDA, SRA, HS")
            return 2
        plan = storage_mode.plan_for(code)
        storage_mode.write_mode(code, self.root)
        self.out(f"✅ Mode de stockage : {plan.code} — {plan.label}")
        self.out(f"   {plan.description}")
        published = self._publish_mode_file(code)
        if published:
            self.out("   📤 storage_mode.json envoyé sur GitHub : le runner appliquera ce mode au prochain stage.")
        else:
            self.out("   ⚠️  storage_mode.json écrit en local seulement : le runner ne le verra qu'après un push du dépôt.")
        return 0

    def _publish_mode_file(self, code: str) -> bool:
        if not (self.root / ".git").exists():
            return False
        if not connection_is_stable(self.probe, 1):
            return False
        rc, _ = self._git(["remote", "get-url", "origin"])
        if rc != 0:
            return False
        self._git(["add", storage_mode.MODE_FILE_NAME])
        rc, _ = self._git(["commit", "-m", f"storage mode {code}", "--", storage_mode.MODE_FILE_NAME])
        rc, branch = self._git(["rev-parse", "--abbrev-ref", "HEAD"])
        target = branch.strip() if rc == 0 and branch.strip() and branch.strip() != "HEAD" else DEFAULT_BRANCH
        rc, _ = self._git(["push", "origin", f"HEAD:{target}"])
        return rc == 0

    def show_help(self) -> None:
        self.out(storage_mode.folder_help())

    def _gh_ids(self, args: Sequence[str]) -> List[str]:
        rc, text = self._gh(args)
        if rc != 0:
            return []
        return [line.strip() for line in text.splitlines() if line.strip().isdigit()]

    def clean_github(self, repo: str) -> None:
        self.out("🛑 Désactivation de sync-drive...")
        self._gh(["workflow", "disable", "sync-drive.yml", "--repo", repo])
        self.out("🗑️  Suppression de la branche cache-auto...")
        self._gh(["api", "-X", "DELETE", f"repos/{repo}/git/refs/heads/cache-auto"])
        self.out("⚡ Annulation de TOUS les workflows en cours...")
        run_args = ["run", "list", "--repo", repo, "--limit", GH_LIST_LIMIT, "--json", "databaseId", "--jq", ".[].databaseId"]
        for run_id in self._gh_ids(run_args):
            self._gh(["run", "cancel", run_id, "--repo", repo])
        self.out("⏳ Attente de l'arrêt complet...")
        self.sleeper(5)
        self.out("🗑️  Suppression DÉFINITIVE de TOUS les runs...")
        for run_id in self._gh_ids(run_args):
            rc, _ = self._gh(["run", "delete", run_id, "--repo", repo])
            if rc != 0:
                self._gh(["run", "delete", run_id, "--repo", repo, "--confirm"])
        self.out("🗑️  Suppression de tous les caches Actions...")
        cache_args = ["cache", "list", "--repo", repo, "--limit", GH_LIST_LIMIT, "--json", "id", "--jq", ".[].id"]
        for cache_id in self._gh_ids(cache_args):
            self._gh(["cache", "delete", cache_id, "--repo", repo])
        self.out("🗑️  Suppression de tous les artéfacts...")
        art_args = ["api", f"repos/{repo}/actions/artifacts?per_page=100", "--jq", ".artifacts[].id"]
        for art_id in self._gh_ids(art_args):
            self._gh(["api", "-X", "DELETE", f"repos/{repo}/actions/artifacts/{art_id}"])

    def purge_drive(self) -> bool:
        rc, _ = self.runner(["rclone", "purge", DRIVE_REMOTE], self.root, False)
        return rc == 0

    def push_code(self, repo: str) -> bool:
        url = f"https://github.com/{repo}.git"
        if not (self.root / ".git").exists():
            self._git(["init"])
        self._git(["branch", "-M", DEFAULT_BRANCH])
        rc, _ = self._git(["remote", "get-url", "origin"])
        if rc != 0:
            self._git(["remote", "add", "origin", url])
        self._git(["config", "http.postBuffer", "524288000"])
        self._git(["add", "."])
        self._git(["commit", "-m", "BASE : code propre"])
        rc, text = self._git(["push", "-f", "origin", DEFAULT_BRANCH])
        if rc != 0:
            self.out(text.strip()[-400:])
        return rc == 0

    def base(self, assume_yes: bool = False, drive: bool = False, repo: str = "") -> int:
        if not is_goangel_folder(self.root):
            self.out("❌ BASE doit être tapé dans le dossier GOANGEL (main.py et config.py introuvables).")
            return 2
        if not assume_yes:
            self.out("⚠️  BASE supprime définitivement le cache, les modèles, l'historique et les logs locaux,")
            self.out("   vide les runs/caches/artéfacts GitHub Actions et la branche cache-auto, puis repousse le code.")
            self.out("   Les secrets GitHub, le fichier .env et le dossier Android IA-GOANGEL ne sont pas touchés.")
            answer = self.ask("   Taper OUI pour continuer : ").strip().upper()
            if answer not in ("OUI", "O", "YES", "Y"):
                self.out("Annulé : rien n'a été supprimé.")
                return 1
        removed = LocalPurge(self.root).run()
        self.out(f"🧹 Local nettoyé ({len(removed)} éléments supprimés).")
        if drive:
            self.out("☁️  Drive : purge de GOANGEL/cache ..." + (" ✅" if self.purge_drive() else " ⚠️ échec (rclone absent ou non configuré)"))
        else:
            self.out("☁️  Drive laissé intact (ajouter --drive pour le purger aussi).")
        if not connection_is_stable(self.probe):
            self.out(MSG_UNSTABLE)
            self.out("   Le local est propre ; relancer BASE avec une connexion stable pour vider GitHub et pousser le code.")
            return 1
        self.out(MSG_STABLE)
        target = self.resolve_repo(repo)
        self.clean_github(target)
        self.out(MSG_BASE_DONE)
        if self.push_code(target):
            self.out(f"🚀 Code poussé sur https://github.com/{target} (branche {DEFAULT_BRANCH}).")
            return 0
        self.out("❌ Push refusé : vérifier la connexion GitHub (gh auth login / identifiants git) puis relancer BASE.")
        return 1


def _cli(argv: List[str]) -> int:
    if len(argv) < 2:
        print("usage: ops.py <base [--yes] [--drive] [--repo OWNER/NAME]|mode NOM|help>", file=sys.stderr)
        return 2
    ops = FolderOps()
    cmd = argv[1].lower()
    rest = argv[2:]
    if cmd == "help":
        ops.show_help()
        return 0
    if cmd == "mode":
        return ops.set_mode(" ".join(rest))
    if cmd == "base":
        repo = ""
        if "--repo" in rest:
            idx = rest.index("--repo")
            repo = rest[idx + 1] if idx + 1 < len(rest) else ""
        return ops.base(assume_yes="--yes" in rest, drive="--drive" in rest, repo=repo)
    print(f"commande inconnue : {argv[1]}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_cli(sys.argv))
