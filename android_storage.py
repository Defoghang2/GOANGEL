import io
import json
import logging
import os
import re
import shutil
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("goangel.android_storage")

ANDROID_ROOT_DEFAULT: str = "/storage/emulated/0/IA-GOANGEL"
SUBDIRS: tuple = ("PREDICTIONS", "RAPPORTS", "HISTORIQUE", "LOGS", "CONFIGURATION", "MODELES")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_LOCK = threading.RLock()


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


def is_android() -> bool:
    if os.getenv("TERMUX_VERSION") or os.getenv("ANDROID_ROOT") or os.getenv("ANDROID_DATA"):
        return True
    return "com.termux" in os.getenv("PREFIX", "")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(1, 10000):
        candidate = path.with_name(f"{path.stem}_{i:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
    return path.with_name(f"{path.stem}_{os.getpid()}{path.suffix}")


class AndroidStorage:

    def __init__(self, root: Optional[str] = None, fallback_root: Optional[str] = None):
        configured = root or os.getenv("GOANGEL_ANDROID_ROOT", "").strip()
        self.root = Path(configured) if configured else Path(ANDROID_ROOT_DEFAULT)
        base_cache = os.getenv("GOANGEL_CACHE_DIR", "").strip() or "./cache"
        self.fallback = Path(fallback_root) if fallback_root else Path(base_cache) / "IA-GOANGEL-PENDING"
        self.android = is_android() or bool(configured)
        self.ready = False
        self.last_error = ""
        self._log_handler: Optional[logging.Handler] = None

    def _writable_root(self) -> Optional[Path]:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            probe = self.root / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return self.root
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def initialize(self) -> bool:
        with _LOCK:
            if not self.android:
                self.ready = False
                return False
            base = self._writable_root()
            if base is None:
                self.ready = False
                return False
            try:
                for name in SUBDIRS:
                    (base / name).mkdir(parents=True, exist_ok=True)
                readme = base / "GOANGEL.txt"
                if not readme.exists():
                    _atomic_write_text(
                        readme,
                        "GOANGEL — sauvegarde automatique\n"
                        "PREDICTIONS : un fichier .txt horodaté par session de prédiction (jamais écrasé)\n"
                        "RAPPORTS    : rapports d'analyse et bilans\n"
                        "HISTORIQUE  : index chronologique des prédictions (JSON lignes)\n"
                        "LOGS        : journal d'exécution et erreurs\n"
                        "CONFIGURATION : instantané de configuration non sensible\n"
                        "MODELES     : état des modèles actifs\n")
                self.ready = True
                self._flush_pending()
                return True
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.ready = False
                return False

    def storage_hint(self) -> str:
        if self.ready:
            return f"Stockage Android actif : {self.root}"
        if not self.android:
            return "Stockage Android non détecté (terminal seul)."
        return ("Stockage Android indisponible (" + (self.last_error or "inconnu") + "). "
                "Dans Termux : lancer 'termux-setup-storage' puis accepter l'autorisation. "
                f"Les fichiers sont gardés en attente dans {self.fallback} et copiés dès que possible.")

    def _target_dir(self, sub: str) -> Path:
        if self.ready or self.initialize():
            return self.root / sub
        return self.fallback / sub

    def _write(self, sub: str, name: str, text: str, unique: bool = True) -> Optional[Path]:
        with _LOCK:
            try:
                directory = self._target_dir(sub)
                path = directory / name
                if unique:
                    path = _unique_path(path)
                _atomic_write_text(path, text)
                return path
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Écriture %s/%s impossible : %s", sub, name, exc)
                return None

    def _flush_pending(self) -> int:
        moved = 0
        if not self.fallback.exists() or not self.ready:
            return 0
        for src in sorted(self.fallback.rglob("*")):
            if not src.is_file() or src.name.endswith(".tmp"):
                continue
            rel = src.relative_to(self.fallback)
            dest = _unique_path(self.root / rel)
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                src.unlink()
                moved += 1
            except Exception as exc:
                logger.warning("Transfert en attente impossible %s : %s", src, exc)
        return moved

    @staticmethod
    def _stamp(now: Optional[datetime] = None) -> str:
        return (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")

    def save_prediction(self, target_date: str, text: str, now: Optional[datetime] = None) -> Optional[Path]:
        clean = strip_ansi(text).strip("\n")
        if not clean.strip():
            return None
        moment = now or datetime.now()
        header = (f"GOANGEL — PRÉDICTIONS POUR LE {target_date}\n"
                  f"Généré le {moment.strftime('%d/%m/%Y à %H:%M:%S')}\n" + "=" * 60 + "\n")
        path = self._write("PREDICTIONS", f"predictions_{target_date}_{self._stamp(moment)}.txt", header + clean + "\n")
        if path is not None:
            entry = {"horodatage": moment.isoformat(timespec="seconds"), "date_cible": target_date,
                     "fichier": path.name, "lignes": clean.count("\n") + 1}
            self.append_history(entry)
        return path

    def append_history(self, entry: Dict[str, Any]) -> None:
        with _LOCK:
            try:
                directory = self._target_dir("HISTORIQUE")
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / "historique.jsonl"
                existing = path.read_text(encoding="utf-8") if path.exists() else ""
                _atomic_write_text(path, existing + json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Historique non mis à jour : %s", exc)

    def save_report(self, title: str, text: str, now: Optional[datetime] = None) -> Optional[Path]:
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_") or "rapport"
        moment = now or datetime.now()
        return self._write("RAPPORTS", f"{safe}_{self._stamp(moment)}.txt", strip_ansi(text).strip("\n") + "\n")

    def save_models_status(self, ml_names: List[str], pb_names: List[str], weights: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        lines = [f"Mise à jour : {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
                 f"Modèles ML actifs ({len(ml_names)}) : " + ", ".join(sorted(ml_names)),
                 f"Modèles statistiques actifs ({len(pb_names)}) : " + ", ".join(sorted(pb_names))]
        if weights:
            numeric = {k: v for k, v in weights.items() if not str(k).startswith("__") and isinstance(v, (int, float))}
            if numeric:
                lines.append("Poids : " + ", ".join(f"{k}={float(v):.3f}" for k, v in sorted(numeric.items(), key=lambda kv: -kv[1])))
        return self._write("MODELES", "modeles_actifs.txt", "\n".join(lines) + "\n", unique=False)

    def save_configuration(self, values: Dict[str, Any]) -> Optional[Path]:
        return self._write("CONFIGURATION", "configuration.json", json.dumps(values, ensure_ascii=False, indent=2, default=str), unique=False)

    def attach_logging(self) -> None:
        with _LOCK:
            if self._log_handler is not None:
                return
            try:
                directory = self._target_dir("LOGS")
                directory.mkdir(parents=True, exist_ok=True)
                handler = logging.FileHandler(directory / "goangel.log", encoding="utf-8", delay=True)
                handler.setLevel(logging.INFO)
                handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
                logging.getLogger("goangel").addHandler(handler)
                self._log_handler = handler
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"


class _Tee(io.TextIOBase):

    def __init__(self, original: Any, buffer: io.StringIO):
        self._original = original
        self._buffer = buffer

    def write(self, text: str) -> int:
        try:
            self._buffer.write(text)
        except Exception:
            pass
        return self._original.write(text)

    def flush(self) -> None:
        try:
            self._original.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return bool(self._original.isatty())
        except Exception:
            return False

    @property
    def encoding(self) -> str:
        return getattr(self._original, "encoding", "utf-8") or "utf-8"


class PredictionRecorder:

    def __init__(self, storage: AndroidStorage, target_date: str, kind: str = "prediction"):
        self.storage = storage
        self.target_date = target_date
        self.kind = kind
        self.buffer = io.StringIO()
        self._saved_stdout: Any = None
        self.saved_path: Optional[Path] = None

    def __enter__(self) -> "PredictionRecorder":
        self._saved_stdout = sys.stdout
        sys.stdout = _Tee(self._saved_stdout, self.buffer)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        sys.stdout = self._saved_stdout
        try:
            text = self.buffer.getvalue()
            if exc is not None:
                text += f"\n[ERREUR] {exc_type.__name__}: {exc}\n"
                self.storage.save_report("erreur_execution", text)
            if self.kind == "prediction":
                self.saved_path = self.storage.save_prediction(self.target_date, text)
            else:
                self.saved_path = self.storage.save_report(self.kind, text)
        except Exception as save_exc:
            logger.warning("Enregistrement impossible : %s", save_exc)
        return False


_STORAGE: Optional[AndroidStorage] = None


def get_storage() -> AndroidStorage:
    global _STORAGE
    if _STORAGE is None:
        _STORAGE = AndroidStorage()
    return _STORAGE


def reset_storage() -> None:
    global _STORAGE
    _STORAGE = None
