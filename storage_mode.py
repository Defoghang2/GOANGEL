import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODE_FILE_NAME: str = "storage_mode.json"
DEFAULT_MODE: str = "SDA"
ENV_OVERRIDE: str = "STORAGE_MODE"

ROOT_DIR: Path = Path(__file__).resolve().parent

_FIRST_STAGES = ("prepare", "refresh")
_LFS_POINTER_PREFIX = b"version https://git-lfs"


@dataclass(frozen=True)
class ModePlan:
    code: str
    label: str
    restore_drive: bool
    restore_runner: bool
    push_drive: bool
    push_runner: bool
    strict_drive: bool
    strict_runner: bool
    runner_full: bool
    description: str


_PLANS: Dict[str, ModePlan] = {
    "SDA": ModePlan(
        "SDA", "SAVED DRIVE ALLS",
        restore_drive=True, restore_runner=False,
        push_drive=True, push_runner=False,
        strict_drive=False, strict_runner=False, runner_full=False,
        description="Drive sauvegarde tout, rien n'est stocké sur le runner GitHub.",
    ),
    "NSR": ModePlan(
        "NSR", "NO SAVED RUNNER",
        restore_drive=True, restore_runner=False,
        push_drive=True, push_runner=False,
        strict_drive=True, strict_runner=False, runner_full=False,
        description="Le runner ne sauvegarde rien et lit tout depuis Drive ; arrêt net si Drive est absent ou incomplet.",
    ),
    "SRA": ModePlan(
        "SRA", "SAVED RUNNER ALLS",
        restore_drive=False, restore_runner=True,
        push_drive=False, push_runner=True,
        strict_drive=False, strict_runner=False, runner_full=True,
        description="Le runner (branche cache-auto) sauvegarde tout, rien n'est stocké sur Drive.",
    ),
    "NSD": ModePlan(
        "NSD", "NO SAVED DRIVE",
        restore_drive=False, restore_runner=True,
        push_drive=False, push_runner=True,
        strict_drive=False, strict_runner=True, runner_full=True,
        description="Drive ne sauvegarde rien, tout est lu depuis le runner ; arrêt net si le runner est absent ou incomplet.",
    ),
    "HS": ModePlan(
        "HS", "HYBRIDE SAVED",
        restore_drive=True, restore_runner=True,
        push_drive=True, push_runner=True,
        strict_drive=True, strict_runner=False, runner_full=True,
        description="Drive et runner sauvegardent tous les deux ; arrêt net si marqueurs/fichiers absents de Drive.",
    ),
}

_ALIASES: Dict[str, str] = {
    "NSR": "NSR", "NOSAVEDRUNNER": "NSR",
    "NSD": "NSD", "NOSAVEDDRIVE": "NSD",
    "SDA": "SDA", "SAVEDDRIVEALLS": "SDA", "SAVEDDRIVEALL": "SDA",
    "SRA": "SRA", "SAVEDRUNNERALLS": "SRA", "SAVEDRUNNERALL": "SRA",
    "HS": "HS", "HYBRIDESAVED": "HS", "HYBRIDSAVED": "HS",
}


def normalize(text: str) -> Optional[str]:
    key = re.sub(r"[^A-Z]", "", str(text or "").upper())
    return _ALIASES.get(key)


def plan_for(code: str) -> ModePlan:
    norm = normalize(code)
    if norm is None:
        raise ValueError(f"mode de stockage inconnu : {code!r}")
    return _PLANS[norm]


def all_plans() -> List[ModePlan]:
    return [_PLANS[k] for k in ("SDA", "NSR", "SRA", "NSD", "HS")]


def mode_path(root: Optional[Path] = None) -> Path:
    return Path(root or ROOT_DIR) / MODE_FILE_NAME


def read_mode(root: Optional[Path] = None, env: Optional[Dict[str, str]] = None) -> str:
    environ = os.environ if env is None else env
    forced = normalize(environ.get(ENV_OVERRIDE, ""))
    if forced:
        return forced
    try:
        with open(mode_path(root), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        stored = normalize(data.get("mode", "")) if isinstance(data, dict) else None
        if stored:
            return stored
    except (OSError, ValueError):
        pass
    return DEFAULT_MODE


def write_mode(code: str, root: Optional[Path] = None) -> Path:
    plan = plan_for(code)
    path = mode_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = {"mode": plan.code, "label": plan.label, "description": plan.description}
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(tmp, path)
    return path


def shell_exports(plan: ModePlan) -> str:
    def flag(value: bool) -> str:
        return "1" if value else "0"

    lines = [
        f"export GOANGEL_STORAGE_MODE={plan.code}",
        f"export SM_RESTORE_DRIVE={flag(plan.restore_drive)}",
        f"export SM_RESTORE_RUNNER={flag(plan.restore_runner)}",
        f"export SM_PUSH_DRIVE={flag(plan.push_drive)}",
        f"export SM_PUSH_RUNNER={flag(plan.push_runner)}",
        f"export SM_STRICT_DRIVE={flag(plan.strict_drive)}",
        f"export SM_STRICT_RUNNER={flag(plan.strict_runner)}",
        f"export SM_RUNNER_FULL={flag(plan.runner_full)}",
    ]
    return "\n".join(lines)


def required_markers(stage: str) -> List[str]:
    if stage in _FIRST_STAGES:
        return []
    needed = ["prepare"]
    if stage == "finalize_agg":
        needed.append("finalize_prep")
    elif stage.startswith("finalize_") and stage not in ("finalize_prep", "finalize_agg"):
        needed.append("train_" + stage[len("finalize_"):])
    return needed


def _is_lfs_pointer(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(32).startswith(_LFS_POINTER_PREFIX)
    except OSError:
        return True


def verify_source(stage: str, source: str, cache_dir: Path) -> Tuple[bool, List[str]]:
    name = "Google Drive" if source == "drive" else "runner GitHub (branche cache-auto)"
    cache = Path(cache_dir)
    problems: List[str] = []
    markers = required_markers(stage)
    if markers:
        hist = cache / "historical.pkl"
        if not hist.is_file() or hist.stat().st_size < 1000 or _is_lfs_pointer(hist):
            problems.append("cache/historical.pkl absent ou invalide")
        for marker in markers:
            if not (cache / "stages" / "done" / f"{marker}.done").is_file():
                problems.append(f"marqueur {marker}.done absent")
    elif not cache.is_dir():
        problems.append("dossier cache absent")
    if problems:
        head = f"STOCKAGE : {name} ne contient pas ce qu'exige le mode {read_mode()} pour le stage {stage}"
        return False, [head] + [f"  - {p}" for p in problems] + [
            "  ARRÊT : aucune tentative consommée. Lancer d'abord le stage prepare, "
            "ou changer de mode (SDA, SRA, HS) avec la commande du dossier."
        ]
    return True, []


def folder_help() -> str:
    rows = [
        "COMMANDES DU DOSSIER GOANGEL (à taper dans le dossier, pas dans le logiciel)",
        "",
        "  BASE                       remet tout à zéro (secrets GitHub intacts) puis pousse le code actuel sur GitHub",
    ]
    for plan in all_plans():
        short = f"{plan.code} / {plan.label}"
        rows.append(f"  {short:<27}{plan.description}")
    rows += [
        "  help                       cette aide ; 'help <commande>' garde l'aide du shell",
        "",
        "Mode par défaut : SDA. Le mode actif est écrit dans storage_mode.json et lu par le runner.",
    ]
    return "\n".join(rows)


def _cli(argv: List[str]) -> int:
    if len(argv) < 2:
        print("usage: storage_mode.py <get|set MODE|shell|verify STAGE SOURCE|help|plans>", file=sys.stderr)
        return 2
    cmd = argv[1]
    if cmd == "get":
        print(read_mode())
        return 0
    if cmd == "set" and len(argv) >= 3:
        code = normalize(" ".join(argv[2:]))
        if code is None:
            print(f"mode inconnu : {' '.join(argv[2:])}", file=sys.stderr)
            return 2
        write_mode(code)
        print(f"Mode de stockage : {_PLANS[code].code} — {_PLANS[code].label}")
        print(_PLANS[code].description)
        return 0
    if cmd == "shell":
        print(shell_exports(plan_for(read_mode())))
        return 0
    if cmd == "verify" and len(argv) >= 4:
        ok, messages = verify_source(argv[2], argv[3], Path(os.getenv("GOANGEL_CACHE_DIR", "cache")))
        for line in messages:
            print(line)
        return 0 if ok else 4
    if cmd == "help":
        print(folder_help())
        return 0
    if cmd == "plans":
        for plan in all_plans():
            print(f"{plan.code}\t{plan.label}\t{plan.description}")
        return 0
    print(f"commande inconnue : {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_cli(sys.argv))
