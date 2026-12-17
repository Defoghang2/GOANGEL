import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

MANIFEST = "code_manifest.json"
PATTERNS = ("*.py", ".github/scripts/*.sh", ".github/workflows/*.yml", "requirements.txt")
IGNORED = {"config.py", "verify_code.py", "make_manifest.py"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_files(root: Path) -> List[str]:
    found = set()
    for pattern in PATTERNS:
        for path in root.glob(pattern):
            if path.is_file() and path.name not in IGNORED:
                found.add(path.relative_to(root).as_posix())
    return sorted(found)


def build(root: Path) -> Dict[str, object]:
    files = {name: digest(root / name) for name in tracked_files(root)}
    return {"revision": files.pop("__revision__", ""), "files": files}


def verify(root: Path) -> int:
    manifest_path = root / MANIFEST
    if not manifest_path.exists():
        print(f"❌ {MANIFEST} absent : le dossier ne contient pas la dernière livraison")
        return 2
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    missing = [n for n in expected if not (root / n).exists()]
    different = [n for n in expected if (root / n).exists() and digest(root / n) != expected[n]]
    if not missing and not different:
        print(f"✅ Code complet : {len(expected)} fichiers conformes à la dernière livraison")
        return 0
    print(f"❌ Code incomplet : {len(missing)} fichier(s) absent(s), {len(different)} différent(s)")
    for name in missing:
        print(f"   absent    : {name}")
    for name in different:
        print(f"   à remplacer : {name}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        manifest = build(args.root)
        (args.root / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
        print(f"{len(manifest['files'])} fichiers enregistrés dans {MANIFEST}")
        return 0
    return verify(args.root)


if __name__ == "__main__":
    sys.exit(main())
