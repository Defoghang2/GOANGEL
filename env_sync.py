import argparse
import pickletools
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import List, Optional, Tuple

PACKAGE = "scikit-learn"
MODEL_FILES = ("models.pkl", "scaler.pkl", "weights.pkl")
STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"}
MINIMUM_PYTHON = {(1, 10): (3, 12), (1, 9): (3, 11), (1, 8): (3, 11), (1, 7): (3, 10)}
VERIFY_CODE = (
    "import pickle, sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "for name in sys.argv[3:]:\n"
    "    with open(Path(sys.argv[2]) / name, 'rb') as handle:\n"
    "        pickle.load(handle)\n"
    "    print('OK', name)\n"
)


class SklearnEnvironmentSync:

    def __init__(self, cache_dir: Path, project_dir: Optional[Path] = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.project_dir = Path(project_dir) if project_dir else Path(__file__).resolve().parent

    @staticmethod
    def scan_version(path: Path) -> Optional[str]:
        expected = False
        with open(path, "rb") as handle:
            for opcode, argument, _ in pickletools.genops(handle):
                if opcode.name in STRING_OPS:
                    if expected:
                        return str(argument)
                    expected = argument == "_sklearn_version"
        return None

    def model_version(self) -> Optional[str]:
        for name in MODEL_FILES:
            path = self.cache_dir / name
            if path.exists():
                version = self.scan_version(path)
                if version:
                    return version
        return None

    @staticmethod
    def installed_version() -> Optional[str]:
        try:
            return metadata.version(PACKAGE)
        except metadata.PackageNotFoundError:
            return None

    def mismatch(self) -> Optional[Tuple[str, Optional[str]]]:
        required, installed = self.model_version(), self.installed_version()
        if required and required != installed:
            return required, installed
        return None

    @staticmethod
    def required_python(version: str) -> Tuple[int, int]:
        major, minor = (int(x) for x in version.split(".")[:2])
        return MINIMUM_PYTHON.get((major, minor), (3, 9))

    @staticmethod
    def pip_command(version: str) -> List[str]:
        return [sys.executable, "-m", "pip", "install", f"{PACKAGE}=={version}"]

    def install(self, version: str) -> bool:
        command = self.pip_command(version)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 and "externally-managed-environment" in result.stderr:
            result = subprocess.run(command + ["--break-system-packages"], capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stderr.strip()[-2000:])
        return result.returncode == 0

    def verify(self) -> bool:
        names = [n for n in MODEL_FILES if (self.cache_dir / n).exists()]
        result = subprocess.run(
            [sys.executable, "-c", VERIFY_CODE, str(self.project_dir), str(self.cache_dir), *names],
            capture_output=True, text=True, cwd=str(self.project_dir))
        print(result.stdout.strip())
        if result.returncode != 0:
            print(result.stderr.strip()[-2000:])
        return result.returncode == 0

    def run(self) -> int:
        required = self.model_version()
        if not required:
            print(f"❌ Aucun modèle scikit-learn lisible dans {self.cache_dir}")
            return 1
        installed = self.installed_version()
        print(f"Modèles : {PACKAGE} {required} | installé : {installed} | Python {sys.version.split()[0]}")
        if installed != required:
            needed = self.required_python(required)
            if sys.version_info[:2] < needed:
                print(f"❌ {PACKAGE} {required} exige Python {needed[0]}.{needed[1]} ou plus récent")
                return 2
            if not self.install(required):
                print("❌ Installation échouée")
                return 3
        if not self.verify():
            print("❌ Les modèles restent illisibles")
            return 4
        print("✅ Environnement aligné, relancez GOANGEL")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent / "cache")
    return SklearnEnvironmentSync(parser.parse_args().cache_dir).run()


if __name__ == "__main__":
    sys.exit(main())
