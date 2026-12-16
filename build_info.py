import hashlib
import sys
from importlib import metadata
from pathlib import Path
from typing import Optional

from intensity_models import INTENSITY_VERSION
from market_layer import MARKET_LAYER_VERSION

BLEND_VERSION = "all-retained-v1"
TRACKED_FILES = ("main.py", "features.py", "goangel_core.py", "intensity_models.py", "market_layer.py", "predict.py", "betting.py")


def _version(package: str) -> Optional[str]:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def fingerprint() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in TRACKED_FILES:
        path = root / name
        digest.update(path.read_bytes() if path.exists() else b"absent")
    return digest.hexdigest()[:10]


def build_line() -> str:
    return (f"🏷️ BUILD {fingerprint()} | blend {BLEND_VERSION} | {INTENSITY_VERSION} | {MARKET_LAYER_VERSION} "
            f"| sklearn {_version('scikit-learn')} | python {sys.version.split()[0]}")


if __name__ == "__main__":
    print(build_line())
