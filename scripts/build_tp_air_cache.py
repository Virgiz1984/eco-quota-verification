from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tp_air_loader import ensure_cache

if __name__ == "__main__":
    paths = ensure_cache(force=True)
    for name, path in paths.items():
        print(f"{name}: {path}")
