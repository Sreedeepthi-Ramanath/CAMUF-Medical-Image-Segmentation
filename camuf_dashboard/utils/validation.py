from pathlib import Path
from typing import Dict


def check_paths(paths: Dict[str, Path]) -> Dict[str, bool]:
    return {
        name: path.exists()
        for name, path in paths.items()
    }


def count_npz_files(directory: Path) -> int:
    if not directory.exists():
        return 0

    return sum(
        1
        for _ in directory.glob("*.npz")
    )
