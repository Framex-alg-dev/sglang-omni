"""Local storage accounting shared by the archive writer and uploader."""

import os
from pathlib import Path

DEFAULT_MAX_BYTES = 8 * 1024**3


def tree_bytes(root: Path) -> int:
    total = 0
    pending: list[str | Path] = [root]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        continue
        except FileNotFoundError:
            continue
    return total
