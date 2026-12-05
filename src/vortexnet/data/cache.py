"""Reading CSV columns once and serving them from a binary cache afterwards."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def csv_header(csv: Path) -> list[str]:
    """Column names of a CSV file, without reading its rows."""
    return list(pd.read_csv(csv, nrows=0).columns)


def cache_key(csv: Path, columns: list[str], n_rows: int | None) -> str:
    """Identifier that changes whenever the file, the column selection or the row limit does."""
    stat = csv.stat()
    payload = json.dumps(
        [str(csv.resolve()), stat.st_mtime_ns, stat.st_size, columns, n_rows]
    ).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def load_columns(
    csv: Path,
    columns: list[str],
    n_rows: int | None = None,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """Return the requested columns as a float32 array of shape ``(rows, len(columns))``.

    The first call parses the CSV and stores the array as ``.npy`` in ``cache_dir``
    (default: ``.cache`` next to the CSV); later calls with the same file, columns and
    row limit load that file instead.
    """
    csv = Path(csv)
    cache_dir = Path(cache_dir) if cache_dir is not None else csv.parent / ".cache"
    cache_file = cache_dir / f"{csv.stem}-{cache_key(csv, columns, n_rows)}.npy"
    if cache_file.exists():
        logger.info("loading cached columns from %s", cache_file)
        return np.load(cache_file)

    logger.info("parsing %s (%d columns)", csv, len(columns))
    frame = pd.read_csv(csv, usecols=columns, dtype=np.float32, nrows=n_rows)
    array = np.ascontiguousarray(frame[columns].to_numpy(dtype=np.float32))
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.tmp.npy")
    np.save(partial, array)
    os.replace(partial, cache_file)
    return array
