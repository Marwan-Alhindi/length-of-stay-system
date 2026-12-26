"""The Parquet store. One file per family per period, written once.

data/parquet/<family>/period=<p>.parquet

A period is a calendar year for SPARCS and a batch number for sources that arrive in batches.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from los import settings


def family_dir(family: str) -> Path:
    d = settings.PARQUET_DIR / family
    d.mkdir(parents=True, exist_ok=True)
    return d


def period_path(family: str, period: int) -> Path:
    return family_dir(family) / f"period={int(period)}.parquet"


def list_periods(family: str) -> list[int]:
    return sorted(int(p.stem.split("=")[1]) for p in family_dir(family).glob("period=*.parquet"))


def write_period(family: str, period: int, df: pd.DataFrame, overwrite: bool = False) -> Path:
    path = period_path(family, period)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists: stored periods are never edited")
    df = df.copy()
    df["period"] = np.int32(period)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    tmp.replace(path)
    return path


def row_count(family: str, period: int) -> int:
    return pq.ParquetFile(period_path(family, period)).metadata.num_rows


def load(family: str, periods: list[int] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    periods = list_periods(family) if periods is None else [int(p) for p in periods]
    frames = []
    for p in periods:
        path = period_path(family, p)
        schema_names = set(pq.ParquetFile(path).schema_arrow.names)
        cols = None if columns is None else [c for c in columns if c in schema_names]
        frames.append(pq.read_table(path, columns=cols).to_pandas())
    if not frames:
        return pd.DataFrame(columns=columns or [])
    out = pd.concat(frames, ignore_index=True)
    if columns is not None:
        for c in columns:  # a column missing in some period is filled with missing values
            if c not in out.columns:
                out[c] = np.nan
    return out


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(family: str, periods: list[int]) -> dict:
    """Identity of the exact data a training run used: file names, hashes and row counts."""
    files = []
    for p in sorted(int(x) for x in periods):
        path = period_path(family, p)
        cache = path.with_suffix(".sha256")
        if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
            sha = cache.read_text().strip()
        else:
            sha = _file_sha(path)
            cache.write_text(sha)
        files.append({"file": path.name, "sha256": sha, "rows": row_count(family, p)})
    content_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:16]
    return {"family": family, "files": files, "content_hash": content_hash,
            "row_count": int(sum(f["rows"] for f in files))}
