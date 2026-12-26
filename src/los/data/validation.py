"""Checks a new batch before it may enter the store. The rules come from the family config.

A batch that fails is not repaired and not partly accepted: it goes to quarantine with the reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

from los.config import FamilyConfig


class BatchRejected(Exception):
    pass


def build_schema(cfg: FamilyConfig) -> pa.DataFrameSchema:
    fs = cfg.feature_set()
    optional = set(cfg.optional_inputs)
    columns: dict[str, pa.Column] = {
        cfg.target: pa.Column(float, checks=[pa.Check.ge(0), pa.Check.le(cfg.target_cap)], nullable=False, coerce=True),
    }
    for c in fs.numeric:
        checks = []
        if c in cfg.numeric_bounds:
            lo, hi = cfg.numeric_bounds[c]
            checks.append(pa.Check.in_range(lo, hi))
        columns[c] = pa.Column(float, checks=checks, nullable=True, coerce=True, required=c not in optional)
    for c in fs.categorical:
        checks = []
        if c in cfg.strict_categories:
            checks.append(pa.Check.isin(cfg.strict_categories[c]))
        columns[c] = pa.Column(str, checks=checks, nullable=True, coerce=True, required=c not in optional)
    return pa.DataFrameSchema(columns, strict=False)


def canonicalize(df: pd.DataFrame, cfg: FamilyConfig) -> pd.DataFrame:
    """Dtypes of the store: text columns as category, numbers as float32."""
    out = df.copy()
    known_cat, known_num = set(), set()
    for fs in cfg.feature_sets.values():
        known_cat.update(fs.categorical)
        known_num.update(fs.numeric)
    for c in out.columns:
        if c in known_cat or c in cfg.subgroups and c not in known_num:
            s = out[c]
            if pd.api.types.is_float_dtype(s.dtype):  # 3.0 -> "3"
                whole = s.notna() & (s == s.round())
                txt = s.astype(object).astype("string")
                txt[whole] = s[whole].astype("int64").astype("string")
                s = txt
            s = s.astype("string").str.strip()
            out[c] = s.mask(s.isin(["", "nan", "None", "<NA>"])).astype("category")
        elif c in known_num or c == cfg.target:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float32")
    return out


def validate_batch(df: pd.DataFrame, cfg: FamilyConfig, min_rows: int = 1) -> pd.DataFrame:
    """Returns the cleaned batch, or raises BatchRejected with every reason found."""
    problems: list[str] = []
    if len(df) < min_rows:
        raise BatchRejected(f"only {len(df)} rows")
    if cfg.target not in df.columns:
        raise BatchRejected(f"missing the target column {cfg.target!r}")
    fs = cfg.feature_set()
    missing = [c for c in fs.raw_columns if c not in df.columns and c not in cfg.optional_inputs]
    if missing:
        raise BatchRejected(f"missing required columns: {missing}")
    work = df.copy()
    for c in fs.raw_columns:  # an optional column that is absent is treated as all missing
        if c not in work.columns:
            work[c] = np.nan
    for c in fs.categorical:
        s = work[c].astype("string").str.strip()
        work[c] = s.mask(s.isin(["", "nan", "None", "<NA>"]))
    try:
        build_schema(cfg).validate(work, lazy=True)
    except pa.errors.SchemaErrors as e:
        cases = e.failure_cases
        for (col, check), grp in cases.groupby(["column", "check"], dropna=False):
            sample = grp["failure_case"].dropna().astype(str).unique()[:5].tolist()
            problems.append(f"{col}: {check} failed on {len(grp)} rows (examples: {sample})")
    if cfg.id_col in work.columns and work[cfg.id_col].duplicated().any():
        problems.append(f"{cfg.id_col} has {int(work[cfg.id_col].duplicated().sum())} duplicates")
    if problems:
        raise BatchRejected("; ".join(problems[:12]))
    return canonicalize(work, cfg)
