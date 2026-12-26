"""New York SPARCS inpatient discharges -> canonical table, one period per discharge year.

Column names changed over the years; the downloader already renamed them. The diagnosis
coding scheme also changed: CCS codes up to 2017, CCSR codes from 2018.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from los import settings
from los.data import store

FAMILY = "sparcs"
CATEGORICAL = ["age_group", "gender", "race", "ethnicity", "admission_type", "ed_indicator", "diagnosis_code",
               "procedure_code", "apr_drg_code", "apr_mdc_code", "severity_code", "risk_of_mortality",
               "medical_surgical", "payer", "service_area", "hospital_county", "facility_id",
               "patient_disposition"]


def _clean(df: pd.DataFrame, year: int, first_row: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["row_id"] = year * 10_000_000 + first_row + np.arange(len(df), dtype=np.int64)
    los_raw = df["length_of_stay"].astype("string").str.strip()
    out["los_capped"] = los_raw.str.contains("+", regex=False).fillna(False).astype(bool)
    out["los_days"] = pd.to_numeric(los_raw.str.replace("+", "", regex=False).str.strip(), errors="coerce").astype("float32")
    for c in CATEGORICAL:
        if c in df.columns:
            s = df[c].astype("string").str.strip()
            out[c] = s.mask(s.isin(["", "nan", "None"]))
        else:
            out[c] = pd.Series(pd.NA, index=df.index, dtype="string")
    # numeric-looking codes arrive with different zero padding in different years
    for c in ["apr_drg_code", "apr_mdc_code", "severity_code"]:
        out[c] = out[c].str.replace(r"^0+(?=\d)", "", regex=True)
    out["facility_id"] = out["facility_id"].str.replace(r"\.0$", "", regex=True).str.replace(r"^0+(?=\d)", "", regex=True)
    # the same value is spelled differently in different years
    out["age_group"] = out["age_group"].str.replace("-", " to ", regex=False)
    out["ed_indicator"] = out["ed_indicator"].str.upper().replace({"TRUE": "Y", "FALSE": "N"})
    out["diagnosis_scheme"] = "CCSR" if year >= 2018 else "CCS"
    out = out[out["los_days"].notna() & (out["los_days"] >= 0)]
    return out


def build(years: list[int] | None = None, overwrite: bool = False, log=print) -> list[int]:
    raw = settings.RAW_DIR / "sparcs"
    built = []
    for ydir in sorted(p for p in raw.iterdir() if p.is_dir() and p.name.isdigit()):
        year = int(ydir.name)
        if years and year not in years:
            continue
        if store.period_path(FAMILY, year).exists() and not overwrite:
            built.append(year)
            continue
        info = json.loads((ydir / "info.json").read_text())
        pages = sorted(ydir.glob("page_*.csv.gz"))
        expected_pages = -(-info["rows"] // info["page_size"])
        if len(pages) < expected_pages:
            log(f"  sparcs {year}: only {len(pages)}/{expected_pages} pages downloaded, skipped for now")
            continue
        frames = []
        for i, page in enumerate(pages):
            df = pd.read_csv(page, dtype="string", compression="gzip")
            frames.append(_clean(df, year, i * info["page_size"]))
        full = pd.concat(frames, ignore_index=True)
        for c in [*CATEGORICAL, "diagnosis_scheme"]:
            full[c] = full[c].astype("category")
        store.write_period(FAMILY, year, full, overwrite=overwrite)
        log(f"  sparcs {year}: {len(full):,} rows (source says {info['rows']:,}), "
            f"mean LOS {full['los_days'].mean():.2f}, median {full['los_days'].median():.0f}")
        built.append(year)
    return built
