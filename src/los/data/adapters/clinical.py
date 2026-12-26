"""Microsoft Hospital Length of Stay (simulated) -> canonical table.

This is the dataset behind the Healora app. Column names follow Aayah's notebooks
(dialysis, psychdisorder). The raw file stores hematocrit and respiration in odd units;
her notebooks rescale them with fixed prototype factors so they look like real units.
We apply the same factors here so the model accepts the values the Healora app sends.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from los import settings
from los.data import store

FAMILY = "clinical"
HEMATOCRIT_FACTOR = 40 / 11.9   # prototype factor from the Healora notebooks, not a clinical unit conversion
RESPIRATION_FACTOR = 16 / 6.5
FLAGS = ["dialysis", "asthma", "irondef", "pneum", "substancedependence", "psychdisorder", "depress",
         "psychother", "fibrosisandother", "malnutrition", "hemo"]
NUMERIC = ["glucose", "bmi", "pulse", "creatinine", "sodium", "hematocrit", "neutrophils", "bloodureanitro",
           "respiration", "secondarydiagnosisnonicd9"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Raw Microsoft columns -> canonical columns. Also used for incoming batches in raw form."""
    df = df.rename(columns={"dialysisrenalendstage": "dialysis", "psychologicaldisordermajor": "psychdisorder"})
    out = pd.DataFrame(index=df.index)
    out["row_id"] = pd.to_numeric(df["eid"], errors="coerce").astype("int64")
    out["los_days"] = pd.to_numeric(df["lengthofstay"], errors="coerce").astype("float32")
    out["rcount"] = pd.to_numeric(df["rcount"].astype("string").str.replace("+", "", regex=False), errors="coerce").clip(0, 5).astype("float32")
    g = df["gender"].astype("string").str.strip().str.upper().str[0]
    out["gender"] = g.where(g.isin(["M", "F"]))
    f = df["facid"].astype("string").str.strip().str.upper()
    out["facid"] = f.where(f.isin(list("ABCDE")))
    for c in [*NUMERIC, *FLAGS]:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    out["hematocrit"] = out["hematocrit"] * HEMATOCRIT_FACTOR
    out["respiration"] = out["respiration"] * RESPIRATION_FACTOR
    dt = pd.to_datetime(df["vdate"], errors="coerce", format="mixed")
    out["admit_month"] = dt.dt.month.astype("float32")
    out["discharged"] = df["discharged"].astype("string")  # known only at discharge: a leakage column, kept to prove it is refused
    return out


def build(overwrite: bool = False, log=print) -> list[int]:
    if store.period_path(FAMILY, 0).exists() and not overwrite:
        return [0]
    raw = pd.read_csv(settings.RAW_DIR / "microsoft" / "LengthOfStay.csv")
    out = clean(raw)
    for c in ["gender", "facid"]:
        out[c] = out[c].astype("category")
    store.write_period(FAMILY, 0, out, overwrite=overwrite)
    log(f"  clinical: {len(out):,} rows, LOS {out['los_days'].min():.0f} to {out['los_days'].max():.0f}, mean {out['los_days'].mean():.3f}")
    return [0]
