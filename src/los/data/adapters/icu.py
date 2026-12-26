"""PhysioNet/CinC Challenge 2012 -> canonical table. 12,000 ICU stays in three sets of 4,000.

Each stay is a text file of "Time,Parameter,Value" rows that covers the first 48 hours in the ICU.
We summarise those 48 hours into one row per stay, so the prediction is made 48 hours after
ICU admission. The target is Length_of_stay from the outcome files (days in hospital).

Periods: 0 = set a, 1 = set b, 2 = set c.
"""
from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from los import settings
from los.data import store

FAMILY = "icu"
SOURCE = "physionet2012"
SETS = {0: ("set-a.zip", "Outcomes-a.txt"), 1: ("set-b.zip", "Outcomes-b.txt"), 2: ("set-c.tar.gz", "Outcomes-c.txt")}
STAYS_PER_SET = 4000

# Time series recorded for at least 40% of the stays (measured on set a). RespRate (27%), TroponinT (22%),
# Cholesterol (8%) and TroponinI (5%) are left out. Weight is used as a static descriptor only.
SERIES = ["HR", "GCS", "Temp", "Urine", "BUN", "Creatinine", "HCT", "Platelets", "WBC", "Na", "K", "Mg", "HCO3",
          "Glucose", "NISysABP", "NIDiasABP", "NIMAP", "SysABP", "DiasABP", "MAP", "pH", "PaCO2", "PaO2", "FiO2",
          "SaO2", "Lactate", "ALT", "AST", "ALP", "Bilirubin", "Albumin"]
STATS = ["mean", "min", "max", "last", "count"]
# Values outside these limits are recording errors (a pH of 735, a temperature of -17.8, a pressure of 0
# from a disconnected line) and are dropped before summarising. Negative values are always dropped.
VALID = {"HR": (1, 300), "Temp": (25, 45), "pH": (6.5, 8.0), "PaO2": (1, 800), "PaCO2": (1, 250),
         "SysABP": (1, 300), "DiasABP": (1, 300), "MAP": (1, 300),
         "NISysABP": (1, 300), "NIDiasABP": (1, 300), "NIMAP": (1, 300)}
VALID_STATIC = {"Age": (0, 130), "Height": (100, 250), "Weight": (20, 400)}
ICU_TYPES = {1: "coronary_care", 2: "cardiac_surgery_recovery", 3: "medical", 4: "surgical"}

NUMERIC_STATIC = ["age", "height", "weight"]
SERIES_FEATURES = [f"{v.lower()}_{s}" for v in SERIES for s in STATS]
EXTRA_FEATURES = ["urine_sum", "mechvent_count"]
SCORES = ["saps_i", "sofa"]                    # severity scores from the outcome files
LEAKAGE = ["survival", "in_hospital_death"]    # outcomes: forbidden in the config
NUMERIC = [*NUMERIC_STATIC, *SERIES_FEATURES, *EXTRA_FEATURES]
CATEGORICAL = ["gender", "icu_type"]


def _members(path: Path):
    """(record id, file bytes) for every stay file in a zip or tar.gz archive, read in memory."""
    if path.name.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith(".txt"):
                    yield int(Path(name).stem), z.read(name)
    else:
        with tarfile.open(path) as t:
            for m in t:
                if m.isfile() and m.name.endswith(".txt"):
                    yield int(Path(m.name).stem), t.extractfile(m).read()


def read_long(path: Path) -> pd.DataFrame:
    """All stay files of one set as one long frame: rid, minutes, parameter, value (file order kept)."""
    parts = []
    for rid, data in _members(path):
        lines = data.decode("ascii", "replace").splitlines()
        if not lines or lines[0].strip() != "Time,Parameter,Value":
            raise ValueError(f"{path.name}: unexpected header in record {rid}: {lines[:1]}")
        parts.append("".join(f"{rid},{ln}\n" for ln in lines[1:] if ln.strip()))
    long = pd.read_csv(io.StringIO("".join(parts)), header=None, names=["rid", "time", "parameter", "value"],
                       dtype={"rid": "int64", "time": "string", "parameter": "string", "value": "float64"})
    hm = long["time"].str.split(":", expand=True)
    long["minutes"] = hm[0].astype("int32") * 60 + hm[1].astype("int32")
    return long.drop(columns=["time"])


def summarise(long: pd.DataFrame) -> pd.DataFrame:
    """One row per stay: static descriptors and 48-hour summaries. Index is the record id."""
    rids = np.sort(long["rid"].unique())
    out = pd.DataFrame(index=pd.Index(rids, name="rid"))

    # the record id written inside the file must be the file name
    inside = long[long["parameter"] == "RecordID"].groupby("rid")["value"].first()
    if not (inside.reindex(rids).to_numpy() == rids).all():
        raise ValueError("icu: a RecordID row does not match its file name")

    # static descriptors are the first rows of each file; -1 means missing
    static = long[long["parameter"].isin(["Age", "Gender", "Height", "ICUType", "Weight"])]
    static = static.groupby(["rid", "parameter"], sort=False)["value"].first().unstack("parameter").reindex(rids)
    for name, (lo, hi) in VALID_STATIC.items():
        v = static[name]
        out[name.lower()] = v.where((v >= lo) & (v <= hi)).astype("float32")
    out["gender"] = static["Gender"].map({0.0: "F", 1.0: "M"})
    out["icu_type"] = static["ICUType"].map({float(k): v for k, v in ICU_TYPES.items()})

    ts = long[long["parameter"].isin(SERIES) & long["value"].notna() & (long["value"] >= 0)]
    keep = np.ones(len(ts), dtype=bool)
    for name, (lo, hi) in VALID.items():
        is_var = (ts["parameter"] == name).to_numpy()
        v = ts["value"].to_numpy()
        keep &= ~(is_var & ((v < lo) | (v > hi)))
    ts = ts[keep].sort_values(["rid", "minutes"], kind="stable")  # stable: ties keep file order, so "last" is the latest row
    agg = ts.groupby(["rid", "parameter"])["value"].agg(["mean", "min", "max", "last", "count", "sum"])
    wide = agg.unstack("parameter").reindex(rids)
    cols = {}
    for var in SERIES:
        for stat in STATS:
            key = (stat, var)
            col = wide[key] if key in wide.columns else pd.Series(np.nan, index=rids)
            cols[f"{var.lower()}_{stat}"] = col.fillna(0) if stat == "count" else col
    cols["urine_sum"] = wide[("sum", "Urine")] if ("sum", "Urine") in wide.columns else pd.Series(np.nan, index=rids)
    vent = long[(long["parameter"] == "MechVent") & (long["value"] == 1)].groupby("rid").size()
    cols["mechvent_count"] = vent.reindex(rids).fillna(0)
    feats = pd.DataFrame(cols, index=out.index).astype("float32")
    return pd.concat([out, feats], axis=1).rename_axis("rid")


def read_outcomes(path: Path) -> pd.DataFrame:
    o = pd.read_csv(path)
    out = pd.DataFrame(index=pd.Index(o["RecordID"].astype("int64"), name="rid"))
    los = o["Length_of_stay"].to_numpy(dtype="float64")
    out["los_days"] = np.where(los >= 0, los, np.nan)  # -1 means unknown
    for src, dst in [("SAPS-I", "saps_i"), ("SOFA", "sofa"), ("Survival", "survival")]:
        v = o[src].to_numpy(dtype="float64")
        out[dst] = np.where(v >= 0, v, np.nan)  # -1: score not computed, or (survival) no death recorded
    out["in_hospital_death"] = o["In-hospital_death"].to_numpy(dtype="float64")
    return out.astype("float32")


def build_period(period: int) -> tuple[pd.DataFrame, int]:
    archive, outcomes = SETS[period]
    raw = settings.RAW_DIR / SOURCE
    feats = summarise(read_long(raw / archive))
    if len(feats) != STAYS_PER_SET:
        raise ValueError(f"icu: {archive} has {len(feats)} stays, expected {STAYS_PER_SET}")
    out = feats.join(read_outcomes(raw / outcomes), how="left")
    n_all = len(out)
    out = out[out["los_days"].notna() & (out["los_days"] >= 0)]
    out = out.reset_index().rename(columns={"rid": "row_id"})
    out["row_id"] = out["row_id"].astype("int64")
    for c in CATEGORICAL:
        out[c] = out[c].astype("string").astype("category")
    return out[["row_id", "los_days", *CATEGORICAL, *NUMERIC, *SCORES, *LEAKAGE]], n_all


def build(overwrite: bool = False, log=print) -> list[int]:
    built = []
    for period, (archive, _) in SETS.items():
        if store.period_path(FAMILY, period).exists() and not overwrite:
            built.append(period)
            continue
        if not (settings.RAW_DIR / SOURCE / archive).exists():
            log(f"  icu period {period}: {archive} is not downloaded, skipped")
            continue
        out, n_all = build_period(period)
        store.write_period(FAMILY, period, out, overwrite=overwrite)
        log(f"  icu period {period} ({archive}): {len(out):,} stays kept of {n_all:,} "
            f"({n_all - len(out)} without a length of stay), {out.shape[1] - 2} columns besides id and target, "
            f"LOS median {out['los_days'].median():.0f}, mean {out['los_days'].mean():.2f}")
        built.append(period)
    return built
