"""Open demo subsets of MIMIC-IV, MIMIC-III and eICU -> one hospital-admission-level canonical table.

About 100 patients each: far too small to train on. This adapter exists so that the day the full
credentialed versions are available, the same code reads them (the full files have the same columns).

Periods: 0 = MIMIC-IV demo, 1 = MIMIC-III demo, 2 = eICU demo.
The target is the hospital length of stay in days (discharge time minus admission time).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from los import settings
from los.data import store

FAMILY = "mimic_demo"
SOURCES = {0: "mimic_iv", 1: "mimic_iii", 2: "eicu"}
ID_OFFSET = 1_000_000_000  # row_id = (period + 1) * ID_OFFSET + the admission id of that database
AGE_CAP = 90.0             # all three databases hide ages above 89

CATEGORICAL = ["source_db", "gender", "admission_type", "admission_source", "insurance", "race"]
LEAKAGE = ["discharge_location", "hospital_expire_flag"]
COLUMNS = ["row_id", "los_days", "patient_id", *CATEGORICAL, "age", *LEAKAGE]

# Levels declared for a column that a database does not have (eICU has no admission type and no insurance).
# A categorical column with no level at all loses its text type in Parquet, and frames of different periods
# could then not be concatenated as categoricals. These are the MIMIC-III levels.
DECLARED_LEVELS = {"admission_type": ["ELECTIVE", "EMERGENCY", "NEWBORN", "URGENT"],
                   "insurance": ["GOVERNMENT", "MEDICAID", "MEDICARE", "PRIVATE", "SELF PAY"]}

UNKNOWN = {"", "?", "NAN", "NONE", "UNKNOWN", "UNKNOWN/NOT SPECIFIED", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER",
           "INFORMATION NOT AVAILABLE", "OTHER/UNKNOWN", "UNKNOWN (DEFAULT)", "** INFO NOT AVAILABLE **"}


def _text(s: pd.Series) -> pd.Series:
    """Upper-case, stripped text; the many ways of writing "unknown" become missing."""
    s = s.astype("string").str.strip().str.upper()
    return s.mask(s.isin(UNKNOWN))


def race_group(s: pd.Series) -> pd.Series:
    """The three databases spell race and ethnicity differently: reduce them to six shared groups.
    Anything that does not clearly belong to one of the first five (for example PORTUGUESE) is OTHER."""
    t = _text(s)
    v = t.fillna("").to_numpy(dtype=object)

    def has(*words: str) -> np.ndarray:
        return np.array([any(w in x for w in words) for x in v], dtype=bool)

    # the first match wins; WHITE is tested before ASIAN because "CAUCASIAN" contains "ASIAN"
    group = np.select(
        [has("HISPANIC", "LATINO"), has("BLACK", "AFRICAN AMERICAN"), has("WHITE", "CAUCASIAN"),
         has("AMERICAN INDIAN", "ALASKA NATIVE", "NATIVE AMERICAN"), has("ASIAN")],
        ["HISPANIC", "BLACK", "WHITE", "NATIVE_AMERICAN", "ASIAN"], default="OTHER")
    return pd.Series(group, index=s.index, dtype="string").mask(t.isna())


def _gender(s: pd.Series) -> pd.Series:
    g = s.astype("string").str.strip().str.upper().str[:1]
    return g.where(g.isin(["M", "F"]))


def _finish(out: pd.DataFrame, period: int, admission_id: pd.Series) -> pd.DataFrame:
    out["row_id"] = (period + 1) * ID_OFFSET + admission_id.astype("int64")
    out["source_db"] = SOURCES[period]
    out["patient_id"] = SOURCES[period] + ":" + out["patient_id"].astype("string")
    out["los_days"] = out["los_days"].astype("float32")
    out["age"] = out["age"].clip(upper=AGE_CAP).astype("float32")
    out["hospital_expire_flag"] = out["hospital_expire_flag"].astype("float32")
    out = out[out["los_days"].notna() & (out["los_days"] >= 0)]
    return out[COLUMNS].reset_index(drop=True)


def _days(start: pd.Series, end: pd.Series) -> pd.Series:
    return (pd.to_datetime(end) - pd.to_datetime(start)).dt.total_seconds() / 86400.0


def clean_mimic_iv(adm: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    df = adm.merge(pat[["subject_id", "gender", "anchor_age", "anchor_year"]], on="subject_id", how="left",
                   validate="many_to_one")
    out = pd.DataFrame(index=df.index)
    out["patient_id"] = df["subject_id"]
    out["los_days"] = _days(df["admittime"], df["dischtime"])
    # anchor_age is the age in anchor_year; both live on the same shifted calendar as admittime
    out["age"] = df["anchor_age"] + (pd.to_datetime(df["admittime"]).dt.year - df["anchor_year"])
    out["gender"] = _gender(df["gender"])
    out["admission_type"] = _text(df["admission_type"])
    out["admission_source"] = _text(df["admission_location"])
    out["insurance"] = _text(df["insurance"])
    out["race"] = race_group(df["race"])
    out["discharge_location"] = _text(df["discharge_location"])
    out["hospital_expire_flag"] = pd.to_numeric(df["hospital_expire_flag"], errors="coerce")
    return _finish(out, 0, df["hadm_id"])


def clean_mimic_iii(adm: pd.DataFrame, pat: pd.DataFrame) -> pd.DataFrame:
    adm, pat = adm.rename(columns=str.lower), pat.rename(columns=str.lower)  # the full release uses upper-case names
    df = adm.merge(pat[["subject_id", "gender", "dob"]], on="subject_id", how="left", validate="many_to_one")
    out = pd.DataFrame(index=df.index)
    out["patient_id"] = df["subject_id"]
    out["los_days"] = _days(df["admittime"], df["dischtime"])
    # patients older than 89 have a date of birth about 300 years before admission: the cap turns that into 90.
    # Years are subtracted as numbers because such a gap overflows a nanosecond timedelta.
    admit, dob = pd.to_datetime(df["admittime"]), pd.to_datetime(df["dob"])
    before_birthday = (admit.dt.month < dob.dt.month) | ((admit.dt.month == dob.dt.month) & (admit.dt.day < dob.dt.day))
    out["age"] = (admit.dt.year - dob.dt.year - before_birthday.astype("int64")).astype("float64")
    out["gender"] = _gender(df["gender"])
    out["admission_type"] = _text(df["admission_type"])
    out["admission_source"] = _text(df["admission_location"])
    out["insurance"] = _text(df["insurance"])
    out["race"] = race_group(df["ethnicity"])
    out["discharge_location"] = _text(df["discharge_location"])
    out["hospital_expire_flag"] = pd.to_numeric(df["hospital_expire_flag"], errors="coerce")
    return _finish(out, 1, df["hadm_id"])


def clean_eicu(patient: pd.DataFrame) -> pd.DataFrame:
    """One row per hospital stay (patienthealthsystemstayid). The patient table has one row per ICU stay;
    offsets are minutes from that ICU admission, so discharge minus admit offset is the hospital stay."""
    p = patient.rename(columns=str.lower)
    p = p.sort_values(["patienthealthsystemstayid", "unitvisitnumber", "patientunitstayid"], kind="stable")
    df = p.drop_duplicates("patienthealthsystemstayid", keep="first").reset_index(drop=True)  # the first ICU stay
    out = pd.DataFrame(index=df.index)
    out["patient_id"] = df["uniquepid"]
    out["los_days"] = (df["hospitaldischargeoffset"] - df["hospitaladmitoffset"]) / 1440.0
    age = df["age"].astype("string").str.strip()
    out["age"] = pd.to_numeric(age.mask(age.str.contains(">", regex=False).fillna(False).astype(bool), "90"), errors="coerce")
    out["gender"] = _gender(df["gender"])
    out["admission_type"] = pd.Series(pd.NA, index=df.index, dtype="string")  # eICU does not record it
    out["admission_source"] = _text(df["hospitaladmitsource"])
    out["insurance"] = pd.Series(pd.NA, index=df.index, dtype="string")       # not in eICU either
    out["race"] = race_group(df["ethnicity"])
    out["discharge_location"] = _text(df["hospitaldischargelocation"])
    status = df["hospitaldischargestatus"].astype("string").str.strip().str.upper()
    out["hospital_expire_flag"] = status.map({"EXPIRED": 1.0, "ALIVE": 0.0}).astype("float64")
    return _finish(out, 2, df["patienthealthsystemstayid"])


def _load(period: int) -> pd.DataFrame | None:
    raw = settings.RAW_DIR
    if period == 0:
        adm, pat = raw / "mimic_iv_demo/hosp/admissions.csv.gz", raw / "mimic_iv_demo/hosp/patients.csv.gz"
        return clean_mimic_iv(pd.read_csv(adm), pd.read_csv(pat)) if adm.exists() and pat.exists() else None
    if period == 1:
        adm, pat = raw / "mimic_iii_demo/ADMISSIONS.csv", raw / "mimic_iii_demo/PATIENTS.csv"
        return clean_mimic_iii(pd.read_csv(adm), pd.read_csv(pat)) if adm.exists() and pat.exists() else None
    path = raw / "eicu_demo/patient.csv.gz"
    return clean_eicu(pd.read_csv(path)) if path.exists() else None


def build(overwrite: bool = False, log=print) -> list[int]:
    built = []
    for period, name in SOURCES.items():
        if store.period_path(FAMILY, period).exists() and not overwrite:
            built.append(period)
            continue
        out = _load(period)
        if out is None:
            log(f"  mimic_demo period {period} ({name}): raw files are not downloaded, skipped")
            continue
        if not out["row_id"].is_unique:
            raise ValueError(f"mimic_demo: admission ids of {name} are not unique")
        for c in [*CATEGORICAL, "discharge_location"]:
            empty = out[c].isna().all()
            out[c] = out[c].astype("string").astype(pd.CategoricalDtype(DECLARED_LEVELS.get(c, ["OTHER"])) if empty else "category")
        store.write_period(FAMILY, period, out, overwrite=overwrite)
        log(f"  mimic_demo period {period} ({name}): {len(out):,} hospital stays, "
            f"{out['patient_id'].nunique():,} patients, LOS median {out['los_days'].median():.2f} days")
        built.append(period)
    return built
