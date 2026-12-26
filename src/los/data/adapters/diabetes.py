"""UCI "Diabetes 130-US hospitals for years 1999-2008" -> canonical table (one batch, period 0).

101,766 inpatient encounters of diabetic patients, 1 to 14 days long. One patient can have
several encounters, so patient_nbr is kept: the splitter uses it to keep a patient on one side.

The file served by the UCI repository writes missing values as "NaN" (older copies use "?").
"None" in max_glu_serum and A1Cresult is a real value: the test was not taken.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from los import settings
from los.data import store

FAMILY = "diabetes"
SOURCE = "uci_diabetes"
MISSING = ["?", "NaN", "nan", ""]

# ids that mean "we do not know" in the dataset's IDs_mapping.csv
UNKNOWN_ADMISSION_TYPE = {"5", "6", "8"}             # Not Available, NULL, Not Mapped
UNKNOWN_ADMISSION_SOURCE = {"9", "15", "17", "20", "21"}  # Not Available, NULL, Not Mapped, Unknown/Invalid

ADMISSION_CATEGORICAL = ["race", "gender", "age", "admission_type_id", "admission_source_id", "payer_code",
                         "medical_specialty", "diag_1_group", "diag_1"]
ADMISSION_NUMERIC = ["number_outpatient", "number_emergency", "number_inpatient"]
CODED_CATEGORICAL = ["diag_2", "diag_3", "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed"]
CODED_NUMERIC = ["num_lab_procedures", "num_procedures", "num_medications", "number_diagnoses"]
LEAKAGE = ["discharge_disposition_id", "readmitted"]
CATEGORICAL = [*ADMISSION_CATEGORICAL, *CODED_CATEGORICAL, *LEAKAGE]


def _text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s.isin(MISSING))


def diag_category(s: pd.Series) -> pd.Series:
    """ICD-9 category: '250.83' -> '250', '8' -> '008' (the file drops leading zeros), 'V57' -> 'V57',
    'E909' -> 'E909' (E categories are four characters long)."""
    head = _text(s).str.upper().str.split(".", n=1).str[0]
    numeric = head.str.fullmatch(r"\d{1,3}").fillna(False).astype(bool)
    return head.mask(numeric, head.str.zfill(3))


def diag_group(category: pd.Series) -> pd.Series:
    """The nine groups of Strack et al. (2014), the paper that published this dataset."""
    num = pd.to_numeric(category.where(category.str.fullmatch(r"\d{3}").fillna(False).astype(bool)), errors="coerce")
    n = num.to_numpy(dtype="float64")
    group = np.select(
        [((n >= 390) & (n <= 459)) | (n == 785), ((n >= 460) & (n <= 519)) | (n == 786),
         ((n >= 520) & (n <= 579)) | (n == 787), n == 250, (n >= 800) & (n <= 999),
         (n >= 710) & (n <= 739), ((n >= 580) & (n <= 629)) | (n == 788), (n >= 140) & (n <= 239)],
        ["circulatory", "respiratory", "digestive", "diabetes", "injury", "musculoskeletal", "genitourinary",
         "neoplasms"], default="other")  # V and E codes and every other chapter land in "other"
    return pd.Series(group, index=category.index, dtype="string").mask(category.isna())


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Raw UCI columns (all text) -> canonical columns. Categorical columns are returned as clean strings."""
    out = pd.DataFrame(index=df.index)
    out["row_id"] = pd.to_numeric(df["encounter_id"], errors="raise").astype("int64")
    out["los_days"] = pd.to_numeric(df["time_in_hospital"], errors="coerce").astype("float32")
    out["patient_nbr"] = pd.to_numeric(df["patient_nbr"], errors="raise").astype("int64")
    out["race"] = _text(df["race"])
    g = _text(df["gender"])
    out["gender"] = g.where(g.isin(["Female", "Male"]))  # three rows say Unknown/Invalid
    out["age"] = _text(df["age"])
    t = _text(df["admission_type_id"])
    out["admission_type_id"] = t.mask(t.isin(UNKNOWN_ADMISSION_TYPE))
    s = _text(df["admission_source_id"])
    out["admission_source_id"] = s.mask(s.isin(UNKNOWN_ADMISSION_SOURCE))
    out["payer_code"] = _text(df["payer_code"])
    out["medical_specialty"] = _text(df["medical_specialty"])
    out["diag_1"] = diag_category(df["diag_1"])
    out["diag_1_group"] = diag_group(out["diag_1"])
    for c in ADMISSION_NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in CODED_NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    out["diag_2"] = diag_category(df["diag_2"])
    out["diag_3"] = diag_category(df["diag_3"])
    for c in ["max_glu_serum", "A1Cresult"]:
        out[c] = _text(df[c]).replace({"None": "not_measured"})
    for c in ["insulin", "change", "diabetesMed"]:
        out[c] = _text(df[c])
    # known only at or after discharge: kept on purpose, listed as forbidden in the config
    out["discharge_disposition_id"] = _text(df["discharge_disposition_id"])
    out["readmitted"] = _text(df["readmitted"])
    out = out[out["los_days"].notna() & (out["los_days"] >= 0)]
    return out[["row_id", "los_days", "patient_nbr", *ADMISSION_CATEGORICAL, *ADMISSION_NUMERIC,
                *CODED_CATEGORICAL, *CODED_NUMERIC, *LEAKAGE]]


def build(overwrite: bool = False, log=print) -> list[int]:
    if store.period_path(FAMILY, 0).exists() and not overwrite:
        return [0]
    # every column as text, and no default missing markers: "None" must survive as a value
    raw = pd.read_csv(settings.RAW_DIR / SOURCE / "diabetic_data.csv", dtype="string", keep_default_na=False)
    out = clean(raw).reset_index(drop=True)
    if not out["row_id"].is_unique:
        raise ValueError("diabetes: encounter_id is not unique")
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    store.write_period(FAMILY, 0, out, overwrite=overwrite)
    log(f"  diabetes: {len(out):,} rows of {len(raw):,}, {out['patient_nbr'].nunique():,} patients, "
        f"LOS {out['los_days'].min():.0f} to {out['los_days'].max():.0f}, mean {out['los_days'].mean():.3f}")
    return [0]
