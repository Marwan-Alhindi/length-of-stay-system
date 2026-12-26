"""CDC National Hospital Discharge Survey (NHDS) public-use files, 1996 to 2010 -> canonical table.

One period per survey year. The files are fixed-width text; the positions and codes below come from
the "Record Layout: Location and Coding of Data Elements" section of each year's NCHS documentation
(kept in data/raw/nhds/docs/). The layout changed four times:

  1996-1997   81 characters  month of ADMISSION in 10-11, one-digit payment codes in 26 and 27
  1998-2000   85 characters  month of DISCHARGE in 10-11, century in 26-27, two-digit payment codes in 79-82
  2001-2007   88 characters  adds type of admission (86) and source of admission (87-88)
  2008-2009   93 characters  adds the admitting diagnosis (89-93); age is top-coded at 90 instead of 99
  2010       149 characters  15 diagnoses and 8 procedures instead of 7 and 4, new source-of-admission codes

Every file is checked against its documentation before it is used: record length, number of records,
survey year, and every coded field must hold a documented code.

Newborn records (babies born in the hospital) are kept, with newborn = Y. NCHS leaves them out of its
published discharge figures, so filter on newborn = N to compare with those.
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd

from los import settings
from los.data import store

FAMILY = "nhds"
SOURCE = "nhds"
YEARS = list(range(1996, 2011))
# "Number of Records" in section II of each year's documentation
RECORDS = {1996: 282_008, 1997: 300_464, 1998: 307_475, 1999: 300_460, 2000: 313_259, 2001: 330_210,
           2002: 327_254, 2003: 319_530, 2004: 370_785, 2005: 375_372, 2006: 376_328, 2007: 365_648,
           2008: 165_630, 2009: 162_151, 2010: 151_551}
AGE_CAP = 90.0        # the files top-code age at 99 until 2007 and at 90 from 2008: use 90 everywhere
N_DX_COUNTED = 7      # diagnoses and procedures are counted over the fields every year has,
N_PROC_COUNTED = 4    # so the counts mean the same thing in 2010 as before

SEX = {1: "M", 2: "F"}
NEWBORN = {1: "Y", 2: "N"}
# Until 1999 code 4 is "Asian/Pacific Islander" and 5 is "Other". From 2000 Asian (4) and Native Hawaiian or
# other Pacific Islander (5) are separate, 6 is "Other", 8 is "Multiple race". 4 and 5 are merged so one
# label means the same thing in every year.
RACE_OLD = {1: "white", 2: "black", 3: "american_indian", 4: "asian_pacific_islander", 5: "other"}
RACE_NEW = {1: "white", 2: "black", 3: "american_indian", 4: "asian_pacific_islander",
            5: "asian_pacific_islander", 6: "other", 8: "multiple"}
MARITAL = {1: "married", 2: "single", 3: "widowed", 4: "divorced", 5: "separated"}
DISCHARGE_STATUS = {1: "routine_home", 2: "left_against_advice", 3: "short_term_facility",
                    4: "long_term_care", 5: "alive_not_stated", 6: "dead"}
SAME_DAY = {0: "Y", 1: "N"}  # length of stay flag: 0 = less than one day
REGION = {1: "northeast", 2: "midwest", 3: "south", 4: "west"}
BED_SIZE = {1: "6-99", 2: "100-199", 3: "200-299", 4: "300-499", 5: "500+"}
OWNERSHIP = {1: "proprietary", 2: "government", 3: "nonprofit"}
PAYER_OLD = {0: "no_charge", 1: "workers_comp", 2: "medicare", 3: "medicaid", 4: "other_government",
             5: "blue_cross", 6: "other_private", 7: "self_pay", 8: "other"}             # 1996-1997, 9 = not stated
PAYER_NEW = {1: "workers_comp", 2: "medicare", 3: "medicaid", 4: "other_government", 5: "blue_cross",
             6: "hmo_ppo", 7: "other_private", 8: "self_pay", 9: "no_charge", 10: "other"}  # 1998+, 99 = not stated
ADMISSION_TYPE = {1: "emergency", 2: "urgent", 3: "elective", 4: "newborn", 5: "trauma"}  # 5 exists from 2010
SOURCE_OLD = {1: "physician_referral", 2: "clinic_referral", 3: "hmo_referral", 4: "transfer_hospital",
              5: "transfer_skilled_nursing", 6: "transfer_other_facility", 7: "emergency_room",
              8: "court_law_enforcement", 9: "other"}                                    # 2001-2009
# 2010 recodes the field ("substantially different" in the documentation). Code 1 is no longer a physician
# referral but any origin outside health care, and it absorbs part of what used to be coded emergency room,
# so it gets its own label. The transfer, court and other codes keep their meaning.
SOURCE_2010 = {1: "non_health_care_origin", 2: "clinic_referral", 3: "transfer_hospital",
               4: "transfer_skilled_nursing", 5: "transfer_other_facility", 6: "emergency_room",
               7: "court_law_enforcement", 8: "transfer_ambulatory_surgery", 9: "transfer_hospice",
               10: "born_inside_hospital", 11: "born_outside_hospital", 12: "other"}

# ICD-9-CM diagnosis chapters: (first category, last category, name)
DX_CHAPTERS = [(1, 139, "infectious"), (140, 239, "neoplasms"), (240, 279, "endocrine_metabolic"),
               (280, 289, "blood"), (290, 319, "mental"), (320, 389, "nervous_sense"), (390, 459, "circulatory"),
               (460, 519, "respiratory"), (520, 579, "digestive"), (580, 629, "genitourinary"),
               (630, 679, "pregnancy_childbirth"), (680, 709, "skin"), (710, 739, "musculoskeletal"),
               (740, 759, "congenital"), (760, 779, "perinatal"), (780, 799, "symptoms_ill_defined"),
               (800, 999, "injury_poisoning")]
# ICD-9-CM procedure chapters by the first two digits of the code
PROC_GROUPS = [(0, 0, "interventions_nec"), (1, 5, "nervous"), (6, 7, "endocrine"), (8, 16, "eye"),
               (17, 17, "other_miscellaneous"), (18, 20, "ear"), (21, 29, "nose_mouth_pharynx"),
               (30, 34, "respiratory"), (35, 39, "cardiovascular"), (40, 41, "hemic_lymphatic"),
               (42, 54, "digestive"), (55, 59, "urinary"), (60, 64, "male_genital"), (65, 71, "female_genital"),
               (72, 75, "obstetrical"), (76, 84, "musculoskeletal"), (85, 86, "integumentary"),
               (87, 99, "diagnostic_therapeutic")]
AGE_GROUPS = ([0, 1, 15, 45, 65, 75, 85, np.inf], ["<1", "1-14", "15-44", "45-64", "65-74", "75-84", "85+"])

CATEGORICAL = ["newborn", "sex", "race", "marital_status", "region", "bed_size", "ownership", "admission_type",
               "admission_source", "payer", "payer_secondary", "diagnosis_category", "diagnosis_chapter",
               "admit_dx_category", "age_group", "procedure_category", "procedure_group", "drg",
               "discharge_status", "same_day_discharge"]
# Closed sets declare all their levels in every year. A categorical column with no level at all (a field
# that a year does not have) would lose its text type in Parquet, and frames of different years could
# then not be concatenated as categoricals.
LEVELS = {
    "newborn": ["N", "Y"], "sex": ["F", "M"], "race": sorted(set(RACE_NEW.values())),
    "marital_status": list(MARITAL.values()), "region": list(REGION.values()), "bed_size": list(BED_SIZE.values()),
    "ownership": list(OWNERSHIP.values()), "admission_type": list(ADMISSION_TYPE.values()),
    "admission_source": sorted(set(SOURCE_OLD.values()) | set(SOURCE_2010.values())),
    "payer": sorted(set(PAYER_OLD.values()) | set(PAYER_NEW.values())),
    "payer_secondary": sorted(set(PAYER_OLD.values()) | set(PAYER_NEW.values())),
    "diagnosis_chapter": [*[name for _, _, name in DX_CHAPTERS], "supplementary_v", "external_cause_e"],
    "age_group": AGE_GROUPS[1], "procedure_group": [*[name for _, _, name in PROC_GROUPS], "none"],
    "discharge_status": list(DISCHARGE_STATUS.values()), "same_day_discharge": ["N", "Y"],
}
COLUMNS = ["row_id", "los_days", "newborn", "sex", "race", "marital_status", "region", "bed_size", "ownership",
           "admission_type", "admission_source", "payer", "payer_secondary", "diagnosis_category",
           "diagnosis_chapter", "admit_dx_category", "age_group", "age", "discharge_month", "admission_month",
           "procedure_category", "procedure_group", "drg", "n_diagnoses", "n_procedures",
           "discharge_status", "same_day_discharge", "survey_weight"]


def record_layout(year: int) -> tuple[dict[str, tuple[int, int]], int]:
    """Field name -> (first, last) position, counted from 1 as in the documentation, and the record length."""
    lay = {"survey_year": (1, 2), "newborn": (3, 3), "age_unit": (4, 4), "age_value": (5, 6), "sex": (7, 7),
           "race": (8, 8), "marital_status": (9, 9), "month": (10, 11), "discharge_status": (12, 12),
           "days_of_care": (13, 16), "los_flag": (17, 17), "region": (18, 18), "bed_size": (19, 19),
           "ownership": (20, 20), "weight": (21, 25)}
    n_dx, n_proc = (15, 8) if year >= 2010 else (7, 4)
    pos = 28
    for i in range(1, n_dx + 1):
        lay[f"dx{i}"] = (pos, pos + 4)
        pos += 5
    for i in range(1, n_proc + 1):
        lay[f"pd{i}"] = (pos, pos + 3)
        pos += 4
    if year <= 1997:
        lay["payer"], lay["payer_secondary"] = (26, 26), (27, 27)
        lay["drg"] = (pos, pos + 2)
        pos += 3
    else:
        lay["century"] = (26, 27)
        lay["payer"], lay["payer_secondary"], lay["drg"] = (pos, pos + 1), (pos + 2, pos + 3), (pos + 4, pos + 6)
        pos += 7
        if year >= 2001:
            lay["admission_type"], lay["admission_source"] = (pos, pos), (pos + 1, pos + 2)
            pos += 3
        if year >= 2008:
            lay["admit_dx"] = (pos, pos + 4)
            pos += 5
    return lay, pos - 1


def _raw_text(year: int) -> str | None:
    """The year's data file as text. 1996 to 2004 are zip archives on the CDC server: read in memory."""
    folder = settings.RAW_DIR / SOURCE
    yy = f"{year % 100:02d}"
    txt, archive = folder / f"NHDS{yy}.PU.txt", folder / f"NHDS{yy}.PU.zip"
    if txt.exists():
        return txt.read_bytes().decode("latin-1")
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            member = max(z.infolist(), key=lambda i: i.file_size)
            return z.read(member).decode("latin-1")
    return None


def read_raw(year: int) -> pd.DataFrame | None:
    """Every field of the layout as stripped text, one row per record, after the structural checks."""
    text = _raw_text(year)
    if text is None:
        return None
    lines = [ln for ln in text.splitlines() if ln.strip(" \t\x1a")]  # some files end with a DOS end-of-file mark
    layout, length = record_layout(year)
    s = pd.Series(lines, dtype="string")
    bad = int((s.str.len() != length).sum())
    if bad:
        raise ValueError(f"nhds {year}: {bad} records are not {length} characters long")
    if len(s) != RECORDS[year]:
        raise ValueError(f"nhds {year}: {len(s):,} records, the documentation says {RECORDS[year]:,}")
    raw = pd.DataFrame({name: s.str.slice(a - 1, b).str.strip() for name, (a, b) in layout.items()})
    if not (raw["survey_year"] == f"{year % 100:02d}").all():
        raise ValueError(f"nhds {year}: the survey year field does not say {year % 100:02d} on every record")
    if "century" in raw and not (raw["century"] == str(year // 100)).all():
        raise ValueError(f"nhds {year}: the century field does not say {year // 100} on every record")
    return raw


def _decode(s: pd.Series, mapping: dict[int, str], year: int, field: str, not_stated: tuple[int, ...] = (),
            required: bool = False) -> pd.Series:
    """Numeric code -> label. Blank and not-stated codes become missing; any other code is an error,
    because it means the field was read from the wrong position."""
    code = pd.to_numeric(s.mask(s == ""), errors="coerce").astype("float64")
    unreadable = s[(s != "") & code.isna()]
    unknown = code[code.notna() & ~code.isin([*mapping, *not_stated])]
    if len(unreadable) or len(unknown):
        seen = sorted(set(unreadable.unique().tolist()) | {str(int(v)) for v in unknown.unique()})
        raise ValueError(f"nhds {year}: undocumented codes in {field}: {seen[:10]}")
    if required and (code.isna() | code.isin(not_stated)).any():
        raise ValueError(f"nhds {year}: {field} is blank on some records")
    return code.map({float(k): v for k, v in mapping.items()}).astype("string")


def dx_category(code: pd.Series) -> pd.Series:
    """ICD-9-CM category of a five-character diagnosis field: '4280-' -> '428', 'V3000' -> 'V30',
    'E9320' -> 'E932' (E categories are four characters long), blank -> missing."""
    c = code.str.replace("-", "", regex=False).str.strip().str.upper()
    c = c.mask(c == "")
    is_e = c.str.startswith("E").fillna(False).astype(bool)
    return c.str[:3].mask(is_e, c.str[:4])


def dx_chapter(category: pd.Series) -> pd.Series:
    numeric = category.str.fullmatch(r"\d{3}").fillna(False).astype(bool)
    n = pd.to_numeric(category.where(numeric), errors="coerce").to_numpy(dtype="float64")
    out = np.full(len(category), None, dtype=object)
    for lo, hi, name in DX_CHAPTERS:
        out[(n >= lo) & (n <= hi)] = name
    first = category.str[:1]
    out[(first == "V").fillna(False).to_numpy(dtype=bool)] = "supplementary_v"
    out[(first == "E").fillna(False).to_numpy(dtype=bool)] = "external_cause_e"
    return pd.Series(out, index=category.index, dtype="string")


def procedure_fields(code: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(two-digit category, chapter group) of a four-character procedure field; 'none' when it is blank."""
    c = code.str.replace("-", "", regex=False).str.strip()
    category = c.str[:2].mask(c == "", "none")
    n = pd.to_numeric(category.where(category != "none"), errors="coerce").to_numpy(dtype="float64")
    group = np.full(len(code), None, dtype=object)
    for lo, hi, name in PROC_GROUPS:
        group[(n >= lo) & (n <= hi)] = name
    group[(category == "none").to_numpy(dtype=bool)] = "none"
    return category, pd.Series(group, index=code.index, dtype="string")


def count_listed(raw: pd.DataFrame, fields: list[str]) -> pd.Series:
    """How many of the given code fields are filled in on each record."""
    n = np.zeros(len(raw), dtype="float32")
    for c in fields:
        n += (raw[c].str.replace("-", "", regex=False).str.strip() != "").to_numpy(dtype=bool)
    return pd.Series(n, index=raw.index)


def clean(raw: pd.DataFrame, year: int) -> pd.DataFrame:
    """Raw text fields of one survey year -> canonical columns (categorical columns still as text)."""
    out = pd.DataFrame(index=raw.index)
    out["row_id"] = year * 1_000_000 + np.arange(len(raw), dtype=np.int64)  # position of the record in the file
    out["los_days"] = pd.to_numeric(raw["days_of_care"], errors="coerce").astype("float32")
    out["newborn"] = _decode(raw["newborn"], NEWBORN, year, "newborn", required=True)
    out["sex"] = _decode(raw["sex"], SEX, year, "sex", required=True)
    out["race"] = _decode(raw["race"], RACE_OLD if year <= 1999 else RACE_NEW, year, "race", not_stated=(9,))
    out["marital_status"] = _decode(raw["marital_status"], MARITAL, year, "marital_status", not_stated=(9,))
    out["region"] = _decode(raw["region"], REGION, year, "region", required=True)
    out["bed_size"] = _decode(raw["bed_size"], BED_SIZE, year, "bed_size", required=True)
    out["ownership"] = _decode(raw["ownership"], OWNERSHIP, year, "ownership", required=True)
    if "admission_type" in raw:
        out["admission_type"] = _decode(raw["admission_type"], ADMISSION_TYPE, year, "admission_type", not_stated=(9,))
        out["admission_source"] = _decode(raw["admission_source"], SOURCE_2010 if year >= 2010 else SOURCE_OLD,
                                          year, "admission_source", not_stated=(99,))
    else:
        out["admission_type"] = pd.Series(pd.NA, index=raw.index, dtype="string")
        out["admission_source"] = pd.Series(pd.NA, index=raw.index, dtype="string")
    payer_map, payer_ns = (PAYER_OLD, (9,)) if year <= 1997 else (PAYER_NEW, (99,))
    out["payer"] = _decode(raw["payer"], payer_map, year, "payer", not_stated=payer_ns)
    out["payer_secondary"] = _decode(raw["payer_secondary"], payer_map, year, "payer_secondary", not_stated=payer_ns)

    out["diagnosis_category"] = dx_category(raw["dx1"])
    out["diagnosis_chapter"] = dx_chapter(out["diagnosis_category"])
    out["admit_dx_category"] = dx_category(raw["admit_dx"]) if "admit_dx" in raw else pd.Series(pd.NA, index=raw.index, dtype="string")

    unit = pd.to_numeric(raw["age_unit"], errors="coerce")
    value = pd.to_numeric(raw["age_value"], errors="coerce")
    if not unit.isin([1, 2, 3]).all() or value.isna().any():
        raise ValueError(f"nhds {year}: age unit or age value is not readable on some records")
    years = np.select([unit == 1, unit == 2, unit == 3], [value, value / 12.0, value / 365.0])
    out["age"] = np.minimum(years, AGE_CAP).astype("float32")
    out["age_group"] = pd.cut(out["age"], bins=AGE_GROUPS[0], labels=AGE_GROUPS[1], right=False).astype("string")

    month = pd.to_numeric(raw["month"], errors="coerce")
    month = month.where(month.between(1, 12)).astype("float32")  # blank or 99 = missing
    nothing = pd.Series(np.nan, index=raw.index, dtype="float32")
    out["discharge_month"] = nothing if year <= 1997 else month
    out["admission_month"] = month if year <= 1997 else nothing

    out["procedure_category"], out["procedure_group"] = procedure_fields(raw["pd1"])
    drg = raw["drg"].mask(raw["drg"].isin(["", "000"]))
    # DRG numbers were reassigned in 2008 (MS-DRG, grouper version 25): the prefix keeps the two apart
    out["drg"] = ("MS-" if year >= 2008 else "CMS-") + drg
    out["n_diagnoses"] = count_listed(raw, [f"dx{i}" for i in range(1, N_DX_COUNTED + 1)])
    out["n_procedures"] = count_listed(raw, [f"pd{i}" for i in range(1, N_PROC_COUNTED + 1)])

    # known only at or after discharge, or not a patient attribute: forbidden as features in the config
    out["discharge_status"] = _decode(raw["discharge_status"], DISCHARGE_STATUS, year, "discharge_status", not_stated=(9,))
    out["same_day_discharge"] = _decode(raw["los_flag"], SAME_DAY, year, "los_flag", required=True)
    out["survey_weight"] = pd.to_numeric(raw["weight"], errors="coerce").astype("float32")
    if out["survey_weight"].isna().any() or (out["survey_weight"] <= 0).any():
        raise ValueError(f"nhds {year}: the analysis weight is missing or not positive on some records")
    out = out[out["los_days"].notna() & (out["los_days"] >= 0)]
    return out[COLUMNS]


def as_category(values: pd.Series, levels: list[str] | None, what: str) -> pd.Series:
    """Text categorical, with the declared levels when the set is closed (see LEVELS)."""
    values = values.astype("string")
    if levels is None:
        return values.astype("category")
    out = values.astype(pd.CategoricalDtype(levels))
    if out.isna().sum() != values.isna().sum():
        raise ValueError(f"{what} has values outside its declared levels")
    return out


def build(overwrite: bool = False, log=print, years: list[int] | None = None) -> list[int]:
    built = []
    for year in YEARS:
        if years and year not in years:
            continue
        if store.period_path(FAMILY, year).exists() and not overwrite:
            built.append(year)
            continue
        raw = read_raw(year)
        if raw is None:
            log(f"  nhds {year}: the file is not downloaded, skipped")
            continue
        out = clean(raw, year).reset_index(drop=True)
        # open sets (codes) take the levels seen in the year; the admitting diagnosis shares the diagnosis levels
        dx_levels = sorted(out["diagnosis_category"].dropna().unique())
        for c in CATEGORICAL:
            levels = LEVELS.get(c) or (dx_levels if c == "admit_dx_category" and out[c].isna().all() else None)
            out[c] = as_category(out[c], levels, f"nhds {year}: {c}")
        store.write_period(FAMILY, year, out, overwrite=overwrite)
        adults = out[out["newborn"] == "N"]
        log(f"  nhds {year}: {len(out):,} records of {len(raw):,} ({(out['newborn'] == 'Y').sum():,} newborns), "
            f"mean days of care {out['los_days'].mean():.2f}, weighted mean without newborns "
            f"{np.average(adults['los_days'], weights=adults['survey_weight']):.2f}")
        built.append(year)
    return built
