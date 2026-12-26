"""Checks on the canonical tables of the four extra families: diabetes, icu, nhds, mimic_demo.

The data tests read the Parquet store and are skipped for a family that has not been built yet.
The small tests at the end need no data: they pin down the parsing rules that are easy to get wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pandas.api.types import union_categoricals

from los import settings
from los.config import get_config
from los.data.adapters import diabetes, icu, mimic_demo, nhds

FAMILIES = ["diabetes", "icu", "nhds", "mimic_demo"]
ADAPTERS = {"diabetes": diabetes, "icu": icu, "nhds": nhds, "mimic_demo": mimic_demo}


def _files(family: str) -> dict[int, object]:
    """period -> Parquet file, without creating the folder when the family was never built."""
    folder = settings.PARQUET_DIR / family
    return {int(p.stem.split("=")[1]): p for p in sorted(folder.glob("period=*.parquet"))} if folder.exists() else {}


def _need(family: str) -> dict[int, object]:
    files = _files(family)
    if not files:
        pytest.skip(f"no Parquet periods for {family}: build it first")
    return files


def _config_columns(cfg) -> dict[str, set[str]]:
    features = {c for fs in cfg.feature_sets.values() for c in fs.raw_columns}
    return {
        "feature sets": features,
        "baseline_groups": {c for g in cfg.baseline_groups for c in g},
        "subgroups": set(cfg.subgroups),
        "group_col": {cfg.group_col} if cfg.group_col else set(),
        "strict_categories": set(cfg.strict_categories),
        "numeric_bounds": set(cfg.numeric_bounds),
        "forbidden_columns": set(cfg.forbidden_columns),
        "id and target": {cfg.id_col, cfg.target, cfg.period_col},
    }


@pytest.mark.parametrize("family", FAMILIES)
def test_config_loads_and_is_consistent(family):
    cfg = get_config(family)
    assert cfg.family == family == ADAPTERS[family].FAMILY
    assert cfg.default_feature_set == "admission" and "admission" in cfg.feature_sets
    features = {c for fs in cfg.feature_sets.values() for c in fs.raw_columns}
    assert not features & set(cfg.forbidden_columns)
    assert set(cfg.optional_inputs) <= features, "optional_inputs must be features"
    assert {cfg.id_col, cfg.target, cfg.period_col}.isdisjoint(features)
    assert len(cfg.bucket_labels) == len(cfg.bucket_edges) + 1
    for fs in cfg.feature_sets.values():
        assert len(fs.raw_columns) == len(set(fs.raw_columns)), f"duplicate columns in feature set {fs.name}"


@pytest.mark.parametrize("family", FAMILIES)
def test_row_id_is_unique_in_the_family(family):
    files = _need(family)
    ids = np.concatenate([pq.read_table(p, columns=["row_id"]).column("row_id").to_numpy() for p in files.values()])
    assert ids.dtype == np.int64
    assert len(np.unique(ids)) == len(ids)


@pytest.mark.parametrize("family", FAMILIES)
def test_target_is_clean(family):
    for period, path in _need(family).items():
        table = pq.read_table(path, columns=["los_days", "period"])
        assert table.schema.field("los_days").type == pa.float32()
        los = table.column("los_days").to_numpy()
        assert len(los) > 0
        assert not np.isnan(los).any(), f"{family} period {period}: missing los_days"
        assert (los >= 0).all(), f"{family} period {period}: negative los_days"
        # incoming batches are refused above target_cap, so the stored data must respect it too
        assert los.max() <= get_config(family).target_cap, f"{family} period {period}: los_days above target_cap"
        assert (table.column("period").to_numpy() == period).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_config_columns_exist_with_the_right_types(family):
    cfg = get_config(family)
    wanted = _config_columns(cfg)
    categorical = {c for fs in cfg.feature_sets.values() for c in fs.categorical}
    numeric = {c for fs in cfg.feature_sets.values() for c in fs.numeric}
    for period, path in _need(family).items():
        schema = pq.ParquetFile(path).schema_arrow
        for where, cols in wanted.items():
            missing = sorted(cols - set(schema.names))
            assert not missing, f"{family} period {period}: {where} names columns that are not in the table: {missing}"
        for c in categorical:
            assert pa.types.is_dictionary(schema.field(c).type), f"{family} period {period}: {c} is not categorical"
        for c in numeric:
            assert schema.field(c).type == pa.float32(), f"{family} period {period}: {c} is not float32"


@pytest.mark.parametrize("family", FAMILIES)
def test_values_respect_strict_categories_and_bounds(family):
    cfg = get_config(family)
    cols = [*cfg.strict_categories, *cfg.numeric_bounds]
    for period, path in _need(family).items():
        df = pq.read_table(path, columns=cols).to_pandas()
        for c, allowed in cfg.strict_categories.items():
            seen = set(df[c].dropna().astype(str).unique())
            assert seen <= set(allowed), f"{family} period {period}: {c} has values outside the closed set: {seen - set(allowed)}"
        for c, (lo, hi) in cfg.numeric_bounds.items():
            v = df[c].dropna()
            assert v.empty or (v.min() >= lo and v.max() <= hi), f"{family} period {period}: {c} is outside [{lo}, {hi}]"


@pytest.mark.parametrize("family", FAMILIES)
def test_categorical_columns_can_be_joined_across_periods(family):
    """A categorical column that is entirely missing in one period (a field that year or database does not
    have) must still be a text categorical, or the training side cannot concatenate the periods."""
    files = _need(family)
    schema = pq.ParquetFile(next(iter(files.values()))).schema_arrow
    cat_cols = [f.name for f in schema if pa.types.is_dictionary(f.type)]
    heads = [pq.ParquetFile(p).read_row_group(0, columns=cat_cols).slice(0, 5).to_pandas() for p in files.values()]
    for c in cat_cols:
        for period, head in zip(files, heads):
            assert len(head[c].cat.categories) > 0, f"{family} period {period}: {c} has no levels"
        union_categoricals([h[c] for h in heads], ignore_order=True)  # raises when the level types differ


def test_nhds_periods_have_the_documented_record_counts():
    files = _need("nhds")
    for year, path in files.items():
        assert pq.ParquetFile(path).metadata.num_rows == nhds.RECORDS[year]


def test_diabetes_has_the_patient_column_for_a_split_by_patient():
    files = _need("diabetes")
    cfg = get_config("diabetes")
    assert cfg.group_col == "patient_nbr"
    table = pq.read_table(files[0], columns=["patient_nbr", "los_days"])
    assert table.schema.field("patient_nbr").type == pa.int64()
    assert table.column("los_days").to_numpy().max() <= cfg.target_cap


def test_mimic_demo_is_not_servable():
    assert get_config("mimic_demo").servable is False


# ---------------------------------------------------------------- parsing rules, no data needed
def test_nhds_record_layout_follows_the_documentation():
    expected_length = {1996: 81, 1997: 81, 1998: 85, 2000: 85, 2001: 88, 2007: 88, 2008: 93, 2009: 93, 2010: 149}
    for year, length in expected_length.items():
        assert nhds.record_layout(year)[1] == length
    old, _ = nhds.record_layout(1997)
    assert old["payer"] == (26, 26) and old["drg"] == (79, 81) and "century" not in old and "admission_type" not in old
    mid, _ = nhds.record_layout(2005)
    assert mid["dx1"] == (28, 32) and mid["pd1"] == (63, 66) and mid["payer"] == (79, 80) and mid["drg"] == (83, 85)
    assert mid["admission_type"] == (86, 86) and mid["admission_source"] == (87, 88) and "admit_dx" not in mid
    assert nhds.record_layout(2009)[0]["admit_dx"] == (89, 93)
    new, _ = nhds.record_layout(2010)
    assert new["dx15"] == (98, 102) and new["pd1"] == (103, 106) and new["pd8"] == (131, 134)
    assert new["payer"] == (135, 136) and new["drg"] == (139, 141) and new["admit_dx"] == (145, 149)


def test_nhds_diagnosis_and_procedure_codes():
    codes = pd.Series(["4280-", "V3000", "E9320", "311--", "     ", "0389-"], dtype="string")
    category = nhds.dx_category(codes)
    assert category.tolist()[:4] == ["428", "V30", "E932", "311"] and pd.isna(category[4]) and category[5] == "038"
    chapter = nhds.dx_chapter(category)
    assert chapter.tolist()[:4] == ["circulatory", "supplementary_v", "external_cause_e", "mental"]
    assert pd.isna(chapter[4]) and chapter[5] == "infectious"
    cat, group = nhds.procedure_fields(pd.Series(["9955", "    ", "3601", "0066", "741-"], dtype="string"))
    assert cat.tolist() == ["99", "none", "36", "00", "74"]
    assert group.tolist() == ["diagnostic_therapeutic", "none", "cardiovascular", "interventions_nec", "obstetrical"]


def test_diabetes_diagnosis_groups():
    codes = pd.Series(["250.83", "8", "V57", "E909", "428", "786", "?", "715.9", "38"], dtype="string")
    category = diabetes.diag_category(codes)
    assert category.tolist()[:6] == ["250", "008", "V57", "E909", "428", "786"] and pd.isna(category[6])
    group = diabetes.diag_group(category)
    assert group.tolist()[:6] == ["diabetes", "other", "other", "other", "circulatory", "respiratory"]
    assert pd.isna(group[6]) and group[7] == "musculoskeletal" and group[8] == "other"


def test_mimic_demo_race_groups():
    raw = pd.Series(["Caucasian", "WHITE - BRAZILIAN", "African American", "ASIAN - CHINESE", "HISPANIC/LATINO - CUBAN",
                     "Native American", "PORTUGUESE", "UNKNOWN", "Other/Unknown", None])
    got = mimic_demo.race_group(raw)
    assert got.tolist()[:7] == ["WHITE", "WHITE", "BLACK", "ASIAN", "HISPANIC", "NATIVE_AMERICAN", "OTHER"]
    assert got[7:].isna().all()


def test_icu_summary_of_one_stay():
    long = pd.DataFrame(
        [(1, "RecordID", 1, 0), (1, "Age", 70, 0), (1, "Gender", 1, 0), (1, "Height", -1, 0), (1, "ICUType", 3, 0),
         (1, "Weight", 80, 0), (1, "HR", 100, 30), (1, "HR", 80, 90), (1, "HR", 0, 95), (1, "HR", 90, 60),
         (1, "pH", 735, 10), (1, "pH", 7.4, 20), (1, "Temp", -17.8, 5), (1, "MechVent", 1, 15), (1, "Urine", 50, 60),
         (1, "Urine", 150, 120)], columns=["rid", "parameter", "value", "minutes"])
    row = icu.summarise(long).loc[1]
    assert (row["age"], row["weight"], row["gender"], row["icu_type"]) == (70, 80, "M", "medical") and np.isnan(row["height"])
    assert (row["hr_mean"], row["hr_min"], row["hr_max"], row["hr_last"], row["hr_count"]) == (90, 80, 100, 80, 3)
    assert row["ph_count"] == 1 and row["ph_max"] == pytest.approx(7.4)   # 735 is a recording error
    assert row["temp_count"] == 0 and np.isnan(row["temp_mean"])
    assert row["urine_sum"] == 200 and row["mechvent_count"] == 1 and row["bun_count"] == 0
