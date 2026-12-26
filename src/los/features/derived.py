"""Family-specific engineered features. Each function returns (frame with new columns, their names)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def clinical(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The engineered features of Aayah's notebooks (ratios, deviations, flags, scores, interactions).

    Calendar year is deliberately left out: a model cannot serve a year it never saw.
    """
    out = df.copy()
    new: dict[str, pd.Series] = {}

    def flag(col: str, cond: pd.Series) -> pd.Series:
        return cond.astype("float32").where(out[col].notna())

    new["season"] = ((out["admit_month"] % 12) // 3).astype("float32")
    new["bun_cr_ratio"] = out["bloodureanitro"] / (out["creatinine"] + 1e-3)
    new["sodium_dev"] = (out["sodium"] - 140).abs()
    new["pulse_dev"] = (out["pulse"] - 75).abs()
    new["respiration_dev"] = (out["respiration"] - 16).abs()
    new["glucose_high"] = flag("glucose", out["glucose"] > 140)
    new["glucose_diabetic"] = flag("glucose", out["glucose"] > 200)
    new["bmi_obese"] = flag("bmi", out["bmi"] > 30)
    new["bmi_underweight"] = flag("bmi", out["bmi"] < 18.5)
    new["creatinine_high"] = flag("creatinine", out["creatinine"] > 1.3)
    new["sodium_abnormal"] = flag("sodium", (out["sodium"] < 135) | (out["sodium"] > 145))
    new["pulse_tachy"] = flag("pulse", out["pulse"] > 100)
    new["pulse_brady"] = flag("pulse", out["pulse"] < 60)

    health = ["dialysis", "asthma", "irondef", "pneum", "malnutrition", "hemo"]
    psych = ["substancedependence", "psychdisorder", "depress", "psychother"]
    critical = ["dialysis", "malnutrition", "pneum"]
    new["health_score"] = out[health].sum(axis=1)
    new["psych_score"] = out[psych].sum(axis=1)
    new["total_conditions"] = new["health_score"] + new["psych_score"]
    new["critical_conditions"] = out[critical].sum(axis=1)
    new["rcount_x_conditions"] = out["rcount"] * new["total_conditions"]
    new["rcount_x_health"] = out["rcount"] * new["health_score"]
    new["rcount_x_dialysis"] = out["rcount"] * out["dialysis"]
    new["abnormal_vitals"] = (new["glucose_high"] + new["bmi_obese"] + new["creatinine_high"]
                              + new["sodium_abnormal"] + new["pulse_tachy"] + new["pulse_brady"])
    new["creatinine_x_dialysis"] = out["creatinine"] * out["dialysis"]
    new["bmi_x_glucose_high"] = out["bmi"] * new["glucose_high"]
    add = pd.DataFrame(new, index=out.index).astype("float32")
    return pd.concat([out, add], axis=1), list(add.columns)


DERIVERS = {"clinical": clinical}


def apply(name: str | None, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if not name:
        return df, []
    return DERIVERS[name](df)
