"""Upper bound for SPARCS: the same model with the codes that are only assigned after the stay
(APR DRG, severity, risk of mortality, procedure). Not registered, not served: a reference number.

Run:  .venv/bin/python scripts/coded_reference.py [as_of]
"""
from __future__ import annotations

import json
import sys

from los import settings
from los.config import get_config
from los.models import fit as F
from los.models.datasets import build_frames

as_of = int(sys.argv[1]) if len(sys.argv) > 1 else 2023
cfg = get_config("sparcs")
out = {"as_of": as_of}
for fs in ("admission", "coded"):
    frames = build_frames(cfg, as_of=as_of, feature_set=fs)
    model, meta = F.fit_model(cfg, frames, feature_set=fs)
    ev = F.evaluate_all(model, cfg, frames)
    out[fs] = {name: {k: v for k, v in ev[name].items() if not isinstance(v, dict)} for name in ("fresh", "future") if ev.get(name)}
    out[fs]["baseline_fresh_mae"] = ev["baselines"]["fresh"]["best_mae"]
    out[fs]["baseline_future_mae"] = (ev["baselines"].get("future") or {}).get("best_mae")
    out[fs]["top_inputs"] = meta["feature_importance"][:8]
    print(fs, {k: round(v, 4) for k, v in out[fs]["fresh"].items() if k in ("mae", "r2", "macro_f1", "long_stay_recall")})
settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
(settings.REPORTS_DIR / "sparcs_coded_reference.json").write_text(json.dumps(out, indent=1))
