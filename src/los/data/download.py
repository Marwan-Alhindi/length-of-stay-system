"""Download every open length-of-stay source into data/raw/<source>/.

Raw files are written once and never edited. Each source gets a manifest.json with
what was fetched, from where, how many bytes and a sha256 per file.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import httpx

from los import settings

UA = {"User-Agent": "los-pipeline/0.1"}

# ---------------------------------------------------------------- SPARCS
SPARCS_DOMAIN = "https://health.data.ny.gov"
SPARCS_IDS = {
    2009: "q6hk-esrj", 2010: "mtfm-rxf4", 2011: "pyhr-5eas", 2012: "u4ud-w55t",
    2013: "npsr-cm47", 2014: "rmwa-zns4", 2015: "82xm-y6g8", 2016: "gnzp-ekau",
    2017: "22g3-z7e7", 2018: "yjgt-tq93", 2019: "4ny4-j5zv", 2020: "nxi5-zj9x",
    2021: "tg3i-cinn", 2022: "5dtw-tffi", 2023: "46xm-urtu", 2024: "sf4k-39ay",
}
# canonical name -> the names that column has had over the years (first match wins)
SPARCS_COLUMNS = {
    "discharge_year": ["discharge_year"],
    "age_group": ["age_group"],
    "gender": ["gender"],
    "race": ["race"],
    "ethnicity": ["ethnicity"],
    "admission_type": ["type_of_admission"],
    "ed_indicator": ["emergency_department_indicator"],
    "length_of_stay": ["length_of_stay"],
    "patient_disposition": ["patient_disposition"],
    "diagnosis_code": ["ccsr_diagnosis_code", "ccs_diagnosis_code"],
    "procedure_code": ["ccsr_procedure_code", "ccs_procedure_code"],
    "apr_drg_code": ["apr_drg_code"],
    "apr_mdc_code": ["apr_mdc_code"],
    "severity_code": ["apr_severity_of_illness_code"],
    "risk_of_mortality": ["apr_risk_of_mortality"],
    "medical_surgical": ["apr_medical_surgical", "apr_medical_surgical_description"],
    "payer": ["payment_typology_1", "source_of_payment_1"],
    "service_area": ["health_service_area", "hospital_service_area"],
    "hospital_county": ["hospital_county"],
    "facility_id": ["permanent_facility_id", "facility_id"],
}
SPARCS_PAGE = 250_000

# ---------------------------------------------------------------- small sources
SIMPLE_SOURCES: dict[str, dict[str, str]] = {
    "microsoft": {
        "LengthOfStay.csv": "https://raw.githubusercontent.com/microsoft/r-server-hospital-length-of-stay/master/Data/LengthOfStay.csv",
    },
    "uci_diabetes": {
        "diabetic_data.csv": "https://archive.ics.uci.edu/static/public/296/data.csv",
    },
    "physionet2012": {
        "set-a.zip": "https://physionet.org/files/challenge-2012/1.0.0/set-a.zip",
        "set-b.zip": "https://physionet.org/files/challenge-2012/1.0.0/set-b.zip",
        "set-c.tar.gz": "https://physionet.org/files/challenge-2012/1.0.0/set-c.tar.gz",
        "Outcomes-a.txt": "https://physionet.org/files/challenge-2012/1.0.0/Outcomes-a.txt",
        "Outcomes-b.txt": "https://physionet.org/files/challenge-2012/1.0.0/Outcomes-b.txt",
        "Outcomes-c.txt": "https://physionet.org/files/challenge-2012/1.0.0/Outcomes-c.txt",
    },
    "mimic_iv_demo": {
        f"{p}": f"https://physionet.org/files/mimic-iv-demo/2.2/{p}"
        for p in ["hosp/admissions.csv.gz", "hosp/patients.csv.gz", "hosp/diagnoses_icd.csv.gz",
                  "hosp/d_icd_diagnoses.csv.gz", "icu/icustays.csv.gz", "LICENSE.txt", "README.txt"]
    },
    "mimic_iii_demo": {
        f"{p}": f"https://physionet.org/files/mimiciii-demo/1.4/{p}"
        # this release has no README file on the server; SHA256SUMS.txt is what it publishes instead
        for p in ["ADMISSIONS.csv", "PATIENTS.csv", "ICUSTAYS.csv", "DIAGNOSES_ICD.csv", "LICENSE.txt", "SHA256SUMS.txt"]
    },
    "eicu_demo": {
        f"{p}": f"https://physionet.org/files/eicu-crd-demo/2.0.1/{p}"
        for p in ["patient.csv.gz", "apachePatientResult.csv.gz", "LICENSE.txt", "SHA256SUMS.txt"]
    },
    "nhds": {
        # The CDC server keeps 1996 to 2004 as zip archives and names the later text files unevenly.
        # Local names are regular: NHDS<yy>.PU.zip for the archives, NHDS<yy>.PU.txt for plain text.
        **{f"NHDS{yy}.PU.{'zip' if remote.endswith('.zip') else 'txt'}":
           f"https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHDS/nhds{yy}/{remote}"
           for yy, remote in {
               "96": "nhds96.zip", "97": "nhds97.zip", "98": "nhds98.zip", "99": "nhds99.zip",
               "00": "nhds00.zip", "01": "nhds01.zip", "02": "NHDS02PU.zip", "03": "NHDS03PU.zip",
               "04": "NHDS04PU.zip", "05": "NHDS05.PU.TXT", "06": "NHDS06.PU.TXT", "07": "NHDS07_PUF.txt",
               "08": "NHDS08.PU.txt", "09": "NHDS09.PU.TXT", "10": "NHDS10.PU.txt"}.items()},
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(client: httpx.Client, url: str, dest: Path, params: dict | None = None, raw: bool = False,
         retries: int = 6) -> int:
    """Stream url to dest (atomic). raw=True keeps the server's gzip bytes as they are."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last = None
    for attempt in range(retries):
        try:
            with client.stream("GET", url, params=params, follow_redirects=True) as r:
                r.raise_for_status()
                if raw and r.headers.get("content-encoding", "") != "gzip":
                    raise RuntimeError(f"expected gzip from {url}, got {r.headers.get('content-encoding')!r}")
                n = 0
                with open(tmp, "wb") as fh:
                    for chunk in (r.iter_raw() if raw else r.iter_bytes()):
                        fh.write(chunk)
                        n += len(chunk)
            tmp.replace(dest)
            return n
        except Exception as e:  # network errors are expected on long downloads
            last = e
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"failed after {retries} tries: {url}: {last!r}")


def _write_manifest(folder: Path, entries: list[dict], extra: dict | None = None) -> None:
    manifest = {"downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files": sorted(entries, key=lambda e: e["file"]), **(extra or {})}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1))


def download_simple(source: str, log=print) -> Path:
    folder = settings.RAW_DIR / source
    entries = []
    with httpx.Client(headers=UA, timeout=httpx.Timeout(120, connect=30)) as client:
        for name, url in SIMPLE_SOURCES[source].items():
            dest = folder / name
            if not dest.exists():
                try:
                    n = _get(client, url, dest, retries=3)
                    log(f"  {source}/{name}: {n:,} bytes")
                except Exception as e:
                    log(f"  {source}/{name}: FAILED {e}")
                    continue
            entries.append({"file": name, "url": url, "bytes": dest.stat().st_size, "sha256": _sha256(dest)})
    _write_manifest(folder, entries)
    return folder


def _sparcs_available_columns(client: httpx.Client, dataset_id: str) -> set[str]:
    r = client.get(f"{SPARCS_DOMAIN}/api/views/{dataset_id}.json")
    r.raise_for_status()
    return {c["fieldName"] for c in r.json()["columns"]}


def _sparcs_select(available: set[str]) -> str:
    parts = []
    for canon, names in SPARCS_COLUMNS.items():
        src = next((n for n in names if n in available), None)
        if src:
            parts.append(f"{src} as {canon}" if src != canon else canon)
    return ",".join(parts)


def download_sparcs(years: list[int] | None = None, workers: int = 4, log=print) -> Path:
    folder = settings.RAW_DIR / "sparcs"
    years = years or sorted(SPARCS_IDS)
    limits = httpx.Limits(max_connections=workers + 2)
    with httpx.Client(headers={**UA, "Accept-Encoding": "gzip"}, timeout=httpx.Timeout(600, connect=30),
                      limits=limits) as client:
        plan = []  # (year, page index, select, total rows)
        meta = {}
        for y in years:
            ds = SPARCS_IDS[y]
            ydir = folder / str(y)
            info_path = ydir / "info.json"
            if info_path.exists():
                info = json.loads(info_path.read_text())
            else:
                total = int(client.get(f"{SPARCS_DOMAIN}/resource/{ds}.json", params={"$select": "count(*)"}).json()[0]["count"])
                info = {"year": y, "dataset_id": ds, "rows": total,
                        "select": _sparcs_select(_sparcs_available_columns(client, ds)),
                        "page_size": SPARCS_PAGE}
                ydir.mkdir(parents=True, exist_ok=True)
                info_path.write_text(json.dumps(info, indent=1))
            meta[y] = info
            for p in range(math.ceil(info["rows"] / info["page_size"])):
                if not (ydir / f"page_{p:04d}.csv.gz").exists():
                    plan.append((y, p))
        log(f"sparcs: {sum(m['rows'] for m in meta.values()):,} rows in {len(years)} years, {len(plan)} pages to fetch")

        def fetch(job):
            y, p = job
            info = meta[y]
            params = {"$select": info["select"], "$order": ":id", "$limit": info["page_size"],
                      "$offset": p * info["page_size"]}
            dest = folder / str(y) / f"page_{p:04d}.csv.gz"
            n = _get(client, f"{SPARCS_DOMAIN}/resource/{info['dataset_id']}.csv", dest, params=params, raw=True)
            return y, p, n

        done = 0
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch, job) for job in plan]
            for fut in as_completed(futures):
                y, p, n = fut.result()
                done += 1
                if done % 5 == 0 or done == len(plan):
                    log(f"  sparcs pages {done}/{len(plan)}  last={y}/p{p} {n/1e6:.1f} MB  elapsed={time.time()-t0:.0f}s")
    entries = []
    for y in years:
        for f in sorted((folder / str(y)).glob("page_*.csv.gz")):
            entries.append({"file": f"{y}/{f.name}", "bytes": f.stat().st_size, "sha256": _sha256(f)})
    _write_manifest(folder, entries, {"years": {str(y): meta[y] for y in years}})
    return folder


def download_all(log=print) -> None:
    settings.ensure_dirs()
    for source in SIMPLE_SOURCES:
        log(f"{source}:")
        download_simple(source, log=log)
    download_sparcs(log=log)


if __name__ == "__main__":
    import sys

    settings.ensure_dirs()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "all":
        download_all()
    elif what == "sparcs":
        download_sparcs(years=[int(a) for a in sys.argv[2:]] or None)
    elif what == "small":
        for s in SIMPLE_SOURCES:
            print(f"{s}:")
            download_simple(s)
    else:
        download_simple(what)
