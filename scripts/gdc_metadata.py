"""Download public GDC metadata and a candidate DX-slide download manifest.

Site eligibility and image QC are deliberately left for review. This does not
reconstruct the manuscript's historical cohort or patient split.
"""

import argparse
import json
from pathlib import Path
import re
import requests
import pandas as pd

API = "https://api.gdc.cancer.gov"


def query(endpoint, filters, fields):
    start = 0
    rows = []
    while True:
        r = requests.get(
            f"{API}/{endpoint}",
            params={
                "filters": json.dumps(filters),
                "fields": ",".join(fields),
                "format": "JSON",
                "size": 500,
                "from": start,
            },
            timeout=120,
        )
        r.raise_for_status()
        data = r.json()["data"]
        hits = data["hits"]
        rows.extend(hits)
        start += len(hits)
        if not hits or start >= data["pagination"]["total"]:
            return rows


def eq(field, value):
    return {"op": "in", "content": {"field": field, "value": [value]}}


def unique(values):
    values = [
        v
        for v in values
        if v is not None
        and str(v).strip().lower()
        not in ("", "unknown", "not reported", "not available", "not applicable", "--")
    ]
    return values[0] if len(set(values)) == 1 else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--download-root", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    case_fields = [
        "case_id",
        "submitter_id",
        "primary_site",
        "demographic.vital_status",
        "demographic.days_to_death",
        "diagnoses.tissue_or_organ_of_origin",
        "diagnoses.site_of_resection_or_biopsy",
        "diagnoses.primary_diagnosis",
        "diagnoses.days_to_last_follow_up",
        "diagnoses.age_at_diagnosis",
        "diagnoses.ajcc_pathologic_stage",
        "diagnoses.tumor_grade",
    ]
    cases = query("cases", eq("project.project_id", "TCGA-HNSC"), case_fields)
    files = query(
        "files",
        {
            "op": "and",
            "content": [
                eq("cases.project.project_id", "TCGA-HNSC"),
                eq("data_format", "SVS"),
            ],
        },
        [
            "file_id",
            "file_name",
            "file_size",
            "md5sum",
            "state",
            "access",
            "cases.case_id",
            "cases.submitter_id",
        ],
    )
    (out / "raw_cases.json").write_text(json.dumps(cases, indent=2))
    (out / "raw_files.json").write_text(json.dumps(files, indent=2))
    rows = []
    for c in cases:
        dem = c.get("demographic") or {}
        dx = c.get("diagnoses") or []
        status = str(dem.get("vital_status", "")).lower()
        follow = [d.get("days_to_last_follow_up") for d in dx]
        follow = [v for v in follow if isinstance(v, (int, float)) and v > 0]
        event = 1 if status == "dead" else 0 if status == "alive" else None
        time = (
            dem.get("days_to_death")
            if event == 1
            else max(follow, default=None)
            if event == 0
            else None
        )
        age = unique([d.get("age_at_diagnosis") for d in dx])
        rows.append(
            dict(
                patient_id=c["submitter_id"],
                case_uuid=c.get("case_id"),
                oral_cavity=None,
                time_days=time,
                event=event,
                age=age / 365.25 if isinstance(age, (int, float)) else None,
                stage=unique([d.get("ajcc_pathologic_stage") for d in dx]),
                grade=unique([d.get("tumor_grade") for d in dx]),
                tissue_sites=";".join(
                    sorted({str(d.get("tissue_or_organ_of_origin")) for d in dx})
                ),
                biopsy_sites=";".join(
                    sorted({str(d.get("site_of_resection_or_biopsy")) for d in dx})
                ),
                dx_labels=";".join(
                    sorted({str(d.get("primary_diagnosis")) for d in dx})
                ),
            )
        )
    pd.DataFrame(rows).to_csv(out / "cases_REQUIRES_CURATION.csv", index=False)
    slides = []
    manifest = []
    for f in files:
        name = f["file_name"]
        if not re.search(r"-DX\d+(?:\.|-)", name, re.I):
            continue
        cs = f.get("cases", [])
        if len(cs) != 1 or f.get("access") != "open":
            continue
        file_id = f["file_id"]
        slides.append(
            dict(
                patient_id=cs[0]["submitter_id"],
                slide_id=file_id,
                path=str((Path(a.download_root) / file_id / name).resolve()),
                diagnostic=1,
                usable=None,
            )
        )
        manifest.append(
            dict(
                id=file_id,
                filename=name,
                md5=f.get("md5sum"),
                size=f.get("file_size"),
                state=f.get("state"),
            )
        )
    pd.DataFrame(slides).to_csv(out / "slides_REQUIRES_QC.csv", index=False)
    pd.DataFrame(manifest).to_csv(out / "gdc_dx_manifest.tsv", sep="\t", index=False)
    print(
        f"Candidate metadata: {len(rows)} cases, {len(slides)} open DX SVS files. Curate eligibility/QC before use."
    )


if __name__ == "__main__":
    main()
