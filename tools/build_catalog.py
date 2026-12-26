#!/usr/bin/env python3
"""Validate optimizations/*/manifest.json and build root catalog.json.

Zero third-party dependencies so it runs reliably in GitHub Actions and local shells.
Usage:
  python3 tools/build_catalog.py          # validate & write catalog.json
  python3 tools/build_catalog.py --check  # validate & fail if catalog.json is out of date
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPT_DIR = ROOT / "optimizations"
CATALOG_PATH = ROOT / "catalog.json"

ID_RE = re.compile(r"^[a-z0-9-]+_[a-z0-9-]+_[a-z0-9-]+_[a-z0-9-]+$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VALID_STATUS = {"verified", "in_progress", "archived", "experimental"}
VALID_CATEGORIES = {"kernel", "triton", "ascendc", "ops", "runtime", "quantization", "memory"}

REQUIRED_TOP = [
    "id",
    "title",
    "status",
    "date",
    "authors",
    "model",
    "kv_type",
    "hardware",
    "scenario",
    "environment",
    "metrics",
    "techniques",
]


def validate_manifest(path: Path, data: dict) -> list[str]:
    errors: list[str] = []
    dir_name = path.parent.name

    for key in REQUIRED_TOP:
        if key not in data:
            errors.append(f"{path}: missing required key '{key}'")

    cid = data.get("id", "")
    if cid != dir_name:
        errors.append(f"{path}: 'id' ({cid!r}) must match directory name ({dir_name!r})")
    if not ID_RE.match(str(cid)):
        errors.append(f"{path}: 'id' ({cid!r}) must match modelname_kvtype_devicetype_casename")

    if data.get("status") not in VALID_STATUS:
        errors.append(f"{path}: invalid status {data.get('status')!r}")

    if not DATE_RE.match(str(data.get("date", ""))):
        errors.append(f"{path}: 'date' must be YYYY-MM-DD")

    authors = data.get("authors")
    if not isinstance(authors, list) or not authors:
        errors.append(f"{path}: 'authors' must be a non-empty list")

    env = data.get("environment")
    if isinstance(env, dict):
        if env.get("profiler_disabled") is not True:
            errors.append(f"{path}: environment.profiler_disabled must be true for formal archive")
    else:
        errors.append(f"{path}: 'environment' must be an object")

    metrics = data.get("metrics")
    if isinstance(metrics, dict):
        for mk in (
            "benchmark_cmd_profile",
            "baseline_label",
            "baseline_raw_tps",
            "achieved_raw_tps",
            "speedup_vs_baseline",
            "accuracy",
            "prefix_cache_hits",
        ):
            if mk not in metrics:
                errors.append(f"{path}: metrics missing '{mk}'")
    else:
        errors.append(f"{path}: 'metrics' must be an object")

    techs = data.get("techniques")
    if isinstance(techs, list) and techs:
        for i, t in enumerate(techs):
            if t.get("category") not in VALID_CATEGORIES:
                errors.append(f"{path}: techniques[{i}].category invalid: {t.get('category')!r}")
            for tk in ("name", "category", "summary"):
                if not t.get(tk):
                    errors.append(f"{path}: techniques[{i}] missing '{tk}'")
    else:
        errors.append(f"{path}: 'techniques' must be a non-empty list")

    return errors


def build_catalog() -> tuple[dict, list[str]]:
    errors: list[str] = []
    cases_list: list[dict] = []
    cases_map: dict[str, dict] = {}
    all_prs: list[dict] = []
    techniques_index: list[dict] = []
    graveyard: list[dict] = []
    authors_set: set[str] = set()
    models_set: set[str] = set()

    if not OPT_DIR.is_dir():
        return {}, [f"Missing directory: {OPT_DIR}"]

    for entry in sorted(OPT_DIR.iterdir()):
        if not entry.is_dir() or entry.name.startswith("_") or entry.name.startswith("."):
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            errors.append(f"Case directory missing manifest.json: {entry.relative_to(ROOT)}")
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in {manifest_path.relative_to(ROOT)}: {exc}")
            continue

        errs = validate_manifest(manifest_path.relative_to(ROOT), data)
        errors.extend(errs)
        if errs:
            continue

        cid = data["id"]
        authors_set.update(data.get("authors", []))
        models_set.add(data["model"])

        case_entry = {
            "id": cid,
            "title": data["title"],
            "summary": data.get("summary", ""),
            "status": data["status"],
            "date": data["date"],
            "authors": data["authors"],
            "model": data["model"],
            "kv_type": data["kv_type"],
            "hardware": data["hardware"],
            "scenario": data["scenario"],
            "report_page": data.get("report_page", ""),
            "repo_path": f"optimizations/{cid}",
            "environment": data["environment"],
            "metrics": data["metrics"],
            "techniques_count": len(data.get("techniques", [])),
            "milestones": data.get("milestones", []),
            "upstream_prs_count": len(data.get("upstream_prs", [])),
        }
        cases_list.append(case_entry)

        # Backwards-compatible map entry
        m = data["metrics"]
        cases_map[cid] = {
            "kv_type": data["kv_type"],
            "page": data.get("report_page") or f"./optimizations/{cid}/",
            "achieved_raw_tps": m["achieved_raw_tps"],
            "speedup_vs_baseline": m["speedup_vs_baseline"],
            "accuracy": m["accuracy"],
            "prefix_cache_hits": m["prefix_cache_hits"],
        }

        for tech in data.get("techniques", []):
            techniques_index.append(
                {
                    "case_id": cid,
                    "model": data["model"],
                    "kv_type": data["kv_type"],
                    "hardware": data["hardware"],
                    "name": tech["name"],
                    "category": tech["category"],
                    "gain": tech.get("gain", ""),
                    "path": f"optimizations/{cid}/{tech.get('path', '')}".rstrip("/"),
                    "summary": tech["summary"],
                    "report_page": data.get("report_page", ""),
                }
            )

        for item in data.get("abandoned_attempts", []):
            graveyard.append(
                {
                    "case_id": cid,
                    "model": data["model"],
                    "kv_type": data["kv_type"],
                    "name": item["name"],
                    "impact": item.get("impact", ""),
                    "reason": item["reason"],
                }
            )

        for pr in data.get("upstream_prs", []):
            all_prs.append({"case_id": cid, **pr})

    # Sort cases by achieved_raw_tps descending
    cases_list.sort(key=lambda c: c["metrics"]["achieved_raw_tps"], reverse=True)

    peak_tps = max((c["metrics"]["achieved_raw_tps"] for c in cases_list), default=0.0)
    catalog = {
        "version": 3,
        "project": "Qwen Extreme Performance Archive",
        "archive_repo": "https://github.com/Karryking3/Qwen_Extreme_Performance",
        "stats": {
            "total_cases": len(cases_list),
            "verified_cases": sum(1 for c in cases_list if c["status"] == "verified"),
            "total_models": len(models_set),
            "total_contributors": len(authors_set),
            "total_techniques": len(techniques_index),
            "total_abandoned_records": len(graveyard),
            "total_upstream_prs": len(all_prs),
            "peak_raw_tps": peak_tps,
        },
        "cases": cases_map,
        "cases_list": cases_list,
        "techniques": techniques_index,
        "graveyard": graveyard,
        "prs": all_prs,
    }
    return catalog, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate case manifests and build catalog.json")
    parser.add_argument("--check", action="store_true", help="Fail if catalog.json differs from generated output")
    args = parser.parse_args()

    catalog, errors = build_catalog()
    if errors:
        print("Manifest validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    rendered = json.dumps(catalog, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if not CATALOG_PATH.is_file() or CATALOG_PATH.read_text(encoding="utf-8") != rendered:
            print(
                "catalog.json is out of date. Run `python3 tools/build_catalog.py` and commit the result.",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {catalog['stats']['total_cases']} cases validated, catalog.json is up to date.")
        return 0

    CATALOG_PATH.write_text(rendered, encoding="utf-8")
    print(
        f"Generated catalog.json: {catalog['stats']['total_cases']} cases, "
        f"{catalog['stats']['total_techniques']} techniques, "
        f"{catalog['stats']['total_abandoned_records']} lessons learned."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
