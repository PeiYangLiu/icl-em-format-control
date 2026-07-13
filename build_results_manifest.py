"""Build a verifiable manifest of everything currently sitting in results/.

The README makes explicit claims about which caches are complete, partial, or
absent. This script makes those claims checkable instead of asserted: it walks
`results/` (git-ignored, never committed) and records, for every JSON file, a
sha256 hash, byte size, top-level shape (dict/list + key or item count), and,
for the common `{"key": {...row...}}` or `[{...row...}, ...]` cache shapes, a
best-effort row count. It does not interpret domain-specific schemas (that is
what `analyze_clustered_tables.py` does) - it only fingerprints what is on
disk right now so the fingerprint can be diffed against the README's claims
later.

No network calls. No modification of any file under results/. Safe to re-run
at any time; it only ever (re)writes results/MANIFEST.json.

Usage:
    python3 build_results_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
OUTPUT = os.path.join(RESULTS_DIR, "MANIFEST.json")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shape_of(obj):
    """Best-effort, schema-agnostic description of a loaded JSON object."""
    if isinstance(obj, list):
        return {"top_level": "list", "n_items": len(obj)}
    if isinstance(obj, dict):
        info = {"top_level": "dict", "n_keys": len(obj)}
        # Common cache shape: {"cond|seed|q": {...row...}, ...} - report it as
        # a row count since that is what most loaders in this repo treat it as.
        if obj and all(isinstance(v, dict) for v in list(obj.values())[:5]):
            info["likely_row_count"] = len(obj)
        # Common analysis-output shape: {"sections": {...}} or {"binary_rows": [...]}.
        for key in ("binary_rows", "rows", "results"):
            if key in obj and isinstance(obj[key], list):
                info[f"len({key})"] = len(obj[key])
        if "sections" in obj and isinstance(obj["sections"], dict):
            info["sections"] = sorted(obj["sections"].keys())
        return info
    return {"top_level": type(obj).__name__}


def describe(path: str) -> dict:
    rel = os.path.relpath(path, HERE)
    entry = {
        "path": rel,
        "bytes": os.path.getsize(path),
        "sha256": sha256_of(path),
        "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path))),
    }
    if path.endswith(".json"):
        try:
            with open(path, encoding="utf-8") as f:
                obj = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            entry["parse_error"] = repr(e)
        else:
            entry["shape"] = shape_of(obj)
    return entry


def main():
    if not os.path.isdir(RESULTS_DIR):
        raise SystemExit(f"no results/ directory found at {RESULTS_DIR}; nothing to fingerprint")

    entries = []
    for dirpath, dirnames, filenames in os.walk(RESULTS_DIR):
        dirnames.sort()
        for name in sorted(filenames):
            if name == "MANIFEST.json":
                continue
            full = os.path.join(dirpath, name)
            if name.endswith((".json", ".log")):
                try:
                    entries.append(describe(full) if name.endswith(".json") else {
                        "path": os.path.relpath(full, HERE),
                        "bytes": os.path.getsize(full),
                        "sha256": sha256_of(full),
                    })
                except OSError as e:
                    entries.append({"path": os.path.relpath(full, HERE), "error": repr(e)})

    manifest = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": (
            "Schema-agnostic fingerprint of results/ at manifest-build time. "
            "Row/shape counts are best-effort and do not certify scientific "
            "completeness by themselves; cross-check against the status "
            "column in README.md and against analyze_clustered_tables.py's "
            "'unavailable_reason' fields for the authoritative completeness "
            "determination of each cache."
        ),
        "n_files": len(entries),
        "files": entries,
    }
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"wrote {OUTPUT} ({len(entries)} files fingerprinted)")


if __name__ == "__main__":
    main()
