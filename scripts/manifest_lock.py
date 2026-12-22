#!/usr/bin/env python3
"""Private Kaggle Dataset Artifact SHA-256 Manifest Lock (manifest_lock.py).

Pairs with Kaggle's official < 1 MB submitted code rule:
When model weights, calibration configs, or lookup tables are offloaded to a private
Kaggle Dataset, `manifest_lock.py` generates a tiny (< 2 KB) `artifact_manifest.json`
plus a self-contained 1 KB `_verify_manifest.py` helper inside `submission_kernel/`.

On kernel startup (and before `submit_kaggle.sh` pushes), every referenced artifact's
SHA-256 is verified — making silent "stale Kaggle Dataset version / wrong weights"
bugs physically impossible!

Usage:
  Generate manifest + drop-in verifier inside submission_kernel/:
    python3 scripts/manifest_lock.py --comp-dir DIR --artifact-dir PATH \
        --dataset-ref owner/dataset-slug [--dataset-version 3] [--emit-verifier]
  Verify an artifact directory against the locked manifest:
    python3 scripts/manifest_lock.py --comp-dir DIR --artifact-dir PATH --verify
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402

DROPIN_VERIFIER_CODE = '''"""Auto-generated Kaggle Dataset SHA-256 startup verifier (< 1.5 KB).

Call `verify_kaggle_artifacts("/kaggle/input/<dataset-slug>")` at the very top of your
submitted Kaggle notebook to abort immediately if Kaggle mounted a stale dataset version.
"""
from __future__ import annotations
import hashlib, json, pathlib


def _sha256(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_kaggle_artifacts(input_dir: str, manifest_path: str | None = None) -> dict:
    mpath = pathlib.Path(manifest_path) if manifest_path else (pathlib.Path(__file__).resolve().parent / "artifact_manifest.json")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    base = pathlib.Path(input_dir)
    errors = []
    for rel, meta in manifest.get("files", {}).items():
        fp = base / rel
        if not fp.exists():
            errors.append(f"MISSING: {rel}")
            continue
        actual = _sha256(fp)
        if actual != meta["sha256"]:
            errors.append(f"STALE_OR_CORRUPT: {rel} (expected {meta['sha256'][:12]}, got {actual[:12]})")
    if errors:
        raise RuntimeError(f"ARTIFACT MANIFEST CHECK FAILED for {manifest.get('dataset_ref')}: " + "; ".join(errors))
    return {"ok": True, "dataset_ref": manifest.get("dataset_ref"), "verified_files": len(manifest.get("files", {}))}
'''


def build_manifest(
    comp_dir: pathlib.Path,
    artifact_dir: pathlib.Path,
    dataset_ref: str,
    dataset_version: str,
    emit_verifier: bool,
) -> Dict[str, Any]:
    if not artifact_dir.exists() or not artifact_dir.is_dir():
        raise FileNotFoundError(f"Artifact directory not found: {artifact_dir}")

    files: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    for p in sorted(artifact_dir.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(artifact_dir)).replace("\\", "/")
        sz = int(p.stat().st_size)
        total_bytes += sz
        files[rel] = {
            "bytes": sz,
            "sha256": cio.sha256_file(p),
        }

    if not files:
        raise ValueError(f"No artifact files found inside {artifact_dir}")

    cfg = cio.load_json(comp_dir / "competition_config.json")
    kdir = comp_dir / cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel")
    kdir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "competition_slug": cfg.get("competition_slug"),
        "dataset_ref": dataset_ref,
        "dataset_version": dataset_version,
        "n_files": len(files),
        "total_artifact_bytes": total_bytes,
        "files": files,
    }
    manifest_path = kdir / "artifact_manifest.json"
    cio.save_json(manifest_path, manifest)

    verifier_path = None
    if emit_verifier:
        vp = kdir / "_verify_manifest.py"
        vp.write_text(DROPIN_VERIFIER_CODE, encoding="utf-8")
        verifier_path = str(vp)

    return {
        "status": "LOCKED",
        "manifest_path": str(manifest_path),
        "manifest_bytes": manifest_path.stat().st_size,
        "verifier_path": verifier_path,
        "dataset_ref": dataset_ref,
        "dataset_version": dataset_version,
        "n_files": len(files),
        "total_artifact_bytes": total_bytes,
    }


def verify_manifest(comp_dir: pathlib.Path, artifact_dir: pathlib.Path, manifest_override: str = "") -> Tuple[bool, Dict[str, Any]]:
    cfg = cio.load_json(comp_dir / "competition_config.json")
    kdir = comp_dir / cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel")
    mpath = pathlib.Path(manifest_override).resolve() if manifest_override else (kdir / "artifact_manifest.json")

    if not mpath.exists():
        return False, {"ok": False, "status": "MISSING_MANIFEST", "error": f"Manifest not found: {mpath}"}

    manifest = cio.load_json(mpath)
    expected_files: Dict[str, Dict[str, Any]] = manifest.get("files") or {}
    mismatches: List[Dict[str, Any]] = []

    for rel, meta in expected_files.items():
        fp = artifact_dir / rel
        if not fp.exists():
            mismatches.append({"file": rel, "error": "MISSING"})
            continue
        actual_hash = cio.sha256_file(fp)
        if actual_hash != meta["sha256"]:
            mismatches.append({
                "file": rel,
                "error": "SHA256_MISMATCH_STALE_OR_CORRUPT",
                "expected": meta["sha256"],
                "actual": actual_hash,
            })

    ok = len(mismatches) == 0
    return ok, {
        "ok": ok,
        "status": "VERIFIED" if ok else "STALE_OR_CORRUPT",
        "dataset_ref": manifest.get("dataset_ref"),
        "dataset_version": manifest.get("dataset_version"),
        "n_files_checked": len(expected_files),
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lock or verify private Kaggle Dataset artifact SHA-256 manifest")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--artifact-dir", required=True, help="Local staged dataset directory (or /kaggle/input/<slug>)")
    parser.add_argument("--dataset-ref", default="", help="Kaggle dataset ref e.g. owner/my-weights")
    parser.add_argument("--dataset-version", default="latest")
    parser.add_argument("--emit-verifier", action="store_true", help="Write drop-in _verify_manifest.py into submission_kernel/")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--manifest", default="", help="Optional explicit manifest JSON path")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    art_dir = pathlib.Path(args.artifact_dir).resolve()

    if args.verify:
        ok, res = verify_manifest(comp_dir, art_dir, manifest_override=args.manifest)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if not args.dataset_ref:
        print("ERROR: --dataset-ref is required when generating a manifest.", file=sys.stderr)
        return 1
    res = build_manifest(comp_dir, art_dir, args.dataset_ref, args.dataset_version, args.emit_verifier)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
