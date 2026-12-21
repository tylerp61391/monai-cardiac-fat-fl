"""Scientific Provenance & Reproducibility Manifest Generator.

Emits a structured ``run_manifest.json`` sidecar alongside every ``cardiac_fat_measurements.csv``
output without altering the frozen 19-column MGH clinical measurement CSV schema.

Captures software/environment versions, git revision, hardware/GPU identity, CLI parameters,
SHA-256 checksums of loaded neural-network weights, and per-scan voxel spacing / slice thickness
(with thick-slice partial-volume flagging > 1.5 mm) so multi-site cohorts remain fully auditable.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from cardiac_fat_fl.clinical_report import (
    CRISP_CT_INFLAMMATION_HU_THRESHOLD,
    SLICE_THICKNESS_WARNING_THRESHOLD_MM,
)
from cardiac_fat_fl.measurement_schema import ADIPOSE_HU_MAX, ADIPOSE_HU_MIN

_TRACKED_PACKAGES = (
    "torch",
    "monai",
    "onnxruntime",
    "onnxruntime-gpu",
    "SimpleITK",
    "pydicom",
    "scipy",
    "numpy",
    "pandas",
    "nvflare",
    "transformers",
)


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _detect_git_revision(repo_root: Path) -> Dict[str, Any]:
    """Return short/full git commit SHA and dirty flag if *repo_root* is a git checkout."""
    git_exe = shutil.which("git")
    if not git_exe or not (repo_root / ".git").exists():
        return {"commit": None, "dirty": None}
    try:
        sha = subprocess.check_output(  # nosec B603
            [git_exe, "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        status = subprocess.check_output(  # nosec B603
            [git_exe, "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return {"commit": sha or None, "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def _collect_package_versions(names: Iterable[str] = _TRACKED_PACKAGES) -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for pkg in names:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _collect_hardware_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def _collect_model_checksums(
    chamber_backend: str,
    model_path: Optional[Union[str, Path]] = None,
    known_sha256: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Compute SHA-256 digests for active neural-network weights present on disk."""
    repo_root = Path(__file__).resolve().parents[2]
    known = known_sha256 or {}
    rel_candidates: List[str] = ["deepheartseg_heart.onnx", "deepheartseg_loc.onnx"]

    cb = chamber_backend.strip().lower()
    if cb in ("monai", "wholebody"):
        rel_candidates.append("wholeBody_ct_segmentation/models/model.pt")
    elif cb in ("nvsegment", "nvsegment_ctmr", "vista3d"):
        rel_candidates.append("nv_segment_ctmr/vista3d_pretrained_model/model.pt")
    elif cb == "totalsegmentator":
        rel_candidates.append(
            "totalseg_v1_cardiac/Task253_TotalSegmentator_part3_cardiac_1139subj/"
            "nnUNetTrainerV2_ep4000_nomirror__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model"
        )

    records: List[Dict[str, Any]] = []
    seen_paths: set[Path] = set()

    if model_path is not None:
        mp = Path(model_path).resolve()
        if mp.is_file():
            seen_paths.add(mp)
            digest = _sha256_file(mp)
            expected = known.get(mp.name)
            records.append(
                {
                    "artifact": mp.name,
                    "path": str(mp),
                    "sha256": digest,
                    "expected_sha256": expected,
                    "verified": (digest.lower() == expected.lower()) if expected else None,
                }
            )

    for rel in rel_candidates:
        cand = repo_root / "models" / rel
        if not cand.is_file():
            alt = Path("models") / rel
            if alt.is_file():
                cand = alt.resolve()
        if cand.is_file() and cand.resolve() not in seen_paths:
            resolved = cand.resolve()
            seen_paths.add(resolved)
            digest = _sha256_file(resolved)
            expected = known.get(rel)
            records.append(
                {
                    "artifact": rel,
                    "path": str(resolved),
                    "sha256": digest,
                    "expected_sha256": expected,
                    "verified": (digest.lower() == expected.lower()) if expected else None,
                }
            )

    return records


def build_participant_provenance(
    participant_id: str,
    scan_path: Union[str, Path],
    meta: Optional[Dict[str, Any]],
    spacing: Sequence[float],
) -> Dict[str, Any]:
    """Build a compact geometry and acquisition provenance record for one quantified scan."""
    meta_dict = meta or {}
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    return {
        "participant_id": str(participant_id),
        "scan_path": str(scan_path),
        "format": meta_dict.get("format"),
        "axis_order": meta_dict.get("axis_order"),
        "spatial_shape": list(meta_dict.get("spatial_shape", [])),
        "voxel_spacing_mm": [round(sx, 6), round(sy, 6), round(sz, 6)],
        "slice_thickness_mm": round(sz, 6),
        "thick_slice_warning": bool(sz > SLICE_THICKNESS_WARNING_THRESHOLD_MM),
    }


def build_run_manifest(
    source_dir: Union[str, Path],
    output_csv: Union[str, Path],
    chamber_backend: str,
    pvat_radial_distance_mm: float,
    mode: str,
    save_seg: bool,
    save_intermediate: bool,
    participants: Sequence[Dict[str, Any]],
    model_path: Optional[Union[str, Path]] = None,
    known_sha256: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Assemble a complete scientific reproducibility manifest for a ``quantify`` run."""
    from cardiac_fat_fl import __version__

    repo_root = Path(__file__).resolve().parents[2]
    git_info = _detect_git_revision(repo_root)
    participant_list = list(participants)
    thick_count = sum(1 for p in participant_list if p.get("thick_slice_warning"))

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "intended_use": "Research Use Only (RUO) — Not FDA-cleared for clinical diagnosis.",
        "software": {
            "package": "monai-cardiac-fat-fl",
            "version": __version__,
            "git_commit": git_info["commit"],
            "git_dirty": git_info["dirty"],
            "python": platform.python_version(),
            "platform": platform.platform(),
            "dependencies": _collect_package_versions(),
        },
        "hardware": _collect_hardware_info(),
        "parameters": {
            "source_dir": str(Path(source_dir).resolve()),
            "output_csv": str(Path(output_csv).resolve()),
            "chamber_backend": chamber_backend,
            "pvat_radial_distance_mm": float(pvat_radial_distance_mm),
            "adipose_hu_window": [float(ADIPOSE_HU_MIN), float(ADIPOSE_HU_MAX)],
            "crisp_ct_inflammation_threshold_hu": float(CRISP_CT_INFLAMMATION_HU_THRESHOLD),
            "slice_thickness_warning_threshold_mm": float(SLICE_THICKNESS_WARNING_THRESHOLD_MM),
            "mode": mode,
            "save_seg": bool(save_seg),
            "save_intermediate": bool(save_intermediate),
        },
        "model_checksums": _collect_model_checksums(
            chamber_backend=chamber_backend,
            model_path=model_path,
            known_sha256=known_sha256,
        ),
        "summary": {
            "quantified_participants": len(participant_list),
            "thick_slice_participants": thick_count,
        },
        "participants": participant_list,
    }


def write_run_manifest(manifest: Dict[str, Any], output_path: Union[str, Path]) -> Path:
    """Write *manifest* as formatted UTF-8 JSON to *output_path*."""
    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest
