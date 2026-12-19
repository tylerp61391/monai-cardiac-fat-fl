"""Lightweight, dependency-free CT participant & DICOM series discovery helpers."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import List, Optional, Tuple, Union


_NON_DICOM_SUFFIXES = frozenset(
    {
        ".nrrd",
        ".nii",
        ".gz",
        ".mha",
        ".mhd",
        ".csv",
        ".tsv",
        ".json",
        ".html",
        ".htm",
        ".pdf",
        ".png",
        ".jpg",
        ".jpeg",
        ".svg",
        ".txt",
        ".xml",
        ".md",
        ".py",
        ".pyc",
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
        ".zip",
        ".tar",
        ".yaml",
        ".yml",
        ".log",
        ".tmp",
        ".lock",
        ".partial",
        ".pkl",
        ".bin",
    }
)


def is_dicom_file(path: Union[str, Path]) -> bool:
    """Return True if *path* is a DICOM image file (``.dcm`` or 128-byte ``DICM`` preamble).

    Supports extensionless hospital PACS / ``IMediaExport`` files (e.g. ``IM_0001``),
    Siemens ``.IMA`` files, and UID-named files while ignoring ``DICOMDIR`` indices.
    """
    p = Path(path)
    name = p.name
    if not name or name.startswith(".") or name.upper() == "DICOMDIR":
        return False
    suffix = p.suffix.lower()
    if suffix == ".dcm":
        try:
            return p.is_file()
        except OSError:
            return False
    if suffix in _NON_DICOM_SUFFIXES:
        return False
    try:
        if not p.is_file():
            return False
        with open(p, "rb") as fh:
            preamble = fh.read(132)
        return len(preamble) == 132 and preamble[128:132] == b"DICM"
    except OSError:
        return False


def list_dicom_files(dir_path: Path, recursive: bool = False, max_depth: int = 2) -> List[Path]:
    """Return sorted DICOM files in *dir_path* (supporting ``.dcm`` and extensionless ``DICM`` files)."""
    results: List[Path] = []
    if not dir_path.is_dir():
        return results

    def _scan(cur: Path, depth: int) -> None:
        try:
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                if entry.is_file():
                    fp = Path(entry.path)
                    if is_dicom_file(fp):
                        results.append(fp)
                elif recursive and depth < max_depth and entry.is_dir():
                    low = entry.name.lower()
                    if low not in ("ohif_export", "segmentation_models", "report", "__pycache__"):
                        _scan(Path(entry.path), depth + 1)
            except OSError:
                continue

    _scan(dir_path, 0)
    return results


def _has_at_least_n_dicoms(dir_path: Path, min_count: int = 5) -> bool:
    """Return True if *dir_path* directly contains at least *min_count* DICOM files."""
    count = 0
    try:
        with os.scandir(dir_path) as it:
            for entry in it:
                if entry.name.startswith(".") or entry.name.upper() == "DICOMDIR":
                    continue
                if entry.is_file() and is_dicom_file(Path(entry.path)):
                    count += 1
                    if count >= min_count:
                        return True
    except OSError:
        return False
    return False


def _find_all_dicom_series_dirs(
    root: Path,
    ignore_lower: Tuple[str, ...],
    min_count: int = 5,
    max_depth: int = 8,
) -> List[Path]:
    """Recursively locate leaf directories containing DICOM series (e.g. ``IMediaExport`` / ``DICOMDIR`` trees)."""
    found: List[Path] = []

    def _walk(cur: Path, depth: int) -> None:
        if _has_at_least_n_dicoms(cur, min_count=min_count):
            found.append(cur)
            return
        if depth >= max_depth:
            return
        try:
            with os.scandir(cur) as it:
                subdirs = sorted(
                    (Path(e.path) for e in it if e.is_dir() and not e.name.startswith(".")),
                    key=lambda p: p.name,
                )
        except OSError:
            return
        for sub in subdirs:
            if any(pat in sub.name.lower() for pat in ignore_lower):
                continue
            _walk(sub, depth + 1)

    _walk(root, 0)
    return found


def _derive_nested_series_ids(root: Path, series_dirs: List[Path]) -> List[Tuple[str, Path]]:
    """Assign clean, collision-free participant/series IDs to recursively discovered DICOM folders."""
    if len(series_dirs) == 1:
        return [(root.name, series_dirs[0])]

    rel_parts = [list(d.relative_to(root).parts) for d in series_dirs]

    # Strip shared leading boilerplate (e.g. IMediaExport/DICOM/PAT_0000/STD_0000)
    while all(len(parts) > 1 for parts in rel_parts) and len({parts[0] for parts in rel_parts}) == 1:
        rel_parts = [parts[1:] for parts in rel_parts]

    # Strip shared trailing wrapper folders (e.g. OBJ_0001) if remaining prefixes stay unique
    while (
        all(len(parts) > 1 for parts in rel_parts)
        and len({parts[-1] for parts in rel_parts}) == 1
        and len({tuple(parts[:-1]) for parts in rel_parts}) == len(rel_parts)
    ):
        rel_parts = [parts[:-1] for parts in rel_parts]

    return [("_".join(parts), d) for parts, d in zip(rel_parts, series_dirs)]


def _find_dicom_series_dir(dir_path: Path) -> Optional[Path]:
    """Check if dir_path or an immediate subdirectory contains a DICOM series."""
    if _has_at_least_n_dicoms(dir_path, 5):
        return dir_path

    # Check immediate subdirectories (e.g. participant/series_name/*.dcm or SER_0000/OBJ_0001/IM_0001)
    try:
        with os.scandir(dir_path) as it:
            for entry in sorted(it, key=lambda e: e.name):
                if entry.is_dir() and not entry.name.startswith("."):
                    sub = Path(entry.path)
                    if _has_at_least_n_dicoms(sub, 5):
                        return sub
    except OSError:
        return None

    return None


def discover_participants(
    source_dir: Union[str, Path],
    scan_filename: Optional[str] = None,
    ignore_patterns: Optional[List[str]] = None,
) -> List[Tuple[str, Path]]:
    """Discover participant CT scans in a source directory supporting DICOM, NRRD, and NIfTI.

    Supports multiple directory layouts:
      1. DICOM series folders: `source_dir/<participant_id>/<series_name>/*.dcm` or `source_dir/<participant_id>/*.dcm`
      2. 3D Volume files: `source_dir/<participant_id>/scan.nrrd` (or `*.nii.gz`, `*.mha`, etc.)
      3. Flat volumes: `source_dir/<participant_id>.nrrd` or `source_dir/<participant_id>.nii.gz`

    Files matching `*.seg.*`, `*.mask.*`, or `eat_pvat*` are strictly ignored.

    Args:
        source_dir: Root directory containing participant scans or subfolders.
        scan_filename: Optional preferred filename (e.g. "scan.nrrd").
        ignore_patterns: Substrings/patterns to ignore when identifying CT scans.

    Returns:
        List of tuples: `(participant_id, path_to_scan_or_dicom_dir)` sorted by participant_id.
    """
    root = Path(source_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Source directory does not exist: {root}")

    if ignore_patterns is None:
        ignore_patterns = [
            ".seg.",
            "_seg.",
            ".mask.",
            "eat_pvat",
            "calcium_xml",
            "graphs",
            "ohif_export",
            "segmentation_models",
        ]

    ignore_lower = tuple(pat.lower() for pat in ignore_patterns)

    # Check if root itself is a single participant study directory (contains DICOM series directly, or a single series subfolder)
    subdirs = [
        d
        for d in root.iterdir()
        if d.is_dir() and not any(pat in d.name.lower() for pat in ignore_lower)
    ]
    dcm_root = _find_dicom_series_dir(root)
    if dcm_root is not None and (dcm_root == root or (dcm_root.parent == root and len(subdirs) == 1)):
        return [(root.name, dcm_root)]

    participants: List[Tuple[str, Path]] = []

    for entry in sorted(root.iterdir()):
        # Ignore segmentation masks and non-target directories
        entry_lower = entry.name.lower()
        if any(pat in entry_lower for pat in ignore_lower):
            continue

        if entry.is_dir():
            participant_id = entry.name

            # 1. Preferred explicit filename
            if scan_filename is not None:
                target = entry / scan_filename
                if target.is_file():
                    participants.append((participant_id, target))
                    continue

            # 2. Check for DICOM series directory (direct or nested)
            dicom_dir = _find_dicom_series_dir(entry)
            if dicom_dir is not None:
                participants.append((participant_id, dicom_dir))
                continue

            # 3. Look for 3D Volume files in folder (.nrrd, .nii, .nii.gz, .mha)
            vol_candidates = [
                f
                for f in entry.iterdir()
                if f.is_file()
                and "." in f.name
                and f.suffix.lower() in [".nrrd", ".nii", ".gz", ".mha", ".mhd"]
                and not any(pat in f.name.lower() for pat in ignore_lower)
            ]
            if len(vol_candidates) == 1:
                participants.append((participant_id, vol_candidates[0]))
            elif len(vol_candidates) > 1:
                ranked = sorted(
                    vol_candidates,
                    key=lambda p: (
                        "scan" not in p.name.lower(),
                        "ct" not in p.name.lower(),
                        len(p.name),
                    ),
                )
                participants.append((participant_id, ranked[0]))

        elif entry.is_file():
            # Flat file layout: source_dir/<participant_id>.nrrd or .nii.gz
            ext = entry.suffix.lower()
            if ext in [".nrrd", ".mha"] or entry_lower.endswith(".nii.gz"):
                pid = entry.name.split(".")[0]
                participants.append((pid, entry))

    # Check for nested Stanford COCA layout (Gated_release_final/patient and deidentified_nongated)
    if not participants:
        coca_roots = [root, root / "cocacoronarycalciumandchestcts-2"]
        for c_root in coca_roots:
            gated_dir = c_root / "Gated_release_final" / "patient"
            nongated_dir = c_root / "deidentified_nongated"
            if gated_dir.is_dir():
                for g_pid, g_path in discover_participants(gated_dir, scan_filename, ignore_patterns):
                    participants.append((g_pid, g_path))
            if nongated_dir.is_dir():
                for ng_pid, ng_path in discover_participants(nongated_dir, scan_filename, ignore_patterns):
                    prefix_pid = f"nongated_{ng_pid}" if gated_dir.is_dir() else ng_pid
                    participants.append((prefix_pid, ng_path))
            if participants:
                participants.sort(
                    key=lambda item: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(item[0]))]
                )
                return participants

    # Fallback: recursively locate nested DICOM series (e.g. hospital IMediaExport / DICOMDIR trees)
    if not participants:
        nested_dicoms = _find_all_dicom_series_dirs(root, ignore_lower=ignore_lower)
        if nested_dicoms:
            participants.extend(_derive_nested_series_ids(root, nested_dicoms))
        else:
            vol_candidates = [
                f
                for f in root.iterdir()
                if f.is_file()
                and "." in f.name
                and f.suffix.lower() in [".nrrd", ".nii", ".gz", ".mha", ".mhd"]
                and not any(pat in f.name.lower() for pat in ignore_lower)
            ]
            if vol_candidates:
                ranked = sorted(
                    vol_candidates,
                    key=lambda p: (
                        "scan" not in p.name.lower(),
                        "ct" not in p.name.lower(),
                        len(p.name),
                    ),
                )
                participants.append((root.name, ranked[0]))

    participants.sort(key=lambda item: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(item[0]))])
    return participants
