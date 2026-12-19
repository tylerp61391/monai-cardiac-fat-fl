"""Regression tests for Linux hardening fixes: DICOM discovery, overwrite safety, backend strictness, and packaging."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import nibabel as nib
import numpy as np
import pytest
import torch
from monai.data import MetaTensor
from typer.testing import CliRunner

from cardiac_fat_fl.anatomy_segmenter import (
    TOTALSEG_TASK253_TO_CANONICAL,
    UnifiedAnatomySegmenter,
    validate_chamber_backend,
)
from cardiac_fat_fl.cli import _process_one_participant, app
from cardiac_fat_fl.discovery import discover_participants, is_dicom_file, list_dicom_files
from cardiac_fat_fl.nv_reason_reporter import get_default_nv_reason_model_dir
from cardiac_fat_fl.regulatory_dossier import build_fda_510k_dhf_dossier

runner = CliRunner()


def _write_fake_dicm(path: Path) -> None:
    """Write a minimal file with the standard 128-byte preamble + 'DICM' magic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 128 + b"DICM" + b"\x02\x00\x00\x00UL\x04\x00\x00\x00\x00\x00")


def test_extensionless_dicom_and_imediaexport_discovery(tmp_path: Path) -> None:
    """Verify extensionless IM_0001 DICOMs and nested IMediaExport / DICOMDIR trees are discovered cleanly."""
    export_root = tmp_path / "DeepFat.Pt1"
    # DICOMDIR index file has a DICM preamble but must NEVER be counted as an image slice
    _write_fake_dicm(export_root / "IMediaExport" / "DICOMDIR")

    ser0 = export_root / "IMediaExport" / "DICOM" / "PAT_0000" / "STD_0000" / "SER_0000" / "OBJ_0001"
    ser1 = export_root / "IMediaExport" / "DICOM" / "PAT_0000" / "STD_0000" / "SER_0001" / "OBJ_0001"
    for i in range(1, 7):
        _write_fake_dicm(ser0 / f"IM_{i:04d}")
        _write_fake_dicm(ser1 / f"IM_{i:04d}")

    non_dcm = ser0 / "notes.txt"
    non_dcm.write_text("not a dicom", encoding="utf-8")

    assert is_dicom_file(ser0 / "IM_0001") is True
    assert is_dicom_file(export_root / "IMediaExport" / "DICOMDIR") is False
    assert is_dicom_file(non_dcm) is False
    assert len(list_dicom_files(ser0)) == 6

    found = discover_participants(export_root)
    assert found == [("SER_0000", ser0.resolve()), ("SER_0001", ser1.resolve())]


def test_sibling_dicom_folders_do_not_overwrite_participant_dir(tmp_path: Path) -> None:
    """Sibling participant DICOM folders directly under source_dir must write masks inside each participant folder."""
    cohort_root = tmp_path / "cohort"
    pt_a = cohort_root / "pt_A"
    pt_b = cohort_root / "pt_B"
    for folder in (pt_a, pt_b):
        for i in range(1, 7):
            _write_fake_dicm(folder / f"IM_{i:04d}")

    fake_ct = MetaTensor(
        torch.full((1, 16, 16, 16), -80.0, dtype=torch.float32),
        meta={"spacing": [1.0, 1.0, 1.0], "origin": [0.0, 0.0, 0.0]},
    )

    with patch("cardiac_fat_fl.cli._WORKER_CACHE", {}):
        for pid, scan_dir in [("pt_A", pt_a), ("pt_B", pt_b)]:
            task = (pid, scan_dir, True, False, 10.0, None, cohort_root, "monai")
            res = _process_one_participant(task, preloaded_ct=fake_ct)
            assert res["status"] == "ok", f"Failed for {pid}: {res}"

    assert (pt_a / "eat_pvat.seg.nrrd").is_file()
    assert (pt_b / "eat_pvat.seg.nrrd").is_file()
    assert not (cohort_root / "eat_pvat.seg.nrrd").exists()


def test_nvsegment_ct_blocked_in_segmenter_and_cli(tmp_path: Path) -> None:
    """NV-Segment-CT must be blocked with a clear ValueError and non-zero CLI exit code."""
    for alias in ("nvsegment_ct", "nvsegment-ct"):
        with pytest.raises(ValueError, match="nvsegment_ct.*disabled"):
            validate_chamber_backend(alias)
        with pytest.raises(ValueError, match="nvsegment_ct.*disabled"):
            UnifiedAnatomySegmenter(backend="heuristic", chamber_backend=alias)

    res = runner.invoke(app, ["quantify", str(tmp_path), "--chamber-backend", "nvsegment_ct"])
    assert res.exit_code != 0
    assert "nvsegment_ct" in res.output


def test_no_silent_fallback_when_requested_backend_unavailable() -> None:
    """Clinical-sized scans must raise RuntimeError rather than silently falling back to MONAI WholeBody."""
    clinical_arr = np.zeros((128, 128, 128), dtype=np.float32)

    # 1. NV-Segment-CTMR unavailable -> must raise, never invoke _run_wholebody_segmentation
    seg_nv = UnifiedAnatomySegmenter(backend="heuristic", chamber_backend="nvsegment_ctmr")
    seg_nv.nvsegment_model = None
    with patch.object(seg_nv, "_run_wholebody_segmentation") as mock_wb:
        with pytest.raises(RuntimeError, match="Silent fallback to MONAI WholeBody is disabled"):
            seg_nv._run_chamber_segmentation(clinical_arr, (1.0, 1.0, 1.0))
        mock_wb.assert_not_called()

    # 2. TotalSegmentator unavailable -> must raise, never invoke _run_wholebody_segmentation
    seg_ts = UnifiedAnatomySegmenter(backend="heuristic", chamber_backend="totalsegmentator")
    with (
        patch.object(seg_ts, "_find_totalseg_task253_dir", return_value=None),
        patch.dict(sys.modules, {"totalsegmentator": None, "totalsegmentator.python_api": None}),
        patch.object(seg_ts, "_run_wholebody_segmentation") as mock_wb,
    ):
        with pytest.raises(RuntimeError, match="Silent fallback to MONAI WholeBody is disabled"):
            seg_ts._run_chamber_segmentation(clinical_arr, (1.0, 1.0, 1.0))
        mock_wb.assert_not_called()


def test_totalsegmentator_task253_native_loader_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify local Task253 checkpoint dispatches to nnU-Net v1 and remaps official v1.5.6 labels (3-8)."""
    task253_dir = tmp_path / "Task253" / "nnUNetTrainerV2_ep4000_nomirror__nnUNetPlansv2.1"
    ckpt = task253_dir / "fold_0" / "model_final_checkpoint.model"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"stub")
    monkeypatch.setenv("TOTALSEG_TASK253_DIR", str(task253_dir))

    def _fake_predict_from_folder(model: str, input_folder: str, output_folder: str, **_kwargs) -> None:
        in_nii = nib.load(str(Path(input_folder) / "case_0000.nii.gz"))
        out_arr = np.zeros(in_nii.shape, dtype=np.int16)
        # Assign one voxel per official Task253 cardiac class (3..8) in RAS coordinates
        for idx, src_cls in enumerate(sorted(TOTALSEG_TASK253_TO_CANONICAL)):
            out_arr[10 + idx, 10, 10] = src_cls
        nib.save(nib.Nifti1Image(out_arr, in_nii.affine), str(Path(output_folder) / "case.nii.gz"))

    fake_nnunet = types.ModuleType("nnunet")
    fake_inf = types.ModuleType("nnunet.inference")
    fake_pred = types.ModuleType("nnunet.inference.predict")
    fake_pred.predict_from_folder = _fake_predict_from_folder  # type: ignore[attr-defined]

    seg_ts = UnifiedAnatomySegmenter(backend="heuristic", chamber_backend="totalsegmentator")
    clinical_arr = np.zeros((128, 128, 128), dtype=np.float32)

    with patch.dict(
        sys.modules,
        {
            "nnunet": fake_nnunet,
            "nnunet.inference": fake_inf,
            "nnunet.inference.predict": fake_pred,
        },
    ):
        mapped = seg_ts._run_totalsegmentator(clinical_arr, (1.0, 1.0, 1.0))

    assert mapped is not None
    assert mapped.shape == clinical_arr.shape
    for dst_cls in TOTALSEG_TASK253_TO_CANONICAL.values():
        assert int(np.sum(mapped == dst_cls)) == 1


def test_download_models_uses_correct_wholebody_bundle_key(tmp_path: Path) -> None:
    """Verify download-models --include-wholebody uses 'wholeBody_ct_segmentation' and works with --include-all."""
    calls: list[dict] = []

    def _fake_bundle_download(**kwargs) -> None:
        calls.append(kwargs)
        model_pt = Path(kwargs["bundle_dir"]) / "wholeBody_ct_segmentation" / "models" / "model.pt"
        model_pt.parent.mkdir(parents=True, exist_ok=True)
        model_pt.write_bytes(b"mock-weights")

    # Pre-create ONNX stubs so only WholeBody download executes
    (tmp_path / "deepheartseg_heart.onnx").write_bytes(b"stub")
    (tmp_path / "deepheartseg_loc.onnx").write_bytes(b"stub")

    fake_monai_bundle = types.ModuleType("monai.bundle")
    fake_monai_bundle.download = _fake_bundle_download  # type: ignore[attr-defined]
    fake_monai = types.ModuleType("monai")
    fake_monai.bundle = fake_monai_bundle  # type: ignore[attr-defined]

    with patch.dict(sys.modules, {"monai": fake_monai, "monai.bundle": fake_monai_bundle}):
        res = runner.invoke(
            app,
            ["download-models", "--output-dir", str(tmp_path), "--include-wholebody", "--skip-verify"],
        )

    assert res.exit_code == 0, res.output
    assert len(calls) == 1
    assert calls[0]["name"] == "wholeBody_ct_segmentation"


def test_nv_reason_os_agnostic_default_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Default NV-Reason-CT directory must be OS-agnostic and respect NV_REASON_MODEL_DIR."""
    monkeypatch.delenv("NV_REASON_MODEL_DIR", raising=False)
    default_dir = get_default_nv_reason_model_dir()
    assert "E:\\" not in str(default_dir)
    assert default_dir.name == "NV-Reason-CT"

    custom = tmp_path / "custom_vlm"
    monkeypatch.setenv("NV_REASON_MODEL_DIR", str(custom))
    assert get_default_nv_reason_model_dir() == custom


def test_regulatory_dossier_explicit_ruo_framing() -> None:
    """DHF JSON template must clearly declare Research Use Only (RUO) status."""
    dossier = build_fda_510k_dhf_dossier()
    assert "Research Use Only" in dossier["regulatory_status"]
    assert "Not FDA-cleared" in dossier["regulatory_status"]
    assert len(dossier["iec_62304_traceability_matrix"]) == 13
    assert len(dossier["iso_14971_risk_controls"]) == 6
