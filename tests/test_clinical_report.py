"""Unit and integration tests for Clinical-Grade Imaging Report & MPR Visualization."""

import io
from pathlib import Path
import numpy as np
import pydicom
from pydicom.uid import EncapsulatedPDFStorage
import pytest
from typer.testing import CliRunner
from PIL import Image

from cardiac_fat_fl.cli import app
from cardiac_fat_fl.clinical_report import (
    CRISP_CT_INFLAMMATION_HU_THRESHOLD,
    encapsulate_pdf_to_dicom,
    evaluate_clinical_risk,
    export_clinical_imaging_report,
    generate_clinical_report_html,
    generate_clinical_report_pdf,
    generate_mpr_snapshot,
)
from cardiac_fat_fl.measurement_schema import ReportedRegion

runner = CliRunner()


def test_evaluate_clinical_risk_low() -> None:
    """Test risk evaluation when EAT volume and PVAT attenuation are within normal limits."""
    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 75.0,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -82.0,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 6.2,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -78.4,
        f"{ReportedRegion.PVAT_LCX} Volume (cm3)": 4.1,
        f"{ReportedRegion.PVAT_LCX} Mean Attenuation (HU)": -75.1,
        f"{ReportedRegion.PVAT_RCA} Volume (cm3)": 5.8,
        f"{ReportedRegion.PVAT_RCA} Mean Attenuation (HU)": -79.0,
    }
    risk = evaluate_clinical_risk(metrics)
    assert risk.overall_tier == "LOW RISK"
    assert risk.eat_burden_category == "Normal"
    assert not risk.pvat_inflammation_detected
    assert "within normal limits" in risk.narrative_summary


def test_evaluate_clinical_risk_elevated_pvat_inflammation() -> None:
    """Test risk evaluation triggers ELEVATED RISK when PVAT attenuation crosses -70.1 HU."""
    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 88.0,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -75.0,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 7.0,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -64.2,  # > -70.1 HU (Inflamed)
        f"{ReportedRegion.PVAT_LCX} Volume (cm3)": 4.5,
        f"{ReportedRegion.PVAT_LCX} Mean Attenuation (HU)": -74.0,
        f"{ReportedRegion.PVAT_RCA} Volume (cm3)": 5.0,
        f"{ReportedRegion.PVAT_RCA} Mean Attenuation (HU)": -78.0,
    }
    risk = evaluate_clinical_risk(metrics)
    assert risk.overall_tier == "ELEVATED RISK"
    assert risk.pvat_inflammation_detected
    assert risk.vessel_risks["LAD"]["is_inflamed"]
    assert not risk.vessel_risks["LCX"]["is_inflamed"]
    assert "LAD" in risk.narrative_summary
    assert "CRISP-CT" in risk.structured_findings_text


def test_evaluate_clinical_risk_elevated_eat_volume() -> None:
    """Test risk evaluation flags high EAT burden when volume exceeds 125 cm3."""
    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 142.5,  # > 125 cm3
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -78.0,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 8.0,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -75.0,
    }
    risk = evaluate_clinical_risk(metrics)
    assert risk.overall_tier == "ELEVATED RISK"
    assert risk.eat_burden_category == "Elevated"
    assert risk.eat_percentile >= 75


def test_generate_mpr_snapshot_with_synthetic_ct(synthetic_ct_fixture: tuple) -> None:
    """Test generation of 3-view orthogonal MPR snapshot montage with alpha-blended overlay."""
    ct_vol, _, _, fat_mask = synthetic_ct_fixture

    # Construct mock 8-compartment mask
    d, h, w = ct_vol.shape
    mask_8ch = np.zeros((8, d, h, w), dtype=np.uint8)
    mask_8ch[0] = fat_mask.astype(np.uint8)
    mask_8ch[5] = fat_mask.astype(np.uint8)  # PVAT LAD

    mpr_img = generate_mpr_snapshot(image=ct_vol, mask=mask_8ch, target_view_size=(160, 160))
    assert isinstance(mpr_img, Image.Image)
    assert mpr_img.mode == "RGBA"
    # Width should be (160 * 3) + (8 * 2) = 496
    assert mpr_img.size[0] == 496
    assert mpr_img.size[1] == 160


def test_generate_clinical_report_html_and_pdf(tmp_path: Path) -> None:
    """Test HTML and vector PDF generation with full clinical metadata."""
    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 105.0,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -76.5,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 7.5,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -68.0,
        f"{ReportedRegion.PVAT_TOTAL} Volume (cm3)": 18.2,
    }

    dummy_mpr = Image.new("RGBA", (300, 100), (10, 20, 40, 255))

    # 1. HTML generation
    html = generate_clinical_report_html(
        metrics=metrics,
        participant_id="PATIENT_TEST_01",
        mpr_image=dummy_mpr,
        ohif_viewer_url="http://127.0.0.1:8000/patient/PATIENT_TEST_01/",
    )
    assert "PATIENT_TEST_01" in html
    assert "CRISP-CT" in html
    assert "Multi-Planar Reconstruction" in html
    assert "data:image/png;base64," in html

    # 2. PDF generation
    pdf_bytes = generate_clinical_report_pdf(
        metrics=metrics,
        participant_id="PATIENT_TEST_01",
        mpr_image=dummy_mpr,
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000  # Valid substantial PDF document


def test_encapsulate_pdf_to_dicom(tmp_path: Path) -> None:
    """Test standard Encapsulated PDF Storage DICOM object creation (SOP .104.1)."""
    dummy_pdf = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
    dcm_out = tmp_path / "eat_pvat_report.dcm"

    result_path = encapsulate_pdf_to_dicom(
        pdf_bytes=dummy_pdf,
        output_dcm_path=dcm_out,
        participant_id="PID_12345",
        document_title="Cardiac Fat AI Report",
    )

    assert result_path.exists()
    ds = pydicom.dcmread(str(result_path))
    assert ds.SOPClassUID == EncapsulatedPDFStorage
    assert ds.SOPClassUID == "1.2.840.10008.5.1.4.1.1.104.1"
    assert ds.Modality == "DOC"
    assert ds.MIMETypeOfEncapsulatedDocument == "application/pdf"
    assert ds.PatientID == "PID_12345"
    assert ds.EncapsulatedDocument.startswith(dummy_pdf)


def test_export_clinical_imaging_report_end_to_end(synthetic_ct_fixture: tuple, tmp_path: Path) -> None:
    """Test full bundle export (HTML, PDF, DICOM Encapsulated PDF, and MPR PNG)."""
    ct_vol, _, _, fat_mask = synthetic_ct_fixture
    d, h, w = ct_vol.shape
    mask_8ch = np.zeros((8, d, h, w), dtype=np.uint8)
    mask_8ch[0] = fat_mask.astype(np.uint8)

    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 92.4,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -79.1,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 5.4,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -74.2,
    }

    out_dir = tmp_path / "clinical_bundle"
    artifacts = export_clinical_imaging_report(
        output_dir=out_dir,
        metrics=metrics,
        image=ct_vol,
        mask=mask_8ch,
        participant_id="STUDY_999",
    )

    assert artifacts["report_html"].exists()
    assert artifacts["report_pdf"].exists()
    assert artifacts["report_dcm"].exists()
    assert artifacts["mpr_png"].exists()

    # Verify DICOM is valid Encapsulated PDF
    ds = pydicom.dcmread(str(artifacts["report_dcm"]))
    assert ds.SOPClassUID == EncapsulatedPDFStorage


def test_cli_report_command(tmp_path: Path) -> None:
    """Test CLI invocation of cardiac-fat-fl report command."""
    # Setup mock study dir with measurements.json
    study_dir = tmp_path / "study_0506"
    study_dir.mkdir()
    metrics_file = study_dir / "cardiac_fat_measurements.json"
    metrics_file.write_text('{"EAT_Total Volume (cm3)": 85.0, "EAT_Total Mean Attenuation (HU)": -80.0}', encoding="utf-8")

    res = runner.invoke(app, ["report", str(study_dir), "--no-browser"])
    assert res.exit_code == 0, f"CLI report command failed: {res.output}"
    assert "Clinical-Grade Cardiovascular AI Diagnostic Report" in res.output
    assert (study_dir / "cardiac_fat_report.html").exists()
    assert (study_dir / "cardiac_fat_report.pdf").exists()
    assert (study_dir / "eat_pvat_report.dcm").exists()


def test_clinical_report_with_nv_reason_ai_narrative(tmp_path: Path) -> None:
    """Test HTML and vector PDF export when NV-Reason-CT AI narrative is included."""
    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 140.7,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -77.0,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 13.1,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -79.0,
        f"{ReportedRegion.PVAT_LCX} Volume (cm3)": 3.1,
        f"{ReportedRegion.PVAT_LCX} Mean Attenuation (HU)": -62.0,
        f"{ReportedRegion.PVAT_TOTAL} Volume (cm3)": 24.5,
    }
    ai_narrative = (
        "TECHNIQUE: Non-contrast CT.\n\n"
        "FINDINGS:\n"
        "Heart: Calcified coronary arteries. Severe epicardial adiposity.\n\n"
        "IMPRESSION:\n"
        "1. Active LCX coronary vascular inflammation.\n"
        "2. Severely elevated epicardial fat burden."
    )

    out_dir = tmp_path / "vlm_report_bundle"
    artifacts = export_clinical_imaging_report(
        output_dir=out_dir,
        metrics=metrics,
        participant_id="VLM_PATIENT_01",
        ai_reasoning_narrative=ai_narrative,
    )

    html_content = artifacts["report_html"].read_text(encoding="utf-8")
    assert "NVIDIA NV-Reason-CT Experimental VLM Draft" in html_content
    assert "Active LCX coronary vascular inflammation" in html_content

    import pymupdf as fitz  # pyright: ignore[reportMissingImports]
    doc = fitz.open(str(artifacts["report_pdf"]))
    assert len(doc) == 2  # Page 1 standard report, Page 2 NV-Reason-CT experimental draft
    p2_text = doc[1].get_text()
    assert "NVIDIA NV-REASON-CT EXPERIMENTAL 3D VLM DRAFT (RUO)" in p2_text
    assert "Active LCX coronary vascular inflammation" in p2_text
    doc.close()


def test_clinical_report_sanitizes_raw_vlm_tags(tmp_path: Path) -> None:
    """Test that raw <answer> and <thought> tags from VLM are sanitized into clean KEY FINDINGS."""
    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 95.0,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -78.0,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 5.0,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -74.0,
    }
    raw_vlm_narrative = (
        "TECHNIQUE: Non-contrast CT.\n\n"
        "FINDINGS:\n"
        "Heart: Calcified coronary arteries.\n\n"
        "IMPRESSION:\n"
        "1. Coronary atherosclerosis.\n"
        "<answer> Coronary artery wall calcification, Emphysema </answer>"
    )

    out_dir = tmp_path / "vlm_sanitized_bundle"
    artifacts = export_clinical_imaging_report(
        output_dir=out_dir,
        metrics=metrics,
        participant_id="VLM_TAG_TEST",
        ai_reasoning_narrative=raw_vlm_narrative,
    )

    # HTML verification
    html_content = artifacts["report_html"].read_text(encoding="utf-8")
    assert "<answer>" not in html_content
    assert "</answer>" not in html_content
    assert "KEY FINDINGS: Coronary artery wall calcification, Emphysema" in html_content

    # PDF verification
    import pymupdf as fitz  # pyright: ignore[reportMissingImports]
    doc = fitz.open(str(artifacts["report_pdf"]))
    assert len(doc) == 2
    p2_text = doc[1].get_text()
    assert "<answer>" not in p2_text
    assert "</answer>" not in p2_text
    assert "KEY FINDINGS: Coronary artery wall calcification, Emphysema" in p2_text
    doc.close()


def test_cohort_batch_report_cli(synthetic_cohort_dir: Path) -> None:
    """Verify CLI batch cohort report generation across multiple participants."""
    from typer.testing import CliRunner
    from cardiac_fat_fl.cli import app

    runner = CliRunner()
    result = runner.invoke(app, ["report", str(synthetic_cohort_dir), "--no-browser", "--limit", "2"])
    assert result.exit_code == 0
    assert "Batch Cohort Clinical Imaging Report Generation" in result.output
    assert "Cohort reports complete" in result.output


def test_generate_mpr_snapshot_superior_at_top_both_zyx_and_xyz() -> None:
    """Assert superior z = D-1 renders at the top ('S') for both (Z, Y, X) and (X, Y, Z) volumes."""
    pw, ph, gap = 120, 120, 8

    # 1. (Z, Y, X) DICOM layout: shape (24, 64, 64), superior half (z >= 12) bright (+300 HU)
    vol_zyx = np.full((24, 64, 64), -200.0, dtype=np.float32)
    vol_zyx[12:, :, :] = 300.0
    mask_zyx = np.zeros((8, 24, 64, 64), dtype=np.uint8)
    mask_zyx[0, 12:, 20:44, 20:44] = 1

    # 2. (X, Y, Z) NRRD layout: shape (64, 64, 24), superior half (z >= 12) bright (+300 HU)
    vol_xyz = np.full((64, 64, 24), -200.0, dtype=np.float32)
    vol_xyz[:, :, 12:] = 300.0
    mask_xyz = np.zeros((8, 64, 64, 24), dtype=np.uint8)
    mask_xyz[0, 20:44, 20:44, 12:] = 1

    for label, vol, mask in [("ZYX", vol_zyx, mask_zyx), ("XYZ", vol_xyz, mask_xyz)]:
        montage = np.array(generate_mpr_snapshot(image=vol, mask=mask, target_view_size=(pw, ph)))
        # Coronal pane: x in [pw+gap, 2*pw+gap); Sagittal pane: x in [2*(pw+gap), 3*pw+2*gap)
        for pane_name, x0 in [("coronal", pw + gap), ("sagittal", 2 * (pw + gap))]:
            pane = montage[:, x0 : x0 + pw, :3].astype(np.float32)
            # Sample clean bands avoiding top badge (y < 28) and bottom orientation label (y > ph - 20)
            top_band = pane[30:55, 25:95].mean()
            btm_band = pane[68:95, 25:95].mean()
            assert top_band > btm_band + 80.0, (
                f"{label} {pane_name} pane appears upside-down: top_band={top_band:.1f}, btm_band={btm_band:.1f}"
            )


def test_slice_thickness_warning_and_vlm_guardrail(tmp_path: Path) -> None:
    """Verify slice-thickness metadata and calibration warnings (>1.5 mm) plus RUO VLM guardrails."""
    import pymupdf as fitz  # pyright: ignore[reportMissingImports]

    metrics = {
        f"{ReportedRegion.EAT_TOTAL} Volume (cm3)": 171.4,
        f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)": -74.8,
        f"{ReportedRegion.PVAT_LAD} Volume (cm3)": 12.0,
        f"{ReportedRegion.PVAT_LAD} Mean Attenuation (HU)": -76.6,
        f"{ReportedRegion.PVAT_LCX} Volume (cm3)": 9.1,
        f"{ReportedRegion.PVAT_LCX} Mean Attenuation (HU)": -69.9,
        f"{ReportedRegion.PVAT_RCA} Volume (cm3)": 8.3,
        f"{ReportedRegion.PVAT_RCA} Mean Attenuation (HU)": -66.9,
    }

    # Thin slice (0.625 mm): metadata present, no thick-slice warning
    risk_thin = evaluate_clinical_risk(metrics, voxel_spacing_mm=(0.488, 0.488, 0.625))
    assert risk_thin.slice_thickness_mm == pytest.approx(0.625)
    assert risk_thin.slice_thickness_warning is None
    assert "0.625 mm" in risk_thin.structured_findings_text
    assert "CALIBRATION CAVEAT" not in risk_thin.structured_findings_text

    # Thick slice (2.5 mm): warning triggered across HTML, PDF, and structured text
    risk_thick = evaluate_clinical_risk(metrics, voxel_spacing_mm=(0.488, 0.488, 2.5))
    assert risk_thick.slice_thickness_mm == pytest.approx(2.5)
    assert risk_thick.slice_thickness_warning is not None
    assert "partial-volume" in risk_thick.slice_thickness_warning.lower()
    assert "CALIBRATION CAVEAT" in risk_thick.structured_findings_text

    out_dir = tmp_path / "thick_slice_bundle"
    artifacts = export_clinical_imaging_report(
        output_dir=out_dir,
        metrics=metrics,
        participant_id="DEEPFAT_SER307",
        voxel_spacing_mm=(0.488, 0.488, 2.5),
        ai_reasoning_narrative="Draft findings text.",
    )

    html = artifacts["report_html"].read_text(encoding="utf-8")
    assert "2.5 mm" in html
    assert "Reconstruction Thickness" in html
    assert "Experimental Guardrail" in html

    doc = fitz.open(str(artifacts["report_pdf"]))
    p1_text = doc[0].get_text()
    p2_text = doc[1].get_text()
    doc.close()
    assert "2.5 mm" in p1_text
    assert "CALIBRATION CAVEAT" in p1_text
    assert "GUARDRAIL NOTICE" in p2_text



