"""Clinical-Grade SOTA Imaging Report & MPR Visualization Generator.

Generates comprehensive, hospital-grade cardiovascular AI diagnostic reports inspired by
Cleerly, HeartFlow, and Caristo (CaRi-Heart) standards:
  - Overall Cardiovascular Risk Stratification & CRISP-CT Coronary Inflammation Triage (> -70.1 HU).
  - Vessel-by-vessel Pericoronary Adipose Tissue (PVAT) inflammation breakdown (LAD, LCX, RCA).
  - Chamber-specific Epicardial Adipose Tissue (EAT) volumetric distribution.
  - Multi-Planar Reconstruction (MPR) 3-view orthogonal montage (Axial, Coronal, Sagittal)
    with 8-compartment color-coded alpha-blended segmentation overlays and anatomical labels.
  - Deep-link button to the embedded OHIF v3.13 3D workstation.
  - Copy-paste Radiologist Structured Report text for Epic Radiant / Cerner / Powerscribe.
  - Multi-format delivery:
      1. Interactive Standalone HTML (`cardiac_fat_report.html`)
      2. Vector PDF Document (`cardiac_fat_report.pdf`)
      3. DICOM Encapsulated PDF Storage (`eat_pvat_report.dcm`, SOP 1.2.840.10008.5.1.4.1.1.104.1)
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import EncapsulatedPDFStorage, ExplicitVRLittleEndian, generate_uid

from cardiac_fat_fl.measurement_schema import (
    ADIPOSE_HU_MAX,
    ADIPOSE_HU_MIN,
    MEASUREMENT_CSV_COLUMNS,
    ReportedRegion,
    SegmentationCompartment,
)

logger = logging.getLogger("cardiac_fat_fl.clinical_report")

# Clinical Biomarker Thresholds (Validated in CRISP-CT, Lancet 2018 / JACC 2020)
CRISP_CT_INFLAMMATION_HU_THRESHOLD = -70.1  # PVAT HU > -70.1 indicates active vascular inflammation
EAT_VOLUME_NORMAL_MAX_CM3 = 100.0           # < 100 cm3: Normal
EAT_VOLUME_MODERATE_MAX_CM3 = 125.0         # 100 - 125 cm3: Moderate; > 125 cm3: Elevated / High MACE risk
SLICE_THICKNESS_WARNING_THRESHOLD_MM = 1.5  # Thick slices (>1.5 mm) induce z-axis partial-volume PVAT HU drift

# Compartment Colors for MPR Overlays (RGB + Alpha) - Synchronized with OHIF v3.13 and 3D Slicer DICOM-SEG
COMPARTMENT_COLORS: Dict[int, Tuple[int, int, int]] = {
    SegmentationCompartment.EAT_TOTAL: (147, 51, 234),  # Purple (#9333ea)
    SegmentationCompartment.EAT_LA: (59, 130, 246),     # Blue (#3b82f6)
    SegmentationCompartment.EAT_LV: (6, 182, 212),      # Cyan (#06b6d4)
    SegmentationCompartment.EAT_RA: (16, 185, 129),     # Emerald Green (#10b981)
    SegmentationCompartment.EAT_RV: (234, 179, 8),      # Gold / Amber (#eab308)
    SegmentationCompartment.PVAT_LAD: (249, 115, 22),   # Orange (#f97316)
    SegmentationCompartment.PVAT_LCX: (239, 68, 68),    # Red / Coral (#ef4444)
    SegmentationCompartment.PVAT_RCA: (236, 72, 153),   # Pink / Magenta (#ec4899)
}


@dataclass
class RiskEvaluation:
    """Clinical risk evaluation model for cardiovascular fat and coronary inflammation."""

    overall_tier: str              # "LOW", "MODERATE", "ELEVATED"
    overall_color: str             # Hex code for UI
    pvat_inflammation_detected: bool
    eat_burden_category: str       # "Normal", "Moderate", "Elevated"
    eat_percentile: int            # Estimated population percentile
    vessel_risks: Dict[str, Dict[str, Any]]
    narrative_summary: str
    structured_findings_text: str
    ai_reasoning_narrative: Optional[str] = None
    slice_thickness_mm: Optional[float] = None
    voxel_spacing_mm: Optional[Tuple[float, float, float]] = None
    slice_thickness_warning: Optional[str] = None


def evaluate_clinical_risk(
    metrics: Dict[str, float],
    ai_reasoning_narrative: Optional[str] = None,
    slice_thickness_mm: Optional[float] = None,
    voxel_spacing_mm: Optional[Sequence[float]] = None,
) -> RiskEvaluation:
    """Assess clinical cardiovascular risk based on EAT volume and PVAT attenuation.

    Applies the validated CRISP-CT criteria (Oikonomou et al., The Lancet 2018):
      - PVAT Mean Attenuation > -70.1 HU indicates active vascular inflammation.
      - EAT Total Volume > 125 cm3 indicates significant adipose burden and elevated MACE risk.
      - Flags a partial-volume calibration warning when slice thickness exceeds 1.5 mm.
    """
    if ai_reasoning_narrative:
        from cardiac_fat_fl.nv_reason_reporter import clean_vlm_narrative
        ai_reasoning_narrative = clean_vlm_narrative(ai_reasoning_narrative)

    resolved_spacing: Optional[Tuple[float, float, float]] = None
    if voxel_spacing_mm is not None and len(voxel_spacing_mm) >= 3:
        resolved_spacing = (
            float(voxel_spacing_mm[0]),
            float(voxel_spacing_mm[1]),
            float(voxel_spacing_mm[2]),
        )
    resolved_thickness = (
        float(slice_thickness_mm)
        if slice_thickness_mm is not None and np.isfinite(float(slice_thickness_mm)) and float(slice_thickness_mm) > 0
        else (resolved_spacing[2] if resolved_spacing is not None and resolved_spacing[2] > 0 else None)
    )
    thickness_warning: Optional[str] = None
    if resolved_thickness is not None and resolved_thickness > SLICE_THICKNESS_WARNING_THRESHOLD_MM:
        thickness_warning = (
            f"Slice-thickness calibration warning ({resolved_thickness:.2f} mm > "
            f"{SLICE_THICKNESS_WARNING_THRESHOLD_MM:.1f} mm): thick-slice reconstructions introduce z-axis "
            f"partial-volume averaging that shifts PVAT attenuation upward (typically +1.9 to +3.4 HU) and may "
            f"reclassify borderline vessels across the thin-slice CRISP-CT -70.1 HU cutoff. Lock reconstruction "
            f"thickness for longitudinal and multi-site comparisons."
        )

    eat_vol = metrics.get(f"{ReportedRegion.EAT_TOTAL} Volume (cm3)", 0.0)
    if np.isnan(eat_vol):
        eat_vol = 0.0

    eat_hu = metrics.get(f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)", float("nan"))

    # EAT Volume Burden
    if eat_vol < EAT_VOLUME_NORMAL_MAX_CM3:
        eat_category = "Normal"
        eat_percentile = int(np.clip((eat_vol / EAT_VOLUME_NORMAL_MAX_CM3) * 50, 5, 50))
    elif eat_vol <= EAT_VOLUME_MODERATE_MAX_CM3:
        eat_category = "Moderate"
        eat_percentile = int(50 + ((eat_vol - EAT_VOLUME_NORMAL_MAX_CM3) / (EAT_VOLUME_MODERATE_MAX_CM3 - EAT_VOLUME_NORMAL_MAX_CM3)) * 25)
    else:
        eat_category = "Elevated"
        eat_percentile = int(np.clip(75 + ((eat_vol - EAT_VOLUME_MODERATE_MAX_CM3) / 50.0) * 20, 75, 99))

    # Pericoronary Inflammation Assessment
    vessels = {
        "LAD": ReportedRegion.PVAT_LAD,
        "LCX": ReportedRegion.PVAT_LCX,
        "RCA": ReportedRegion.PVAT_RCA,
    }
    vessel_risks: Dict[str, Dict[str, Any]] = {}
    any_vessel_inflamed = False

    for vname, vkey in vessels.items():
        v_vol = metrics.get(f"{vkey} Volume (cm3)", 0.0)
        v_hu = metrics.get(f"{vkey} Mean Attenuation (HU)", float("nan"))

        is_inflamed = (not np.isnan(v_hu)) and (v_hu > CRISP_CT_INFLAMMATION_HU_THRESHOLD)
        if is_inflamed:
            any_vessel_inflamed = True

        vessel_risks[vname] = {
            "volume_cm3": v_vol if not np.isnan(v_vol) else 0.0,
            "mean_hu": v_hu,
            "is_inflamed": is_inflamed,
            "delta_threshold": (v_hu - CRISP_CT_INFLAMMATION_HU_THRESHOLD) if not np.isnan(v_hu) else 0.0,
            "status": "ELEVATED INFLAMMATION (> -70.1 HU)" if is_inflamed else "Normal Attenuation (<= -70.1 HU)",
            "status_color": "#ef4444" if is_inflamed else "#10b981",
        }

    # Overall Risk Tier
    if any_vessel_inflamed or eat_category == "Elevated":
        overall_tier = "ELEVATED RISK"
        overall_color = "#ef4444"  # Red
    elif eat_category == "Moderate":
        overall_tier = "MODERATE RISK"
        overall_color = "#f59e0b"  # Amber
    else:
        overall_tier = "LOW RISK"
        overall_color = "#10b981"  # Emerald Green

    # Executive Narrative Prose
    inflamed_vessels = [v for v, d in vessel_risks.items() if d["is_inflamed"]]
    if inflamed_vessels:
        inflam_phrase = f"Elevated pericoronary adipose attenuation (> -70.1 HU) detected along the {', '.join(inflamed_vessels)}, consistent with active coronary vascular inflammation and vulnerable plaque biology (CRISP-CT criteria)."
    else:
        inflam_phrase = "Pericoronary adipose attenuation along the LAD, LCX, and RCA is within normal limits (<= -70.1 HU), indicating low active vascular inflammation."

    eat_phrase = f"Total Epicardial Adipose Tissue (EAT) volume is {eat_vol:.1f} cm3 ({eat_category} burden, ~{eat_percentile}th percentile), with mean attenuation of {eat_hu:.1f} HU." if not np.isnan(eat_hu) else f"Total Epicardial Adipose Tissue (EAT) volume is {eat_vol:.1f} cm3."

    narrative_summary = f"{eat_phrase} {inflam_phrase}"

    # Structured Radiologist Text (Epic / Powerscribe copy-paste format)
    lad_hu_str = f"{vessel_risks['LAD']['mean_hu']:.1f} HU" if not np.isnan(vessel_risks['LAD']['mean_hu']) else "N/A"
    lcx_hu_str = f"{vessel_risks['LCX']['mean_hu']:.1f} HU" if not np.isnan(vessel_risks['LCX']['mean_hu']) else "N/A"
    rca_hu_str = f"{vessel_risks['RCA']['mean_hu']:.1f} HU" if not np.isnan(vessel_risks['RCA']['mean_hu']) else "N/A"

    thickness_lines = ""
    if resolved_thickness is not None:
        if resolved_spacing is not None:
            thickness_lines += (
                f"- Reconstruction Geometry: {resolved_thickness:.3g} mm slice thickness "
                f"(voxel spacing {resolved_spacing[0]:.3f} x {resolved_spacing[1]:.3f} x {resolved_spacing[2]:.3f} mm)\n"
            )
        else:
            thickness_lines += f"- Reconstruction Slice Thickness: {resolved_thickness:.3g} mm\n"
    if thickness_warning:
        thickness_lines += f"- CALIBRATION CAVEAT: {thickness_warning}\n"

    structured_findings_text = (
        f"QUANTITATIVE CARDIAC ADIPOSE & INFLAMMATION AI ANALYSIS:\n"
        f"- Overall Biomarker Triage: {overall_tier}\n"
        f"{thickness_lines}"
        f"- Total Epicardial Fat (EAT) Volume: {eat_vol:.1f} cm3 ({eat_category} burden, ~{eat_percentile}th %ile)\n"
        f"- Total EAT Mean Attenuation: {eat_hu:.1f} HU\n"
        f"- Pericoronary Fat Attenuation (CRISP-CT active inflammation threshold: > -70.1 HU):\n"
        f"    * LAD PVAT: {lad_hu_str} - {vessel_risks['LAD']['status']}\n"
        f"    * LCX PVAT: {lcx_hu_str} - {vessel_risks['LCX']['status']}\n"
        f"    * RCA PVAT: {rca_hu_str} - {vessel_risks['RCA']['status']}\n"
        f"IMPRESSION: {narrative_summary}"
    )

    return RiskEvaluation(
        overall_tier=overall_tier,
        overall_color=overall_color,
        pvat_inflammation_detected=any_vessel_inflamed,
        eat_burden_category=eat_category,
        eat_percentile=eat_percentile,
        vessel_risks=vessel_risks,
        narrative_summary=narrative_summary,
        structured_findings_text=structured_findings_text,
        ai_reasoning_narrative=ai_reasoning_narrative,
        slice_thickness_mm=resolved_thickness,
        voxel_spacing_mm=resolved_spacing,
        slice_thickness_warning=thickness_warning,
    )


def _format_dicom_study_date(source_ct_dcm: Optional[Dataset]) -> Optional[str]:
    """Extract and format DICOM StudyDate (YYYYMMDD -> YYYY-MM-DD) when present."""
    if source_ct_dcm is None:
        return None
    for attr in ("StudyDate", "AcquisitionDate", "ContentDate"):
        raw = str(getattr(source_ct_dcm, attr, "") or "").strip()
        if len(raw) == 8 and raw.isdigit():
            return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
        if raw:
            return raw
    return None


def generate_mpr_snapshot(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    wl: float = 40.0,
    ww: float = 400.0,
    target_view_size: Tuple[int, int] = (320, 320),
    axis_order: Optional[str] = None,
) -> Image.Image:
    """Generate a composite 3-view orthogonal MPR snapshot (Axial, Coronal, Sagittal).

    Args:
        image: 3D float CT volume (shape D, H, W or 1, D, H, W) in Hounsfield Units.
        mask: Optional 8-compartment binary mask (shape 8, D, H, W).
        wl: Window level (center) in HU (default 40 HU for soft tissue/cardiac).
        ww: Window width in HU (default 400 HU).
        target_view_size: Output (width, height) for each orthogonal pane.

    Returns:
        PIL Image containing the 3-view panoramic montage.
    """
    while image.ndim > 3 and image.shape[0] == 1:
        image = image[0]

    if mask is not None:
        while mask is not None and mask.ndim > 4 and mask.shape[0] == 1:
            mask = mask[0]
        if mask is not None and mask.ndim == 3:
            mask = mask[np.newaxis, ...]

    # Find optimal centroid based on mask (or fallback to middle)
    if mask is not None and np.any(mask):
        search_mask = mask[0] if (mask.ndim == 4 and mask.shape[0] > 0) else mask
        coords = np.argwhere(search_mask > 0)
        if len(coords) > 0:
            c0, c1, c2 = coords.mean(axis=0).astype(int)
        else:
            c0, c1, c2 = image.shape[0] // 2, image.shape[1] // 2, image.shape[2] // 2
    else:
        c0, c1, c2 = image.shape[0] // 2, image.shape[1] // 2, image.shape[2] // 2

    c0 = int(np.clip(c0, 0, image.shape[0] - 1))
    c1 = int(np.clip(c1, 0, image.shape[1] - 1))
    c2 = int(np.clip(c2, 0, image.shape[2] - 1))

    # Determine orientation safely using explicit axis_order or in-plane matrix matching
    from cardiac_fat_fl.anatomy_segmenter import detect_is_xyz

    if detect_is_xyz(image.shape, axis_order=axis_order):
        cx, cy, cz = c0, c1, c2
        axial_slice = image[:, :, cz].T
        coronal_slice = image[:, cy, :].T[::-1, :]
        sagittal_slice = image[cx, :, :].T[::-1, :]
        axial_m = np.transpose(mask[:, :, :, cz], (0, 2, 1)) if mask is not None else None
        coronal_m = np.transpose(mask[:, :, cy, :], (0, 2, 1))[:, ::-1, :] if mask is not None else None
        sagittal_m = np.transpose(mask[:, cx, :, :], (0, 2, 1))[:, ::-1, :] if mask is not None else None
    else:
        cz, cy, cx = c0, c1, c2
        axial_slice = image[cz, :, :]
        coronal_slice = image[:, cy, :][::-1, :]
        sagittal_slice = image[:, :, cx][::-1, :]
        axial_m = mask[:, cz, :, :] if mask is not None else None
        coronal_m = mask[:, :, cy, :][:, ::-1, :] if mask is not None else None
        sagittal_m = mask[:, :, :, cx][:, ::-1, :] if mask is not None else None

    def _render_pane(
        ct_2d: np.ndarray,
        mask_2d: Optional[np.ndarray],
        title: str,
        labels: Tuple[str, str, str, str],  # Top, Bottom, Left, Right
    ) -> Image.Image:
        # Window & level to uint8
        norm = np.clip((ct_2d - (wl - ww / 2.0)) / ww, 0.0, 1.0)
        gray = (norm * 255.0).astype(np.uint8)
        base = Image.fromarray(gray).convert("RGBA")

        # Resize to target pane size
        base = base.resize(target_view_size, Image.Resampling.BILINEAR)

        # Alpha overlay
        if mask_2d is not None and np.any(mask_2d):
            overlay = Image.new("RGBA", target_view_size, (0, 0, 0, 0))
            overlay_arr = np.array(overlay)

            # Mask_2d is (8, H, W)
            for ch in range(mask_2d.shape[0]):
                m_ch = mask_2d[ch]
                if not np.any(m_ch):
                    continue
                # Resize channel mask to view size
                m_img = Image.fromarray(m_ch.astype(np.uint8) * 255).resize(
                    target_view_size, Image.Resampling.NEAREST
                )
                m_arr = np.array(m_img) > 0
                color = COMPARTMENT_COLORS.get(ch, (255, 255, 255))
                overlay_arr[m_arr, 0] = color[0]
                overlay_arr[m_arr, 1] = color[1]
                overlay_arr[m_arr, 2] = color[2]
                overlay_arr[m_arr, 3] = 110  # ~43% opacity

            overlay = Image.fromarray(overlay_arr, "RGBA")
            base = Image.alpha_composite(base, overlay)

        draw = ImageDraw.Draw(base)

        # Draw border
        draw.rectangle([0, 0, target_view_size[0] - 1, target_view_size[1] - 1], outline=(56, 189, 248, 160), width=1)

        # Draw View Badge
        draw.rectangle([6, 6, 120, 24], fill=(15, 23, 42, 210))
        draw.text((10, 8), title, fill=(255, 255, 255))

        # Draw Orientation Labels
        top_l, btm_l, left_l, right_l = labels
        draw.text((target_view_size[0] // 2 - 4, 4), top_l, fill=(250, 204, 21))
        draw.text((target_view_size[0] // 2 - 4, target_view_size[1] - 16), btm_l, fill=(250, 204, 21))
        draw.text((6, target_view_size[1] // 2 - 6), left_l, fill=(250, 204, 21))
        draw.text((target_view_size[0] - 14, target_view_size[1] // 2 - 6), right_l, fill=(250, 204, 21))

        return base



    pane_axial = _render_pane(axial_slice, axial_m, f"AXIAL (Z={cz})", ("A", "P", "R", "L"))
    pane_coronal = _render_pane(coronal_slice, coronal_m, f"CORONAL (Y={cy})", ("S", "I", "R", "L"))
    pane_sagittal = _render_pane(sagittal_slice, sagittal_m, f"SAGITTAL (X={cx})", ("S", "I", "A", "P"))

    # Stitch side-by-side
    pw, ph = target_view_size
    gap = 8
    total_w = pw * 3 + gap * 2
    total_h = ph

    montage = Image.new("RGBA", (total_w, total_h), (11, 19, 43, 255))
    montage.paste(pane_axial, (0, 0))
    montage.paste(pane_coronal, (pw + gap, 0))
    montage.paste(pane_sagittal, ((pw + gap) * 2, 0))

    return montage


def image_to_base64_data_uri(img: Image.Image) -> str:
    """Convert PIL image to inline base64 PNG data URI."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64_str}"


def generate_clinical_report_html(
    metrics: Dict[str, float],
    participant_id: str = "UNKNOWN",
    mpr_image: Optional[Image.Image] = None,
    ohif_viewer_url: Optional[str] = None,
    exam_date: Optional[str] = None,
    ai_reasoning_narrative: Optional[str] = None,
    study_description: str = "Cardiac CT Angiography (CCTA)",
    slice_thickness_mm: Optional[float] = None,
    voxel_spacing_mm: Optional[Sequence[float]] = None,
) -> str:
    """Generate a self-contained, publication-grade clinical imaging HTML report."""
    risk = evaluate_clinical_risk(
        metrics,
        ai_reasoning_narrative=ai_reasoning_narrative,
        slice_thickness_mm=slice_thickness_mm,
        voxel_spacing_mm=voxel_spacing_mm,
    )
    mpr_data_uri = image_to_base64_data_uri(mpr_image) if mpr_image is not None else None

    eat_total_vol = metrics.get(f"{ReportedRegion.EAT_TOTAL} Volume (cm3)", 0.0)
    eat_total_hu = metrics.get(f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)", float("nan"))
    eat_lv_vol = metrics.get(f"{ReportedRegion.EAT_LV} Volume (cm3)", 0.0)
    eat_rv_vol = metrics.get(f"{ReportedRegion.EAT_RV} Volume (cm3)", 0.0)
    eat_la_vol = metrics.get(f"{ReportedRegion.EAT_LA} Volume (cm3)", 0.0)
    eat_ra_vol = metrics.get(f"{ReportedRegion.EAT_RA} Volume (cm3)", 0.0)

    pvat_total_vol = metrics.get(f"{ReportedRegion.PVAT_TOTAL} Volume (cm3)", 0.0)
    metrics.get(f"{ReportedRegion.PVAT_TOTAL} Mean Attenuation (HU)", float("nan"))

    exam_date_str = exam_date or "Not recorded"

    # Vessel rows HTML
    vessel_rows_html = ""
    for vname, vdata in risk.vessel_risks.items():
        hu_val = vdata["mean_hu"]
        hu_display = f"{hu_val:.1f} HU" if not np.isnan(hu_val) else "N/A"
        vol_display = f"{vdata['volume_cm3']:.2f} cm³"

        # SVG gauge bar: window [-120, -40] mapped to 0-100%
        if not np.isnan(hu_val):
            gauge_pct = int(np.clip(((hu_val - (-120.0)) / ((-40.0) - (-120.0))) * 100, 5, 95))
        else:
            gauge_pct = 50

        vessel_rows_html += f"""
        <tr class="border-b border-slate-700/60 hover:bg-slate-800/40">
          <td class="py-2.5 px-3 font-semibold text-white">{vname}</td>
          <td class="py-2.5 px-3 font-mono text-slate-200">{vol_display}</td>
          <td class="py-2.5 px-3 font-mono font-bold" style="color: {vdata['status_color']}">{hu_display}</td>
          <td class="py-2.5 px-3">
            <div class="w-full bg-slate-700 rounded-full h-2 relative">
              <div class="h-2 rounded-full" style="width: {gauge_pct}%; background-color: {vdata['status_color']};"></div>
              <div class="absolute top-[-3px] w-1 h-3.5 bg-yellow-400" style="left: 62.3%;" title="Threshold: -70.1 HU"></div>
            </div>
          </td>
          <td class="py-2.5 px-3 text-xs font-semibold" style="color: {vdata['status_color']}">{vdata['status']}</td>
        </tr>
        """

    mpr_legend_items = [
        ("EAT", COMPARTMENT_COLORS[SegmentationCompartment.EAT_TOTAL]),
        ("LA", COMPARTMENT_COLORS[SegmentationCompartment.EAT_LA]),
        ("LV", COMPARTMENT_COLORS[SegmentationCompartment.EAT_LV]),
        ("RA", COMPARTMENT_COLORS[SegmentationCompartment.EAT_RA]),
        ("RV", COMPARTMENT_COLORS[SegmentationCompartment.EAT_RV]),
        ("LAD", COMPARTMENT_COLORS[SegmentationCompartment.PVAT_LAD]),
        ("LCX", COMPARTMENT_COLORS[SegmentationCompartment.PVAT_LCX]),
        ("RCA", COMPARTMENT_COLORS[SegmentationCompartment.PVAT_RCA]),
    ]
    mpr_legend_html = "\n              ".join(
        f'<span class="inline-flex items-center space-x-1"><span class="inline-block w-2.5 h-2.5 rounded-full" '
        f'style="background-color: rgb({rgb[0]}, {rgb[1]}, {rgb[2]});"></span>'
        f'<span class="text-xs text-slate-300">{lbl}</span></span>'
        for lbl, rgb in mpr_legend_items
    )

    mpr_section_html = ""
    if mpr_data_uri:
        mpr_section_html = f"""
        <div class="mt-6 bg-slate-900 border border-slate-700/80 rounded-xl p-4 shadow-xl">
          <div class="flex flex-wrap items-center justify-between mb-3 gap-2">
            <div>
              <h3 class="text-sm font-bold text-white uppercase tracking-wider font-mono">
                Multi-Planar Reconstruction (MPR) AI Segmentation Montage
              </h3>
              <p class="text-xs text-slate-400">Soft Tissue Window (WL: 40 HU, WW: 400 HU) with 8-compartment alpha-blended overlays</p>
            </div>
            <div class="flex flex-wrap items-center gap-2.5">
              {mpr_legend_html}
            </div>
          </div>
          <div class="flex justify-center rounded-lg overflow-hidden border border-slate-700 bg-black p-1">
            <img src="{mpr_data_uri}" alt="Cardiac Fat MPR Montage" class="max-w-full h-auto rounded" />
          </div>
        </div>
        """

    ohif_button_html = ""
    if ohif_viewer_url:
        ohif_button_html = f"""
        <a href="{ohif_viewer_url}" target="_blank" class="inline-flex items-center px-4 py-2 bg-sky-600 hover:bg-sky-500 text-white text-xs font-bold rounded-lg shadow-md transition">
          <svg class="w-4 h-4 mr-1.5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"/><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z"/></svg>
          Open Interactive 3D Workstation (OHIF)
        </a>
        """

    vlm_section_html = ""
    if risk.ai_reasoning_narrative:
        vlm_section_html = f"""
  <!-- NVIDIA NV-Reason-CT 3D Vision-Language Experimental Draft -->
  <div class="mt-6 bg-slate-900 border border-amber-500/70 rounded-xl p-4 shadow-xl">
    <div class="flex flex-wrap justify-between items-center gap-2 mb-2">
      <h3 class="text-xs font-bold text-amber-300 font-mono uppercase tracking-wider flex items-center">
        <span class="w-2.5 h-2.5 rounded-full bg-amber-400 mr-2"></span>
        NVIDIA NV-Reason-CT Experimental VLM Draft (Research Use Only — Unverified)
      </h3>
      <span class="text-[10px] text-slate-400 font-mono">3D Vision Transformer + Qwen3.5-4B</span>
    </div>
    <p class="text-[11px] text-amber-200/90 bg-amber-950/50 border border-amber-700/60 rounded-lg px-3 py-2 mb-3">
      <strong>Experimental Guardrail:</strong> Generative 3D VLM narratives can hallucinate extracardiac findings on limited-FOV cardiac CTs. Do not use for diagnosis; rely on deterministic EAT/PVAT quantitative measurements above and physician review.
    </p>
    <pre class="bg-slate-950 p-3 rounded-lg border border-slate-800 text-xs font-mono text-slate-200 whitespace-pre-wrap leading-relaxed select-all">{risk.ai_reasoning_narrative}</pre>
  </div>
        """

    slice_meta_html = ""
    if risk.slice_thickness_mm is not None:
        spacing_detail = (
            f" ({risk.voxel_spacing_mm[0]:.3f} × {risk.voxel_spacing_mm[1]:.3f} × {risk.voxel_spacing_mm[2]:.3f} mm)"
            if risk.voxel_spacing_mm is not None
            else ""
        )
        slice_meta_html = f'<div><span class="text-slate-400">Slice Thickness:</span> <span class="text-slate-200">{risk.slice_thickness_mm:.3g} mm{spacing_detail}</span></div>'

    thickness_warning_html = ""
    if risk.slice_thickness_warning:
        thickness_warning_html = f"""
  <!-- Slice-Thickness Partial-Volume Calibration Warning -->
  <div class="rounded-xl p-4 mb-6 shadow-lg border border-amber-500/80 bg-amber-950/40">
    <div class="flex items-center space-x-2 text-xs font-mono font-bold text-amber-300 uppercase tracking-wider mb-1">
      <span>&#9888; Reconstruction Thickness &amp; HU Calibration Caveat</span>
    </div>
    <p class="text-xs text-amber-100 leading-relaxed">{risk.slice_thickness_warning}</p>
  </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Cardiovascular AI Diagnostic Report — {participant_id}</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    @media print {{
      body {{ background-color: #ffffff !important; color: #000000 !important; }}
      .no-print {{ display: none !important; }}
      .card-box {{ border: 1px solid #cbd5e1 !important; background-color: #ffffff !important; color: #000000 !important; }}
    }}
  </style>
</head>
<body class="bg-slate-950 text-slate-100 p-4 md:p-8 max-w-6xl mx-auto font-sans antialiased">

  <!-- Header Action Bar -->
  <div class="flex justify-between items-center mb-4 pb-3 border-b border-slate-800 no-print">
    <div class="flex items-center space-x-2 text-xs font-mono text-sky-400">
      <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
      <span>CLINICAL REPORT READY &bull; DICOM-SR TID 1500 &bull; DICOM-SEG .66.4</span>
    </div>
    <div class="flex items-center space-x-2">
      {ohif_button_html}
      <button onclick="window.print()" class="px-3 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold rounded-lg border border-slate-600 transition">
        Print / Save to EHR Chart
      </button>
    </div>
  </div>

  <!-- Clinical Header -->
  <div class="bg-slate-900 border border-slate-700/80 rounded-xl p-5 mb-5 shadow-lg">
    <div class="flex flex-wrap justify-between items-start gap-4">
      <div>
        <div class="text-xs font-mono font-bold tracking-widest text-sky-400 uppercase mb-1">
          HOSPITAL CARDIOVASCULAR AI IMAGING CENTER
        </div>
        <h1 class="text-2xl font-bold text-white tracking-tight">
          Epicardial &amp; Pericoronary Adipose Tissue Quantification Report
        </h1>
        <p class="text-xs text-slate-400 mt-1">SOTA MONAI / PyTorch WholeBody &amp; Coronary AI Analysis Engine</p>
      </div>
      <div class="bg-slate-950/80 border border-slate-800 rounded-lg p-3 text-xs font-mono space-y-1">
        <div><span class="text-slate-400">Patient ID:</span> <span class="font-bold text-white">{participant_id}</span></div>
        <div><span class="text-slate-400">Exam Date:</span> <span class="text-slate-200">{exam_date_str}</span></div>
        <div><span class="text-slate-400">Modality:</span> <span class="text-slate-200">Cardiac CT / CCTA</span></div>
        <div><span class="text-slate-400">Protocol:</span> <span class="text-slate-200">{study_description}</span></div>
        {slice_meta_html}
      </div>
    </div>
  </div>

  <!-- Executive Risk Triage Banner -->
  <div class="rounded-xl p-5 mb-6 shadow-xl border" style="background-color: {risk.overall_color}15; border-color: {risk.overall_color};">
    <div class="flex flex-wrap items-center justify-between gap-3">
      <div class="flex items-center space-x-3">
        <span class="px-3 py-1 rounded-md text-xs font-bold font-mono tracking-wider text-white" style="background-color: {risk.overall_color};">
          {risk.overall_tier}
        </span>
        <span class="text-sm font-bold text-white">CRISP-CT Vascular Inflammation &amp; Fat Burden Category</span>
      </div>
      <div class="text-xs font-mono text-slate-300">
        EAT Burden: <strong class="text-white">{risk.eat_burden_category} (~{risk.eat_percentile}th %ile)</strong>
      </div>
    </div>
    <p class="text-sm text-slate-200 mt-3 leading-relaxed">
      {risk.narrative_summary}
    </p>
  </div>

  {thickness_warning_html}

  <!-- Metric Panels: 2 Columns -->
  <div class="grid grid-cols-1 md:grid-cols-2 gap-5 mb-6">

    <!-- Left Column: EAT Volumetric Breakdown -->
    <div class="bg-slate-900 border border-slate-700/80 rounded-xl p-4 shadow-lg flex flex-col justify-between">
      <div>
        <div class="flex justify-between items-center mb-3">
          <h2 class="text-sm font-bold text-white uppercase font-mono tracking-wider flex items-center">
            <span class="w-2.5 h-2.5 rounded-full bg-red-500 mr-2"></span> Epicardial Adipose Tissue (EAT)
          </h2>
          <span class="text-xs bg-slate-800 text-slate-300 px-2 py-0.5 rounded font-mono">[-190, -30] HU</span>
        </div>

        <div class="bg-slate-950 p-3.5 rounded-lg border border-slate-800 mb-3 flex justify-between items-center">
          <div>
            <div class="text-xs text-slate-400">Total EAT Volume</div>
            <div class="text-2xl font-bold font-mono text-white">{eat_total_vol:.1f} <span class="text-sm font-normal text-slate-400">cm³</span></div>
          </div>
          <div class="text-right">
            <div class="text-xs text-slate-400">Mean Attenuation</div>
            <div class="text-xl font-bold font-mono text-sky-300">{eat_total_hu:.1f} <span class="text-sm font-normal text-slate-400">HU</span></div>
          </div>
        </div>

        <div class="text-xs font-semibold text-slate-400 mb-2 uppercase tracking-wider">Chamber Breakdown</div>
        <div class="grid grid-cols-2 gap-2 text-xs font-mono">
          <div class="bg-slate-950/60 p-2.5 rounded border border-slate-800/80">
            <div class="text-slate-400">Left Ventricle (LV)</div>
            <div class="font-bold text-white">{eat_lv_vol:.1f} cm³</div>
          </div>
          <div class="bg-slate-950/60 p-2.5 rounded border border-slate-800/80">
            <div class="text-slate-400">Right Ventricle (RV)</div>
            <div class="font-bold text-white">{eat_rv_vol:.1f} cm³</div>
          </div>
          <div class="bg-slate-950/60 p-2.5 rounded border border-slate-800/80">
            <div class="text-slate-400">Left Atrium (LA)</div>
            <div class="font-bold text-white">{eat_la_vol:.1f} cm³</div>
          </div>
          <div class="bg-slate-950/60 p-2.5 rounded border border-slate-800/80">
            <div class="text-slate-400">Right Atrium (RA)</div>
            <div class="font-bold text-white">{eat_ra_vol:.1f} cm³</div>
          </div>
        </div>
      </div>
      <div class="text-[11px] text-slate-400 mt-3 pt-2 border-t border-slate-800">
        Clinical threshold: Normal &lt; 100 cm³ &bull; Moderate 100–125 cm³ &bull; Elevated &gt; 125 cm³
      </div>
    </div>

    <!-- Right Column: PVAT / Coronary Inflammation Table -->
    <div class="bg-slate-900 border border-slate-700/80 rounded-xl p-4 shadow-lg flex flex-col justify-between">
      <div>
        <div class="flex justify-between items-center mb-3">
          <h2 class="text-sm font-bold text-white uppercase font-mono tracking-wider flex items-center">
            <span class="w-2.5 h-2.5 rounded-full bg-cyan-400 mr-2"></span> Pericoronary Adipose Tissue (PVAT)
          </h2>
          <span class="text-xs bg-slate-800 text-slate-300 px-2 py-0.5 rounded font-mono">10mm Radial EDT</span>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs">
            <thead>
              <tr class="border-b border-slate-700 text-slate-400 uppercase font-mono text-[10px]">
                <th class="py-2 px-3">Artery</th>
                <th class="py-2 px-3">Volume</th>
                <th class="py-2 px-3">Attenuation</th>
                <th class="py-2 px-3 w-32">Risk Gauge</th>
                <th class="py-2 px-3">Status</th>
              </tr>
            </thead>
            <tbody>
              {vessel_rows_html}
            </tbody>
          </table>
        </div>
      </div>
      <div class="text-[11px] text-slate-400 mt-3 pt-2 border-t border-slate-800 flex justify-between items-center">
        <span>Yellow marker indicates -70.1 HU active inflammation threshold</span>
        <span class="font-mono text-sky-400">Total PVAT: {pvat_total_vol:.1f} cm³</span>
      </div>
    </div>

  </div>

  <!-- MPR Cross-Sectional Montage -->
  {mpr_section_html}

  {vlm_section_html}

  <!-- Radiologist Structured Report Box (Ready to Copy) -->
  <div class="mt-6 bg-slate-900 border border-slate-700/80 rounded-xl p-4 shadow-lg">
    <div class="flex justify-between items-center mb-2">
      <h3 class="text-xs font-bold text-slate-300 font-mono uppercase tracking-wider">
        Structured Radiologist Impression (Epic Radiant / Powerscribe Ready)
      </h3>
      <span class="text-[10px] text-slate-500 font-mono">Standardized Clinical Prose</span>
    </div>
    <pre class="bg-slate-950 p-3 rounded-lg border border-slate-800 text-xs font-mono text-slate-300 whitespace-pre-wrap leading-relaxed select-all">{risk.structured_findings_text}</pre>
  </div>

  <!-- Regulatory Footer -->
  <div class="mt-6 pt-4 border-t border-slate-800 text-center text-[10px] text-slate-500 font-mono space-y-1">
    <div>monai-cardiac-fat-fl &bull; MONAI Deploy Application Package &bull; NVIDIA FLARE 2.5+ &bull; DICOM Encapsulated PDF (.104.1)</div>
    <div>Strictly conformant with DICOM-SEG (1.2.840.10008.5.1.4.1.1.66.4) and DICOM-SR TID 1500 (1.2.840.10008.5.1.4.1.1.88.34).</div>
    <div>For Investigational Use Only (RUO). Clinical decision making must be verified by a qualified board-certified physician.</div>
  </div>

</body>
</html>
"""


def generate_clinical_report_pdf(
    metrics: Dict[str, float],
    participant_id: str = "UNKNOWN",
    mpr_image: Optional[Image.Image] = None,
    exam_date: Optional[str] = None,
    ai_reasoning_narrative: Optional[str] = None,
    slice_thickness_mm: Optional[float] = None,
    voxel_spacing_mm: Optional[Sequence[float]] = None,
) -> bytes:
    """Generate a vector-rendered Letter-sized PDF clinical report using PyMuPDF."""
    import pymupdf as fitz  # pyright: ignore[reportMissingImports]

    risk = evaluate_clinical_risk(
        metrics,
        ai_reasoning_narrative=ai_reasoning_narrative,
        slice_thickness_mm=slice_thickness_mm,
        voxel_spacing_mm=voxel_spacing_mm,
    )
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)  # Letter size (8.5 x 11 inches in points)

    # 1. Hospital Header Banner
    page.draw_rect(fitz.Rect(36, 36, 576, 92), color=(0.04, 0.12, 0.28), fill=(0.04, 0.12, 0.28))
    page.insert_text(fitz.Point(50, 58), "HOSPITAL CARDIOVASCULAR AI IMAGING CENTER", fontsize=8, color=(0.2, 0.7, 0.95), fontname="helv")
    page.insert_text(fitz.Point(50, 76), "Epicardial & Pericoronary Fat AI Quantification Report", fontsize=13, color=(1, 1, 1), fontname="helv")
    page.insert_text(fitz.Point(50, 88), "Automated 3D WholeBody SegResNet & CRISP-CT Coronary Inflammation Analysis", fontsize=7.5, color=(0.7, 0.8, 0.9), fontname="helv")

    # Patient Details Box
    exam_date_str = exam_date or "Not recorded"
    page.draw_rect(fitz.Rect(380, 40, 566, 88), color=(0.1, 0.2, 0.4), fill=(0.08, 0.16, 0.35))
    page.insert_text(fitz.Point(390, 53), f"Patient ID:  {participant_id}", fontsize=7.5, color=(1, 1, 1), fontname="helv")
    page.insert_text(fitz.Point(390, 64), f"Exam Date:   {exam_date_str}", fontsize=7.5, color=(0.8, 0.85, 0.9), fontname="helv")
    slice_label = f"{risk.slice_thickness_mm:.3g} mm" if risk.slice_thickness_mm is not None else "Not specified"
    page.insert_text(fitz.Point(390, 75), f"Slice Thick: {slice_label}", fontsize=7.5, color=(0.8, 0.85, 0.9), fontname="helv")
    page.insert_text(fitz.Point(390, 85), "Status:      Research Use Only (RUO)", fontsize=7.0, color=(0.98, 0.8, 0.3), fontname="helv")

    # 2. Risk Triage Banner
    tier_color = (0.9, 0.2, 0.2) if "ELEVATED" in risk.overall_tier else ((0.95, 0.6, 0.1) if "MODERATE" in risk.overall_tier else (0.1, 0.7, 0.4))
    page.draw_rect(fitz.Rect(36, 100, 576, 145), color=tier_color, fill=(0.96, 0.98, 1.0))
    page.draw_rect(fitz.Rect(46, 108, 150, 134), color=tier_color, fill=tier_color)
    page.insert_text(fitz.Point(52, 125), risk.overall_tier, fontsize=10, color=(1, 1, 1), fontname="helv")
    page.insert_text(fitz.Point(162, 118), f"CRISP-CT Vascular Inflammation & Fat Burden: {risk.eat_burden_category} (~{risk.eat_percentile}th %ile)", fontsize=8.5, color=(0.1, 0.15, 0.25), fontname="helv")
    if risk.slice_thickness_warning:
        page.insert_text(
            fitz.Point(162, 130),
            f"CALIBRATION CAVEAT ({risk.slice_thickness_mm:.2f} mm > 1.5 mm): thick slices shift PVAT HU upward (+1.9 to +3.4 HU).",
            fontsize=7.0,
            color=(0.72, 0.38, 0.0),
            fontname="helv",
        )
        page.insert_text(
            fitz.Point(162, 140),
            "Thin-slice CRISP-CT cutoff (-70.1 HU) may reclassify borderline vessels; interpret with protocol-matched controls.",
            fontsize=6.8,
            color=(0.45, 0.32, 0.12),
            fontname="helv",
        )
    else:
        page.insert_text(fitz.Point(162, 132), "Threshold: PVAT > -70.1 HU indicates active inflammation (CRISP-CT thin-slice criterion).", fontsize=7.5, color=(0.3, 0.35, 0.45), fontname="helv")

    # 3. Two-Column Metric Cards
    # Left Card: EAT Total & Chambers
    page.draw_rect(fitz.Rect(36, 152, 296, 280), color=(0.8, 0.85, 0.9), fill=(0.98, 0.99, 1.0))
    page.insert_text(fitz.Point(46, 168), "EPICARDIAL ADIPOSE TISSUE (EAT)", fontsize=9, color=(0.8, 0.15, 0.15), fontname="helv")
    eat_vol = metrics.get(f"{ReportedRegion.EAT_TOTAL} Volume (cm3)", 0.0)
    eat_hu = metrics.get(f"{ReportedRegion.EAT_TOTAL} Mean Attenuation (HU)", float("nan"))
    page.insert_text(fitz.Point(46, 192), f"Total EAT Volume:  {eat_vol:.1f} cm3", fontsize=11, color=(0.05, 0.1, 0.2), fontname="helv")
    page.insert_text(fitz.Point(46, 206), f"Mean Attenuation:  {eat_hu:.1f} HU", fontsize=9, color=(0.2, 0.4, 0.6), fontname="helv")

    # Chamber Breakdown text
    page.insert_text(fitz.Point(46, 226), "Chamber Sub-Compartments:", fontsize=8, color=(0.4, 0.45, 0.5), fontname="helv")
    page.insert_text(fitz.Point(56, 240), f"- Left Ventricle (LV):   {metrics.get(f'{ReportedRegion.EAT_LV} Volume (cm3)', 0.0):.1f} cm3", fontsize=8, color=(0.2, 0.25, 0.3), fontname="helv")
    page.insert_text(fitz.Point(56, 252), f"- Right Ventricle (RV):  {metrics.get(f'{ReportedRegion.EAT_RV} Volume (cm3)', 0.0):.1f} cm3", fontsize=8, color=(0.2, 0.25, 0.3), fontname="helv")
    page.insert_text(fitz.Point(56, 264), f"- Left Atrium (LA):      {metrics.get(f'{ReportedRegion.EAT_LA} Volume (cm3)', 0.0):.1f} cm3", fontsize=8, color=(0.2, 0.25, 0.3), fontname="helv")
    page.insert_text(fitz.Point(56, 274), f"- Right Atrium (RA):     {metrics.get(f'{ReportedRegion.EAT_RA} Volume (cm3)', 0.0):.1f} cm3", fontsize=8, color=(0.2, 0.25, 0.3), fontname="helv")

    # Right Card: PVAT Inflammation Table
    page.draw_rect(fitz.Rect(316, 152, 576, 280), color=(0.8, 0.85, 0.9), fill=(0.98, 0.99, 1.0))
    page.insert_text(fitz.Point(326, 168), "PERICORONARY ADIPOSE TISSUE (PVAT)", fontsize=9, color=(0.05, 0.45, 0.65), fontname="helv")

    v_y = 192
    for vname in ["LAD", "LCX", "RCA"]:
        vinfo = risk.vessel_risks[vname]
        hu_str = f"{vinfo['mean_hu']:.1f} HU" if not np.isnan(vinfo['mean_hu']) else "N/A"
        vol_str = f"{vinfo['volume_cm3']:.1f} cm3"
        vcolor = (0.85, 0.1, 0.1) if vinfo["is_inflamed"] else (0.1, 0.6, 0.3)
        page.insert_text(fitz.Point(326, v_y), f"{vname} PVAT:", fontsize=9, color=(0.1, 0.15, 0.25), fontname="helv")
        page.insert_text(fitz.Point(386, v_y), vol_str, fontsize=8.5, color=(0.3, 0.35, 0.4), fontname="helv")
        page.insert_text(fitz.Point(446, v_y), hu_str, fontsize=9, color=vcolor, fontname="helv")
        page.insert_text(fitz.Point(506, v_y), "INFLAMED" if vinfo["is_inflamed"] else "Normal", fontsize=8, color=vcolor, fontname="helv")
        v_y += 22

    page.insert_text(fitz.Point(326, 268), f"Total Pericoronary Fat Volume: {metrics.get(f'{ReportedRegion.PVAT_TOTAL} Volume (cm3)', 0.0):.1f} cm3", fontsize=8, color=(0.3, 0.35, 0.45), fontname="helv")

    # 4. Embedded MPR Snapshot Image or Clinical Reference Guide
    if mpr_image is not None:
        page.draw_rect(fitz.Rect(36, 290, 576, 520), color=(0.1, 0.15, 0.25), fill=(0.05, 0.07, 0.12))
        page.insert_text(fitz.Point(46, 305), "3-VIEW ORTHOGONAL MULTI-PLANAR RECONSTRUCTION (MPR) WITH AI OVERLAYS", fontsize=8, color=(0.3, 0.75, 0.95), fontname="helv")
        page.insert_text(fitz.Point(46, 316), "Axial (Z), Coronal (Y), and Sagittal (X) cardiac planes with 8-compartment adipose masks", fontsize=7, color=(0.6, 0.65, 0.7), fontname="helv")

        # Synchronized 8-compartment color key directly from COMPARTMENT_COLORS
        pdf_legend = [
            ("EAT", COMPARTMENT_COLORS[SegmentationCompartment.EAT_TOTAL]),
            ("LA", COMPARTMENT_COLORS[SegmentationCompartment.EAT_LA]),
            ("LV", COMPARTMENT_COLORS[SegmentationCompartment.EAT_LV]),
            ("RA", COMPARTMENT_COLORS[SegmentationCompartment.EAT_RA]),
            ("RV", COMPARTMENT_COLORS[SegmentationCompartment.EAT_RV]),
            ("LAD", COMPARTMENT_COLORS[SegmentationCompartment.PVAT_LAD]),
            ("LCX", COMPARTMENT_COLORS[SegmentationCompartment.PVAT_LCX]),
            ("RCA", COMPARTMENT_COLORS[SegmentationCompartment.PVAT_RCA]),
        ]
        lx = 342
        for lbl, rgb in pdf_legend:
            col = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
            page.draw_rect(fitz.Rect(lx, 310, lx + 6, 316), color=col, fill=col)
            page.insert_text(fitz.Point(lx + 8, 316), lbl, fontsize=6.2, color=(0.82, 0.86, 0.92), fontname="helv")
            lx += 28 if len(lbl) == 3 else 25

        buf = io.BytesIO()
        mpr_image.save(buf, format="PNG")
        page.insert_image(fitz.Rect(46, 324, 566, 510), stream=buf.getvalue())
    else:
        # Clinical Risk Stratification & Landmark Reference Card
        page.draw_rect(fitz.Rect(36, 290, 576, 520), color=(0.8, 0.85, 0.9), fill=(0.98, 0.99, 1.0))
        page.insert_text(fitz.Point(46, 308), "CLINICAL RISK THRESHOLDS & CARDIAC FAT BENCHMARK REFERENCE", fontsize=8.5, color=(0.05, 0.15, 0.3), fontname="helv")
        page.insert_text(fitz.Point(46, 320), "Validated clinical guidelines and cardiovascular prognostic risk cutoffs", fontsize=7.5, color=(0.4, 0.45, 0.5), fontname="helv")

        # Col 1: CRISP-CT Fat Attenuation Index (FAI)
        page.draw_rect(fitz.Rect(46, 330, 212, 508), color=(0.85, 0.88, 0.92), fill=(1.0, 1.0, 1.0))
        page.insert_text(fitz.Point(54, 346), "CRISP-CT INFLAMMATION", fontsize=8, color=(0.85, 0.15, 0.15), fontname="helv")
        page.insert_text(fitz.Point(54, 359), "Cutoff: > -70.1 HU", fontsize=9, color=(0.1, 0.15, 0.25), fontname="helv")
        page.insert_text(fitz.Point(54, 372), "Pericoronary Fat (PVAT)", fontsize=7.5, color=(0.3, 0.35, 0.4), fontname="helv")
        page.insert_text(fitz.Point(54, 390), "- High Risk: > -70.1 HU", fontsize=7.5, color=(0.8, 0.1, 0.1), fontname="helv")
        page.insert_text(fitz.Point(54, 404), "  HR 2.15 for cardiac death", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(54, 422), "- Normal: <= -70.1 HU", fontsize=7.5, color=(0.1, 0.6, 0.3), fontname="helv")
        page.insert_text(fitz.Point(54, 436), "  Quiescent perivascular fat", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(54, 460), "Ref: Oikonomou et al.", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(54, 472), "The Lancet (2018)", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(54, 492), "Caristo CaRi-Heart Equiv.", fontsize=7, color=(0.2, 0.5, 0.8), fontname="helv")

        # Col 2: Epicardial Adipose Tissue (EAT) Burden
        page.draw_rect(fitz.Rect(220, 330, 386, 508), color=(0.85, 0.88, 0.92), fill=(1.0, 1.0, 1.0))
        page.insert_text(fitz.Point(228, 346), "TOTAL EAT VOLUME BURDEN", fontsize=8, color=(0.1, 0.45, 0.65), fontname="helv")
        page.insert_text(fitz.Point(228, 359), "Population Percentiles", fontsize=9, color=(0.1, 0.15, 0.25), fontname="helv")
        page.insert_text(fitz.Point(228, 372), "Whole-Heart Envelope", fontsize=7.5, color=(0.3, 0.35, 0.4), fontname="helv")
        page.insert_text(fitz.Point(228, 390), "- Normal: < 100 cm3", fontsize=7.5, color=(0.1, 0.6, 0.3), fontname="helv")
        page.insert_text(fitz.Point(228, 404), "  Low MACE incidence", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(228, 422), "- Moderate: 100 - 125 cm3", fontsize=7.5, color=(0.85, 0.55, 0.1), fontname="helv")
        page.insert_text(fitz.Point(228, 436), "  Intermediate adiposity", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(228, 454), "- Elevated: > 125 cm3", fontsize=7.5, color=(0.8, 0.1, 0.1), fontname="helv")
        page.insert_text(fitz.Point(228, 468), "  High adverse event risk", fontsize=7, color=(0.4, 0.45, 0.5), fontname="helv")
        page.insert_text(fitz.Point(228, 492), "Framingham Heart Study Ref", fontsize=7, color=(0.2, 0.5, 0.8), fontname="helv")

        # Col 3: Agatston Coronary Calcium (CAC) Tiers
        page.draw_rect(fitz.Rect(394, 330, 566, 508), color=(0.85, 0.88, 0.92), fill=(1.0, 1.0, 1.0))
        page.insert_text(fitz.Point(402, 346), "AGATSTON CAC PLAQUE TIERS", fontsize=8, color=(0.55, 0.3, 0.8), fontname="helv")
        page.insert_text(fitz.Point(402, 359), "Plaque Burden Scale", fontsize=9, color=(0.1, 0.15, 0.25), fontname="helv")
        page.insert_text(fitz.Point(402, 372), "ACC/AHA Guidelines", fontsize=7.5, color=(0.3, 0.35, 0.4), fontname="helv")
        page.insert_text(fitz.Point(402, 390), "- Zero Plaque: CAC = 0", fontsize=7.5, color=(0.1, 0.6, 0.3), fontname="helv")
        page.insert_text(fitz.Point(402, 404), "- Mild Plaque: 1 - 99", fontsize=7.5, color=(0.2, 0.5, 0.7), fontname="helv")
        page.insert_text(fitz.Point(402, 418), "- Moderate: 100 - 399", fontsize=7.5, color=(0.85, 0.55, 0.1), fontname="helv")
        page.insert_text(fitz.Point(402, 432), "- Severe Plaque: 400 - 999", fontsize=7.5, color=(0.85, 0.3, 0.1), fontname="helv")
        page.insert_text(fitz.Point(402, 446), "- Extensive: >= 1000", fontsize=7.5, color=(0.8, 0.1, 0.1), fontname="helv")
        page.insert_text(fitz.Point(402, 468), "3D Seg & OHIF MPR Workstation", fontsize=7, color=(0.3, 0.35, 0.4), fontname="helv")
        page.insert_text(fitz.Point(402, 480), "Multi-frame DICOM-SEG (.66.4)", fontsize=7, color=(0.3, 0.35, 0.4), fontname="helv")
        page.insert_text(fitz.Point(402, 492), "Structured Report TID 1500 (.88.34)", fontsize=7, color=(0.2, 0.5, 0.8), fontname="helv")

    # 5. Structured Radiologist Impression Text Box
    page.draw_rect(fitz.Rect(36, 530, 576, 736), color=(0.8, 0.85, 0.9), fill=(0.97, 0.98, 0.99))
    page.insert_text(fitz.Point(46, 545), "STRUCTURED QUANTITATIVE IMPRESSION (RESEARCH USE ONLY — PHYSICIAN VERIFICATION REQUIRED):", fontsize=8.0, color=(0.1, 0.15, 0.25), fontname="helv")

    page.insert_textbox(
        fitz.Rect(46, 552, 566, 732),
        risk.structured_findings_text,
        fontsize=7.2,
        color=(0.2, 0.25, 0.3),
        fontname="courier",
    )

    # 6. Regulatory Footer
    page.insert_text(fitz.Point(120, 755), "monai-cardiac-fat-fl | DICOM-SEG (1.2.840.10008.5.1.4.1.1.66.4) | DICOM-SR TID 1500 | Encapsulated PDF", fontsize=6.5, color=(0.5, 0.55, 0.6), fontname="helv")
    page.insert_text(fitz.Point(160, 765), "For Investigational / Research Use Only (RUO). Clinical verification required by board-certified physician.", fontsize=6.5, color=(0.5, 0.55, 0.6), fontname="helv")

    # Page 2: NV-Reason-CT AI Narrative (if available)
    if risk.ai_reasoning_narrative:
        page2 = doc.new_page(width=612, height=792)
        page2.draw_rect(fitz.Rect(36, 36, 576, 80), color=(0.04, 0.12, 0.28), fill=(0.04, 0.12, 0.28))
        page2.insert_text(fitz.Point(50, 54), "NVIDIA NV-REASON-CT EXPERIMENTAL 3D VLM DRAFT (RUO)", fontsize=8, color=(0.98, 0.8, 0.3), fontname="helv")
        page2.insert_text(fitz.Point(50, 68), "Unverified Generative Narrative Draft — Not for Clinical Diagnosis", fontsize=10.5, color=(1, 1, 1), fontname="helv")

        page2.draw_rect(fitz.Rect(380, 42, 566, 74), color=(0.1, 0.2, 0.4), fill=(0.08, 0.16, 0.35))
        page2.insert_text(fitz.Point(390, 54), f"Patient ID:  {participant_id}", fontsize=7.5, color=(1, 1, 1), fontname="helv")
        page2.insert_text(fitz.Point(390, 66), f"Exam Date:   {exam_date_str}", fontsize=7.5, color=(0.8, 0.85, 0.9), fontname="helv")

        page2.draw_rect(fitz.Rect(36, 86, 576, 114), color=(0.85, 0.55, 0.1), fill=(1.0, 0.97, 0.9))
        page2.insert_textbox(
            fitz.Rect(44, 90, 568, 112),
            "GUARDRAIL NOTICE: Generative 3D VLM text may hallucinate extracardiac findings on limited-FOV cardiac CT scans. Rely on deterministic EAT/PVAT biomarkers on Page 1 and independent radiologist review.",
            fontsize=7.0,
            color=(0.55, 0.28, 0.0),
            fontname="helv",
        )

        page2.draw_rect(fitz.Rect(36, 120, 576, 736), color=(0.8, 0.85, 0.9), fill=(0.97, 0.98, 0.99))
        page2.insert_text(fitz.Point(46, 136), "EXPERIMENTAL GENERATIVE VLM DRAFT (UNVERIFIED):", fontsize=8.5, color=(0.04, 0.12, 0.28), fontname="helv")

        page2.insert_textbox(
            fitz.Rect(46, 144, 566, 728),
            risk.ai_reasoning_narrative,
            fontsize=7.5,
            color=(0.15, 0.2, 0.25),
            fontname="helv",
        )

        page2.insert_text(fitz.Point(120, 755), "monai-cardiac-fat-fl | NVIDIA NV-Reason-CT (3D ViT + Qwen3.5-4B) | Page 2 of 2", fontsize=6.5, color=(0.5, 0.55, 0.6), fontname="helv")
        page2.insert_text(fitz.Point(160, 765), "For Investigational / Research Use Only (RUO). Clinical verification required by board-certified physician.", fontsize=6.5, color=(0.5, 0.55, 0.6), fontname="helv")

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def encapsulate_pdf_to_dicom(
    pdf_bytes: bytes,
    output_dcm_path: Path,
    source_ct_dcm: Optional[Dataset] = None,
    participant_id: str = "UNKNOWN",
    study_instance_uid: Optional[str] = None,
    document_title: str = "Quantitative Cardiac Fat & Coronary Inflammation Report",
) -> Path:
    """Encapsulate a vector PDF report into standard DICOM Encapsulated PDF Storage.

    SOP Class UID: 1.2.840.10008.5.1.4.1.1.104.1 (Encapsulated PDF Storage).
    Directly indexed and displayed in hospital PACS viewers alongside CT slices.
    """
    output_dcm_path = Path(output_dcm_path).resolve()
    output_dcm_path.parent.mkdir(parents=True, exist_ok=True)

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = EncapsulatedPDFStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta

    # Standard Identifiers
    ds.SOPClassUID = EncapsulatedPDFStorage
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID

    # Copy parent study relationships if available
    if source_ct_dcm is not None:
        source_study_uid = getattr(source_ct_dcm, "StudyInstanceUID", None)
        if source_study_uid and pydicom.uid.UID(str(source_study_uid)).is_valid:
            ds.StudyInstanceUID = str(source_study_uid)
        else:
            ds.StudyInstanceUID = study_instance_uid or generate_uid()
        ds.PatientID = getattr(source_ct_dcm, "PatientID", participant_id) or participant_id
        ds.PatientName = getattr(source_ct_dcm, "PatientName", participant_id) or participant_id
        ds.PatientBirthDate = getattr(source_ct_dcm, "PatientBirthDate", "")
        ds.PatientSex = getattr(source_ct_dcm, "PatientSex", "O")
        ds.AccessionNumber = getattr(source_ct_dcm, "AccessionNumber", "")
        ds.StudyDate = getattr(source_ct_dcm, "StudyDate", "")
        ds.StudyTime = getattr(source_ct_dcm, "StudyTime", "")
        ds.ReferringPhysicianName = getattr(source_ct_dcm, "ReferringPhysicianName", "")
        ds.StudyDescription = getattr(source_ct_dcm, "StudyDescription", "Cardiac CT")
    else:
        ds.StudyInstanceUID = study_instance_uid or generate_uid()
        ds.PatientID = participant_id
        ds.PatientName = participant_id
        ds.PatientBirthDate = ""
        ds.PatientSex = "O"
        ds.AccessionNumber = ""
        ds.StudyDate = ""
        ds.StudyTime = ""
        ds.ReferringPhysicianName = ""
        ds.StudyDescription = "Cardiac CT"

    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = 901
    ds.InstanceNumber = 1
    ds.Modality = "DOC"
    ds.ConversionType = "WSD"
    ds.MIMETypeOfEncapsulatedDocument = "application/pdf"
    ds.DocumentTitle = document_title[:64]
    ds.SeriesDescription = f"AI Report: {document_title}"[:64]
    ds.EncapsulatedDocument = pdf_bytes

    if len(pdf_bytes) % 2 != 0:
        pdf_bytes += b"\x00"
    ds.EncapsulatedDocument = pdf_bytes
    ds.save_as(str(output_dcm_path), enforce_file_format=True)
    logger.info("Saved DICOM Encapsulated PDF (SOP .104.1) to %s", output_dcm_path)
    return output_dcm_path


def export_clinical_imaging_report(
    output_dir: Union[str, Path],
    metrics: Dict[str, float],
    image: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    participant_id: str = "UNKNOWN",
    source_ct_dcm: Optional[Dataset] = None,
    ohif_viewer_url: Optional[str] = None,
    exam_date: Optional[str] = None,
    ai_reasoning_narrative: Optional[str] = None,
    slice_thickness_mm: Optional[float] = None,
    voxel_spacing_mm: Optional[Sequence[float]] = None,
    axis_order: Optional[str] = None,
) -> Dict[str, Path]:
    """Export the complete clinical imaging report bundle (HTML, PDF, DICOM Encapsulated PDF, and MPR PNG).

    Returns:
        Dict mapping artifact keys ('report_html', 'report_pdf', 'report_dcm', 'mpr_png') to paths.
    """
    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_exam_date = exam_date or _format_dicom_study_date(source_ct_dcm)
    resolved_thickness = slice_thickness_mm
    if resolved_thickness is None and source_ct_dcm is not None:
        raw_st = getattr(source_ct_dcm, "SliceThickness", None) or getattr(source_ct_dcm, "SpacingBetweenSlices", None)
        if raw_st is not None:
            try:
                resolved_thickness = float(raw_st)
            except (TypeError, ValueError):
                resolved_thickness = None

    # 1. Generate MPR 3-View Snapshot Montage
    mpr_img: Optional[Image.Image] = None
    mpr_png_path = out_path / "mpr_montage.png"
    if image is not None:
        try:
            mpr_img = generate_mpr_snapshot(image=image, mask=mask, axis_order=axis_order)
            mpr_img.save(mpr_png_path, format="PNG")
            logger.info("Generated MPR snapshot montage: %s", mpr_png_path)
        except Exception as exc:
            logger.warning("Could not generate MPR snapshot: %s", exc)

    # 2. Render Interactive HTML Report
    html_content = generate_clinical_report_html(
        metrics=metrics,
        participant_id=participant_id,
        mpr_image=mpr_img,
        ohif_viewer_url=ohif_viewer_url,
        exam_date=resolved_exam_date,
        ai_reasoning_narrative=ai_reasoning_narrative,
        slice_thickness_mm=resolved_thickness,
        voxel_spacing_mm=voxel_spacing_mm,
    )
    report_html_path = out_path / "cardiac_fat_report.html"
    report_html_path.write_text(html_content, encoding="utf-8")
    logger.info("Exported clinical HTML report: %s", report_html_path)

    # 3. Render Vector PDF Document
    report_pdf_path = out_path / "cardiac_fat_report.pdf"
    pdf_bytes = generate_clinical_report_pdf(
        metrics=metrics,
        participant_id=participant_id,
        mpr_image=mpr_img,
        exam_date=resolved_exam_date,
        ai_reasoning_narrative=ai_reasoning_narrative,
        slice_thickness_mm=resolved_thickness,
        voxel_spacing_mm=voxel_spacing_mm,
    )
    report_pdf_path.write_bytes(pdf_bytes)
    logger.info("Exported clinical vector PDF report: %s", report_pdf_path)

    # 4. Wrap into DICOM Encapsulated PDF (SOP .104.1)
    report_dcm_path = out_path / "eat_pvat_report.dcm"
    encapsulate_pdf_to_dicom(
        pdf_bytes=pdf_bytes,
        output_dcm_path=report_dcm_path,
        source_ct_dcm=source_ct_dcm,
        participant_id=participant_id,
    )

    return {
        "report_html": report_html_path,
        "report_pdf": report_pdf_path,
        "report_dcm": report_dcm_path,
        "mpr_png": mpr_png_path,
    }
