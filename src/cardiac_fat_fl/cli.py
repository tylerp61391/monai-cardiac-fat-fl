"""Command Line Interface for Cardiac Fat Quantification and Federated Learning.

Provides end-to-end processing, anatomy segmentation, EAT/PVAT mask computation,
CSV export, and federated training routines matching the MGH CardiacFatQuant specification.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union, cast

import typer
from rich.console import Console
from rich.table import Table

from cardiac_fat_fl.measurement_schema import (
    DEFAULT_PVAT_RADIAL_DISTANCE_MM,
    MEASUREMENT_CSV_COLUMNS,
    validate_measurement_dataframe,
)

if TYPE_CHECKING:
    import pandas as pd

app = typer.Typer(
    name="cardiac-fat-fl",
    help="MONAI, FLARE & OHIF pipeline for Epicardial and Pericoronary Adipose Tissue (EAT/PVAT) quantification from cardiac CT.",
    add_completion=False,
)
console = Console()


_WORKER_CACHE: dict = {}


def _process_one_participant(task: Tuple[Any, ...], preloaded_ct=None) -> dict:
    """Worker function to process a single participant scan."""
    import numpy as np
    from cardiac_fat_fl.anatomy_segmenter import UnifiedAnatomySegmenter
    from cardiac_fat_fl.io_metatensor import (
        read_nrrd_as_metatensor,
        write_coronary_sulci_seg_nrrd,
        write_eat_pvat_seg_nrrd,
        write_monai_wholebody_ct_segmentation_seg_nrrd,
    )
    from cardiac_fat_fl.transforms import ComputeEatPvatMasksd, QuantifyAdiposeMetricsd

    pid, scan_path, save_seg, save_intermediate, pvat_radius, model_path, source_dir, *extra = task
    chamber_backend = str(extra[0]) if extra else "monai"
    try:
        meta_ct = preloaded_ct if preloaded_ct is not None else read_nrrd_as_metatensor(scan_path)
        data_dict = {
            "image": meta_ct,
            "participant_id": pid,
        }
        cache_key = (float(pvat_radius), str(model_path) if model_path is not None else "", chamber_backend)
        if cache_key not in _WORKER_CACHE:
            mask_tx = ComputeEatPvatMasksd(
                keys=["image"],
                pvat_radial_distance_mm=pvat_radius,
            )
            mask_tx._segmenter = UnifiedAnatomySegmenter(
                model_path=model_path,
                backend="onnx" if model_path is not None and str(model_path).endswith(".onnx") else "auto",
                chamber_backend=chamber_backend,
            )
            quant_tx = QuantifyAdiposeMetricsd(keys=["image"])
            _WORKER_CACHE[cache_key] = (mask_tx, quant_tx)
        mask_transform, quant_transform = _WORKER_CACHE[cache_key]

        # Step 1: Compute 8-compartment EAT/PVAT masks
        data_dict = mask_transform(data_dict)
        seg_mask_8ch = data_dict["pred"]
        anatomy = data_dict.get("anatomy_masks")

        if scan_path.is_dir():
            if scan_path.parent.name == pid and (scan_path.parent != source_dir or scan_path.name != pid):
                participant_dir = scan_path.parent
            else:
                participant_dir = scan_path
        else:
            participant_dir = scan_path.parent

        ref_header = meta_ct.meta.get("nrrd_header")
        spacing = tuple(meta_ct.meta.get("spacing", (1.0, 1.0, 1.0)))
        origin = tuple(meta_ct.meta.get("origin", (0.0, 0.0, 0.0))) if "origin" in meta_ct.meta else None

        # Save eat_pvat.seg.nrrd in participant directory if requested
        if save_seg:
            seg_path = participant_dir / "eat_pvat.seg.nrrd"
            write_eat_pvat_seg_nrrd(
                seg_data=seg_mask_8ch,
                output_path=seg_path,
                reference_header=ref_header,
                spacing=spacing,
                origin=origin,
            )

        # Save MGH-compatible intermediate masks if requested
        if save_intermediate and anatomy is not None:
            # 1. heart.seg.nrrd (pericardial sac binary mask)
            heart_path = participant_dir / "heart.seg.nrrd"
            write_eat_pvat_seg_nrrd(
                seg_data=anatomy.pericardium.astype(np.uint8),
                output_path=heart_path,
                reference_header=ref_header,
                spacing=spacing,
                origin=origin,
            )

            # 2. totalsegmentator_1-5mm_masks.seg.nrrd (multi-label chamber & vessel mask)
            # 2. monai_wholebody_ct_segmentation_1-5mm_masks.seg.nrrd (strictly neural network anatomy)
            tot_seg = np.zeros_like(anatomy.pericardium, dtype=np.uint16)
            if anatomy.aorta is not None:
                tot_seg[anatomy.aorta] = 7
            if anatomy.pulmonary_artery is not None:
                tot_seg[anatomy.pulmonary_artery] = 49
            if anatomy.myocardium is not None:
                tot_seg[anatomy.myocardium] = 44
            tot_seg[anatomy.la] = 45
            tot_seg[anatomy.lv] = 46
            tot_seg[anatomy.ra] = 47
            tot_seg[anatomy.rv] = 48

            if chamber_backend in ("nvsegment", "nvsegment_ctmr", "vista3d"):
                tot_filename = "nv_segment_ctmr_masks.seg.nrrd"
            elif chamber_backend == "totalsegmentator":
                tot_filename = "totalsegmentator_1-5mm_masks.seg.nrrd"
            else:
                tot_filename = "monai_wholebody_ct_segmentation_1-5mm_masks.seg.nrrd"

            monai_tot_path = participant_dir / tot_filename
            write_monai_wholebody_ct_segmentation_seg_nrrd(
                seg_data=tot_seg,
                output_path=monai_tot_path,
                reference_header=ref_header,
                spacing=spacing,
                origin=origin,
            )

            # 3. Optional coronary_sulci.seg.nrrd (derived geometric sulci seeds)
            sulci_seg = np.zeros_like(anatomy.pericardium, dtype=np.uint16)
            if anatomy.lad is not None:
                sulci_seg[anatomy.lad] = 1
            if anatomy.lcx is not None:
                sulci_seg[anatomy.lcx] = 2
            if anatomy.rca is not None:
                sulci_seg[anatomy.rca] = 3
            if np.any(sulci_seg > 0):
                write_coronary_sulci_seg_nrrd(
                    seg_data=sulci_seg,
                    output_path=participant_dir / "coronary_sulci.seg.nrrd",
                    reference_header=ref_header,
                    spacing=spacing,
                    origin=origin,
                )

        # Step 2: Quantify volumes and mean attenuation
        data_dict = quant_transform(data_dict)
        from cardiac_fat_fl.provenance import build_participant_provenance

        prov = build_participant_provenance(
            participant_id=pid,
            scan_path=scan_path,
            meta=meta_ct.meta if hasattr(meta_ct, "meta") else {},
            spacing=spacing,
        )
        return {"status": "ok", "participant_id": pid, "metrics": data_dict["metrics"], "provenance": prov}
    except Exception as exc:
        return {"status": "error", "participant_id": pid, "error": str(exc)}


def _display_preview(df: pd.DataFrame) -> None:
    """Render preview table of quantified adipose metrics."""
    table = Table(title="Cardiac Fat Quantification Summary (Preview)")
    table.add_column("Participant ID", justify="left", style="cyan")
    table.add_column("EAT Total (cm3)", justify="right")
    table.add_column("EAT Total HU", justify="right")
    table.add_column("PVAT Total (cm3)", justify="right")
    table.add_column("PVAT Total HU", justify="right")

    for _, row in df.head(5).iterrows():
        table.add_row(
            str(row["participant_id"]),
            f"{row['EAT Total Volume (cm3)']:.2f}",
            f"{row['EAT Total Mean Attenuation (HU)']:.1f}",
            f"{row['PVAT Total Volume (cm3)']:.2f}",
            f"{row['PVAT Total Mean Attenuation (HU)']:.1f}",
        )
    console.print(table)


@app.command("quantify")
def quantify(
    source_dir: Path = typer.Argument(
        ...,
        help="Root directory containing participant subfolders (source_dir/<participant_id>/scan.nrrd).",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directory to save the aggregate CSV. Defaults to source_dir.",
    ),
    save_seg: bool = typer.Option(
        True,
        "--save-seg/--no-save-seg",
        help="Whether to write `eat_pvat.seg.nrrd` inside each participant directory.",
    ),
    save_intermediate: bool = typer.Option(
        False,
        "--save-intermediate/--no-save-intermediate",
        help="Save intermediate masks: `heart.seg.nrrd` and `monai_wholebody_ct_segmentation_1-5mm_masks.seg.nrrd`.",
    ),
    csv_filename: str = typer.Option(
        "cardiac_fat_measurements.csv",
        "--csv-filename",
        "-c",
        help="Filename for the exported measurements CSV.",
    ),
    pvat_radius: float = typer.Option(
        DEFAULT_PVAT_RADIAL_DISTANCE_MM,
        "--pvat-radius",
        "-r",
        help="Radial dilation distance in mm for pericoronary adipose tissue (PVAT).",
    ),
    model_path: Optional[Path] = typer.Option(
        None,
        "--model-path",
        "-m",
        help="Optional path to PyTorch or ONNX model weights for anatomy segmentation.",
    ),
    chamber_backend: str = typer.Option(
        "monai",
        "--chamber-backend",
        "-cb",
        help="Cardiac chamber segmentation engine: 'monai' (SegResNet 1.5mm), 'nvsegment_ctmr' (NV-Segment-CTMR VISTA-3D 4-chamber), or 'totalsegmentator' (Task253 nnU-Net v1 or licensed v2 heartchambers_highres).",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        "-n",
        help="Optional maximum number of participants to process (useful for large cohorts).",
    ),
    workers: int = typer.Option(
        0,
        "--workers",
        "-w",
        help="Number of parallel worker processes. Default 0 (auto-detect safe concurrency based on host CPU, RAM, and GPU). Set > 0 for manual override.",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume execution by skipping participant IDs already recorded in destination CSV.",
    ),
    mode: str = typer.Option(
        "research",
        "--mode",
        help="Pipeline execution mode: 'research' (enforces de-identification & pseudonyms) or 'clinical' (preserves patient identity for EHR/PACS).",
    ),
) -> None:
    """Execute end-to-end quantification across participants in source_dir."""
    import pandas as pd
    from cardiac_fat_fl.anatomy_segmenter import UnifiedAnatomySegmenter, validate_chamber_backend
    from cardiac_fat_fl.discovery import discover_participants

    try:
        chamber_backend = validate_chamber_backend(chamber_backend)
    except ValueError as exc:
        console.print(f"[bold red]Invalid --chamber-backend:[/bold red] {exc}")
        raise typer.Exit(code=1)
    from cardiac_fat_fl.hardware import (
        detect_hardware,
        display_hardware_summary,
        validate_worker_concurrency,
    )
    from cardiac_fat_fl.io_metatensor import read_nrrd_as_metatensor
    from cardiac_fat_fl.transforms import ComputeEatPvatMasksd, QuantifyAdiposeMetricsd

    console.print(f"[bold cyan]Scanning directory:[/bold cyan] {source_dir}")

    # Step 0: Dynamic hardware inspection and safe concurrency sizing
    profile = detect_hardware()
    display_hardware_summary(profile, console=console)

    if workers <= 0:
        actual_workers = profile.recommended_workers
        console.print(f"[bold green]Auto-configured safe worker concurrency: {actual_workers} worker(s)[/bold green]")
    else:
        actual_workers = validate_worker_concurrency(workers, profile)
        if actual_workers < workers:
            console.print(
                f"[bold yellow]Safety Throttle:[/bold yellow] Requested {workers} workers exceeds host safe memory budget "
                f"({profile.available_ram_gb:.1f} GB available). Throttling safely to {actual_workers} worker(s) "
                f"to prevent system freeze or out-of-memory crash."
            )
        else:
            console.print(f"[cyan]Using requested concurrency: {actual_workers} worker(s)[/cyan]")

    participants = discover_participants(source_dir)
    if not participants:
        console.print("[yellow]No participant scans found. Ensure layout is source_dir/<id>/scan.nrrd or contains DICOM series[/yellow]")
        raise typer.Exit(code=1)

    if limit is not None and limit > 0:
        participants = participants[:limit]
        console.print(f"[green]Processing limited subset of {len(participants)} participant(s).[/green]")
    else:
        console.print(f"[green]Discovered {len(participants)} participant(s) to process.[/green]")

    out_root = output_dir if output_dir is not None else source_dir
    out_root.mkdir(parents=True, exist_ok=True)
    csv_dest = out_root / csv_filename

    # Handle resume logic
    existing_rows: List[dict] = []
    completed_pids = set()
    if resume and csv_dest.exists():
        try:
            df_existing = pd.read_csv(csv_dest)
            if "participant_id" in df_existing.columns:
                completed_pids = set(df_existing["participant_id"].astype(str))
                existing_rows = df_existing.to_dict("records")
                console.print(f"[cyan]Found existing measurements CSV with {len(completed_pids)} participant(s). Resuming...[/cyan]")
        except Exception as e:
            console.print(f"[yellow]Could not read existing CSV for resume: {e}. Starting fresh.[/yellow]")

    if completed_pids:
        remaining_participants = [p for p in participants if str(p[0]) not in completed_pids]
        console.print(f"[green]{len(completed_pids)} participant(s) already completed. {len(remaining_participants)} remaining to process.[/green]")
    else:
        remaining_participants = participants

    def _flush_csv(all_rows: List[dict]) -> pd.DataFrame:
        df_out = pd.DataFrame(all_rows)
        for col in MEASUREMENT_CSV_COLUMNS:
            if col not in df_out.columns:
                df_out[col] = float("nan")
        df_out = cast(pd.DataFrame, df_out[MEASUREMENT_CSV_COLUMNS])
        df_out.to_csv(csv_dest, index=False)
        return df_out

    if not remaining_participants:
        console.print(f"[bold green]All {len(participants)} participant(s) are already quantified in {csv_dest}.[/bold green]")
        df_final = _flush_csv(existing_rows)
        validate_measurement_dataframe(df_final)
        _display_preview(df_final)
        return

    tasks = [
        (pid, scan_path, save_seg, save_intermediate, pvat_radius, model_path, source_dir, chamber_backend)
        for pid, scan_path in remaining_participants
    ]

    all_rows = list(existing_rows)
    provenance_records: List[Dict[str, Any]] = []
    total_remaining = len(tasks)

    if actual_workers <= 1:
        with console.status("[bold green]Processing cardiac scans..."):
            for idx, task in enumerate(tasks, start=1):
                pid = task[0]
                console.print(f"[{idx}/{total_remaining}] Processing: [bold]{pid}[/bold]")
                res = _process_one_participant(task)
                if res["status"] == "ok":
                    all_rows.append(res["metrics"])
                    if "provenance" in res:
                        provenance_records.append(res["provenance"])
                    if idx % 5 == 0:
                        _flush_csv(all_rows)
                else:
                    console.print(f"  [red]Failed {pid}: {res.get('error')}[/red]")
    elif profile.has_cuda:
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        console.print(
            f"[bold cyan]Launching GPU pipeline with {actual_workers} asynchronous DICOM I/O pre-fetch threads...[/bold cyan]"
        )
        # Pre-warm GPU models once in main process before streaming
        _warm_key = (float(pvat_radius), str(model_path) if model_path is not None else "", chamber_backend)
        if _warm_key not in _WORKER_CACHE:
            mask_tx = ComputeEatPvatMasksd(keys=["image"], pvat_radial_distance_mm=pvat_radius)
            mask_tx._segmenter = UnifiedAnatomySegmenter(
                model_path=model_path,
                backend="onnx" if model_path is not None and str(model_path).endswith(".onnx") else "auto",
                chamber_backend=chamber_backend,
            )
            _WORKER_CACHE[_warm_key] = (mask_tx, QuantifyAdiposeMetricsd(keys=["image"]))

        max_prefetch = max(2, actual_workers * 2)
        with ThreadPoolExecutor(max_workers=actual_workers) as io_pool:
            pending_queue = deque()
            task_iter = iter(tasks)
            for _ in range(min(max_prefetch, total_remaining)):
                t = next(task_iter)
                pending_queue.append((t, io_pool.submit(read_nrrd_as_metatensor, t[1])))

            completed_count = 0
            while pending_queue:
                cur_task, io_future = pending_queue.popleft()
                nxt = next(task_iter, None)
                if nxt is not None:
                    pending_queue.append((nxt, io_pool.submit(read_nrrd_as_metatensor, nxt[1])))

                completed_count += 1
                pid = cur_task[0]
                try:
                    preloaded = io_future.result()
                    res = _process_one_participant(cur_task, preloaded_ct=preloaded)
                    if res["status"] == "ok":
                        all_rows.append(res["metrics"])
                        if "provenance" in res:
                            provenance_records.append(res["provenance"])
                        eat_vol = res["metrics"].get("EAT Total Volume (cm3)", 0.0)
                        pvat_vol = res["metrics"].get("PVAT Total Volume (cm3)", 0.0)
                        console.print(
                            f"[{completed_count}/{total_remaining}] Completed: [bold]{pid}[/bold] "
                            f"(EAT: {eat_vol:.1f} cm3, PVAT: {pvat_vol:.1f} cm3)",
                            highlight=False,
                        )
                    else:
                        console.print(f"[{completed_count}/{total_remaining}] [red]Failed {pid}: {res.get('error')}[/red]")
                except Exception as exc:
                    console.print(f"[{completed_count}/{total_remaining}] [red]Exception {pid}: {exc}[/red]")

                if completed_count % 10 == 0:
                    _flush_csv(all_rows)
    else:
        console.print(f"[bold cyan]Launching parallel processing with {actual_workers} workers...[/bold cyan]")
        with ProcessPoolExecutor(max_workers=actual_workers) as executor:
            future_to_pid = {
                executor.submit(_process_one_participant, task): task[0]
                for task in tasks
            }
            completed_count = 0
            for future in as_completed(future_to_pid):
                completed_count += 1
                pid = future_to_pid[future]
                try:
                    res = future.result()
                    if res["status"] == "ok":
                        all_rows.append(res["metrics"])
                        if "provenance" in res:
                            provenance_records.append(res["provenance"])
                        eat_vol = res["metrics"].get("EAT Total Volume (cm3)", 0.0)
                        pvat_vol = res["metrics"].get("PVAT Total Volume (cm3)", 0.0)
                        console.print(f"[{completed_count}/{total_remaining}] Completed: [bold]{pid}[/bold] (EAT: {eat_vol:.1f} cm3, PVAT: {pvat_vol:.1f} cm3)")
                    else:
                        console.print(f"[{completed_count}/{total_remaining}] [red]Failed {pid}: {res.get('error')}[/red]")
                except Exception as exc:
                    console.print(f"[{completed_count}/{total_remaining}] [red]Exception {pid}: {exc}[/red]")

                if completed_count % 10 == 0:
                    _flush_csv(all_rows)

    df_final = _flush_csv(all_rows)
    validate_measurement_dataframe(df_final)
    console.print(f"[bold green]Successfully finalized {len(df_final)} participant measurement(s):[/bold green] {csv_dest}")
    try:
        from cardiac_fat_fl.provenance import build_run_manifest, write_run_manifest

        manifest = build_run_manifest(
            source_dir=source_dir,
            output_csv=csv_dest,
            chamber_backend=chamber_backend,
            pvat_radial_distance_mm=pvat_radius,
            mode=mode,
            save_seg=save_seg,
            save_intermediate=save_intermediate,
            participants=provenance_records,
            model_path=model_path,
            known_sha256=KNOWN_MODEL_SHA256,
        )
        manifest_path = write_run_manifest(manifest, csv_dest.with_name("run_manifest.json"))
        console.print(f"[dim]Provenance manifest saved:[/dim] {manifest_path}")
    except Exception as exc:
        console.print(f"[yellow]Warning: Could not write provenance manifest: {exc}[/yellow]")
    _display_preview(df_final)


@app.command("federated-train")
def federated_train(
    data_dir: Path = typer.Option(
        ...,
        "--data-dir",
        "-d",
        help="Path to directory containing participant scans.",
        exists=True,
        file_okay=False,
    ),
    rounds: int = typer.Option(1, "--rounds", "-r", help="Number of simulated federated training rounds."),
    fedprox_mu: float = typer.Option(0.01, "--mu", help="FedProx proximal parameter mu."),
    fed_bn: bool = typer.Option(True, "--fed-bn/--no-fed-bn", help="Enable FedBN local norm retention."),
) -> None:
    """Run a local federated client training simulation."""
    from cardiac_fat_fl.fl_client_algo import CardiacFatClientAlgo

    console.print(f"[bold cyan]Initializing CardiacFatClientAlgo on:[/bold cyan] {data_dir}")
    client = CardiacFatClientAlgo(
        data_dir=data_dir,
        fedprox_mu=fedprox_mu,
        fed_bn=fed_bn,
    )
    client.initialize()

    from monai.fl.utils.exchange_object import ExchangeObject

    for r in range(1, rounds + 1):
        console.print(f"[bold green]Round {r}/{rounds}: Starting local training...[/bold green]")
        client.train(ExchangeObject())
        weights_obj = client.get_weights()
        num_tensors = len(weights_obj.weights) if weights_obj.weights else 0
        console.print(f"Round {r}: Extracted {num_tensors} weight tensors (FedBN={fed_bn}).")

        eval_obj = client.evaluate(ExchangeObject())
        console.print(f"Round {r} Eval Metrics: {eval_obj.metrics}")

    console.print("[bold green]Federated client training step completed successfully.[/bold green]")


@app.command("federated-stats")
def federated_stats(
    csv_path: Path = typer.Option(
        "cardiac_fat_measurements.csv",
        "--csv-path",
        "-c",
        help="Path to cardiac_fat_measurements.csv file.",
        exists=True,
    )
) -> None:
    """Execute federated statistics extraction across local measurements CSV."""
    from cardiac_fat_fl.fl_stats_executor import CardiacFatStatsExecutor

    executor = CardiacFatStatsExecutor(csv_path=csv_path)
    res = executor.compute_local_stats()
    console.print(f"[bold green]Federated Cohort Statistics (N={res['participant_count']}):[/bold green]")
    for metric_name, details in res.get("metrics", {}).items():
        if details["count"] > 0:
            console.print(f"  • {metric_name}: Mean={details['mean']:.2f}, Std={details['std']:.2f}, Range=[{details['min']:.1f}, {details['max']:.1f}]")


@app.command("federated-simulate")
def federated_simulate(
    job_dir: Optional[Path] = typer.Option(
        None,
        "--job-dir",
        "-j",
        help="Path to NVIDIA FLARE job package directory (default: jobs/cardiac_fat_fl).",
    ),
    n_clients: int = typer.Option(
        2,
        "--n-clients",
        "-n",
        help="Number of simulated hospital client sites.",
    ),
    threads: int = typer.Option(
        2,
        "--threads",
        "-t",
        help="Number of concurrent simulator execution threads.",
    ),
    rounds: Optional[int] = typer.Option(
        None,
        "--rounds",
        "-r",
        help="Override number of federated aggregation rounds.",
    ),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        "-w",
        help="Directory to save simulation run logs, consensus checkpoints, and artifacts.",
    ),
    gpu: Optional[str] = typer.Option(
        None,
        "--gpu",
        help="GPU device IDs (e.g. '0' or '0,1') or None for CPU.",
    ),
) -> None:
    """Execute a turnkey NVIDIA FLARE 2.5+ multi-hospital federated simulation."""
    from cardiac_fat_fl.federated_simulator import run_federated_simulation

    console.print("[bold cyan]══════════════════════════════════════════════════════════════════[/bold cyan]")
    console.print("[bold green]  NVIDIA FLARE 2.5+ SOTA Federated Learning Simulator[/bold green]")
    console.print("[bold cyan]══════════════════════════════════════════════════════════════════[/bold cyan]")
    console.print(f"  • [bold]Clients (Hospital Sites):[/bold] {n_clients}")
    console.print(f"  • [bold]Parallel Threads:[/bold] {threads}")
    console.print(f"  • [bold]Rounds Override:[/bold] {rounds if rounds is not None else 'Job Default'}")
    console.print(f"  • [bold]Job Directory:[/bold] {job_dir or 'jobs/cardiac_fat_fl'}")
    if gpu:
        console.print(f"  • [bold]GPU Devices:[/bold] {gpu}")
    console.print("[dim]Launching simulated multi-site distillation (FedProx + FedBN)...[/dim]\n")

    res = run_federated_simulation(
        job_dir=job_dir,
        workspace=workspace,
        n_clients=n_clients,
        threads=threads,
        num_rounds=rounds,
        gpu=gpu,
    )

    if res.get("success"):
        console.print("\n[bold green]✓ Federated Simulation Completed Successfully![/bold green]")
        console.print(f"  • [bold]Status:[/bold] {res.get('status')}")
        console.print(f"  • [bold]Workspace:[/bold] {res.get('workspace')}")
        if res.get("persisted_models"):
            console.print(f"  • [bold]Persisted Consensus Checkpoints:[/bold] {', '.join(res['persisted_models'])}")
    else:
        console.print(f"\n[bold red]✗ Federated Simulation Failed with Exit Code {res.get('exit_code')}[/bold red]")
        sys.exit(res.get("exit_code", 1))


@app.command("compare-models")
def compare_models(
    scan_path: Path = typer.Argument(
        ...,
        help="Path to CT volume file (.nrrd, .nii.gz) or participant DICOM series directory.",
        exists=True,
        resolve_path=True,
    ),
    onnx_seg_model: Path = typer.Option(
        Path("models/deepheartseg_heart.onnx"),
        "--onnx-model",
        help="Path to converted DeepHeartSeg ONNX segmentation model.",
    ),
    onnx_loc_model: Path = typer.Option(
        Path("models/deepheartseg_loc.onnx"),
        "--loc-model",
        help="Path to converted DeepHeartSeg ONNX localization model.",
    ),
) -> None:
    """Run side-by-side comparison between Modernized pipeline and frozen foundational DeepHeartSeg ONNX model."""
    import numpy as np
    from cardiac_fat_fl.anatomy_segmenter import UnifiedAnatomySegmenter
    from cardiac_fat_fl.io_metatensor import read_nrrd_as_metatensor
    from cardiac_fat_fl.measurement_schema import REPORTED_REGIONS
    from cardiac_fat_fl.transforms import ComputeEatPvatMasksd, QuantifyAdiposeMetricsd

    console.print(f"[bold cyan]Running Equivalency Comparison on:[/bold cyan] {scan_path.name}")

    meta_ct = read_nrrd_as_metatensor(scan_path)
    ct_arr = meta_ct.detach().cpu().numpy()
    while ct_arr.ndim > 3:
        ct_arr = ct_arr[0]
    spacing = tuple(meta_ct.meta.get("spacing", (1.0, 1.0, 1.0)))

    mask_tx = ComputeEatPvatMasksd(keys=["image"])
    quant_tx = QuantifyAdiposeMetricsd(keys=["image"])

    # 1. Run Modernized Heuristic Pipeline
    seg_heur = UnifiedAnatomySegmenter(backend="heuristic")
    anat_heur = seg_heur.segment(ct_arr, spacing=spacing)
    res_heur = quant_tx(mask_tx({"image": meta_ct, "anatomy": anat_heur, "participant_id": "Modern"}))["metrics"]

    # 2. Run DeepHeartSeg ONNX Pipeline
    seg_onnx = UnifiedAnatomySegmenter(
        model_path=onnx_seg_model,
        loc_model_path=onnx_loc_model,
        backend="onnx",
    )
    anat_onnx = seg_onnx.segment(ct_arr, spacing=spacing)
    res_onnx = quant_tx(mask_tx({"image": meta_ct, "anatomy": anat_onnx, "participant_id": "ONNX_Foundational"}))["metrics"]

    # Calculate Dice overlap of Pericardium
    inter = np.sum(anat_heur.pericardium & anat_onnx.pericardium)
    dice = (2.0 * inter) / (np.sum(anat_heur.pericardium) + np.sum(anat_onnx.pericardium))

    table = Table(title=f"Clinical Equivalency Analysis (Pericardium Dice: {dice*100:.2f}%)")
    table.add_column("Anatomical Region", style="cyan", justify="left")
    table.add_column("Modern Vol (cm3)", justify="right")
    table.add_column("ONNX Vol (cm3)", justify="right")
    table.add_column("Vol Diff (cm3)", justify="right")
    table.add_column("Modern HU", justify="right")
    table.add_column("ONNX HU", justify="right")
    table.add_column("HU Delta", justify="right")

    for region in REPORTED_REGIONS:
        reg = region.value
        v_h = res_heur[f"{reg} Volume (cm3)"]
        v_o = res_onnx[f"{reg} Volume (cm3)"]
        hu_h = res_heur[f"{reg} Mean Attenuation (HU)"]
        hu_o = res_onnx[f"{reg} Mean Attenuation (HU)"]
        v_diff = abs(v_h - v_o)
        hu_delta = abs(hu_h - hu_o) if not np.isnan(hu_h) and not np.isnan(hu_o) else np.nan

        table.add_row(
            reg,
            f"{v_h:.2f}",
            f"{v_o:.2f}",
            f"{v_diff:.2f}",
            f"{hu_h:.1f}" if not np.isnan(hu_h) else "NaN",
            f"{hu_o:.1f}" if not np.isnan(hu_o) else "NaN",
            f"{hu_delta:.2f}" if not np.isnan(hu_delta) else "-",
        )

    console.print(table)


@app.command("view")
def view_sample(
    sample_dir: Path = typer.Argument(
        ...,
        help="Path to participant directory containing scan and eat_pvat.seg.nrrd.",
        exists=True,
        resolve_path=True,
    ),
    port: int = typer.Option(8000, "--port", "-p", help="Port for the local web viewer."),
    export_only: bool = typer.Option(False, "--export-only", help="Export DICOM & DICOM-SEG without running server."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not open web browser automatically."),
) -> None:
    """Launch the OHIF-compatible interactive viewer for a participant sample."""
    from cardiac_fat_fl.ohif_viewer import launch_viewer

    launch_viewer(
        sample_dir=sample_dir,
        port=port,
        open_browser=not no_browser,
        export_only=export_only,
    )


@app.command("export-ohif")
def export_ohif_cmd(
    sample_dir: Path = typer.Argument(
        ...,
        help="Path to participant directory containing scan and eat_pvat.seg.nrrd.",
        exists=True,
        resolve_path=True,
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Output directory for OHIF DICOM and DICOM-SEG files.",
    ),
) -> None:
    """Export a participant sample into OHIF-compliant DICOM CT series and DICOM-SEG."""
    from cardiac_fat_fl.ohif_exporter import export_sample_to_ohif

    dest = export_sample_to_ohif(sample_dir=sample_dir, output_dir=output_dir)
    console.print(f"[bold green]Successfully exported OHIF package to:[/bold green] {dest}")


@app.command("hardware")
def hardware_info() -> None:
    """Inspect host CPUs, RAM, and CUDA GPUs to display safe concurrency recommendations."""
    from cardiac_fat_fl.hardware import detect_hardware, display_hardware_summary

    profile = detect_hardware()
    display_hardware_summary(profile, console=console)



KNOWN_MODEL_SHA256: dict[str, str] = {
    "deepheartseg_heart.onnx": "4015c53fa3fcdaa8b93e9d528f2410b8d34cdba07286e69b4f09a6e3c9644553",
    "deepheartseg_loc.onnx": "94fbafee767d872f3fb0bae364d5922387963034bf59f75e8ea5971ba0306c93",
    "wholeBody_ct_segmentation/models/model.pt": "80b429fb4b080df11c9ed0b0bdaa8a615ff083921bb213a512cf285afbc4e3fe",
    "wholeBody_ct_segmentation/models/model_lowres.pt": "c3ab55eb979785fdcb30690872c210bbeee73d79a170c32fdaa1eca117779f90",
    "nv_segment_ct/vista3d_pretrained_model/model.pt": "c92bab26d00b4a5d89fa8a383900cdeb88302fd318e5e816df0bbec7106d9a1b",
    "nv_segment_ctmr/vista3d_pretrained_model/model.pt": "6c6d86a48a7a9d377ddb41d663d487cfedd6456df3b828ecd931e5cba5e71f99",
    "totalseg_v1_cardiac/Task253_TotalSegmentator_part3_cardiac_1139subj/nnUNetTrainerV2_ep4000_nomirror__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model": "6fcd6e711a6eeb2241590a3f51b52fc96479cc75807b59ca6de0eb4fb506d944",
    "federated/FL_global_model.pt": "e606fabbc0df835fd739582adde5854483e7916b8309785345bd4cd60ceeeeb3",
}


def _verify_model_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Compute and verify SHA-256 checksum of a model file."""
    import hashlib

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest().lower() == expected_sha256.lower()


@app.command("download-models")
def download_models_cmd(
    repo_tag: str = typer.Option(
        "v1.0.0",
        "--tag",
        "-t",
        help="Release tag version to fetch models from.",
    ),
    repo_url: str = typer.Option(
        "https://github.com/tylerp61391/monai-cardiac-fat-fl",
        "--repo",
        "-r",
        help="GitHub repository URL.",
    ),
    output_dir: Path = typer.Option(
        Path("models"),
        "--output-dir",
        "-o",
        help="Destination directory for downloaded ONNX models.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Re-download and overwrite existing ONNX files.",
    ),
    skip_verify: bool = typer.Option(
        False,
        "--skip-verify",
        help="Skip SHA-256 integrity verification against known release digests.",
    ),
    include_wholebody: bool = typer.Option(
        False,
        "--include-wholebody",
        "-w",
        help="Download and verify official NVIDIA NGC / MONAI Model Zoo wholeBody_ct_segmentation bundle.",
    ),
    include_nvsegment: bool = typer.Option(
        False,
        "--include-nvsegment",
        help="Download and verify NVIDIA-MedTech NV-Segment-CTMR (VISTA-3D 4-chamber) foundation model from Hugging Face.",
    ),
    include_totalseg: bool = typer.Option(
        False,
        "--include-totalseg",
        help="Download and verify official TotalSegmentator v1 Task253 cardiac checkpoint (nnU-Net).",
    ),
    include_nvreason: bool = typer.Option(
        False,
        "--include-nvreason",
        help="Download and verify NVIDIA NV-Reason-CT 3D Vision-Language model (Qwen3.5-4B + 3D ViT) from Hugging Face.",
    ),
    nvreason_dir: Optional[Path] = typer.Option(
        None,
        "--nvreason-dir",
        help="Destination directory for NV-Reason-CT model weights (defaults to $NV_REASON_MODEL_DIR or <output-dir>/NV-Reason-CT).",
    ),
    include_all: bool = typer.Option(
        False,
        "--include-all",
        "-a",
        help="Download and verify all supported model tracks (DeepHeartSeg ONNX, NGC WholeBody, NV-Segment, TotalSeg).",
    ),
) -> None:
    """Download validated DeepHeartSeg ONNX models from GitHub Release assets."""
    import urllib.request
    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TextColumn,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    models = ["deepheartseg_heart.onnx", "deepheartseg_loc.onnx"]
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = repo_url.rstrip("/") + f"/releases/download/{repo_tag}"

    for model_name in models:
        target = output_dir / model_name
        expected_hash = KNOWN_MODEL_SHA256.get(model_name)
        if target.exists() and not force:
            if not skip_verify and expected_hash:
                if _verify_model_file_sha256(target, expected_hash):
                    console.print(f"[green]Model already present and verified:[/green] {target} [dim](SHA-256 valid)[/dim]")
                else:
                    console.print(f"[bold red]Warning: Integrity mismatch for existing model:[/bold red] {target}. Use --force to re-download.")
            else:
                console.print(f"[green]Model already present:[/green] {target} (use --force to re-download)")
            continue

        url = f"{base_url}/{model_name}"
        console.print(f"[cyan]Downloading {model_name} from:[/cyan] {url}")
        try:
            with Progress(
                TextColumn("[bold blue]{task.fields[filename]}", justify="right"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task_id = progress.add_task("download", filename=model_name, total=None)

                def reporthook(block_num: int, block_size: int, total_size: int) -> None:
                    if total_size > 0:
                        progress.update(task_id, total=total_size, completed=block_num * block_size)

                urllib.request.urlretrieve(url, str(target), reporthook=reporthook)  # nosec B310

            if not skip_verify and expected_hash:
                if _verify_model_file_sha256(target, expected_hash):
                    console.print(f"[bold green]Integrity verified:[/bold green] {model_name} SHA-256 checksum matches release digest.")
                else:
                    console.print(f"[bold red]Security Error: Checksum mismatch for {model_name}![/bold red]")
                    target.unlink(missing_ok=True)
                    raise typer.Exit(code=1)

            console.print(f"[bold green]Successfully saved:[/bold green] {target}")
        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[yellow]Could not download {model_name} from {url}: {e}[/yellow]")
            console.print("[dim]Note: Ensure release assets are published or specify custom --repo / --tag.[/dim]")

    # Verify or download NVIDIA NGC / MONAI Model Zoo wholeBody_ct_segmentation bundle
    wb_target = output_dir / "wholeBody_ct_segmentation" / "models" / "model.pt"
    wb_hash = KNOWN_MODEL_SHA256["wholeBody_ct_segmentation/models/model.pt"]

    if include_wholebody or include_all:
        if wb_target.exists() and not force:
            if not skip_verify:
                if _verify_model_file_sha256(wb_target, wb_hash):
                    console.print(f"[green]NGC WholeBody model already present and verified:[/green] {wb_target} [dim](SHA-256 valid)[/dim]")
                else:
                    console.print(f"[bold red]Warning: Integrity mismatch for NGC WholeBody model:[/bold red] {wb_target}. Use --force to re-download.")
            else:
                console.print(f"[green]NGC WholeBody model already present:[/green] {wb_target}")
        else:
            console.print("[cyan]Downloading wholeBody_ct_segmentation from MONAI Model Zoo...[/cyan]")
            try:
                import monai.bundle
                download_fn = getattr(monai.bundle, "download")
                try:
                    download_fn(
                        name="wholeBody_ct_segmentation",
                        bundle_dir=output_dir,
                        source="github",
                    )
                except Exception:
                    download_fn(
                        name="wholeBody_ct_segmentation",
                        bundle_dir=output_dir,
                        source="monaihosting",
                    )
                if not skip_verify and wb_target.exists():
                    if _verify_model_file_sha256(wb_target, wb_hash):
                        console.print("[bold green]Integrity verified:[/bold green] wholeBody_ct_segmentation model.pt SHA-256 matches official release digest.")
                    else:
                        console.print("[bold red]Security Error: Checksum mismatch for wholeBody_ct_segmentation model.pt![/bold red]")
                        wb_target.unlink(missing_ok=True)
                        raise typer.Exit(code=1)
                console.print(f"[bold green]Successfully installed MONAI WholeBody bundle to:[/bold green] {output_dir / 'wholeBody_ct_segmentation'}")
            except typer.Exit:
                raise
            except Exception as e:
                console.print(f"[yellow]Could not download wholeBody_ct_segmentation bundle: {e}[/yellow]")
    elif wb_target.exists():
        if not skip_verify:
            if _verify_model_file_sha256(wb_target, wb_hash):
                console.print(f"[green]NGC WholeBody model present and verified:[/green] {wb_target} [dim](SHA-256 valid)[/dim]")
            else:
                console.print(f"[bold red]Warning: Integrity mismatch for NGC WholeBody model:[/bold red] {wb_target}.")

            wb_low_target = output_dir / "wholeBody_ct_segmentation" / "models" / "model_lowres.pt"
            wb_low_hash = KNOWN_MODEL_SHA256.get("wholeBody_ct_segmentation/models/model_lowres.pt")
            if wb_low_target.exists() and wb_low_hash:
                if _verify_model_file_sha256(wb_low_target, wb_low_hash):
                    console.print(f"[green]NGC WholeBody low-res model verified:[/green] {wb_low_target} [dim](SHA-256 valid)[/dim]")
                else:
                    console.print(f"[bold red]Warning: Integrity mismatch for NGC WholeBody low-res model:[/bold red] {wb_low_target}.")

    # 3. NVIDIA-MedTech NV-Segment-CTMR 4-Chamber Foundation Model (VISTA-3D)
    nv_ctmr_target = output_dir / "nv_segment_ctmr" / "vista3d_pretrained_model" / "model.pt"
    nv_ctmr_hash = KNOWN_MODEL_SHA256["nv_segment_ctmr/vista3d_pretrained_model/model.pt"]

    if include_nvsegment or include_all:
        try:
            from huggingface_hub import snapshot_download

            if not nv_ctmr_target.exists() or force:
                console.print("[cyan]Downloading nvidia/NV-Segment-CTMR from Hugging Face...[/cyan]")
                snapshot_download(repo_id="nvidia/NV-Segment-CTMR", local_dir=str(output_dir / "nv_segment_ctmr"))  # nosec B615
        except Exception as exc:
            console.print(f"[yellow]Could not download NV-Segment-CTMR model from Hugging Face: {exc}[/yellow]")

    if nv_ctmr_target.exists():
        if not skip_verify and _verify_model_file_sha256(nv_ctmr_target, nv_ctmr_hash):
            console.print(f"[green]NV-Segment-CTMR model verified:[/green] {nv_ctmr_target} [dim](SHA-256 valid)[/dim]")
        elif not skip_verify:
            console.print(f"[bold red]Warning: Integrity mismatch for NV-Segment-CTMR:[/bold red] {nv_ctmr_target}.")

    # 4. TotalSegmentator v1 Manuscript Checkpoint (Task253 nnU-Net)
    ts_rel = "totalseg_v1_cardiac/Task253_TotalSegmentator_part3_cardiac_1139subj/nnUNetTrainerV2_ep4000_nomirror__nnUNetPlansv2.1/fold_0/model_final_checkpoint.model"
    ts_target = output_dir / ts_rel
    ts_hash = KNOWN_MODEL_SHA256[ts_rel]

    if (include_totalseg or include_all) and (not ts_target.exists() or force):
        console.print("[cyan]Downloading TotalSegmentator Task253 cardiac checkpoint (v1.5.6-weights)...[/cyan]")
        import zipfile
        ts_zip_url = "https://github.com/wasserth/TotalSegmentator/releases/download/v1.5.6-weights/Task253_TotalSegmentator_part3_cardiac_1139subj.zip"
        ts_zip_path = output_dir / "totalseg_v1_cardiac" / "Task253.zip"
        ts_zip_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(ts_zip_url, str(ts_zip_path))  # nosec B310
            with zipfile.ZipFile(ts_zip_path, "r") as zf:
                zf.extractall(output_dir / "totalseg_v1_cardiac")
            ts_zip_path.unlink(missing_ok=True)
            console.print(f"[bold green]Installed TotalSegmentator Task253 checkpoint to:[/bold green] {output_dir / 'totalseg_v1_cardiac'}")
        except Exception as exc:
            console.print(f"[yellow]Could not download TotalSegmentator weights: {exc}[/yellow]")

    if ts_target.exists():
        if not skip_verify and _verify_model_file_sha256(ts_target, ts_hash):
            console.print(f"[green]TotalSegmentator Task253 cardiac model verified:[/green] {ts_target} [dim](SHA-256 valid)[/dim]")
        elif not skip_verify:
            console.print(f"[bold red]Warning: Integrity mismatch for TotalSegmentator model:[/bold red] {ts_target}.")

    # 5. NVIDIA NV-Reason-CT 3D Vision-Language Foundation Model (Experimental / RUO)
    resolved_nvreason_dir = (
        nvreason_dir.expanduser()
        if nvreason_dir is not None
        else Path(os.environ.get("NV_REASON_MODEL_DIR", str(output_dir / "NV-Reason-CT"))).expanduser()
    )
    if include_nvreason:
        console.print(f"[cyan]Downloading nvidia/NV-Reason-CT to {resolved_nvreason_dir}...[/cyan]")
        try:
            from huggingface_hub import snapshot_download
            resolved_nvreason_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id="nvidia/NV-Reason-CT", local_dir=str(resolved_nvreason_dir))  # nosec B615
            console.print(f"[bold green]Successfully installed NV-Reason-CT to:[/bold green] {resolved_nvreason_dir}")
        except Exception as exc:
            console.print(f"[yellow]Could not download NV-Reason-CT from Hugging Face: {exc}[/yellow]")
    elif (resolved_nvreason_dir / "model.safetensors").exists():
        console.print(f"[green]NVIDIA NV-Reason-CT model present:[/green] {resolved_nvreason_dir / 'model.safetensors'} [dim]({(resolved_nvreason_dir / 'model.safetensors').stat().st_size / 1e9:.2f} GB)[/dim]")

    # 6. Federated consensus checkpoint
    fl_target = output_dir / "federated" / "FL_global_model.pt"
    fl_hash = KNOWN_MODEL_SHA256["federated/FL_global_model.pt"]
    if fl_target.exists():
        if not skip_verify and _verify_model_file_sha256(fl_target, fl_hash):
            console.print(f"[green]Federated consensus global model verified:[/green] {fl_target} [dim](SHA-256 valid)[/dim]")




@app.command("push")
def push_pacs(
    target_path: Path = typer.Argument(
        ...,
        help="Path to participant directory, ohif_export directory, or eat_pvat_seg.dcm file to push to PACS.",
        exists=True,
    ),
    url: Optional[str] = typer.Option(
        None,
        "--url",
        "-u",
        help="Target DICOMweb STOW-RS URL (e.g., http://localhost:8042/dicom-web/studies or http://localhost:8042/instances).",
    ),
    host: Optional[str] = typer.Option(
        None,
        "--host",
        "-h",
        help="Target PACS hostname or IP address for DIMSE C-STORE (e.g., 192.168.1.50).",
    ),
    port: int = typer.Option(
        104,
        "--port",
        "-p",
        help="Target PACS port for DIMSE C-STORE (common: 104, 4242, 11112).",
    ),
    called_aet: str = typer.Option(
        "ANY-SCP",
        "--called-aet",
        help="Target PACS Application Entity Title (AET).",
    ),
    calling_aet: str = typer.Option(
        "CARDIAC_FAT_FL",
        "--calling-aet",
        help="Local Application Entity Title (AET).",
    ),
    include_ct: bool = typer.Option(
        False,
        "--include-ct",
        help="Push full CT slice series along with the DICOM-SEG (default: DICOM-SEG only).",
    ),
    username: Optional[str] = typer.Option(
        None,
        "--username",
        help="HTTP Basic Auth username for DICOMweb STOW-RS.",
    ),
    password: Optional[str] = typer.Option(
        None,
        "--password",
        help="HTTP Basic Auth password for DICOMweb STOW-RS.",
    ),
    token: Optional[str] = typer.Option(
        None,
        "--token",
        help="Bearer Authorization token for DICOMweb STOW-RS.",
    ),
    fhir_url: Optional[str] = typer.Option(
        None,
        "--fhir-url",
        help="Target HL7 FHIR R4 endpoint URL (e.g. https://fhir.hospital.org/r4 or http://localhost:8080/fhir).",
    ),
    fhir_token: Optional[str] = typer.Option(
        None,
        "--fhir-token",
        help="Bearer Authorization token for HL7 FHIR server (defaults to --token if omitted).",
    ),
    timeout: int = typer.Option(
        120,
        "--timeout",
        help="Network timeout in seconds.",
    ),
    ca_bundle: Optional[Path] = typer.Option(
        None,
        "--ca-bundle",
        help="Path to custom CA certificate bundle (.pem/.crt) for enterprise TLS verification.",
        exists=True,
    ),
    insecure: bool = typer.Option(
        False,
        "--insecure",
        "-k",
        help="Disable TLS/SSL certificate verification (not recommended for production).",
    ),
) -> None:
    """Store DICOM-SEG / CT volumes to PACS (STOW-RS / C-STORE) and/or post FHIR R4 bundles to EHR."""
    from cardiac_fat_fl.pacs_client import (
        find_dicom_instances_to_push,
        push_to_dicomweb_stow,
        push_to_dimse_cstore,
    )

    if not url and not host and not fhir_url:
        console.print("[bold red]Error:[/bold red] You must specify a DICOMweb endpoint (--url), DIMSE PACS host (--host), or HL7 FHIR server (--fhir-url).")
        console.print("[dim]Example DICOMweb: cardiac-fat-fl push ./0 --url http://localhost:8042/dicom-web/studies[/dim]")
        console.print("[dim]Example DIMSE:    cardiac-fat-fl push ./0 --host 192.168.1.50 --port 104 --called-aet PACSSERVER[/dim]")
        console.print("[dim]Example FHIR:     cardiac-fat-fl push ./0 --fhir-url https://fhir.hospital.org/r4 --fhir-token $TOKEN[/dim]")
        raise typer.Exit(code=1)

    ca_cert: Optional[Union[Path, bool]] = None
    if insecure:
        if ca_bundle:
            console.print("[yellow]Warning: Both --ca-bundle and --insecure specified; ignoring CA bundle and disabling TLS verification.[/yellow]")
        ca_cert = False
        console.print("[bold yellow]Security Warning: TLS certificate verification is disabled (--insecure).[/bold yellow]")
    elif ca_bundle:
        ca_cert = ca_bundle
        console.print(f"[cyan]Using custom Root CA bundle:[/cyan] {ca_bundle}")

    # 1. DICOM PACS Transmission (DICOMweb STOW-RS or DIMSE C-STORE)
    if url or host:
        try:
            instances = find_dicom_instances_to_push(target_path, include_ct=include_ct)
        except Exception as e:
            console.print(f"[bold red]Discovery Error:[/bold red] {e}")
            raise typer.Exit(code=1)

        console.print(f"[bold cyan]Found {len(instances)} DICOM instance(s) to store:[/bold cyan]")
        for inst in instances[:5]:
            console.print(f"  • {inst.name} ({inst.stat().st_size / 1024:.1f} KB)")
        if len(instances) > 5:
            console.print(f"  ... and {len(instances) - 5} more files.")

        if url:
            console.print(f"[cyan]Connecting to DICOMweb STOW-RS endpoint:[/cyan] {url}")
            auth = (username, password) if username and password else None
            res = push_to_dicomweb_stow(
                instances,
                stow_url=url,
                auth=auth,
                token=token,
                timeout=timeout,
                ca_cert=ca_cert,
            )

            if res["failed_count"] == 0:
                console.print(f"[bold green]Success: Stored {res['success_count']} instance(s) to PACS via STOW-RS.[/bold green]")
            else:
                console.print(f"[bold yellow]Warning: Transmitted with issues:[/bold yellow] {res['success_count']} succeeded, {res['failed_count']} failed.")
                console.print(f"[dim]{res['details']}[/dim]")
                raise typer.Exit(code=1)

        if host:
            console.print(f"[cyan]Initiating DICOM DIMSE C-STORE association:[/cyan] {calling_aet} -> {called_aet}@{host}:{port}")
            res = push_to_dimse_cstore(
                instances,
                host=host,
                port=port,
                called_aet=called_aet,
                calling_aet=calling_aet,
                timeout=timeout,
            )

            if res["failed_count"] == 0:
                console.print(f"[bold green]Success: Stored {res['success_count']} instance(s) to PACS via C-STORE.[/bold green]")
            else:
                console.print(f"[bold yellow]Warning: C-STORE issues:[/bold yellow] {res['success_count']} succeeded, {res['failed_count']} failed.")
                console.print(f"[dim]{res['details']}[/dim]")
                raise typer.Exit(code=1)

    # 2. HL7 FHIR R4 Bundle push
    if fhir_url:
        from cardiac_fat_fl.fhir_client import (
            create_bundle_for_study,
            push_to_fhir_server,
        )

        study_dir = target_path if target_path.is_dir() else target_path.parent
        console.print(f"[cyan]Generating HL7 FHIR R4 transaction bundle for study:[/cyan] {study_dir}")
        try:
            bundle = create_bundle_for_study(study_dir, bundle_type="transaction")
        except Exception as e:
            console.print(f"[bold red]FHIR Bundle Generation Error:[/bold red] {e}")
            raise typer.Exit(code=1)

        console.print(f"[cyan]Transmitting FHIR bundle ({len(bundle.get('entry', []))} resources) to:[/cyan] {fhir_url}")
        effective_token = fhir_token or token
        fhir_res = push_to_fhir_server(
            bundle=bundle,
            fhir_base_url=fhir_url,
            auth_token=effective_token,
            timeout=timeout,
            ca_cert=ca_cert,
        )
        if fhir_res["success"]:
            console.print(f"[bold green]Success: Transmitted FHIR bundle with {fhir_res['entries_count']} resource(s) to EHR.[/bold green]")
        else:
            console.print(f"[bold red]Error: FHIR transmission failed with status {fhir_res['status_code']}:[/bold red]")
            console.print(f"[dim]{fhir_res['response']}[/dim]")
            raise typer.Exit(code=1)


@app.command(name="map-run")
def map_run(
    input_path: Path = typer.Option(
        Path("/var/monai/input"),
        "--input",
        "-i",
        help="Input DICOM study directory, NRRD, or NIfTI scan.",
    ),
    output_path: Path = typer.Option(
        Path("/var/monai/output"),
        "--output",
        "-o",
        help="Output directory for DICOM-SEG, DICOM-SR TID 1500, and metrics.",
    ),
    models_dir: Optional[Path] = typer.Option(
        None,
        "--models",
        "-m",
        help="Directory containing deep learning model weights (defaults to models/).",
    ),
    pvat_radius: float = typer.Option(
        10.0,
        "--pvat-radius",
        help="Pericoronary Adipose Tissue radial dilation distance in mm (default: 10.0 mm).",
    ),
) -> None:
    """Execute the MONAI Deploy Application Package (MAP) pipeline.

    Loads a clinical CT study, executes dual-network anatomy segmentation + 3D Voronoi EDT,
    and exports multi-frame DICOM-SEG, DICOM-SR TID 1500, and 19-column CSV/JSON metrics.
    """
    from cardiac_fat_fl.monai_deploy import run_monai_deploy_pipeline

    console.print("[bold cyan]MONAI Deploy Application Package (MAP) Pipeline[/bold cyan]")
    console.print(f"  Input:       {input_path}")
    console.print(f"  Output:      {output_path}")
    console.print(f"  PVAT Radius: {pvat_radius} mm")

    resolved_models = models_dir if models_dir is not None else Path("models")
    try:
        artifacts = run_monai_deploy_pipeline(
            input_path=input_path,
            output_path=output_path,
            models_dir=resolved_models,
            pvat_radius_mm=pvat_radius,
        )
        console.print("[bold green]MONAI Deploy pipeline completed successfully![/bold green]")
        for k, v in artifacts.items():
            console.print(f"  [cyan]{k}:[/cyan] {v}")
    except Exception as exc:
        console.print(f"[bold red]MONAI Deploy execution failed:[/bold red] {exc}")
        raise typer.Exit(code=1)


@app.command(name="daemon")
def daemon_cmd(
    inbox: Path = typer.Argument(
        ...,
        help="Path to incoming study inbox directory to monitor for new cardiac CT scans.",
    ),
    outbox: Optional[Path] = typer.Option(
        None,
        "--outbox",
        "-o",
        help="Output directory where DICOM-SEG, DICOM-SR, and measurement CSVs are saved.",
    ),
    archive: Optional[Path] = typer.Option(
        None,
        "--archive",
        "-a",
        help="Optional archive folder to move input scans to once successfully processed.",
    ),
    failed: Optional[Path] = typer.Option(
        None,
        "--failed",
        "-f",
        help="Optional destination folder for scans that fail or are corrupted.",
    ),
    pacs_url: Optional[str] = typer.Option(
        None,
        "--pacs-url",
        help="Target DICOMweb STOW-RS URL (e.g. http://localhost:8042/dicom-web/studies).",
    ),
    pacs_host: Optional[str] = typer.Option(
        None,
        "--pacs-host",
        help="Target PACS hostname or IP address for DIMSE C-STORE.",
    ),
    pacs_port: Optional[int] = typer.Option(
        None,
        "--pacs-port",
        help="Target PACS DIMSE port (e.g. 104, 4242).",
    ),
    called_aet: str = typer.Option(
        "ANY-SCP",
        "--called-aet",
        help="Target Application Entity Title (AET) for DIMSE C-STORE.",
    ),
    calling_aet: str = typer.Option(
        "CARDIAC_FAT_FL",
        "--calling-aet",
        help="Local Application Entity Title (AET).",
    ),
    include_ct: bool = typer.Option(
        False,
        "--include-ct/--no-include-ct",
        help="Push original CT series slices to PACS alongside DICOM-SEG and DICOM-SR.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run/--live",
        help="Process scans and save locally in outbox, but skip network transmission to PACS.",
    ),
    single_pass: bool = typer.Option(
        False,
        "--single-pass/--continuous",
        help="Process all settled studies currently in inbox once and exit (batch/cron mode).",
    ),
    poll_interval: float = typer.Option(
        5.0,
        "--poll-interval",
        help="Seconds between inbox polling cycles in continuous mode (default: 5.0).",
    ),
    settle_seconds: float = typer.Option(
        5.0,
        "--settle-seconds",
        help="Quiet duration in seconds required for incoming files before processing starts.",
    ),
    models_dir: Optional[Path] = typer.Option(
        None,
        "--models",
        "-m",
        help="Directory containing deep learning model weights (default: models/).",
    ),
    pvat_radius: float = typer.Option(
        10.0,
        "--pvat-radius",
        help="Pericoronary Adipose Tissue radial dilation distance in mm (default: 10.0 mm).",
    ),
    max_studies: Optional[int] = typer.Option(
        None,
        "--max-studies",
        help="Maximum number of studies to process before terminating (default: unlimited).",
    ),
    ca_bundle: Optional[Path] = typer.Option(
        None,
        "--ca-bundle",
        help="Custom CA certificate bundle path for DICOMweb TLS verification.",
    ),
    insecure: bool = typer.Option(
        False,
        "--insecure",
        help="Disable SSL/TLS certificate verification for local development testbeds.",
    ),
    mode: str = typer.Option(
        "clinical",
        "--mode",
        help="Operational mode: 'clinical' (preserves patient identity for hospital PACS/EHR) or 'research' (enforces de-identification).",
    ),
) -> None:
    """Run the Automated PACS Watchdog & Auto-Router Daemon.

    Monitors an incoming directory for newly arrived cardiac CT scans, executes the MONAI Deploy
    MAP pipeline, computes 8-compartment EAT/PVAT metrics, and auto-routes DICOM-SEG (.66.4) and
    DICOM-SR TID 1500 (.88.34) directly to PACS.

    Strictly opt-in / dormant by default. Use --dry-run for non-destructive local validation.
    """
    from cardiac_fat_fl.pacs_daemon import DaemonConfig, PACSWatchdogDaemon

    ca_cert: Optional[Union[str, Path, bool]] = None
    if insecure:
        ca_cert = False
    elif ca_bundle is not None:
        ca_cert = ca_bundle

    config = DaemonConfig(
        inbox_dir=inbox,
        outbox_dir=outbox,
        archive_dir=archive,
        failed_dir=failed,
        settle_seconds=settle_seconds,
        poll_interval=poll_interval,
        models_dir=models_dir,
        pvat_radius_mm=pvat_radius,
        pacs_url=pacs_url,
        pacs_host=pacs_host,
        pacs_port=pacs_port,
        called_aet=called_aet,
        calling_aet=calling_aet,
        include_ct=include_ct,
        dry_run=dry_run,
        ca_cert=ca_cert,
        single_pass=single_pass,
        max_studies=max_studies,
    )

    console.print("[bold cyan]================================================================[/bold cyan]")
    console.print("[bold cyan]       Automated Clinical PACS Watchdog & Auto-Router Daemon    [/bold cyan]")
    console.print("[bold cyan]================================================================[/bold cyan]")
    console.print(f"  [bold]Inbox Dir:[/bold]       {config.inbox_dir}")
    console.print(f"  [bold]Outbox Dir:[/bold]      {config.outbox_dir}")
    console.print(f"  [bold]Archive Dir:[/bold]     {config.archive_dir or '(leave in inbox)'}")
    console.print(f"  [bold]Failed Dir:[/bold]      {config.failed_dir or '(leave in inbox)'}")
    console.print(f"  [bold]Mode:[/bold]            {'[yellow]DRY-RUN (no network push)[/yellow]' if dry_run else '[green]LIVE PACS AUTO-ROUTING[/green]'}")
    console.print(f"  [bold]Execution:[/bold]       {'Single pass (batch)' if single_pass else f'Continuous polling ({poll_interval}s)'}")
    if pacs_url:
        console.print(f"  [bold]PACS Route:[/bold]      STOW-RS -> {pacs_url}")
    elif pacs_host and pacs_port:
        console.print(f"  [bold]PACS Route:[/bold]      DIMSE C-STORE -> {called_aet}@{pacs_host}:{pacs_port}")
    else:
        console.print("  [bold]PACS Route:[/bold]      [dim]None (local storage in outbox only)[/dim]")

    daemon = PACSWatchdogDaemon(config)

    def on_study_completed(summary: Dict[str, Any]) -> None:
        sid = summary.get("study_id", "unknown")
        status = summary.get("status")
        if status == "success":
            console.print(f"[bold green]Study [{sid}] processed successfully[/bold green]")
            pacs_info = summary.get("pacs_result", {})
            if pacs_info.get("status") == "dry_run_success":
                console.print(f"  [yellow]{pacs_info.get('details')}[/yellow]")
            elif "details" in pacs_info:
                console.print(f"  [cyan]{pacs_info.get('details')}[/cyan]")
        else:
            console.print(f"[bold red]Study [{sid}] failed:[/bold red] {summary.get('error')}")

    try:
        summary = daemon.run(progress_callback=on_study_completed)
        console.print("\n[bold green]Daemon finished cleanly.[/bold green]")
        console.print(f"  Processed: {summary['processed_count']} | Failed: {summary['failed_count']} | Reason: {summary['termination_reason']}")
    except KeyboardInterrupt:
        daemon.stop()
        console.print("\n[yellow]Daemon interrupted by user (SIGINT). Exiting safely.[/yellow]")


@app.command(name="report")
def report_cmd(
    input_path: Path = typer.Argument(
        ...,
        help="Path to study directory, participant folder, or output folder containing metrics.",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        "-o",
        help="Directory to save the clinical report bundle (defaults to input_path or input_path/report).",
    ),
    open_browser: bool = typer.Option(
        True,
        "--browser/--no-browser",
        help="Automatically open the interactive HTML report in your default web browser.",
    ),
    vlm_narrative: bool = typer.Option(
        False,
        "--vlm/--no-vlm",
        help="Run NVIDIA NV-Reason-CT 3D Vision-Language model to generate AI clinical findings and impression.",
    ),
    vlm_model_dir: Optional[Path] = typer.Option(
        None,
        "--vlm-model-dir",
        help="Custom path to NV-Reason-CT model directory (defaults to $NV_REASON_MODEL_DIR or models/NV-Reason-CT).",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        "-l",
        help="Maximum participants to process when generating reports across a cohort directory.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Re-generate reports even if cardiac_fat_report.pdf already exists on disk.",
    ),
    mode: str = typer.Option(
        "research",
        "--mode",
        help="Report execution mode: 'research' (de-identified pseudonyms) or 'clinical' (preserves real patient MRN, Name, and hospital metadata).",
    ),
) -> None:
    """Generate a SOTA clinical-grade cardiovascular imaging report (Cleerly / HeartFlow style).

    Computes overall cardiovascular risk, CRISP-CT coronary inflammation status (> -70.1 HU),
    vessel-by-vessel PVAT meters (LAD, LCX, RCA), chamber EAT breakdown, and a 3-view orthogonal
    MPR cross-sectional montage (Axial, Coronal, Sagittal) with 8-compartment overlays.

    Outputs:
      1. Interactive Standalone HTML Report (cardiac_fat_report.html)
      2. Vector PDF Document (cardiac_fat_report.pdf)
      3. DICOM Encapsulated PDF (eat_pvat_report.dcm, SOP 1.2.840.10008.5.1.4.1.1.104.1)
      4. MPR Snapshot Montage (mpr_montage.png)
    """
    import json
    import webbrowser
    import numpy as np
    import pandas as pd
    from cardiac_fat_fl.clinical_report import export_clinical_imaging_report
    from cardiac_fat_fl.io_metatensor import read_medical_image_as_metatensor, read_nrrd_as_metatensor

    resolved_input = Path(input_path).resolve()
    if not resolved_input.exists():
        console.print(f"[bold red]Input path does not exist:[/bold red] {resolved_input}")
        raise typer.Exit(code=1)

    # 1. Discover metrics (CSV or JSON)
    metrics: Dict[str, float] = {}
    csv_candidates = [
        resolved_input / "cardiac_fat_measurements.csv",
        resolved_input / "outbox" / "cardiac_fat_measurements.csv",
    ]
    json_candidates = [
        resolved_input / "cardiac_fat_measurements.json",
        resolved_input / "outbox" / "cardiac_fat_measurements.json",
    ]

    for jc in json_candidates:
        if jc.exists():
            try:
                metrics = json.loads(jc.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    is_cohort_csv = False
    if not metrics:
        for cc in csv_candidates:
            if cc.exists():
                try:
                    df = pd.read_csv(cc)
                    if len(df) > 1:
                        is_cohort_csv = True
                        break
                    elif not df.empty:
                        row = df.iloc[0].to_dict()
                        metrics = {k: float(v) for k, v in row.items() if k != "participant_id" and pd.notna(v)}
                        break
                except Exception:
                    pass

    # If metrics still missing, run quantification on the fly
    ct_image_np: Optional[np.ndarray] = None
    mask_np: Optional[np.ndarray] = None
    pid = resolved_input.name

    # Check for CT scan and segmentation mask
    seg_candidates = [
        resolved_input / "eat_pvat.seg.nrrd",
        resolved_input / f"{resolved_input.name}_eat_pvat.seg.nrrd",
    ]
    found_seg = next((s for s in seg_candidates if s.exists()), None)

    # Check if input path is a cohort directory with multiple participants
    if (is_cohort_csv or (not metrics and not found_seg)) and resolved_input.is_dir():
        from cardiac_fat_fl.cohort_research import CohortDataset

        ds = CohortDataset(resolved_input)
        if len(ds.participants) > 1:
            console.print("[bold cyan]================================================================[/bold cyan]")
            console.print("[bold cyan]       Batch Cohort Clinical Imaging Report Generation          [/bold cyan]")
            console.print("[bold cyan]================================================================[/bold cyan]")
            console.print(f"  [bold]Cohort Directory:[/bold] {resolved_input}")
            console.print(f"  [bold]Discovered Cases:[/bold] {len(ds.participants)}")

            eligible = [p for p in ds.participants.values() if p.metrics and len(p.metrics) > 0]
            if limit and limit > 0:
                eligible = eligible[:limit]
            console.print(f"  [bold]Eligible Cases:[/bold]   {len(eligible)}")

            gen_count = 0
            skip_count = 0
            err_count = 0
            for p in eligible:
                pdf_f = p.study_dir / "cardiac_fat_report.pdf"
                if not overwrite and pdf_f.exists():
                    skip_count += 1
                    continue
                try:
                    export_clinical_imaging_report(
                        output_dir=p.study_dir,
                        metrics=p.metrics,
                        participant_id=p.participant_id,
                        ohif_viewer_url=f"http://127.0.0.1:8000/patient/{p.participant_id}/",
                    )
                    gen_count += 1
                except Exception as ex:
                    console.print(f"[yellow]Failed for {p.participant_id}: {ex}[/yellow]")
                    err_count += 1
            console.print(f"\n[bold green]Cohort reports complete:[/bold green] {gen_count} generated, {skip_count} skipped, {err_count} errors.")
            return

    mask_spacing: Optional[Tuple[float, float, float]] = None
    if found_seg:
        try:
            mask_meta = read_nrrd_as_metatensor(found_seg)
            mask_np = mask_meta.cpu().numpy() if hasattr(mask_meta, "cpu") else np.asarray(mask_meta)
            if "spacing" in mask_meta.meta and len(mask_meta.meta["spacing"]) >= 3:
                sp = mask_meta.meta["spacing"]
                mask_spacing = (float(sp[0]), float(sp[1]), float(sp[2]))
        except Exception as exc:
            console.print(f"[yellow]Warning: Could not load segmentation mask: {exc}[/yellow]")

    # Find CT scan
    from cardiac_fat_fl.discovery import _find_dicom_series_dir, is_dicom_file, list_dicom_files

    ct_candidates = [
        resolved_input / "img.nrrd",
        resolved_input / "scan.nrrd",
        resolved_input / "ct.nrrd",
        resolved_input / f"{resolved_input.name}.nrrd",
    ]
    found_ct = next((c for c in ct_candidates if c.exists()), None)
    if not found_ct:
        # Check if resolved_input is itself a scan file
        if resolved_input.is_file() and (
            resolved_input.suffix.lower() in [".nrrd", ".nii", ".gz", ".dcm"] or is_dicom_file(resolved_input)
        ):
            found_ct = resolved_input
        elif resolved_input.is_dir():
            # Check for DICOM folder (.dcm or extensionless DICM slices, direct or 1-level nested)
            found_ct = _find_dicom_series_dir(resolved_input)

    voxel_spacing_mm: Optional[Tuple[float, float, float]] = mask_spacing
    slice_thickness_mm: Optional[float] = mask_spacing[2] if mask_spacing is not None else None
    source_ct_dcm: Optional[Any] = None
    ct_axis_order: Optional[str] = None

    if found_ct:
        try:
            ct_meta = read_medical_image_as_metatensor(found_ct)
            ct_image_np = ct_meta.cpu().numpy() if hasattr(ct_meta, "cpu") else np.asarray(ct_meta)
            ct_axis_order = ct_meta.meta.get("axis_order")
            if "spacing" in ct_meta.meta and len(ct_meta.meta["spacing"]) >= 3:
                sp = ct_meta.meta["spacing"]
                voxel_spacing_mm = (float(sp[0]), float(sp[1]), float(sp[2]))
                slice_thickness_mm = float(sp[2])
        except Exception as exc:
            console.print(f"[yellow]Warning: Could not load CT volume: {exc}[/yellow]")

        if found_ct.is_dir():
            dcm_files = list_dicom_files(found_ct)
            if dcm_files:
                try:
                    import pydicom

                    source_ct_dcm = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
                    raw_st = getattr(source_ct_dcm, "SliceThickness", None)
                    if raw_st is not None and slice_thickness_mm is None:
                        slice_thickness_mm = float(raw_st)
                except Exception:
                    source_ct_dcm = None

    target_out = output_dir if output_dir is not None else (resolved_input if resolved_input.is_dir() else resolved_input.parent / "report")
    target_out.mkdir(parents=True, exist_ok=True)

    console.print("[bold cyan]================================================================[/bold cyan]")
    console.print("[bold cyan]       Clinical-Grade Cardiovascular AI Diagnostic Report       [/bold cyan]")
    console.print("[bold cyan]================================================================[/bold cyan]")
    console.print(f"  [bold]Patient / Study ID:[/bold] {pid}")
    console.print(f"  [bold]Output Directory:[/bold]   {target_out}")
    console.print(f"  [bold]3-View MPR Snapshot:[/bold] {'[green]Active (CT + 8-ch Overlay)[/green]' if ct_image_np is not None else '[yellow]Skipped (no CT loaded)[/yellow]'}")

    ai_narrative: Optional[str] = None
    if vlm_narrative:
        from cardiac_fat_fl.nv_reason_reporter import generate_nv_reason_narrative, is_nv_reason_available

        if found_ct and is_nv_reason_available(vlm_model_dir):
            console.print("  [bold]AI VLM Narrative:[/bold]    [green]Running NVIDIA NV-Reason-CT (BF16, SDPA)...[/green]")
            try:
                ai_narrative = generate_nv_reason_narrative(
                    ct_path=found_ct,
                    metrics=metrics,
                    model_dir=vlm_model_dir,
                    mode="structured",
                )
                console.print("  [bold green]NV-Reason-CT narrative generated successfully![/bold green]")
            except Exception as exc:
                console.print(f"  [yellow]Warning: NV-Reason-CT generation failed: {exc}[/yellow]")
        else:
            console.print("  [bold]AI VLM Narrative:[/bold]    [yellow]Skipped (CT scan missing or weights not found)[/yellow]")

    artifacts = export_clinical_imaging_report(
        output_dir=target_out,
        metrics=metrics,
        image=ct_image_np,
        mask=mask_np,
        participant_id=pid,
        source_ct_dcm=source_ct_dcm,
        ohif_viewer_url=f"http://127.0.0.1:8000/patient/{pid}/",
        ai_reasoning_narrative=ai_narrative,
        slice_thickness_mm=slice_thickness_mm,
        voxel_spacing_mm=voxel_spacing_mm,
        axis_order=ct_axis_order,
    )

    console.print("\n[bold green]Report bundle successfully generated:[/bold green]")
    for k, v in artifacts.items():
        console.print(f"  [cyan]{k}:[/cyan] {v}")

    if open_browser and artifacts.get("report_html") and artifacts["report_html"].exists():
        console.print(f"\n[dim]Opening report in browser: {artifacts['report_html']}[/dim]")
        webbrowser.open(artifacts["report_html"].as_uri())


@app.command("dashboard")
def dashboard(
    cohort_dir: Optional[Path] = typer.Option(
        None,
        "--cohort-dir",
        "-c",
        help="Path to cohort directory (e.g. Stanford COCA, Harvard CardiacFatQuant, or example_source_dir). If omitted, checks CARDIAC_COHORT_DIR or defaults to example_source_dir.",
    ),
    port: int = typer.Option(8050, "--port", "-p", help="Port to bind dashboard server."),
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host address to bind."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't open browser automatically."),
) -> None:
    """Launch the interactive Cardiac Research Dashboard."""
    from cardiac_fat_fl.dashboard import launch_dashboard

    launch_dashboard(
        cohort_dir=cohort_dir,
        host=host,
        port=port,
        auto_open=not no_browser,
    )


@app.command("benchmark")
def benchmark(
    cohort_dir: Path = typer.Option(
        ...,
        "--cohort-dir",
        "-c",
        help="Cohort directory containing participant scans and segmentations.",
        exists=True,
    ),
    candidate: str = typer.Option("eat_pvat.seg.nrrd", "--candidate", help="Filename or pattern of candidate segmentation mask."),
    reference: str = typer.Option("ground_truth.seg.nrrd", "--reference", help="Filename or pattern of reference / ground truth segmentation mask."),
    limit: int = typer.Option(50, "--limit", "-l", help="Maximum number of cases to evaluate."),
    output_csv: Optional[Path] = typer.Option(None, "--output-csv", "-o", help="Path to export benchmark summary CSV."),
    output_json: Optional[Path] = typer.Option(None, "--output-json", help="Path to export benchmark summary JSON."),
) -> None:
    """Execute multi-compartment segmentation benchmarking and DICE evaluation across a cohort."""
    from cardiac_fat_fl.cohort_research import CohortDataset
    from cardiac_fat_fl.io_metatensor import read_nrrd_as_metatensor
    from cardiac_fat_fl.segmentation_evaluator import SegmentationBenchmarkEngine

    console.print(f"[bold cyan]Initializing Segmentation Benchmark Engine on:[/bold cyan] {cohort_dir}")
    cohort = CohortDataset(cohort_dir)
    engine = SegmentationBenchmarkEngine(candidate_name=candidate, reference_name=reference)

    pairs = []
    for pid, p in cohort.participants.items():
        if len(pairs) >= limit:
            break
        p_dir = p.study_dir
        cand_p = p_dir / candidate if not (p_dir / candidate).is_file() else (p_dir / candidate)
        ref_p = p_dir / reference if not (p_dir / reference).is_file() else (p_dir / reference)

        if not cand_p.is_file():
            for fname in p.available_segmentations.values():
                if candidate.lower() in fname.name.lower():
                    cand_p = fname
                    break
        if not ref_p.is_file():
            for fname in p.available_segmentations.values():
                if reference.lower() in fname.name.lower():
                    ref_p = fname
                    break

        if cand_p.is_file() and ref_p.is_file():
            try:
                c_mt = read_nrrd_as_metatensor(cand_p)
                r_mt = read_nrrd_as_metatensor(ref_p)
                c_arr = c_mt.detach().cpu().numpy()
                r_arr = r_mt.detach().cpu().numpy()
                sp = tuple(c_mt.meta.get("spacing", (1.0, 1.0, 1.0)))
                pairs.append((pid, c_arr, r_arr, sp))
            except Exception as e:
                console.print(f"[yellow]Skipping {pid}: {e}[/yellow]")

    if not pairs:
        console.print(f"[bold red]No matching cases found containing both '{candidate}' and '{reference}' in {cohort_dir}.[/bold red]")
        raise typer.Exit(code=1)

    console.print(f"[bold green]Evaluating {len(pairs)} cases...[/bold green]")
    report = engine.evaluate_cohort(pairs)

    table = Table(title=f"Multi-Compartment Segmentation Benchmark (Mean Dice: {report.mean_overall_dice*100:.2f}%)")
    table.add_column("Compartment", style="cyan")
    table.add_column("Mean Dice", justify="right", style="green")
    table.add_column("Median Dice", justify="right")
    table.add_column("Dice IQR", justify="right")
    table.add_column("Mean IoU", justify="right", style="cyan")
    table.add_column("Abs Vol Diff (cm3)", justify="right")
    table.add_column("Rel Vol Err (%)", justify="right")

    for comp, stats_dict in report.compartment_summary.items():
        table.add_row(
            comp,
            f"{stats_dict['mean_dice']*100:.1f}%",
            f"{stats_dict['median_dice']*100:.1f}%",
            f"{stats_dict['iqr_dice']*100:.1f}%",
            f"{stats_dict['mean_iou']*100:.1f}%",
            f"{stats_dict['mean_abs_volume_diff_cm3']:.2f}",
            f"{stats_dict['mean_relative_volume_error_pct']:.1f}%",
        )
    console.print(table)

    if output_csv:
        engine.export_summary_csv(report, output_csv)
        console.print(f"[green]Exported benchmark CSV:[/green] {output_csv}")
    if output_json:
        engine.export_summary_json(report, output_json)
        console.print(f"[green]Exported benchmark JSON:[/green] {output_json}")





@app.command("fhir-export")
def fhir_export_cmd(
    target_path: Path = typer.Argument(
        ...,
        help="Path to study or participant directory containing cardiac measurements.",
        exists=True,
    ),
    output_path: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Destination JSON file path (defaults to <study_dir>/cardiac_fat_fhir_bundle.json).",
    ),
    bundle_type: str = typer.Option(
        "transaction",
        "--bundle-type",
        "-b",
        help="FHIR bundle type: 'transaction' (REST bundle) or 'collection' (document/message).",
    ),
) -> None:
    """Export 3D cardiac fat quantification and CRISP-CT inflammation metrics as a standard HL7 FHIR R4 Bundle JSON."""
    from cardiac_fat_fl.fhir_client import (
        create_bundle_for_study,
        export_fhir_bundle,
    )

    study_dir = target_path if target_path.is_dir() else target_path.parent
    dest_path = output_path or (study_dir / "cardiac_fat_fhir_bundle.json")

    try:
        bundle = create_bundle_for_study(study_dir, bundle_type=bundle_type)
        saved = export_fhir_bundle(bundle, dest_path)
        console.print(f"[bold green]Successfully exported HL7 FHIR R4 {bundle_type} bundle:[/bold green]")
        console.print(f"  • Path: {saved}")
        console.print(f"  • Total Resources: {len(bundle.get('entry', []))}")
        for entry in bundle.get("entry", []):
            res = entry.get("resource", {})
            rtype = res.get("resourceType")
            rid = res.get("id")
            console.print(f"    - [cyan]{rtype}[/cyan] ({rid})")
    except Exception as e:
        console.print(f"[bold red]Export Error:[/bold red] {e}")
        raise typer.Exit(code=1)


@app.command("fhir-server")
def fhir_server(
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        "-h",
        help="Host interface to bind the FHIR mock server.",
    ),
    port: int = typer.Option(
        8080,
        "--port",
        "-p",
        help="Port to serve the HL7 FHIR R4 Mock Server.",
    ),
    storage_dir: Optional[Path] = typer.Option(
        None,
        "--storage-dir",
        "-s",
        help="Optional directory to persist ingested FHIR resources as JSON files.",
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Do not automatically launch web browser to CapabilityStatement.",
    ),
) -> None:
    """Launch the self-contained HL7 FHIR R4 Mock Server & Epic on FHIR Sandbox."""
    from cardiac_fat_fl.fhir_server import launch_fhir_server

    launch_fhir_server(
        host=host,
        port=port,
        storage_dir=storage_dir,
        auto_open=not no_browser,
    )


@app.command("mcp-server")
def mcp_server(
    fhir_url: str = typer.Option(
        "http://127.0.0.1:8050/r4",
        "--fhir-url",
        "-u",
        help="Base URL of the HL7 FHIR R4 server (local sandbox or hospital EHR).",
    ),
    token: Optional[str] = typer.Option(
        None,
        "--token",
        "-t",
        help="Optional Bearer token for Epic SMART on FHIR OAuth 2.0 authorization.",
    ),
    cohort_dir: Optional[Path] = typer.Option(
        None,
        "--cohort-dir",
        "-c",
        help="Optional default cohort directory for research queries.",
    ),
) -> None:
    """Launch the Model Context Protocol (MCP) Server for AI assistants (stdio JSON-RPC)."""
    from cardiac_fat_fl.epic_mcp_server import launch_mcp_server

    launch_mcp_server(
        fhir_base_url=fhir_url,
        bearer_token=token,
        default_cohort_dir=cohort_dir,
    )


@app.command("parity-audit")
def parity_audit(
    cohort_dir: Path = typer.Argument(
        ...,
        help="Path to the cohort or Stanford COCA directory.",
    ),
    mode: str = typer.Option(
        "controlled_stage3",
        "--mode",
        "-m",
        help="Audit mode: 'controlled_stage3' (1:1 7-rule morphology parity) or 'curated_vs_legacy' (Curated DeepHeartSeg + 7-rule vs Legacy).",
    ),
    num_cases: int = typer.Option(
        10,
        "--num-cases",
        "-n",
        help="Maximum number of segmented cases to evaluate.",
    ),
    seed: int = typer.Option(
        42,
        "--seed",
        help="Random seed for deterministic case sampling.",
    ),
    compute_surface_distances: bool = typer.Option(
        False,
        "--compute-surface-distances/--no-compute-surface-distances",
        help="Compute 3D surface distance metrics (HD95, MASD).",
    ),
    save_parity_outputs: bool = typer.Option(
        True,
        "--save-parity-outputs/--no-save-parity-outputs",
        help="Save aligned NRRD segmentations and measurements to study folders.",
    ),
    output_json: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional output JSON path for the 4-checkpoint parity report.",
    ),
) -> None:
    """Run the 4-Checkpoint End-to-End Architectural Parity Audit (monai-cardiac-fat-fl vs. CardiacFatQuant)."""
    import json
    from cardiac_fat_fl.coca_parity import run_architectural_parity_audit

    if not cohort_dir.exists():
        console.print(f"[red]Error: Cohort directory not found: {cohort_dir}[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[cyan]Running 4-Checkpoint Architectural Parity Audit ({mode}) on {cohort_dir}...[/cyan]"
    )
    report = run_architectural_parity_audit(
        cohort_dir=cohort_dir,
        mode=mode,
        limit=num_cases,
        seed=seed,
        compute_surface_distances=compute_surface_distances,
        save_parity_outputs_to_disk=save_parity_outputs,
    )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[green]Saved parity audit report to {output_json}[/green]")

    cp_d = report.get("checkpoint_d", {})
    console.print(
        f"[bold green]Evaluated {report.get('participant_count', 0)} case(s)[/bold green] | "
        f"Overall Mean Dice: {report.get('mean_overall_dice', 0.0):.6f} | "
        f"EAT Vol MAE: {cp_d.get('eat_volume_mae_cm3', 0.0):.3f} cm3"
    )


@app.command(name="deid-audit")
def deid_audit_cmd(
    target_path: Path = typer.Argument(
        ...,
        help="Path to study directory, single DICOM, or full cohort.",
        exists=True,
        resolve_path=True,
    ),
    mode: str = typer.Option(
        "research",
        "--mode",
        help="Evaluation mode: 'research' (enforces zero PHI) or 'clinical' (verifies geometry only).",
    ),
    output_report: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Optional path to export JSON audit report.",
    ),
    sanitize: bool = typer.Option(
        False,
        "--sanitize",
        help="Automatically de-identify and sanitize any detected PHI leaks into an 'anonymized/' subfolder.",
    ),
) -> None:
    """Pre-flight audit for DICOM PS 3.15 Annex E & HIPAA Safe Harbor de-identification compliance."""
    from cardiac_fat_fl.anonymizer import audit_study_anonymization, anonymize_dicom_series
    import json

    console.print(f"[cyan]Auditing DICOM de-identification ({mode} mode) on: {target_path}[/cyan]")
    report = audit_study_anonymization(target_path, mode=mode)

    status_color = "green" if report.is_anonymized else "red"
    console.print(
        f"[{status_color}]Audit Result: {report.summary.get('status', 'FAIL')} - {report.summary.get('message', '')}[/{status_color}]"
    )
    console.print(
        f"Files scanned: {report.total_files_scanned} | PHI Leaks: {report.phi_leaks_found} | Geometry Defects: {report.geometry_defects_found}"
    )

    if output_report is not None:
        output_report.parent.mkdir(parents=True, exist_ok=True)
        output_report.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        console.print(f"[green]Saved audit report to {output_report}[/green]")

    if sanitize and not report.is_anonymized:
        clean_dir = (
            target_path.parent / f"{target_path.name}_anonymized"
            if target_path.is_dir()
            else target_path.parent / "anonymized"
        )
        console.print(f"[yellow]Auto-sanitizing detected PHI leaks to {clean_dir}...[/yellow]")
        anonymize_dicom_series(target_path, clean_dir)
        console.print(f"[bold green]Successfully sanitized study to {clean_dir}[/bold green]")

    if not report.is_anonymized and not sanitize:
        raise typer.Exit(code=1)


@app.command(name="anonymize")
def anonymize_cmd(
    source_dir: Path = typer.Argument(
        ...,
        help="Source directory containing raw DICOM series.",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
    output_dir: Path = typer.Option(
        ...,
        "--output-dir",
        "-o",
        help="Destination directory for de-identified DICOM files.",
    ),
    pseudonym_id: Optional[str] = typer.Option(
        None,
        "--id",
        help="Pseudonym participant ID (e.g. SITE01_0001). Defaults to folder name.",
    ),
    site_id: str = typer.Option(
        "RESEARCH",
        "--site-id",
        help="Clinical site identifier prefix.",
    ),
    date_shift_days: Optional[int] = typer.Option(
        None,
        "--shift-days",
        help="Days to shift dates (defaults to deterministic hash offset).",
    ),
) -> None:
    """Batch de-identify a DICOM study or cohort with strict cardiac geometry and HU preservation."""
    from cardiac_fat_fl.anonymizer import anonymize_dicom_series

    console.print(f"[cyan]De-identifying DICOM series from {source_dir} to {output_dir}...[/cyan]")
    anonymize_dicom_series(
        input_dir=source_dir,
        output_dir=output_dir,
        pseudonym_id=pseudonym_id,
        site_id=site_id,
        date_shift_days=date_shift_days,
    )
    console.print("[bold green]De-identification complete. Safe for research & federated learning.[/bold green]")


@app.command("ci-check")
def ci_check(
    full_pytest: bool = typer.Option(
        False,
        "--full",
        help="Run the entire 140+ test suite instead of the fast CI simulation subset.",
    ),
) -> None:
    """Run local pre-push CI quality gates (Ruff, Bandit SAST, and GitHub runner simulation)."""
    import os
    import subprocess
    import sys

    console.print("[bold cyan]1. Running Ruff static analysis...[/bold cyan]")
    r1 = subprocess.run([sys.executable, "-m", "ruff", "check", "src/", "tests/"], check=False)  # nosec B603
    if r1.returncode != 0:
        raise typer.Exit(code=r1.returncode)
    console.print("[green][PASS] Ruff passed (0 errors)[/green]")

    console.print("[bold cyan]2. Running GitHub Actions environment simulation (FORCE_COLOR=1, no optional VLM deps)...[/bold cyan]")
    env = dict(os.environ)
    env["FORCE_COLOR"] = "1"
    env["COLUMNS"] = "80"
    test_targets = ["tests/"] if full_pytest else [
        "tests/test_nv_reason.py",
        "tests/test_cli.py",
        "tests/test_ci_workflows.py",
        "tests/test_anonymizer.py",
    ]
    py_cmd = (
        "import sys, pytest; "
        "sys.modules['transformers'] = None; "
        f"raise SystemExit(pytest.main({test_targets!r} + ['-q']))"
    )
    r2 = subprocess.run([sys.executable, "-c", py_cmd], env=env, check=False)  # nosec B603
    if r2.returncode != 0:
        raise typer.Exit(code=r2.returncode)
    console.print("[bold green][PASS] All local CI quality gates passed![/bold green]")


@app.command("regulatory-export")
def regulatory_export(
    output_pdf: Path = typer.Option(
        Path("docs/regulatory/FDA_510k_SaMD_DHF_Evidence_Dossier.pdf"),
        "--output-pdf",
        "-o",
        help="Destination path for the vector PDF Path-Toward-SaMD DHF Traceability Template (RUO).",
    ),
    output_json: Optional[Path] = typer.Option(
        None,
        "--output-json",
        "-j",
        help="Optional destination path for the machine-readable JSON DHF Traceability Template (RUO).",
    ),
    cohort_dir: Optional[Path] = typer.Option(
        None,
        "--cohort-dir",
        "-c",
        help="Optional cohort directory to include live clinical verification metrics.",
    ),
) -> None:
    """Generate a Path-Toward-SaMD Design History File (DHF) Traceability Template (RUO — PDF & JSON)."""
    from cardiac_fat_fl.regulatory_dossier import (
        build_fda_510k_dhf_dossier,
        generate_fda_510k_dhf_pdf,
    )

    cohort_summary = None
    if cohort_dir and cohort_dir.exists():
        from cardiac_fat_fl.cohort_research import CohortDataset

        ds = CohortDataset(cohort_dir)
        cohort_summary = ds.compute_summary_analytics()

    pdf_out = generate_fda_510k_dhf_pdf(output_pdf_path=output_pdf, cohort_summary=cohort_summary)
    console.print(f"[bold green]Exported SaMD DHF Traceability Template PDF (RUO):[/bold green] {pdf_out}")
    if output_json:
        import json

        dossier = build_fda_510k_dhf_dossier(cohort_summary=cohort_summary)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(dossier, indent=2), encoding="utf-8")
        console.print(f"[bold green]Exported SaMD DHF Traceability Template JSON (RUO):[/bold green] {output_json}")


if __name__ == "__main__":
    app()


