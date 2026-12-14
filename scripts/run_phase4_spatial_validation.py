"""Phase 4 Validation: Multi-Region Spatial Crosstalk, Live Repetition Code, and Heterogeneous Surface Code QEC.

Addresses the single-pair homogeneity question by characterizing three disjoint,
topologically distinct 5-qubit regions on `ibm_fez`:
  - Region A (`corner_leaf_0_1`):     pair (0, 1),     chain [0, 1, 2, 3, 4]         (deg 1-2-2-3-2)
  - Region B (`mid_junction_81_82`):  pair (81, 82),   chain [81, 82, 83, 84, 85]    (deg 3-2-3-2-3)
  - Region C (`far_interior_136_143`):pair (136, 143), chain [136, 143, 144, 145, 146] (deg 2-3-2-2-2)

For each region:
  1. Runs (or loads) 2-qubit Simultaneous RB to extract regional f_ZZ (MHz) and local residual error.
  2. Runs (or loads) a native SWAP-free 5-qubit (d=3) multi-round Phase-Flip Repetition Code on hardware
     and compares measured PyMatching LER against the Digital-Twin held-out Stim prediction.
  3. Evaluates rotated surface code LER (d in {3, 5, 7}) comparing single-corner homogeneous projection
     against the empirical multi-region heterogeneous f_ZZ distribution with naive vs. per-edge MWPM.

Usage:
    # Local Aer dry-run check:
    python scripts/run_phase4_spatial_validation.py --dry-run

    # Live IBM Quantum `ibm_fez` execution (or reuse latest saved region JSONs with --reuse):
    python scripts/run_phase4_spatial_validation.py --live
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymatching

from qtwin.calibration import fit_srb_json
from qtwin.hardware.rb_experiment import connect_ibm_backend
from qtwin.hardware.repetition_code import (
    RepetitionCodeConfig,
    build_stim_phase_flip_repetition_circuit,
    run_phase_flip_repetition_code,
)
from qtwin.hardware.srb_experiment import SRBConfig, run_simultaneous_rb
from qtwin.qec import (
    QECBenchmarkPoint,
    compute_suppression_factor,
    load_ibm_fez_calibration,
    run_heterogeneous_surface_code_benchmark,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
HARDWARE_DIR = ROOT_DIR / "outputs" / "hardware"
PLOTS_DIR = ROOT_DIR / "outputs" / "plots"
REPORTS_DIR = ROOT_DIR / "outputs" / "reports"


@dataclass(frozen=True)
class RegionSpec:
    label: str
    short_title: str
    topology_note: str
    pair: tuple[int, int]
    chain: tuple[int, int, int, int, int]
    dry_run_zz_mhz: float
    dry_run_cz_err: float
    dry_run_ro_err: float


REGIONS: tuple[RegionSpec, ...] = (
    RegionSpec(
        label="regionA_corner_0_1",
        short_title="Region A: Corner (0,1)",
        topology_note="deg(1,2) leaf-boundary [0,1,2,3,4]",
        pair=(0, 1),
        chain=(0, 1, 2, 3, 4),
        dry_run_zz_mhz=0.28,
        dry_run_cz_err=0.0040,
        dry_run_ro_err=0.016,
    ),
    RegionSpec(
        label="regionB_mid_81_82",
        short_title="Region B: Mid Junction (81,82)",
        topology_note="deg(3,2) bulk heavy-hex [81,82,83,84,85]",
        pair=(81, 82),
        chain=(81, 82, 83, 84, 85),
        dry_run_zz_mhz=0.58,
        dry_run_cz_err=0.0130,
        dry_run_ro_err=0.035,
    ),
    RegionSpec(
        label="regionC_far_136_143",
        short_title="Region C: Far Interior (136,143)",
        topology_note="deg(2,3) clean interior [136,143,144,145,146]",
        pair=(136, 143),
        chain=(136, 143, 144, 145, 146),
        dry_run_zz_mhz=0.09,
        dry_run_cz_err=0.0019,
        dry_run_ro_err=0.007,
    ),
)


def _find_latest_file(pattern: str) -> Path | None:
    if not HARDWARE_DIR.exists():
        return None
    matches = sorted(HARDWARE_DIR.glob(pattern), reverse=True)
    return matches[0] if matches else None


def _predict_stim_repcode_lers(
    rep_data: dict[str, Any],
    *,
    fitted_zz_mhz: float,
    fitted_local_err: float,
    shots: int = 40_000,
    seed: int = 500,
) -> dict[int, float]:
    cal = rep_data["calibration"]
    per_q = cal["per_qubit"]
    t1_avg = float(np.mean([q["t1_us"] for q in per_q if q.get("t1_us")]))
    t2_avg = float(np.mean([q["t2_us"] for q in per_q if q.get("t2_us")]))
    ro_avg = float(np.mean([q["readout_error"] for q in per_q if q.get("readout_error") is not None]))
    sx_ns = float(per_q[0].get("sx_duration_ns") or 24.0)
    cz_errs = [float(x) for x in cal["cz_errors"]]
    cz_dur = float(np.mean(cal.get("cz_durations_ns") or [68.0]))
    twirl = int(rep_data.get("twirl_layers_per_round", 4))
    is_live = rep_data.get("mode") == "ibm_quantum"
    # Reported ibm_fez hardware durations: readout_length = 1.66 us, reset = 1.684 us
    ro_len_us = 1.66 if is_live else 0.0
    rst_len_us = 1.684 if is_live else 0.0
    per_q_specs = [
        (
            float(q.get("t1_us") or t1_avg),
            float(q.get("t2_us") or t2_avg),
            float(q.get("readout_error") if q.get("readout_error") is not None else ro_avg),
        )
        for q in per_q
    ]

    preds: dict[int, float] = {}
    for r in rep_data["rounds_list"]:
        sc = build_stim_phase_flip_repetition_circuit(
            int(r),
            t1_us=t1_avg,
            t2_us=min(t2_avg, 2.0 * t1_avg),
            gate_1q_ns=sx_ns,
            cz_errors=cz_errs,
            readout_error=max(ro_avg, 1e-4),
            local_residual_error=fitted_local_err,
            zz_coupling_mhz=fitted_zz_mhz,
            twirl_layers_per_round=twirl,
            cz_duration_ns=cz_dur,
            per_qubit_t1_t2_ro=per_q_specs,
            readout_length_us=ro_len_us,
            reset_length_us=rst_len_us,
        )
        dem = sc.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        matcher = pymatching.Matching.from_detector_error_model(dem)
        dets, obs = sc.compile_detector_sampler(seed=seed + int(r)).sample(
            shots=shots, separate_observables=True
        )
        decoded = matcher.decode_batch(dets)
        preds[int(r)] = float(np.mean(np.any(decoded != obs, axis=1)))
    return preds


def _connect_with_retry(backend_name: str, retries: int = 3) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            print(f"Connecting to IBM Quantum backend '{backend_name}' (attempt {attempt}/{retries})...", flush=True)
            b = connect_ibm_backend(backend_name)
            # Pre-fetch properties once so per-region calls hit cached metadata
            _ = b.properties()
            print(f"Connected to {b.name} (pending_jobs={b.status().pending_jobs}).", flush=True)
            return b
        except Exception as exc:
            last_exc = exc
            print(f"Connection attempt {attempt} failed: {exc}", flush=True)
            if attempt < retries:
                time.sleep(3.0)
    assert last_exc is not None
    raise last_exc


def collect_or_load_region_data(
    *,
    dry_run: bool,
    reuse: bool,
    backend_name: str = "ibm_fez",
) -> list[dict[str, Any]]:
    mode_tag = "dry_run_aer" if dry_run else "ibm_quantum"
    records: list[dict[str, Any]] = []
    live_backend: Any | None = None

    for idx, reg in enumerate(REGIONS):
        qa, qb = reg.pair
        srb_pattern = f"srb_2q_{mode_tag}_*_q{qa}_{qb}_*.json"
        rep_pattern = f"repcode_d3_{mode_tag}_*_{reg.label}_*.json"

        # For Region A (0,1), do not reuse Nov 23 JSON unless a Dec 14+ or repcode match exists,
        # unless --reuse is passed; with --reuse we still want fresh Dec 2026 pair (0,1) if no repcode exists yet.
        srb_candidates = sorted(HARDWARE_DIR.glob(srb_pattern), reverse=True) if (reuse and HARDWARE_DIR.exists()) else []
        if not dry_run and reg.pair == (0, 1):
            # Only reuse a Phase 4 session SRB file (20261214+), keeping 20261123 as historical drift baseline
            srb_candidates = [p for p in srb_candidates if "20261123" not in p.name]
        srb_path = srb_candidates[0] if srb_candidates else None

        if srb_path is None:
            if not dry_run and live_backend is None:
                live_backend = _connect_with_retry(backend_name)
            print(f"[{reg.short_title}] Running 2-qubit SRB on pair {reg.pair}...", flush=True)
            srb_cfg = SRBConfig(
                qubit_pair=reg.pair if not dry_run else None,
                lengths=(1, 20, 50, 100, 200, 350, 500),
                num_samples=5,
                shots=1024,
                seed=100 + idx,
                dry_run=dry_run,
                backend_name=backend_name if not dry_run else None,
                dry_run_zz_mhz=reg.dry_run_zz_mhz,
                output_dir=HARDWARE_DIR,
            )
            srb_res = run_simultaneous_rb(srb_cfg, backend=live_backend)
            srb_path = Path(srb_res.output_file)
            print(f"[{reg.short_title}] SRB saved: {srb_path.name} (jobs={srb_res.job_ids})", flush=True)

        srb_fit = fit_srb_json(srb_path, mode="fit_zz", alpha_method="analytic")
        fit_obj = srb_fit["fit"]
        mean_loc_err = 0.5 * (fit_obj.local_error_a + fit_obj.local_error_b)
        print(
            f"[{reg.short_title}] Fitted f_ZZ = {fit_obj.zz_coupling_mhz:.4f} +/- {fit_obj.zz_coupling_mhz_err} MHz",
            flush=True,
        )

        rep_path = _find_latest_file(rep_pattern) if reuse else None
        if rep_path is None:
            if not dry_run and live_backend is None:
                live_backend = _connect_with_retry(backend_name)
            print(f"[{reg.short_title}] Running 5Q phase-flip repetition code on {reg.chain}...", flush=True)
            rep_cfg = RepetitionCodeConfig(
                region_label=reg.label,
                qubit_chain=reg.chain,
                rounds_list=(1, 2, 3, 4),
                twirl_layers_per_round=6,
                shots=2048,
                seed=200 + idx,
                dry_run=dry_run,
                backend_name=backend_name if not dry_run else None,
                dry_run_zz_mhz=reg.dry_run_zz_mhz,
                dry_run_cz_error=reg.dry_run_cz_err,
                dry_run_readout_error=reg.dry_run_ro_err,
                output_dir=HARDWARE_DIR,
            )
            rep_res = run_phase_flip_repetition_code(
                rep_cfg,
                decoder_zz_mhz=fit_obj.zz_coupling_mhz,
                decoder_local_error=max(mean_loc_err, 2e-4),
                backend=live_backend,
            )
            rep_path = Path(rep_res.output_file)
            print(f"[{reg.short_title}] RepCode saved: {rep_path.name} (jobs={rep_res.job_ids})", flush=True)

        rep_raw = json.loads(rep_path.read_text(encoding="utf-8"))
        twin_preds = _predict_stim_repcode_lers(
            rep_raw,
            fitted_zz_mhz=fit_obj.zz_coupling_mhz,
            fitted_local_err=max(mean_loc_err, 2e-4),
        )

        records.append(
            {
                "spec": reg,
                "srb_path": srb_path,
                "srb_analysis": srb_fit,
                "rep_path": rep_path,
                "rep_raw": rep_raw,
                "twin_repcode_preds": twin_preds,
            }
        )
    return records


def _plot_phase4(
    records: list[dict[str, Any]],
    sc_pts: list[QECBenchmarkPoint],
    *,
    mode_title: str,
    out_path: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=150)
    colors = ["#2563eb", "#dc2626", "#059669"]

    # Panel A: Regional SRB-extracted f_ZZ vs Measured R=4 Repetition-Code LER
    short_names = [r["spec"].short_title.split(":")[0] + f"\n{r['spec'].pair}" for r in records]
    f_zzs = [r["srb_analysis"]["fit"].zz_coupling_mhz for r in records]
    f_zz_errs = [r["srb_analysis"]["fit"].zz_coupling_mhz_err or 0.0 for r in records]
    r4_meas = [r["rep_raw"]["metrics_by_round"][-1]["ler_mwpm"] for r in records]
    r4_errs = [r["rep_raw"]["metrics_by_round"][-1]["ler_mwpm_std"] for r in records]
    r4_pred = [r["twin_repcode_preds"][r["rep_raw"]["rounds_list"][-1]] for r in records]

    x = np.arange(len(records))
    ax1_twin = ax1.twinx()
    w = 0.26
    ax1.bar(
        x - w,
        f_zzs,
        width=w,
        yerr=f_zz_errs,
        capsize=3,
        color="#1e3a8a",
        alpha=0.85,
        label="SRB Extracted $f_{ZZ}$ (MHz)",
    )
    ax1_twin.bar(
        x,
        r4_meas,
        width=w,
        yerr=r4_errs,
        capsize=3,
        color="#dc2626",
        alpha=0.85,
        label="Measured RepCode LER ($R=4$)",
    )
    ax1_twin.bar(
        x + w,
        r4_pred,
        width=w,
        color="#059669",
        alpha=0.85,
        label="Digital-Twin Pred LER ($R=4$)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.5)
    ax1.set_ylabel("Extracted $f_{ZZ}$ (MHz)", color="#1e3a8a")
    ax1_twin.set_ylabel("Phase-Flip Repetition Code LER ($R=4$)", color="#991b1b")
    ax1.set_title("A. Spatial Crosstalk & Held-Out QEC LER")
    ax1.grid(True, axis="y", alpha=0.25)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, frameon=True)

    # Panel B: Repetition Code LER vs Syndrome Rounds R across the 3 regions (Measured vs Twin)
    for rec, col in zip(records, colors):
        spec = rec["spec"]
        rounds = [m["rounds"] for m in rec["rep_raw"]["metrics_by_round"]]
        meas = [m["ler_mwpm"] for m in rec["rep_raw"]["metrics_by_round"]]
        errs = [m["ler_mwpm_std"] for m in rec["rep_raw"]["metrics_by_round"]]
        preds = [rec["twin_repcode_preds"][int(r)] for r in rounds]
        f_zz_v = rec["srb_analysis"]["fit"].zz_coupling_mhz

        ax2.errorbar(
            rounds,
            meas,
            yerr=errs,
            fmt="o-",
            color=col,
            capsize=3,
            linewidth=1.9,
            markersize=5,
            label=f"{spec.short_title} meas ($f_{{ZZ}}={f_zz_v:.2f}$ MHz)",
        )
        ax2.plot(
            rounds,
            preds,
            "s--",
            color=col,
            alpha=0.75,
            linewidth=1.5,
            markersize=4,
            label=f"{spec.short_title.split(':')[0]} twin pred",
        )

    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xlabel("Syndrome Extraction Rounds $R$")
    ax2.set_ylabel("Repetition Code Logical Error Rate (LER)")
    ax2.set_title(f"B. Live 5Q Repetition Code vs. Digital Twin ({mode_title})")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7.2, frameon=True)

    # Panel C: Rotated Surface Code (Corner Homogeneous vs Heterogeneous Empirical Map)
    sc_styles = [
        ("corner_homogeneous_projection", "Single-Pair Homogeneous Projection", "#dc2626", "^--"),
        ("heterogeneous_naive_decoder", "Heterogeneous Chip + Naive Decoder", "#2563eb", "s-."),
        ("heterogeneous_per_edge_decoder", "Heterogeneous Chip + Per-Edge Twin Decoder", "#059669", "D-"),
    ]
    for reg_key, label, col, fmt in sc_styles:
        pts = sorted([p for p in sc_pts if p.regime == reg_key], key=lambda p: p.distance)
        ds = [p.distance for p in pts]
        lers = [max(p.ler, 1e-6) for p in pts]
        errs = [p.ler_std for p in pts]
        ax3.errorbar(
            ds,
            lers,
            yerr=errs,
            fmt=fmt,
            color=col,
            capsize=3.5,
            linewidth=2.0,
            markersize=5.5,
            label=label,
        )

    ax3.set_yscale("log")
    ax3.set_xticks([3, 5, 7])
    ax3.set_xlabel("Rotated Surface Code Distance $d$ ($\\mathrm{rounds} = d$)")
    ax3.set_ylabel("Surface Code Logical Error Rate (LER)")
    ax3.set_title("C. Homogeneous vs. Spatial Twin Surface Code")
    ax3.grid(True, which="both", alpha=0.25)
    ax3.legend(loc="best", fontsize=7.8, frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _write_report(
    records: list[dict[str, Any]],
    sc_pts: list[QECBenchmarkPoint],
    *,
    mode_title: str,
    out_path: Path,
) -> None:
    f_zzs = np.asarray([r["srb_analysis"]["fit"].zz_coupling_mhz for r in records], dtype=float)
    r4_meas = np.asarray(
        [r["rep_raw"]["metrics_by_round"][-1]["ler_mwpm"] for r in records], dtype=float
    )
    r4_pred = np.asarray(
        [r["twin_repcode_preds"][r["rep_raw"]["rounds_list"][-1]] for r in records], dtype=float
    )
    corr_zz_ler = (
        float(np.corrcoef(f_zzs, r4_meas)[0, 1])
        if np.std(f_zzs) > 1e-9 and np.std(r4_meas) > 1e-9
        else 0.0
    )
    corr_pred_meas = (
        float(np.corrcoef(r4_pred, r4_meas)[0, 1])
        if np.std(r4_pred) > 1e-9 and np.std(r4_meas) > 1e-9
        else 0.0
    )

    lines = [
        f"# Phase 4 Spatial Crosstalk & Heterogeneous QEC Report ({mode_title})",
        "",
        "## 1. Multi-Region Simultaneous RB & Live 5-Qubit Repetition Code Summary",
        "",
        "| Region | Topology & 5Q Chain | SRB Job / File | $\\Delta\\mathrm{EPC}_a$ / $\\Delta\\mathrm{EPC}_b$ | Extracted $f_{ZZ}$ (MHz) | RepCode LER ($R=4$, Meas) | Digital-Twin LER ($R=4$, Pred) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]

    for rec in records:
        spec = rec["spec"]
        raw_srb = rec["srb_analysis"]["raw"]
        fit = rec["srb_analysis"]["fit"]
        m_r4 = rec["rep_raw"]["metrics_by_round"][-1]
        p_r4 = rec["twin_repcode_preds"][m_r4["rounds"]]
        zz_err = f" ± {fit.zz_coupling_mhz_err:.4f}" if fit.zz_coupling_mhz_err is not None else ""
        job_s = (raw_srb.get("job_ids") or ["local"])[0]
        lines.append(
            f"| **{spec.short_title}** | `{spec.topology_note}` | `{job_s}` | "
            f"`{raw_srb['delta_epc_a']:+.2e}` / `{raw_srb['delta_epc_b']:+.2e}` | "
            f"`{fit.zz_coupling_mhz:.4f}{zz_err}` | "
            f"`{m_r4['ler_mwpm']:.4f} ± {m_r4['ler_mwpm_std']:.4f}` | "
            f"`{p_r4:.4f}` |"
        )

    lines.extend(
        [
            "",
            f"- **Pearson correlation ($f_{{ZZ}}$ vs. Measured $R=4$ Repetition-Code LER):** `{corr_zz_ler:+.3f}`",
            f"- **Pearson correlation (Digital-Twin Predicted LER vs. Measured LER at $R=4$):** `{corr_pred_meas:+.3f}`",
            "",
            "## 2. Multi-Round Phase-Flip Repetition Code Trajectory ($R \\in \\{1, 2, 3, 4\\}$)",
            "",
            "| Region | RepCode Job | $R=1$ (Meas / Pred) | $R=2$ (Meas / Pred) | $R=3$ (Meas / Pred) | $R=4$ (Meas / Pred) | Adj. Detector Corr ($R=4$) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for rec in records:
        spec = rec["spec"]
        rep_raw = rec["rep_raw"]
        preds = rec["twin_repcode_preds"]
        r_job = (rep_raw.get("job_ids") or ["local"])[0]
        cells = [
            f"`{m['ler_mwpm']:.4f}` / `{preds[m['rounds']]:.4f}`"
            for m in rep_raw["metrics_by_round"]
        ]
        adj_c = rep_raw["metrics_by_round"][-1]["adjacent_detector_corr"]
        lines.append(
            f"| **{spec.short_title}** | `{r_job}` | " + " | ".join(cells) + f" | `{adj_c:+.5f}` |"
        )

    by_rd = {(p.regime, p.distance): p for p in sc_pts}
    lines.extend(
        [
            "",
            "## 3. Homogeneous Corner Extrapolation vs. Heterogeneous Multi-Region Surface Code ($60{,}000$ shots/point)",
            "",
            "| Surface Code Model | LER ($d=3$) | LER ($d=5$) | LER ($d=7$) | $\\Lambda_{3\\to 5}$ | $\\Lambda_{5\\to 7}$ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for key, label in (
        ("corner_homogeneous_projection", "Single-Pair Corner Homogeneous Projection"),
        ("heterogeneous_naive_decoder", "Empirical Heterogeneous Chip + Naive Decoder"),
        ("heterogeneous_per_edge_decoder", "Empirical Heterogeneous Chip + Per-Edge Twin Decoder"),
    ):
        p3, p5, p7 = by_rd[(key, 3)], by_rd[(key, 5)], by_rd[(key, 7)]
        l35 = compute_suppression_factor(p3.ler, p5.ler)
        l57 = compute_suppression_factor(p5.ler, p7.ler)
        l35_s = f"{l35:.2f}" if l35 is not None else "N/A"
        l57_s = f"{l57:.2f}" if l57 is not None else "N/A"
        lines.append(
            f"| **{label}** | `{p3.ler:.4e} ± {p3.ler_std:.1e}` | "
            f"`{p5.ler:.4e} ± {p5.ler_std:.1e}` | `{p7.ler:.4e} ± {p7.ler_std:.1e}` | "
            f"`{l35_s}` | `{l57_s}` |"
        )

    n5 = by_rd[("heterogeneous_naive_decoder", 5)].ler
    a5 = by_rd[("heterogeneous_per_edge_decoder", 5)].ler
    n7 = by_rd[("heterogeneous_naive_decoder", 7)].ler
    a7 = by_rd[("heterogeneous_per_edge_decoder", 7)].ler
    red5 = 100.0 * (n5 - a5) / n5 if n5 > 0 else 0.0
    red7 = 100.0 * (n7 - a7) / n7 if n7 > 0 else 0.0

    lines.extend(
        [
            "",
            f"- **Per-Edge Noise-Aware Decoder LER Reduction on Heterogeneous Grid:** "
            f"`{red5:+.1f}%` at $d=5$, `{red7:+.1f}%` at $d=7$.",
            "",
            "![Phase 4 Spatial Crosstalk and Heterogeneous QEC](../plots/phase4_spatial_qec_validation.png)",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 multi-region spatial QEC validation.")
    parser.add_argument("--dry-run", action="store_true", help="Run on local Qiskit Aer.")
    parser.add_argument("--live", action="store_true", help="Run against live IBM Quantum backend.")
    parser.add_argument("--reuse", action="store_true", help="Reuse latest saved JSONs if present.")
    parser.add_argument("--backend", type=str, default="ibm_fez")
    parser.add_argument("--sc-shots", type=int, default=60_000)
    args = parser.parse_args()

    dry_run = not args.live if not args.dry_run else True
    if args.live:
        dry_run = False

    records = collect_or_load_region_data(
        dry_run=dry_run,
        reuse=args.reuse,
        backend_name=args.backend,
    )

    pool_zz = [r["srb_analysis"]["fit"].zz_coupling_mhz for r in records]
    corner_zz = pool_zz[0]
    base_cal = load_ibm_fez_calibration(HARDWARE_DIR)

    sc_pts = run_heterogeneous_surface_code_benchmark(
        base_cal,
        pool_zz,
        corner_zz_mhz=corner_zz,
        distances=(3, 5, 7),
        shots=args.sc_shots,
        seed=400,
    )

    mode_title = "Qiskit Aer Ground Truth" if dry_run else f"Live IBM Quantum `{args.backend}`"
    suffix = "_aer" if dry_run else ""
    plot_path = PLOTS_DIR / f"phase4_spatial_qec_validation{suffix}.png"
    report_path = REPORTS_DIR / f"phase4_spatial_validation{suffix}.md"

    _plot_phase4(records, sc_pts, mode_title=mode_title, out_path=plot_path)
    _write_report(records, sc_pts, mode_title=mode_title, out_path=report_path)

    print(f"Phase 4 spatial validation complete ({mode_title}):")
    for rec in records:
        spec = rec["spec"]
        fit = rec["srb_analysis"]["fit"]
        m_r4 = rec["rep_raw"]["metrics_by_round"][-1]
        p_r4 = rec["twin_repcode_preds"][m_r4["rounds"]]
        print(
            f"  {spec.short_title:34s} | f_ZZ={fit.zz_coupling_mhz:.4f} MHz | "
            f"RepCode R=4 Meas LER={m_r4['ler_mwpm']:.4f} vs Twin Pred={p_r4:.4f}"
        )
    print(f"Saved plot:   {plot_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
