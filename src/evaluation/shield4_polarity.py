# -*- coding: utf-8 -*-
"""
SHIELD 4: Cellular Polarity, Circularity & Spindle-Shape Restoration (processed_v5)
===================================================================================
Validates bidirectional morphological polarity (circularity = 4*pi*Area/Perimeter^2 and
bounding-box aspect ratio) across ALL 4 finalized models on processed_v5/test (Seed 2026).
Reads `results/morphological_validation/full_test_morphometrics.csv`.
"""

import csv
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

MODELS = ["cyclegan", "cut", "ldm_v12", "ldm_v16"]
MODEL_LABELS = {
    "cyclegan": "CycleGAN v2",
    "cut": "CUT GAN",
    "ldm_v12": "LDM v12",
    "ldm_v16": "LDM v16 Stage 2",
}
MODEL_COLORS = {
    "cyclegan": "#f59e0b",
    "cut": "#8b5cf6",
    "ldm_v12": "#06b6d4",
    "ldm_v16": "#10b981",
}


def _safe_tests(out_c: np.ndarray, in_c: np.ndarray):
    diff = out_c - in_c
    if len(out_c) < 2 or np.allclose(diff, 0.0):
        return 0.0, 1.0, 0.0, 1.0
    t_res = stats.ttest_rel(out_c, in_c)
    t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
    p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    try:
        w_res = stats.wilcoxon(out_c, in_c)
        w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, p_w = 0.0, 1.0
    return t_stat, p_t, w_stat, p_w


def _compute_polarity_stats(task_rows: list, m: str, ref_target_circ: np.ndarray, task: str) -> dict:
    valid = [
        r for r in task_rows
        if float(r["input_area"]) > 0.0
        and float(r[f"{m}_area"]) > 0.0
        and float(r["input_circularity"]) > 0.0
        and float(r[f"{m}_circularity"]) > 0.0
    ]
    n_total = len(task_rows)
    n_valid = len(valid)
    if n_valid == 0:
        return {"n_valid": 0, "n_total": n_total}

    in_c = np.array([float(r["input_circularity"]) for r in valid], dtype=np.float64)
    out_c = np.array([float(r[f"{m}_circularity"]) for r in valid], dtype=np.float64)
    delta_c = out_c - in_c

    t_stat, p_t, w_stat, p_w = _safe_tests(out_c, in_c)
    ks_res = stats.ks_2samp(out_c, ref_target_circ)
    fidelity = float((np.mean(delta_c > 0) if task == "aging" else np.mean(delta_c < 0)) * 100.0)

    return {
        "n_valid": n_valid,
        "n_total": n_total,
        "in_circ_mean": float(np.mean(in_c)),
        "in_circ_std": float(np.std(in_c)),
        "in_circ_median": float(np.median(in_c)),
        "out_circ_mean": float(np.mean(out_c)),
        "out_circ_std": float(np.std(out_c)),
        "out_circ_median": float(np.median(out_c)),
        "delta_circ_mean": float(np.mean(delta_c)),
        "rel_shift_pct": float((np.mean(out_c) / np.mean(in_c) - 1.0) * 100.0),
        "directional_fidelity_pct": fidelity,
        "t_stat": t_stat,
        "p_value": p_t,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_w,
        "ks_vs_target_stat": float(ks_res.statistic),
        "ks_vs_target_p": float(ks_res.pvalue),
    }


def main():
    results_dir = os.path.join(root_dir, "results", "morphological_validation")
    artifact_dir = os.environ.get("AGY_ARTIFACT_DIR")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, "full_test_morphometrics.csv")
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    aging_rows = [r for r in rows if r["task"] == "aging"]
    rejuv_rows = [r for r in rows if r["task"] == "rejuvenation"]
    print(f"[*] Shield 4 loaded morphometrics: {len(aging_rows)} Aging + {len(rejuv_rows)} Rejuv = {len(rows)} cells")

    real_y_c = np.array([
        float(r["input_circularity"]) for r in aging_rows
        if float(r["input_area"]) > 0.0 and float(r["input_circularity"]) > 0.0
    ])
    real_s_c = np.array([
        float(r["input_circularity"]) for r in rejuv_rows
        if float(r["input_area"]) > 0.0 and float(r["input_circularity"]) > 0.0
    ])

    summary = {
        "cohort": {"aging_n": len(aging_rows), "rejuvenation_n": len(rejuv_rows), "total_n": len(rows)},
        "real_controls": {
            "young_valid_n": int(len(real_y_c)),
            "young_circ_mean": float(np.mean(real_y_c)),
            "young_circ_std": float(np.std(real_y_c)),
            "young_circ_median": float(np.median(real_y_c)),
            "senescent_valid_n": int(len(real_s_c)),
            "senescent_circ_mean": float(np.mean(real_s_c)),
            "senescent_circ_std": float(np.std(real_s_c)),
            "senescent_circ_median": float(np.median(real_s_c)),
        },
        "models": {},
    }

    lines = [
        "=" * 95,
        "SHIELD 4 REPORT: CELLULAR POLARITY, CIRCULARITY & SPINDLE RESTORATION (processed_v5/test)",
        f"Real Control Circularity: Young={np.mean(real_y_c):.4f} +/- {np.std(real_y_c):.4f} (Med {np.median(real_y_c):.3f}, N={len(real_y_c)}) | "
        f"Senescent={np.mean(real_s_c):.4f} +/- {np.std(real_s_c):.4f} (Med {np.median(real_s_c):.3f}, N={len(real_s_c)})",
        "=" * 95,
    ]

    for m in MODELS:
        s_ag = _compute_polarity_stats(aging_rows, m, real_s_c, "aging")
        s_rj = _compute_polarity_stats(rejuv_rows, m, real_y_c, "rejuvenation")
        summary["models"][m] = {"label": MODEL_LABELS[m], "aging": s_ag, "rejuvenation": s_rj}

        lines.append(f"\n[{MODEL_LABELS[m]}]")
        lines.append(
            f"  AGING (Young->Senes, valid={s_ag['n_valid']}/{s_ag['n_total']}): "
            f"Circ {s_ag['in_circ_mean']:.4f} -> {s_ag['out_circ_mean']:.4f} "
            f"(dC={s_ag['delta_circ_mean']:+.4f}, {s_ag['rel_shift_pct']:+.1f}%, Fidelity={s_ag['directional_fidelity_pct']:.1f}%) | "
            f"t={s_ag['t_stat']:.3f}, p={s_ag['p_value']:.3e} | KS_vs_Senes={s_ag['ks_vs_target_stat']:.4f} (p={s_ag['ks_vs_target_p']:.3e})"
        )
        lines.append(
            f"  REJUV (Senes->Young, valid={s_rj['n_valid']}/{s_rj['n_total']}): "
            f"Circ {s_rj['in_circ_mean']:.4f} -> {s_rj['out_circ_mean']:.4f} "
            f"(dC={s_rj['delta_circ_mean']:+.4f}, {s_rj['rel_shift_pct']:+.1f}%, Fidelity={s_rj['directional_fidelity_pct']:.1f}%) | "
            f"t={s_rj['t_stat']:.3f}, p={s_rj['p_value']:.3e} | KS_vs_Young={s_rj['ks_vs_target_stat']:.4f} (p={s_rj['ks_vs_target_p']:.3e})"
        )

    rep_path = os.path.join(results_dir, "polarity_statistical_report.txt")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    json_path = os.path.join(results_dir, "shield4_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved Report -> {rep_path}")
    print(f"[OK] Saved JSON   -> {json_path}")

    # 300 DPI Comparative Figure
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig = plt.figure(figsize=(20, 11), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], hspace=0.28, wspace=0.22)

    def _valid_out_circ(rows_list, m):
        return np.array([
            float(r[f"{m}_circularity"]) for r in rows_list
            if float(r["input_area"]) > 0.0 and float(r[f"{m}_area"]) > 0.0 and float(r[f"{m}_circularity"]) > 0.0
        ])

    # Panel A: Aging Polarity Loss
    ax1 = fig.add_subplot(gs[0, 0])
    data_ag = [real_y_c] + [_valid_out_circ(aging_rows, m) for m in MODELS] + [real_s_c]
    labels_ag = ["Young (In)"] + [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS] + ["Senescent (Ref)"]
    cols_ag = ["#3b82f6"] + [MODEL_COLORS[m] for m in MODELS] + ["#ef4444"]
    vp1 = ax1.violinplot(data_ag, showmeans=False, showmedians=False, showextrema=False)
    for pc, c in zip(vp1["bodies"], cols_ag):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    ax1.boxplot(
        data_ag, widths=0.18, patch_artist=True,
        boxprops=dict(facecolor="white", alpha=0.9),
        medianprops=dict(color="black", linewidth=1.8),
        flierprops=dict(marker="o", markersize=2, alpha=0.3),
    )
    ax1.set_xticks(range(1, len(labels_ag) + 1))
    ax1.set_xticklabels(labels_ag, fontsize=9, fontweight="bold")
    ax1.set_ylabel("Circularity (4π·Area / Perimeter²)", fontweight="bold")
    ax1.set_title("A. Cellular Polarity Loss in Aging (Young Spindle → Senescent Pancake)", fontweight="bold")

    # Panel B: Rejuvenation Spindle Restoration
    ax2 = fig.add_subplot(gs[0, 1])
    data_rj = [real_s_c] + [_valid_out_circ(rejuv_rows, m) for m in MODELS] + [real_y_c]
    labels_rj = ["Senescent (In)"] + [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS] + ["Young (Ref)"]
    cols_rj = ["#ef4444"] + [MODEL_COLORS[m] for m in MODELS] + ["#3b82f6"]
    vp2 = ax2.violinplot(data_rj, showmeans=False, showmedians=False, showextrema=False)
    for pc, c in zip(vp2["bodies"], cols_rj):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    ax2.boxplot(
        data_rj, widths=0.18, patch_artist=True,
        boxprops=dict(facecolor="white", alpha=0.9),
        medianprops=dict(color="black", linewidth=1.8),
        flierprops=dict(marker="o", markersize=2, alpha=0.3),
    )
    ax2.set_xticks(range(1, len(labels_rj) + 1))
    ax2.set_xticklabels(labels_rj, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Circularity (4π·Area / Perimeter²)", fontweight="bold")
    ax2.set_title("B. Spindle Shape Restoration in Rejuvenation (Pancake → Spindle)", fontweight="bold")

    # Panel C: Paired Delta Circularity Distributions for flagship LDM v16 Stage 2
    ax3 = fig.add_subplot(gs[1, 0])
    bins = np.linspace(-0.5, 0.5, 50)
    for m, ls in (("ldm_v16", "-"), ("cyclegan", "--")):
        da = np.array([
            float(r[f"{m}_circularity"]) - float(r["input_circularity"])
            for r in aging_rows
            if float(r["input_area"]) > 0 and float(r[f"{m}_area"]) > 0 and float(r[f"{m}_circularity"]) > 0 and float(r["input_circularity"]) > 0
        ])
        dr = np.array([
            float(r[f"{m}_circularity"]) - float(r["input_circularity"])
            for r in rejuv_rows
            if float(r["input_area"]) > 0 and float(r[f"{m}_area"]) > 0 and float(r[f"{m}_circularity"]) > 0 and float(r["input_circularity"]) > 0
        ])
        if m == "ldm_v16":
            ax3.hist(da, bins=bins, color="#ef4444", alpha=0.55, edgecolor="black", label=f"LDM v16 Aging ΔC (μ={np.mean(da):+.3f})")
            ax3.hist(dr, bins=bins, color="#3b82f6", alpha=0.55, edgecolor="black", label=f"LDM v16 Rejuv ΔC (μ={np.mean(dr):+.3f})")
        else:
            ax3.hist(da, bins=bins, histtype="step", linewidth=1.8, linestyle=ls, color="#f59e0b", label=f"CycleGAN Aging ΔC (μ={np.mean(da):+.3f})")
            ax3.hist(dr, bins=bins, histtype="step", linewidth=1.8, linestyle=ls, color="#a855f7", label=f"CycleGAN Rejuv ΔC (μ={np.mean(dr):+.3f})")
    ax3.axvline(0.0, color="black", linestyle="--", linewidth=1.5)
    ax3.set_xlabel("Paired ΔCircularity (Output - Input)", fontweight="bold")
    ax3.set_ylabel("Cell Count", fontweight="bold")
    ax3.set_title("C. Paired Polarity Shift Distributions (LDM v16 Stage 2 vs CycleGAN)", fontweight="bold")
    ax3.legend(fontsize=9)

    # Panel D: Summary Card
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#0f172a")
    ax4.set_xticks([])
    ax4.set_yticks([])
    ax4.set_title("D. 4-Model Circularity & Spindle Fidelity Summary", fontweight="bold", pad=10)

    y_pos = 0.88
    ax4.text(0.03, y_pos, "Model", color="#38bdf8", fontsize=9.5, fontweight="bold", transform=ax4.transAxes)
    ax4.text(0.28, y_pos, "Aging ΔC (Fid%)", color="#38bdf8", fontsize=9.5, fontweight="bold", transform=ax4.transAxes)
    ax4.text(0.58, y_pos, "Rejuv ΔC (Fid%)", color="#38bdf8", fontsize=9.5, fontweight="bold", transform=ax4.transAxes)
    ax4.text(0.97, y_pos, "p-val (Ag / Rj)", color="#38bdf8", fontsize=9.5, fontweight="bold", transform=ax4.transAxes, ha="right")
    y_pos -= 0.13

    for m in MODELS:
        ag = summary["models"][m]["aging"]
        rj = summary["models"][m]["rejuvenation"]
        col = "#4ade80" if m == "ldm_v16" else "white"
        fw = "bold" if m == "ldm_v16" else "normal"
        ax4.text(0.03, y_pos, MODEL_LABELS[m], color=col, fontsize=9, fontweight=fw, transform=ax4.transAxes)
        ax4.text(0.28, y_pos, f"{ag['delta_circ_mean']:+.4f} ({ag['directional_fidelity_pct']:.1f}%)", color=col, fontsize=8.8, fontweight=fw, transform=ax4.transAxes)
        ax4.text(0.58, y_pos, f"{rj['delta_circ_mean']:+.4f} ({rj['directional_fidelity_pct']:.1f}%)", color=col, fontsize=8.8, fontweight=fw, transform=ax4.transAxes)
        ax4.text(0.97, y_pos, f"{ag['p_value']:.1e} / {rj['p_value']:.1e}", color=col, fontsize=8.5, fontweight=fw, transform=ax4.transAxes, ha="right")
        y_pos -= 0.14

    ax4.text(
        0.03,
        0.12,
        f"Real Controls: Young μ={np.mean(real_y_c):.3f} | Senescent μ={np.mean(real_s_c):.3f}",
        color="#cbd5e1",
        fontsize=9,
        transform=ax4.transAxes,
    )

    plt.suptitle(
        f"Biological Shield 4: 4-Model Cellular Polarity & Spindle Restoration (processed_v5/test, N={len(rows)})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    out_fig = os.path.join(results_dir, "figure_cellular_polarity_circularity.png")
    plt.savefig(out_fig, bbox_inches="tight", dpi=300)
    plt.close()
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy2(out_fig, os.path.join(artifact_dir, "figure_cellular_polarity_circularity.png"))
    print(f"[OK] Saved 300 DPI Polarity Figure -> {out_fig}")
    print("\n[FINISHED] Shield 4 evaluation complete!")


if __name__ == "__main__":
    main()
