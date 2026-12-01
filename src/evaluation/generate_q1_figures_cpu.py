# -*- coding: utf-8 -*-
"""
CPU-Only Q1 Publication Figure Generator (Fig 4.2 and Fig 4.8)
--------------------------------------------------------------
Generates:
  1. results/figures/figure_4_2_sweep_and_5seed_master.png
  2. results/figures/figure_4_8_qualitative_4model_and_v16_trajectory.png
Uses Times New Roman serif styling, 300 DPI, clean white backgrounds, zero GPU.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONIOENCODING"] = "utf-8"

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "results" / "figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#1f2937",
        "axes.linewidth": 0.9,
        "xtick.color": "#111827",
        "ytick.color": "#111827",
        "text.color": "#111827",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
    }
)

MODEL_ORDER = [
    ("cut_gan", "CUT GAN\n(Ep 170)", "#d97706", "CUT GAN (Ep 170)"),
    ("cyclegan_v2", "CycleGAN v2\n(Ep 10)", "#2563eb", "CycleGAN v2 (Ep 10)"),
    ("ldm_v12_epoch_300", "LDM v12\n(Ep 300)", "#059669", "LDM v12 (Ep 300)"),
    ("ldm_v16_stage2_epoch_150", "LDM v16 Stage 2\n(Ep 150)", "#b91c1c", "LDM v16 Stage 2 (Ep 150)"),
]


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ldm_val_curve(csv_path: Path, val_col: str, epoch_offset: int = 0) -> tuple[list[int], list[float]]:
    """Load non-NaN validation curve deduplicating resumed epochs by keeping latest entry."""
    by_epoch: dict[int, float] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            ep = int(float(row["epoch"])) + epoch_offset
            raw_v = row[val_col]
            if raw_v.lower() != "nan":
                by_epoch[ep] = float(raw_v)
    eps = sorted(by_epoch.keys())
    return eps, [by_epoch[e] for e in eps]


def make_figure_4_2():
    cg_sweep = load_json(BASE_DIR / "results" / "generated" / "cyclegan_v2_sweep" / "cyclegan_v2_val_sweep_metrics.json")
    cut_sweep = load_json(BASE_DIR / "results" / "generated" / "cut_sweep" / "cut_sweep_metrics.json")
    four_way = load_json(BASE_DIR / "results" / "generated" / "four_way_seed_invariance_comparison.json")
    t43 = load_json(BASE_DIR / "results" / "generated" / "table4_3_structural_metrics.json")

    struct_map = {}
    for rec in t43:
        m = rec["model"]
        vals = (rec["aging_ssim"], rec["rejuv_ssim"], rec["aging_lpips"], rec["rejuv_lpips"])
        if "CycleGAN" in m:
            struct_map["cyclegan_v2"] = vals
        elif "CUT" in m:
            struct_map["cut_gan"] = vals
        elif "v12" in m:
            struct_map["ldm_v12_epoch_300"] = vals
        elif "v16" in m:
            struct_map["ldm_v16_stage2_epoch_150"] = vals

    fig, axes = plt.subplots(3, 2, figsize=(14.5, 13.8), dpi=300)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.935, bottom=0.055, wspace=0.30, hspace=0.34)
    fig.suptitle(
        "Validation Convergence (GANs vs. LDMs) and Four-Model Five-Seed Master Benchmark (processed_v5)",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    # ------------------------------------------------------------------
    # Panel A: Adversarial Validation Epoch Sweep (CycleGAN v2 & CUT on v5/val)
    # ------------------------------------------------------------------
    axA = axes[0, 0]
    cg_rows = sorted(cg_sweep["results"], key=lambda r: r["epoch"])
    ct_rows = sorted(cut_sweep["results"], key=lambda r: r["epoch"])

    cg_ep = [r["epoch"] for r in cg_rows]
    cg_acc = [r["overall_acc"] for r in cg_rows]
    cg_fid = [r["mean_fid"] for r in cg_rows]

    ct_ep = [r["epoch"] for r in ct_rows]
    ct_acc = [r["overall_acc"] for r in ct_rows]
    ct_fid = [r["mean_fid"] for r in ct_rows]

    l1 = axA.plot(cg_ep, cg_acc, color="#2563eb", lw=2.0, marker="o", ms=3.5, label="CycleGAN v2 ACC (%)")
    l2 = axA.plot(ct_ep, ct_acc, color="#d97706", lw=2.0, marker="s", ms=3.5, label="CUT GAN ACC (%)")
    axA.axvline(cg_sweep["best_epoch"], color="#2563eb", ls=":", lw=1.4, alpha=0.85)
    axA.axvline(cut_sweep["best_epoch"], color="#d97706", ls=":", lw=1.4, alpha=0.85)

    axA.annotate(
        f"CycleGAN Best\nEp {cg_sweep['best_epoch']}",
        xy=(cg_sweep["best_epoch"], cg_acc[0]),
        xytext=(cg_sweep["best_epoch"] + 16, 94.5),
        fontsize=8.5,
        color="#1e40af",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0),
    )
    ct_best_idx = ct_ep.index(cut_sweep["best_epoch"])
    axA.annotate(
        f"CUT Best\nEp {cut_sweep['best_epoch']}",
        xy=(cut_sweep["best_epoch"], ct_acc[ct_best_idx]),
        xytext=(cut_sweep["best_epoch"] - 48, 63.5),
        fontsize=8.5,
        color="#92400e",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.0),
    )

    axA.set_xlabel("Training Epoch", fontsize=10.2, fontweight="bold")
    axA.set_ylabel("Validation Overall Accuracy (%)", fontsize=10.2, fontweight="bold")
    axA.set_ylim(55, 102)
    axA.set_xlim(0, 210)
    axA.grid(True, ls="--", alpha=0.35)

    axA_r = axA.twinx()
    l3 = axA_r.plot(cg_ep, cg_fid, color="#2563eb", lw=1.5, ls="--", alpha=0.65, label="CycleGAN v2 Mean FID")
    l4 = axA_r.plot(ct_ep, ct_fid, color="#d97706", lw=1.5, ls="--", alpha=0.65, label="CUT GAN Mean FID")
    axA_r.set_ylabel("Validation Mean Target FID (Lower = Better)", fontsize=9.8, color="#4b5563")
    axA_r.set_ylim(45, 165)

    lines = l1 + l2 + l3 + l4
    labels = [ln.get_label() for ln in lines]
    axA.legend(lines, labels, loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92, ncol=2)
    axA.set_title("A. Adversarial Validation Epoch-Sweep Instability (v5/val)", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel B: Diffusion Validation Loss Convergence (LDM v12 & LDM v16 Stage 2)
    # ------------------------------------------------------------------
    axB_conv = axes[0, 1]
    v12_base_ep, v12_base_loss = load_ldm_val_curve(BASE_DIR / "results" / "generated" / "ldm" / "v12_v5_data" / "train_log.csv", "val_loss", 0)
    v12_lp_ep, v12_lp_loss = load_ldm_val_curve(BASE_DIR / "results" / "generated" / "ldm" / "v12_v5_data_lpips" / "train_log.csv", "val_loss", 250)
    v16_ep, v16_all = load_ldm_val_curve(BASE_DIR / "results" / "generated" / "ldm" / "v16_stage2_msc" / "train_log.csv", "val_all", 0)
    _, v16_yng = load_ldm_val_curve(BASE_DIR / "results" / "generated" / "ldm" / "v16_stage2_msc" / "train_log.csv", "val_young", 0)
    _, v16_sen = load_ldm_val_curve(BASE_DIR / "results" / "generated" / "ldm" / "v16_stage2_msc" / "train_log.csv", "val_senes", 0)

    axB_conv.plot(v12_base_ep, v12_base_loss, color="#059669", lw=1.9, marker="o", ms=2.6, label="LDM v12 Base MSE Val Loss (Ep 5–250)")
    axB_conv.plot(v12_lp_ep, v12_lp_loss, color="#059669", lw=1.9, ls="--", marker="s", ms=3.0, label="LDM v12 LPIPS FT Val Loss (Ep 255–300)")
    axB_conv.plot(v16_ep, v16_all, color="#b91c1c", lw=2.2, label="LDM v16 Stage 2 EMA Val All (Ep 2–150)")
    axB_conv.plot(v16_ep, v16_yng, color="#ef4444", lw=1.2, ls=":", alpha=0.8, label="LDM v16 Val Young Stratum")
    axB_conv.plot(v16_ep, v16_sen, color="#7f1d1d", lw=1.2, ls="-.", alpha=0.8, label="LDM v16 Val Senescent Stratum")

    axB_conv.axvline(250, color="#059669", ls=":", lw=1.2, alpha=0.7)
    axB_conv.text(246, 0.184, "LPIPS FT\n(+0.1 LPIPS)", ha="right", fontsize=8.0, color="#065f46", fontweight="bold")
    axB_conv.scatter([150], [v16_all[-1]], color="#b91c1c", edgecolor="#111827", s=55, zorder=6)
    axB_conv.annotate(
        f"v16 Selected\nEp 150 ({v16_all[-1]:.4f})",
        xy=(150, v16_all[-1]),
        xytext=(156, 0.164),
        fontsize=8.2,
        color="#991b1b",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0),
    )
    axB_conv.scatter([300], [v12_lp_loss[-1]], color="#059669", edgecolor="#111827", s=55, zorder=6)
    axB_conv.annotate(
        f"v12 Selected\nEp 300 ({v12_lp_loss[-1]:.4f})",
        xy=(300, v12_lp_loss[-1]),
        xytext=(240, 0.140),
        fontsize=8.2,
        color="#065f46",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
    )

    axB_conv.set_xlabel("Training Epoch", fontsize=10.2, fontweight="bold")
    axB_conv.set_ylabel("Validation Diffusion Loss (v5/val)", fontsize=10.2, fontweight="bold")
    axB_conv.set_xlim(0, 315)
    axB_conv.set_ylim(0.125, 0.198)
    axB_conv.grid(True, ls="--", alpha=0.35)
    axB_conv.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.92)
    axB_conv.set_title("B. Diffusion Validation Loss Convergence (v5/val)", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel C: 5-Seed Pareto Frontier (Target FID vs ResNet-18 ACC)
    # ------------------------------------------------------------------
    axB = axes[1, 0]
    label_offsets_ag = {
        "cut_gan": (6, -12),
        "cyclegan_v2": (-76, -2),
        "ldm_v12_epoch_300": (7, -11),
        "ldm_v16_stage2_epoch_150": (-24, 10),
    }
    label_offsets_rj = {
        "cut_gan": (6, 4),
        "cyclegan_v2": (7, -10),
        "ldm_v12_epoch_300": (7, -4),
        "ldm_v16_stage2_epoch_150": (6, -14),
    }
    short_names = {
        "cut_gan": "CUT",
        "cyclegan_v2": "CycleGAN v2",
        "ldm_v12_epoch_300": "LDM v12",
        "ldm_v16_stage2_epoch_150": "LDM v16",
    }

    for key, _, color, full_name in MODEL_ORDER:
        sm = four_way[key]["summary"]
        axB.errorbar(
            sm["aging_fid_mean"],
            sm["aging_acc_mean"],
            xerr=sm["aging_fid_std"],
            yerr=sm["aging_acc_std"],
            fmt="o",
            color=color,
            ms=8.5,
            capsize=3.5,
            lw=1.4,
            markeredgecolor="#111827",
            markeredgewidth=0.7,
        )
        dx, dy = label_offsets_ag[key]
        axB.annotate(
            f"{short_names[key]} (Ag)",
            (sm["aging_fid_mean"], sm["aging_acc_mean"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            fontweight="bold",
        )
        axB.errorbar(
            sm["reju_fid_mean"],
            sm["reju_acc_mean"],
            xerr=sm["reju_fid_std"],
            yerr=sm["reju_acc_std"],
            fmt="^",
            color=color,
            ms=8.5,
            capsize=3.5,
            lw=1.4,
            markeredgecolor="#111827",
            markeredgewidth=0.7,
        )
        dx_r, dy_r = label_offsets_rj[key]
        axB.annotate(
            f"{short_names[key]} (Rj)",
            (sm["reju_fid_mean"], sm["reju_acc_mean"]),
            xytext=(dx_r, dy_r),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            fontweight="bold",
        )

    axB.scatter([], [], marker="o", s=65, color="#374151", label="Aging (Young -> Senescent)")
    axB.scatter([], [], marker="^", s=65, color="#374151", label="Rejuvenation (Senescent -> Young)")
    axB.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.92)
    axB.set_xlabel("Target Inception FID (Lower = Better Distributional Fit)", fontsize=10.2, fontweight="bold")
    axB.set_ylabel("ResNet-18 Target Accuracy (%)", fontsize=10.2, fontweight="bold")
    axB.set_xlim(43, 72)
    axB.set_ylim(54, 101)
    axB.grid(True, ls="--", alpha=0.35)
    axB.set_title("C. Frozen Test Pareto Frontier (5 Seeds, N = 672)", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel D: Bidirectional Accuracy & >=4/5 Supermajority Consensus
    # ------------------------------------------------------------------
    axC = axes[1, 1]
    x = np.arange(len(MODEL_ORDER))
    w = 0.25

    ag_means = [four_way[k]["summary"]["aging_acc_mean"] for k, *_ in MODEL_ORDER]
    ag_stds = [four_way[k]["summary"]["aging_acc_std"] for k, *_ in MODEL_ORDER]
    rj_means = [four_way[k]["summary"]["reju_acc_mean"] for k, *_ in MODEL_ORDER]
    rj_stds = [four_way[k]["summary"]["reju_acc_std"] for k, *_ in MODEL_ORDER]
    ov_means = [four_way[k]["summary"]["overall_acc_mean"] for k, *_ in MODEL_ORDER]
    ov_stds = [four_way[k]["summary"]["overall_acc_std"] for k, *_ in MODEL_ORDER]

    ag_sup = [four_way[k]["determinism"]["aging_supermajority_4_of_5"] for k, *_ in MODEL_ORDER]
    rj_sup = [four_way[k]["determinism"]["reju_supermajority_4_of_5"] for k, *_ in MODEL_ORDER]

    b1 = axC.bar(x - w, ag_means, w, yerr=ag_stds, capsize=3, color="#93c5fd", edgecolor="#1e3a8a", label="Aging ACC (% ± SD)")
    b2 = axC.bar(x, rj_means, w, yerr=rj_stds, capsize=3, color="#fca5a5", edgecolor="#7f1d1d", label="Rejuv ACC (% ± SD)")
    b3 = axC.bar(x + w, ov_means, w, yerr=ov_stds, capsize=3, color="#cbd5e1", edgecolor="#334155", label="Overall ACC (% ± SD)")

    axC.scatter(x - w, ag_sup, marker="D", s=45, color="#1d4ed8", zorder=5, label="Aging >=4/5 Consensus (%)")
    axC.scatter(x, rj_sup, marker="D", s=45, color="#b91c1c", zorder=5, label="Rejuv >=4/5 Consensus (%)")

    for bars, stds in [(b1, ag_stds), (b2, rj_stds), (b3, ov_stds)]:
        for bar, sd in zip(bars, stds):
            h = bar.get_height()
            axC.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + sd + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    axC.set_xticks(x)
    axC.set_xticklabels([lbl for _, lbl, _, _ in MODEL_ORDER], fontsize=9.2, fontweight="bold")
    axC.set_ylabel("Accuracy / Consensus Rate (%)", fontsize=10.2, fontweight="bold")
    axC.set_ylim(45, 112)
    axC.grid(True, axis="y", ls="--", alpha=0.35)
    axC.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True, framealpha=0.92)
    axC.set_title("D. Conversion Accuracy & Cross-Seed >=4/5 Consensus", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel E: PassageClock v3.5 Delta-P
    # ------------------------------------------------------------------
    axD = axes[2, 0]
    ag_dp = [four_way[k]["summary"]["aging_delta_p_mean"] for k, *_ in MODEL_ORDER]
    ag_dp_sd = [four_way[k]["summary"]["aging_delta_p_std"] for k, *_ in MODEL_ORDER]
    rj_dp = [four_way[k]["summary"]["reju_delta_p_mean"] for k, *_ in MODEL_ORDER]
    rj_dp_sd = [four_way[k]["summary"]["reju_delta_p_std"] for k, *_ in MODEL_ORDER]

    w2 = 0.34
    d1 = axD.bar(x - w2 / 2, ag_dp, w2, yerr=ag_dp_sd, capsize=3, color="#f59e0b", edgecolor="#78350f", label="Aging ΔP (+Passage Shift)")
    d2 = axD.bar(x + w2 / 2, rj_dp, w2, yerr=rj_dp_sd, capsize=3, color="#0d9488", edgecolor="#134e4a", label="Rejuv ΔP (−Passage Shift)")
    axD.axhline(0, color="#111827", lw=1.0)

    for bar, sd in zip(d1, ag_dp_sd):
        h = bar.get_height()
        axD.text(bar.get_x() + bar.get_width() / 2.0, h + sd + 0.6, f"+{h:.2f}P", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for bar, sd in zip(d2, rj_dp_sd):
        h = bar.get_height()
        axD.text(bar.get_x() + bar.get_width() / 2.0, h - sd - 0.7, f"{h:.2f}P", ha="center", va="top", fontsize=8.2, fontweight="bold")

    axD.set_xticks(x)
    axD.set_xticklabels([lbl for _, lbl, _, _ in MODEL_ORDER], fontsize=9.2, fontweight="bold")
    axD.set_ylabel("PassageClock v3.5 Paired Shift ΔP (Passages)", fontsize=10.2, fontweight="bold")
    axD.set_ylim(-25.0, 18.0)
    axD.grid(True, axis="y", ls="--", alpha=0.35)
    axD.legend(loc="lower left", fontsize=8.2, frameon=True, framealpha=0.92)
    axD.set_title("E. PassageClock v3.5 Paired Shifts (ΔP, 5 Seeds)", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel F: Seed-2026 Structural Retention (SSIM) & Remodeling (LPIPS)
    # ------------------------------------------------------------------
    axF = axes[2, 1]
    ag_ssim = [struct_map[k][0] for k, *_ in MODEL_ORDER]
    rj_ssim = [struct_map[k][1] for k, *_ in MODEL_ORDER]
    ag_lpips = [struct_map[k][2] for k, *_ in MODEL_ORDER]
    rj_lpips = [struct_map[k][3] for k, *_ in MODEL_ORDER]

    w3 = 0.24
    s1 = axF.bar(x - 0.5 * w3, ag_ssim, w3, color="#60a5fa", edgecolor="#1e3a8a", label="Aging SSIM (Higher = Similar)")
    s2 = axF.bar(x + 0.5 * w3, rj_ssim, w3, color="#a7f3d0", edgecolor="#065f46", label="Rejuv SSIM (Higher = Similar)")
    for bar in list(s1) + list(s2):
        h = bar.get_height()
        axF.text(bar.get_x() + bar.get_width() / 2.0, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    axF.set_xticks(x)
    axF.set_xticklabels([lbl for _, lbl, _, _ in MODEL_ORDER], fontsize=9.2, fontweight="bold")
    axF.set_ylabel("Input–Output SSIM (Seed 2026)", fontsize=10.2, fontweight="bold")
    axF.set_ylim(0.60, 1.04)
    axF.grid(True, axis="y", ls="--", alpha=0.35)

    axF_r = axF.twinx()
    p1 = axF_r.plot(x - 0.5 * w3, ag_lpips, color="#991b1b", marker="o", ms=7, lw=1.8, label="Aging LPIPS (Lower = Pixel-Close)")
    p2 = axF_r.plot(x + 0.5 * w3, rj_lpips, color="#d97706", marker="^", ms=7, lw=1.8, ls="--", label="Rejuv LPIPS (Lower = Pixel-Close)")
    axF_r.set_ylabel("Perceptual Distance LPIPS (Higher = Remodeling)", fontsize=9.8, color="#7f1d1d")
    axF_r.set_ylim(0.10, 0.54)

    bars_handles, bars_labels = axF.get_legend_handles_labels()
    lp_handles, lp_labels = axF_r.get_legend_handles_labels()
    axF.legend(bars_handles + lp_handles, bars_labels + lp_labels, loc="lower left", fontsize=7.4, ncol=2, frameon=True, framealpha=0.92)
    axF.set_title("F. Structural Retention (SSIM) & Remodeling (LPIPS, Seed 2026)", fontsize=11.2, fontweight="bold", loc="left", pad=8)

    out_path = OUT_DIR / "figure_4_2_sweep_and_5seed_master.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Fig 4.2 -> {out_path}")


def select_qualitative_cells():
    morph_path = BASE_DIR / "results" / "morphological_validation" / "full_test_morphometrics.csv"
    morph = {(r["task"].lower(), r["filename"]): r for r in csv.DictReader(morph_path.open(encoding="utf-8"))}

    ag_csv = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed2026" / "aging_trajectory" / "aging_trajectory_per_sample.csv"
    rj_csv = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed2026" / "rejuvenation_trajectory" / "rejuvenation_trajectory_per_sample.csv"

    ag_traj = {r["filename"]: r for r in csv.DictReader(ag_csv.open(encoding="utf-8"))}
    rj_traj = {r["filename"]: r for r in csv.DictReader(rj_csv.open(encoding="utf-8"))}

    ag_candidates = []
    for fname, t in ag_traj.items():
        m = morph.get(("aging", fname))
        if not m:
            continue
        in_a = float(m["input_area"])
        v16_a = float(m["ldm_v16_area"])
        v12_a = float(m["ldm_v12_area"])
        confs = [float(t[f"step{i}_senescent_conf"]) for i in range(1, 6)]
        passages = [float(t[f"step{i}_passage"]) for i in range(1, 6)]
        if 22000 <= in_a <= 38000 and 58000 <= v16_a <= 88000 and v12_a >= 50000 and confs[-1] >= 0.92 and passages[-1] > float(t["calibrated_passage"]) + 4.0:
            mono = sum(confs[i] <= confs[i + 1] + 0.03 for i in range(4))
            score = mono * 10.0 + confs[-1] * 5.0 - abs(v16_a - 68000) / 10000.0
            ag_candidates.append((score, fname, m, t))
    ag_candidates.sort(key=lambda x: x[0], reverse=True)

    rj_candidates = []
    for fname, t in rj_traj.items():
        m = morph.get(("rejuvenation", fname))
        if not m:
            continue
        in_a = float(m["input_area"])
        v16_a = float(m["ldm_v16_area"])
        v12_a = float(m["ldm_v12_area"])
        confs = [float(t[f"step{i}_young_conf"]) for i in range(1, 6)]
        passages = [float(t[f"step{i}_passage"]) for i in range(1, 6)]
        if 60000 <= in_a <= 92000 and 20000 <= v16_a <= 34000 and v12_a <= 42000 and confs[-1] >= 0.90 and passages[-1] < float(t["calibrated_passage"]) - 8.0:
            mono = sum(confs[i] <= confs[i + 1] + 0.03 for i in range(4))
            score = mono * 10.0 + confs[-1] * 5.0 - abs(v16_a - 27000) / 10000.0
            rj_candidates.append((score, fname, m, t))
    rj_candidates.sort(key=lambda x: x[0], reverse=True)

    if len(ag_candidates) < 2 or len(rj_candidates) < 2:
        raise RuntimeError(f"Insufficient high-clarity candidates: aging={len(ag_candidates)}, rejuv={len(rj_candidates)}")

    return ag_candidates[:2], rj_candidates[:2]


def make_figure_4_8():
    ag_sel, rj_sel = select_qualitative_cells()
    print("Selected Aging exemplars:", [x[1] for x in ag_sel])
    print("Selected Rejuv exemplars:", [x[1] for x in rj_sel])

    fig = plt.figure(figsize=(15.5, 14.2), dpi=300)
    outer = gridspec.GridSpec(2, 1, height_ratios=[2.05, 1.15], hspace=0.26, left=0.055, right=0.985, top=0.885, bottom=0.04)
    fig.suptitle(
        "Qualitative Four-Model Counterfactual Comparison and Continuous Five-Step LDM v16 Trajectories (Seed 2026)",
        fontsize=14,
        fontweight="bold",
        y=0.972,
    )

    # ------------------------------------------------------------------
    # Panel A (4 rows x 5 cols)
    # ------------------------------------------------------------------
    gsA = gridspec.GridSpecFromSubplotSpec(4, 5, subplot_spec=outer[0], wspace=0.06, hspace=0.26)
    col_titles_A = [
        "Real Test Input",
        "CycleGAN v2 (Ep 10)",
        "CUT GAN (Ep 170)",
        "LDM v12 (Ep 300)",
        "LDM v16 Stage 2 (Ep 150)",
    ]

    rows_A = [
        ("Aging #1", "young", "aging", "aging_trajectory", ag_sel[0]),
        ("Aging #2", "young", "aging", "aging_trajectory", ag_sel[1]),
        ("Rejuv #1", "senescent", "rejuv", "rejuvenation_trajectory", rj_sel[0]),
        ("Rejuv #2", "senescent", "rejuv", "rejuvenation_trajectory", rj_sel[1]),
    ]

    for r_idx, (row_tag, real_sub, gan_sub, v16_sub, (_, fname, morph, _)) in enumerate(rows_A):
        in_area = float(morph["input_area"])
        paths_and_labels = [
            (
                BASE_DIR / "data" / "processed_v5" / "test" / real_sub / fname,
                f"Area: {in_area / 1000:.1f}k px²",
            ),
            (
                BASE_DIR / "results" / "generated" / "cyclegan_seed_sweep" / "seed_2026" / gan_sub / fname,
                f"Area: {float(morph['cyclegan_area']) / 1000:.1f}k ({((float(morph['cyclegan_area']) - in_area) / in_area * 100):+.0f}%)",
            ),
            (
                BASE_DIR / "results" / "generated" / "cut_seed_sweep" / "seed_2026" / gan_sub / fname,
                f"Area: {float(morph['cut_area']) / 1000:.1f}k ({((float(morph['cut_area']) - in_area) / in_area * 100):+.0f}%)",
            ),
            (
                BASE_DIR / "results" / "generated" / "seed_sweep" / "seed_2026" / gan_sub / fname,
                f"Area: {float(morph['ldm_v12_area']) / 1000:.1f}k ({((float(morph['ldm_v12_area']) - in_area) / in_area * 100):+.0f}%)",
            ),
            (
                BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed2026" / v16_sub / "gen_step5" / fname,
                f"Area: {float(morph['ldm_v16_area']) / 1000:.1f}k ({((float(morph['ldm_v16_area']) - in_area) / in_area * 100):+.0f}%)",
            ),
        ]

        for c_idx, (img_p, sub_lbl) in enumerate(paths_and_labels):
            ax = fig.add_subplot(gsA[r_idx, c_idx])
            ax.imshow(Image.open(img_p).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#b91c1c" if c_idx == 4 else "#374151")
                sp.set_linewidth(1.6 if c_idx == 4 else 0.9)
            if r_idx == 0:
                ax.set_title(col_titles_A[c_idx], fontsize=10.5, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(row_tag, fontsize=10, fontweight="bold", labelpad=6)
            ax.set_xlabel(sub_lbl, fontsize=8.3, labelpad=3)

    fig.text(
        0.055,
        0.930,
        "A. Cross-Model Translation Quality on Frozen Test MSCs (Morphological Area Shifts Annotated)",
        fontsize=11.5,
        fontweight="bold",
        ha="left",
    )

    # ------------------------------------------------------------------
    # Panel B (2 rows x 6 cols: Input + t1..t5 for LDM v16 Stage 2)
    # ------------------------------------------------------------------
    gsB = gridspec.GridSpecFromSubplotSpec(2, 6, subplot_spec=outer[1], wspace=0.06, hspace=0.38)
    fig.text(
        0.055,
        0.355,
        "B. LDM v16 Stage 2 Continuous Five-Step Trajectory Progression (PassageClock v3.5 & ResNet-18 Target Confidence)",
        fontsize=11.5,
        fontweight="bold",
        ha="left",
    )

    ag_fn, ag_t = ag_sel[0][1], ag_sel[0][3]
    rj_fn, rj_t = rj_sel[0][1], rj_sel[0][3]

    traj_specs = [
        (
            0,
            "Aging\nTrajectory",
            "young",
            "aging_trajectory",
            ag_fn,
            ag_t,
            "step{i}_senescent_conf",
            ["Input (Young)", "t1 (P6.0)", "t2 (P8.5)", "t3 (P11.5)", "t4 (P14.5)", "t5 (P17.5/20)"],
        ),
        (
            1,
            "Rejuvenation\nTrajectory",
            "senescent",
            "rejuvenation_trajectory",
            rj_fn,
            rj_t,
            "step{i}_young_conf",
            ["Input (Senes.)", "t1 (P14.5)", "t2 (P11.5)", "t3 (P8.5)", "t4 (P6.0)", "t5 (P3.5)"],
        ),
    ]

    for r_idx, row_lbl, real_sub, v16_sub, fname, trow, conf_tpl, step_titles in traj_specs:
        # Column 0: Real Input
        ax0 = fig.add_subplot(gsB[r_idx, 0])
        ax0.imshow(Image.open(BASE_DIR / "data" / "processed_v5" / "test" / real_sub / fname).convert("RGB"))
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.set_title(step_titles[0], fontsize=9.8, fontweight="bold", pad=5)
        ax0.set_ylabel(row_lbl, fontsize=9.8, fontweight="bold", labelpad=6)
        cal_p = float(trow["calibrated_passage"])
        ax0.set_xlabel(f"Clock: {cal_p:.1f}P (Baseline)", fontsize=8.1, labelpad=3)

        # Columns 1..5: gen_step1 .. gen_step5
        for step_i in range(1, 6):
            ax = fig.add_subplot(gsB[r_idx, step_i])
            img_p = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed2026" / v16_sub / f"gen_step{step_i}" / fname
            ax.imshow(Image.open(img_p).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#b91c1c" if step_i == 5 else "#374151")
                sp.set_linewidth(1.5 if step_i == 5 else 0.9)
            ax.set_title(step_titles[step_i], fontsize=9.8, fontweight="bold", pad=5)
            p_pred = float(trow[f"step{step_i}_passage"])
            conf_pct = float(trow[conf_tpl.format(i=step_i)]) * 100.0
            ax.set_xlabel(f"Clock: {p_pred:.1f}P | Conf: {conf_pct:.0f}%", fontsize=8.1, labelpad=3)

    out_path = OUT_DIR / "figure_4_8_qualitative_4model_and_v16_trajectory.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Fig 4.8 -> {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_figure_4_2()
    make_figure_4_8()


if __name__ == "__main__":
    main()
