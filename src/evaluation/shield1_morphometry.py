# -*- coding: utf-8 -*-
"""
SHIELD 1: Cellular Morphometry, Difference Mapping & Manifold Population Alignment (processed_v5)
=================================================================================================
Evaluates physical single-cell morphometrics across ALL 4 finalized models on processed_v5/test:
  - CycleGAN v2 (Epoch 10, Seed 2026)
  - CUT GAN (Epoch 170, Seed 2026)
  - LDM v12 (Epoch 300, Seed 2026)
  - LDM v16 Stage 2 MSC (Epoch 150 Step 5, Seed 2026)

Uses precomputed Mask R-CNN segmentation caches (`scratch/mrcnn_masks_v5_*.npy`).
Outputs CSV, JSON summary, statistical hypothesis report, violin plots, and exemplar panels
to `results/morphological_validation/`.
"""

import argparse
import csv
import json
import os
import shutil
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import skimage.io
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
VALID_EXTS = (".jpg", ".jpeg", ".png")


def _load_mask_dict(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing Mask R-CNN cache: {path}. Run mrcnn_mask_extractor.py --target all first."
        )
    loaded = np.load(path, allow_pickle=True)
    return loaded.item() if (hasattr(loaded, "shape") and loaded.ndim == 0) else dict(loaded)


def get_paths(base_dir: str):
    scratch_dir = os.path.join(base_dir, "scratch")
    return {
        "input_dir": {
            "aging": os.path.join(base_dir, "data", "processed_v5", "test", "young"),
            "rejuvenation": os.path.join(base_dir, "data", "processed_v5", "test", "senescent"),
        },
        "input_masks": {
            "aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_input_young.npy")),
            "rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_input_senescent.npy")),
        },
        "models": {
            "cyclegan": {
                "aging": os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "aging"),
                "rejuvenation": os.path.join(base_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "rejuv"),
                "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cyclegan_aging.npy")),
                "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cyclegan_rejuv.npy")),
            },
            "cut": {
                "aging": os.path.join(base_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "aging"),
                "rejuvenation": os.path.join(base_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "rejuv"),
                "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cut_aging.npy")),
                "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cut_rejuv.npy")),
            },
            "ldm_v12": {
                "aging": os.path.join(base_dir, "results", "generated", "seed_sweep", "seed_2026", "aging"),
                "rejuvenation": os.path.join(base_dir, "results", "generated", "seed_sweep", "seed_2026", "rejuv"),
                "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v12_aging.npy")),
                "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v12_rejuv.npy")),
            },
            "ldm_v16": {
                "aging": os.path.join(
                    base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory", "gen_step5"
                ),
                "rejuvenation": os.path.join(
                    base_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory", "gen_step5"
                ),
                "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_aging.npy")),
                "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_rejuv.npy")),
            },
        },
    }


def compute_morphometrics(mask: np.ndarray) -> dict:
    mask_bool = np.asarray(mask, dtype=bool)
    area = float(np.sum(mask_bool))
    if area <= 0.0:
        return {"area": 0.0, "perimeter": 0.0, "circularity": 0.0, "aspect_ratio": 1.0}
    contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    _, _, w, h = cv2.boundingRect(mask_bool.astype(np.uint8))
    aspect_ratio = float(w) / float(h) if h > 0 else 1.0
    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "aspect_ratio": aspect_ratio,
    }


def draw_contour_overlay(img_rgb, mask, color=(0, 255, 0), thickness=2):
    overlay = img_rgb.copy()
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if np.any(mask_u8):
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, thickness)
    return overlay


def compute_difference_map(img_target, img_input, mask_input):
    diff = np.mean(np.abs(img_target.astype(np.float32) - img_input.astype(np.float32)), axis=-1)
    mask_bool = np.asarray(mask_input) > 0
    if np.any(mask_bool) and np.any(~mask_bool):
        in_cell_diff = float(np.mean(diff[mask_bool]))
        bg_diff = float(np.mean(diff[~mask_bool]))
        cdi = in_cell_diff / (bg_diff + 1e-6)
    else:
        cdi = 0.0
    return diff, float(cdi)


def _safe_paired_tests(out_vals: np.ndarray, in_vals: np.ndarray):
    diff = out_vals - in_vals
    if len(out_vals) < 2 or np.allclose(diff, 0.0):
        return 0.0, 1.0, 0.0, 1.0
    t_res = stats.ttest_rel(out_vals, in_vals)
    t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
    p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
    try:
        w_res = stats.wilcoxon(out_vals, in_vals)
        w_stat = float(w_res.statistic)
        p_w = float(w_res.pvalue)
    except Exception:
        w_stat, p_w = 0.0, 1.0
    return t_stat, p_t, w_stat, p_w


def _compute_model_task_stats(task_rows: list, model_key: str, ref_target_areas: np.ndarray, task: str) -> dict:
    valid = [
        r for r in task_rows
        if float(r["input_area"]) > 0.0 and float(r[f"{model_key}_area"]) > 0.0
    ]
    n_total = len(task_rows)
    n_valid = len(valid)
    if n_valid == 0:
        return {"n_valid": 0, "n_total": n_total}

    in_a = np.array([float(r["input_area"]) for r in valid], dtype=np.float64)
    out_a = np.array([float(r[f"{model_key}_area"]) for r in valid], dtype=np.float64)
    delta_a = np.array([float(r[f"{model_key}_delta_area"]) for r in valid], dtype=np.float64)
    cdis = np.array([float(r[f"{model_key}_cdi"]) for r in valid], dtype=np.float64)

    t_stat, p_t, w_stat, p_w = _safe_paired_tests(out_a, in_a)
    ks_res = stats.ks_2samp(out_a, ref_target_areas)
    q10, q90 = np.percentile(ref_target_areas, [10, 90])
    phys_match_pct = float(np.mean((out_a >= q10) & (out_a <= q90)) * 100.0)
    dir_fidelity_pct = float(
        (np.mean(delta_a > 0) if task == "aging" else np.mean(delta_a < 0)) * 100.0
    )

    return {
        "n_valid": n_valid,
        "n_total": n_total,
        "input_area_mean": float(np.mean(in_a)),
        "input_area_std": float(np.std(in_a)),
        "input_area_median": float(np.median(in_a)),
        "out_area_mean": float(np.mean(out_a)),
        "out_area_std": float(np.std(out_a)),
        "out_area_median": float(np.median(out_a)),
        "delta_area_mean_pct": float(np.mean(delta_a)),
        "delta_area_median_pct": float(np.median(delta_a)),
        "mean_cdi": float(np.mean(cdis)),
        "median_cdi": float(np.median(cdis)),
        "directional_fidelity_pct": dir_fidelity_pct,
        "physiological_range_10_90_pct": phys_match_pct,
        "target_q10": float(q10),
        "target_q90": float(q90),
        "t_stat": t_stat,
        "p_value": p_t,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_w,
        "ks_vs_target_stat": float(ks_res.statistic),
        "ks_vs_target_p": float(ks_res.pvalue),
    }


def evaluate_population(paths: dict, results_dir: str, artifact_dir: str):
    print("\n" + "=" * 85)
    print("RUNNING SHIELD 1: FULL POPULATION MORPHOMETRIC EVALUATION (processed_v5, 4 MODELS)")
    print("=" * 85, flush=True)

    records = []
    for task in ("aging", "rejuvenation"):
        in_dir = paths["input_dir"][task]
        files = sorted([f for f in os.listdir(in_dir) if f.lower().endswith(VALID_EXTS)])
        print(f"[*] Evaluating {task.upper()} cohort (N={len(files)})...", flush=True)

        for idx, fname in enumerate(files):
            img_in = skimage.io.imread(os.path.join(in_dir, fname))
            if img_in.ndim == 2:
                img_in = np.stack([img_in] * 3, axis=-1)
            mask_in = np.asarray(paths["input_masks"][task].get(fname, np.zeros(img_in.shape[:2], dtype=bool))) > 0
            m_in = compute_morphometrics(mask_in)

            rec = {
                "task": task,
                "filename": fname,
                "input_area": round(m_in["area"], 1),
                "input_perimeter": round(m_in["perimeter"], 2),
                "input_circularity": round(m_in["circularity"], 4),
                "input_aspect_ratio": round(m_in["aspect_ratio"], 4),
            }

            for m in MODELS:
                m_spec = paths["models"][m]
                img_out = skimage.io.imread(os.path.join(m_spec[task], fname))
                if img_out.ndim == 2:
                    img_out = np.stack([img_out] * 3, axis=-1)
                mask_out = np.asarray(
                    m_spec[f"masks_{task}"].get(fname, np.zeros(img_out.shape[:2], dtype=bool))
                ) > 0
                m_out = compute_morphometrics(mask_out)
                _, cdi = compute_difference_map(img_out, img_in, mask_in)
                d_area = ((m_out["area"] - m_in["area"]) / m_in["area"] * 100.0) if m_in["area"] > 0 else 0.0

                rec[f"{m}_area"] = round(m_out["area"], 1)
                rec[f"{m}_perimeter"] = round(m_out["perimeter"], 2)
                rec[f"{m}_circularity"] = round(m_out["circularity"], 4)
                rec[f"{m}_aspect_ratio"] = round(m_out["aspect_ratio"], 4)
                rec[f"{m}_delta_area"] = round(d_area, 2)
                rec[f"{m}_cdi"] = round(cdi, 4)

            records.append(rec)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(files):
                print(f"    [{idx + 1}/{len(files)}] Done", flush=True)

    csv_path = os.path.join(results_dir, "full_test_morphometrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] Saved CSV -> {csv_path}", flush=True)

    aging_rows = [r for r in records if r["task"] == "aging"]
    rejuv_rows = [r for r in records if r["task"] == "rejuvenation"]
    real_young_areas = np.array([float(r["input_area"]) for r in aging_rows if float(r["input_area"]) > 0.0])
    real_senes_areas = np.array([float(r["input_area"]) for r in rejuv_rows if float(r["input_area"]) > 0.0])

    summary = {
        "cohort": {"aging_n": len(aging_rows), "rejuvenation_n": len(rejuv_rows), "total_n": len(records)},
        "real_controls": {
            "young_valid_n": int(len(real_young_areas)),
            "young_area_mean": float(np.mean(real_young_areas)),
            "young_area_std": float(np.std(real_young_areas)),
            "young_area_median": float(np.median(real_young_areas)),
            "senescent_valid_n": int(len(real_senes_areas)),
            "senescent_area_mean": float(np.mean(real_senes_areas)),
            "senescent_area_std": float(np.std(real_senes_areas)),
            "senescent_area_median": float(np.median(real_senes_areas)),
        },
        "models": {},
    }

    lines = [
        "=" * 95,
        "SHIELD 1 STATISTICAL HYPOTHESIS REPORT: CELLULAR MORPHOMETRY (processed_v5/test, Seed 2026)",
        f"Test Cohort: N = {len(records)} pairs ({len(aging_rows)} Aging, {len(rejuv_rows)} Rejuvenation)",
        f"Real Control Valid Masks: Young={len(real_young_areas)}/{len(aging_rows)} "
        f"(Mean {np.mean(real_young_areas):.1f} +/- {np.std(real_young_areas):.1f} px, Med {np.median(real_young_areas):.1f}) | "
        f"Senescent={len(real_senes_areas)}/{len(rejuv_rows)} "
        f"(Mean {np.mean(real_senes_areas):.1f} +/- {np.std(real_senes_areas):.1f} px, Med {np.median(real_senes_areas):.1f})",
        "=" * 95,
    ]

    for m in MODELS:
        s_ag = _compute_model_task_stats(aging_rows, m, real_senes_areas, "aging")
        s_rj = _compute_model_task_stats(rejuv_rows, m, real_young_areas, "rejuvenation")
        summary["models"][m] = {"label": MODEL_LABELS[m], "aging": s_ag, "rejuvenation": s_rj}

        lines.append(f"\n[{MODEL_LABELS[m]}]")
        lines.append(
            f"  AGING (Young->Senes, valid={s_ag['n_valid']}/{s_ag['n_total']}): "
            f"Area {s_ag['input_area_mean']:.1f} -> {s_ag['out_area_mean']:.1f} px "
            f"(dArea={s_ag['delta_area_mean_pct']:+.2f}%, Fidelity={s_ag['directional_fidelity_pct']:.1f}%, "
            f"CDI={s_ag['mean_cdi']:.2f}x, Phys10-90={s_ag['physiological_range_10_90_pct']:.1f}%) | "
            f"t={s_ag['t_stat']:.3f}, p={s_ag['p_value']:.3e} | KS_vs_Senes={s_ag['ks_vs_target_stat']:.4f} (p={s_ag['ks_vs_target_p']:.3e})"
        )
        lines.append(
            f"  REJUV (Senes->Young, valid={s_rj['n_valid']}/{s_rj['n_total']}): "
            f"Area {s_rj['input_area_mean']:.1f} -> {s_rj['out_area_mean']:.1f} px "
            f"(dArea={s_rj['delta_area_mean_pct']:+.2f}%, Fidelity={s_rj['directional_fidelity_pct']:.1f}%, "
            f"CDI={s_rj['mean_cdi']:.2f}x, Phys10-90={s_rj['physiological_range_10_90_pct']:.1f}%) | "
            f"t={s_rj['t_stat']:.3f}, p={s_rj['p_value']:.3e} | KS_vs_Young={s_rj['ks_vs_target_stat']:.4f} (p={s_rj['ks_vs_target_p']:.3e})"
        )

    rep_path = os.path.join(results_dir, "statistical_hypothesis_report.txt")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    json_path = os.path.join(results_dir, "shield1_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved Report -> {rep_path}")
    print(f"[OK] Saved JSON   -> {json_path}")

    # 4-Panel Population Figure
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=300)

    def _valid_vals(rows_list, col):
        return np.array([float(r[col]) for r in rows_list if float(r[col]) > 0.0 and float(r["input_area"]) > 0.0])

    # Panel A: Aging Surface Area
    data_a = [real_young_areas] + [_valid_vals(aging_rows, f"{m}_area") for m in MODELS] + [real_senes_areas]
    labels_a = ["Young\n(Input)"] + [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS] + ["Senescent\n(Target)"]
    cols_a = ["#3b82f6"] + [MODEL_COLORS[m] for m in MODELS] + ["#ef4444"]
    vp_a = axes[0, 0].violinplot(data_a, showmeans=False, showmedians=True)
    for pc, c in zip(vp_a["bodies"], cols_a):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[0, 0].set_xticks(range(1, len(labels_a) + 1))
    axes[0, 0].set_xticklabels(labels_a, fontsize=9, fontweight="bold")
    axes[0, 0].set_ylabel("Cell Surface Area (px)", fontweight="bold")
    axes[0, 0].set_title("A) Aging (Young -> Senescent): Cell Surface Area Distribution", fontweight="bold")

    # Panel B: Rejuvenation Surface Area
    data_b = [real_senes_areas] + [_valid_vals(rejuv_rows, f"{m}_area") for m in MODELS] + [real_young_areas]
    labels_b = ["Senescent\n(Input)"] + [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS] + ["Young\n(Target)"]
    cols_b = ["#ef4444"] + [MODEL_COLORS[m] for m in MODELS] + ["#3b82f6"]
    vp_b = axes[0, 1].violinplot(data_b, showmeans=False, showmedians=True)
    for pc, c in zip(vp_b["bodies"], cols_b):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[0, 1].set_xticks(range(1, len(labels_b) + 1))
    axes[0, 1].set_xticklabels(labels_b, fontsize=9, fontweight="bold")
    axes[0, 1].set_ylabel("Cell Surface Area (px)", fontweight="bold")
    axes[0, 1].set_title("B) Rejuvenation (Senescent -> Young): Cell Surface Area Distribution", fontweight="bold")

    # Panel C: Paired Delta Area (%) across models (Aging vs Rejuvenation)
    delta_data = []
    delta_labels = []
    delta_cols = []
    for m in MODELS:
        da = np.array([float(r[f"{m}_delta_area"]) for r in aging_rows if float(r["input_area"]) > 0 and float(r[f"{m}_area"]) > 0])
        dr = np.array([float(r[f"{m}_delta_area"]) for r in rejuv_rows if float(r["input_area"]) > 0 and float(r[f"{m}_area"]) > 0])
        delta_data.extend([da, dr])
        delta_labels.extend([f"{MODEL_LABELS[m]}\nAging", f"{MODEL_LABELS[m]}\nRejuv"])
        delta_cols.extend([MODEL_COLORS[m], MODEL_COLORS[m]])
    vp_c = axes[1, 0].violinplot(delta_data, showmeans=False, showmedians=True)
    for pc, c in zip(vp_c["bodies"], delta_cols):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[1, 0].axhline(0.0, color="black", linestyle="--", alpha=0.7)
    axes[1, 0].set_xticks(range(1, len(delta_labels) + 1))
    axes[1, 0].set_xticklabels(delta_labels, fontsize=8, fontweight="bold")
    axes[1, 0].set_ylabel("Paired Area Change ΔArea (%)", fontweight="bold")
    axes[1, 0].set_title("C) Bidirectional Morphological ΔArea (%) by Model", fontweight="bold")

    # Panel D: CDI Comparison
    cdi_data = []
    cdi_labels = []
    cdi_cols = []
    for m in MODELS:
        ca = np.array([float(r[f"{m}_cdi"]) for r in aging_rows if float(r["input_area"]) > 0])
        cr = np.array([float(r[f"{m}_cdi"]) for r in rejuv_rows if float(r["input_area"]) > 0])
        cdi_data.extend([ca, cr])
        cdi_labels.extend([f"{MODEL_LABELS[m]}\nAging", f"{MODEL_LABELS[m]}\nRejuv"])
        cdi_cols.extend([MODEL_COLORS[m], MODEL_COLORS[m]])
    vp_d = axes[1, 1].violinplot(cdi_data, showmeans=False, showmedians=True)
    for pc, c in zip(vp_d["bodies"], cdi_cols):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[1, 1].axhline(1.0, color="red", linestyle="--", alpha=0.7)
    axes[1, 1].set_xticks(range(1, len(cdi_labels) + 1))
    axes[1, 1].set_xticklabels(cdi_labels, fontsize=8, fontweight="bold")
    axes[1, 1].set_ylabel("Change Density Index (CDI = In-Cell / BG Diff)", fontweight="bold")
    axes[1, 1].set_title("D) Foreground Specificity (CDI > 1.0x) Across Models", fontweight="bold")

    plt.suptitle(
        f"Shield 1: 4-Model Morphological & Population Validation (processed_v5/test, N={len(records)})",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    out_fig = os.path.join(results_dir, "figure_population_violin_plots.png")
    plt.savefig(out_fig, bbox_inches="tight", dpi=300)
    plt.close()
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy2(out_fig, os.path.join(artifact_dir, "figure_population_violin_plots.png"))
    print(f"[OK] Generated -> {out_fig}")

    return records


def render_exemplar_panels(paths: dict, records: list, results_dir: str, artifact_dir: str):
    print("\n" + "=" * 85)
    print("RUNNING SHIELD 1: 4-MODEL EXEMPLAR MORPHOLOGICAL PANELS")
    print("=" * 85, flush=True)

    for task, title, out_fig in (
        (
            "aging",
            "Shield 1 (Aging: Young -> Senescent) — 4-Model Single-Cell Morphometry Comparison",
            "figure_aging_morphological_validation.png",
        ),
        (
            "rejuvenation",
            "Shield 1 (Rejuvenation: Senescent -> Young) — 4-Model Single-Cell Morphometry Comparison",
            "figure_rejuvenation_morphological_validation.png",
        ),
    ):
        cand = [
            r for r in records
            if r["task"] == task
            and float(r["input_area"]) > 1500
            and all(float(r[f"{m}_area"]) > 500 for m in MODELS)
        ]
        # Rank so exemplar rows highlight expected directional transition + clean foreground CDI
        if task == "aging":
            cand.sort(key=lambda r: float(r["ldm_v16_delta_area"]) + 10.0 * float(r["ldm_v16_cdi"]), reverse=True)
        else:
            cand.sort(key=lambda r: -float(r["ldm_v16_delta_area"]) + 10.0 * float(r["ldm_v16_cdi"]), reverse=True)

        chosen = [r["filename"] for r in cand[:3]]
        if not chosen:
            chosen = [r["filename"] for r in records if r["task"] == task][:3]

        fig = plt.figure(figsize=(22, 4.3 * len(chosen)), dpi=300)
        gs = gridspec.GridSpec(len(chosen), 5, wspace=0.08, hspace=0.18)
        col_titles = ["Input Cell\n(Ground-Truth Mask)"] + [f"{MODEL_LABELS[m]}\n(Seed 2026)" for m in MODELS]

        for row_idx, fname in enumerate(chosen):
            img_in = skimage.io.imread(os.path.join(paths["input_dir"][task], fname))
            mask_in = paths["input_masks"][task][fname]
            m_in = compute_morphometrics(mask_in)
            ov_in = draw_contour_overlay(img_in, mask_in, (255, 255, 0), 2)

            ax0 = fig.add_subplot(gs[row_idx, 0])
            ax0.imshow(ov_in)
            ax0.set_xticks([])
            ax0.set_yticks([])
            if row_idx == 0:
                ax0.set_title(col_titles[0], fontsize=11, fontweight="bold", pad=10)
            ax0.set_ylabel(f"{fname[:24]}\nArea: {int(m_in['area']):,} px", fontsize=9, fontweight="bold")

            for col_idx, m in enumerate(MODELS, start=1):
                m_spec = paths["models"][m]
                img_out = skimage.io.imread(os.path.join(m_spec[task], fname))
                mask_out = m_spec[f"masks_{task}"][fname]
                m_out = compute_morphometrics(mask_out)
                _, cdi = compute_difference_map(img_out, img_in, mask_in)
                d_area = ((m_out["area"] - m_in["area"]) / (m_in["area"] + 1e-6)) * 100.0
                ov_out = draw_contour_overlay(img_out, mask_out, (0, 255, 0), 2)

                ax = fig.add_subplot(gs[row_idx, col_idx])
                ax.imshow(ov_out)
                ax.set_xticks([])
                ax.set_yticks([])
                if row_idx == 0:
                    ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=10)
                ax.text(
                    0.04,
                    0.06,
                    f"Area: {int(m_out['area']):,} px\nΔArea: {d_area:+.1f}% | CDI: {cdi:.2f}x",
                    transform=ax.transAxes,
                    color="white",
                    fontsize=8.5,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.72),
                )

        plt.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
        out_path = os.path.join(results_dir, out_fig)
        plt.savefig(out_path, bbox_inches="tight", dpi=300)
        plt.close()
        if artifact_dir and os.path.exists(artifact_dir):
            shutil.copy2(out_path, os.path.join(artifact_dir, out_fig))
        print(f"[OK] Generated Exemplar Panel -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Shield 1: 4-Model Morphometry & Population Alignment (processed_v5)")
    parser.add_argument("--mode", choices=["all", "exemplars", "population"], default="all")
    args = parser.parse_args()

    results_dir = os.path.join(root_dir, "results", "morphological_validation")
    artifact_dir = os.environ.get("AGY_ARTIFACT_DIR")
    os.makedirs(results_dir, exist_ok=True)

    paths = get_paths(root_dir)
    records = evaluate_population(paths, results_dir, artifact_dir)
    if args.mode in ("exemplars", "all"):
        render_exemplar_panels(paths, records, results_dir, artifact_dir)

    print("\n[FINISHED] Shield 1 evaluation complete!")


if __name__ == "__main__":
    main()
