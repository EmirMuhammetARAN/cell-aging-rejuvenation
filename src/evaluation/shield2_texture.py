# -*- coding: utf-8 -*-
"""
SHIELD 2: Cytoplasmic Texture, Shannon Entropy & Intra-Cellular Granularity Suite (processed_v5)
==================================================================================================
Evaluates intra-cellular cytoplasmic texture across ALL 4 finalized models on processed_v5/test:
  - CycleGAN v2 (Ep 10), CUT GAN (Ep 170), LDM v12 (Ep 300), LDM v16 Stage 2 (Ep 150 Step 5)
Uses 7x7 elliptical morphological erosion on each image's own Mask R-CNN mask (input masks for
input baseline, per-model output masks for generated cells) to remove peripheral edge-glow artifacts.
"""

import csv
import json
import os
import shutil
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import skimage.feature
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


def compute_shannon_entropy(pixels: np.ndarray, num_bins: int = 64) -> float:
    if len(pixels) == 0:
        return 0.0
    counts, _ = np.histogram(pixels, bins=num_bins, range=(0, 256))
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts[counts > 0].astype(np.float64) / float(total)
    return float(-np.sum(probs * np.log2(probs)))


def extract_cytoplasmic_texture(img_rgb, mask, apply_erosion: bool = True, erosion_kernel_size: int = 7) -> dict:
    if img_rgb.ndim == 2:
        gray = img_rgb
    else:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    mask_bool = np.asarray(mask, dtype=bool)
    if np.sum(mask_bool) == 0:
        return {"entropy": 0.0, "glcm_contrast": 0.0, "glcm_homogeneity": 0.0}

    if apply_erosion:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion_kernel_size, erosion_kernel_size))
        eroded = cv2.erode(mask_bool.astype(np.uint8), kernel, iterations=1) > 0
        if np.sum(eroded) < 20:
            eroded = mask_bool
    else:
        eroded = mask_bool

    cell_pixels = gray[eroded]
    entropy_val = compute_shannon_entropy(cell_pixels)

    ys, xs = np.where(eroded)
    cropped_gray = gray[np.min(ys):np.max(ys) + 1, np.min(xs):np.max(xs) + 1]
    quantized = (cropped_gray // 8).astype(np.uint8)
    glcm = skimage.feature.graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    contrast = float(np.mean(skimage.feature.graycoprops(glcm, "contrast")))
    homogeneity = float(np.mean(skimage.feature.graycoprops(glcm, "homogeneity")))
    return {"entropy": entropy_val, "glcm_contrast": contrast, "glcm_homogeneity": homogeneity}


def _safe_paired_ttest(out_vals: np.ndarray, in_vals: np.ndarray):
    if len(out_vals) < 2 or np.allclose(out_vals - in_vals, 0.0):
        return 0.0, 1.0
    res = stats.ttest_rel(out_vals, in_vals)
    return (
        float(res.statistic) if np.isfinite(res.statistic) else 0.0,
        float(res.pvalue) if np.isfinite(res.pvalue) else 1.0,
    )


def _compute_model_texture_stats(task_rows: list, m: str, ref_target_h: np.ndarray) -> dict:
    valid = [r for r in task_rows if float(r["in_entropy"]) > 0.0 and float(r[f"{m}_entropy"]) > 0.0]
    n_total = len(task_rows)
    n_valid = len(valid)
    if n_valid == 0:
        return {"n_valid": 0, "n_total": n_total}

    in_h = np.array([float(r["in_entropy"]) for r in valid], dtype=np.float64)
    out_h = np.array([float(r[f"{m}_entropy"]) for r in valid], dtype=np.float64)
    in_c = np.array([float(r["in_contrast"]) for r in valid], dtype=np.float64)
    out_c = np.array([float(r[f"{m}_contrast"]) for r in valid], dtype=np.float64)
    out_hom = np.array([float(r[f"{m}_homogeneity"]) for r in valid], dtype=np.float64)

    t_h, p_h = _safe_paired_ttest(out_h, in_h)
    t_c, p_c = _safe_paired_ttest(out_c, in_c)
    ks_h = stats.ks_2samp(out_h, ref_target_h)

    return {
        "n_valid": n_valid,
        "n_total": n_total,
        "in_entropy_mean": float(np.mean(in_h)),
        "in_entropy_std": float(np.std(in_h)),
        "out_entropy_mean": float(np.mean(out_h)),
        "out_entropy_std": float(np.std(out_h)),
        "delta_entropy_mean": float(np.mean(out_h - in_h)),
        "t_entropy": t_h,
        "p_entropy": p_h,
        "in_contrast_mean": float(np.mean(in_c)),
        "in_contrast_std": float(np.std(in_c)),
        "out_contrast_mean": float(np.mean(out_c)),
        "out_contrast_std": float(np.std(out_c)),
        "delta_contrast_mean": float(np.mean(out_c - in_c)),
        "t_contrast": t_c,
        "p_contrast": p_c,
        "out_homogeneity_mean": float(np.mean(out_hom)),
        "ks_entropy_vs_target_stat": float(ks_h.statistic),
        "ks_entropy_vs_target_p": float(ks_h.pvalue),
    }


def main():
    results_dir = os.path.join(root_dir, "results", "morphological_validation")
    artifact_dir = os.environ.get("AGY_ARTIFACT_DIR")
    os.makedirs(results_dir, exist_ok=True)
    scratch_dir = os.path.join(root_dir, "scratch")

    print("\n" + "=" * 85)
    print("RUNNING SHIELD 2: 4-MODEL CYTOPLASMIC TEXTURE & SHANNON ENTROPY (processed_v5)")
    print("=" * 85, flush=True)

    in_dirs = {
        "aging": os.path.join(root_dir, "data", "processed_v5", "test", "young"),
        "rejuvenation": os.path.join(root_dir, "data", "processed_v5", "test", "senescent"),
    }
    in_masks = {
        "aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_input_young.npy")),
        "rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_input_senescent.npy")),
    }
    model_specs = {
        "cyclegan": {
            "aging": os.path.join(root_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "aging"),
            "rejuvenation": os.path.join(root_dir, "results", "generated", "cyclegan_seed_sweep", "seed_2026", "rejuv"),
            "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cyclegan_aging.npy")),
            "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cyclegan_rejuv.npy")),
        },
        "cut": {
            "aging": os.path.join(root_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "aging"),
            "rejuvenation": os.path.join(root_dir, "results", "generated", "cut_seed_sweep", "seed_2026", "rejuv"),
            "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cut_aging.npy")),
            "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_cut_rejuv.npy")),
        },
        "ldm_v12": {
            "aging": os.path.join(root_dir, "results", "generated", "seed_sweep", "seed_2026", "aging"),
            "rejuvenation": os.path.join(root_dir, "results", "generated", "seed_sweep", "seed_2026", "rejuv"),
            "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v12_aging.npy")),
            "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v12_rejuv.npy")),
        },
        "ldm_v16": {
            "aging": os.path.join(
                root_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory", "gen_step5"
            ),
            "rejuvenation": os.path.join(
                root_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory", "gen_step5"
            ),
            "masks_aging": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_aging.npy")),
            "masks_rejuvenation": _load_mask_dict(os.path.join(scratch_dir, "mrcnn_masks_v5_ldm_v16_rejuv.npy")),
        },
    }

    records = []
    for task in ("aging", "rejuvenation"):
        files = sorted([f for f in os.listdir(in_dirs[task]) if f.lower().endswith(VALID_EXTS)])
        print(f"[*] Evaluating {task.upper()} cohort (N={len(files)})...", flush=True)

        for idx, fname in enumerate(files):
            img_in = skimage.io.imread(os.path.join(in_dirs[task], fname))
            mask_in = np.asarray(in_masks[task].get(fname, np.zeros((512, 512), dtype=bool))) > 0
            tex_in = extract_cytoplasmic_texture(img_in, mask_in, apply_erosion=True, erosion_kernel_size=7)

            rec = {
                "task": task,
                "filename": fname,
                "in_entropy": round(tex_in["entropy"], 4),
                "in_contrast": round(tex_in["glcm_contrast"], 4),
                "in_homogeneity": round(tex_in["glcm_homogeneity"], 4),
            }
            for m in MODELS:
                spec = model_specs[m]
                img_out = skimage.io.imread(os.path.join(spec[task], fname))
                mask_out = np.asarray(spec[f"masks_{task}"].get(fname, np.zeros((512, 512), dtype=bool))) > 0
                tex_out = extract_cytoplasmic_texture(img_out, mask_out, apply_erosion=True, erosion_kernel_size=7)

                rec[f"{m}_entropy"] = round(tex_out["entropy"], 4)
                rec[f"{m}_contrast"] = round(tex_out["glcm_contrast"], 4)
                rec[f"{m}_homogeneity"] = round(tex_out["glcm_homogeneity"], 4)
                rec[f"{m}_delta_entropy"] = round(tex_out["entropy"] - tex_in["entropy"], 4) if (tex_in["entropy"] > 0 and tex_out["entropy"] > 0) else 0.0
                rec[f"{m}_delta_contrast"] = round(tex_out["glcm_contrast"] - tex_in["glcm_contrast"], 4) if (tex_in["entropy"] > 0 and tex_out["entropy"] > 0) else 0.0

            records.append(rec)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(files):
                print(f"    [{idx + 1}/{len(files)}] Done", flush=True)

    csv_path = os.path.join(results_dir, "full_test_texture_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"[OK] Saved CSV -> {csv_path}")

    aging_rows = [r for r in records if r["task"] == "aging"]
    rejuv_rows = [r for r in records if r["task"] == "rejuvenation"]
    real_y_h = np.array([float(r["in_entropy"]) for r in aging_rows if float(r["in_entropy"]) > 0.0])
    real_s_h = np.array([float(r["in_entropy"]) for r in rejuv_rows if float(r["in_entropy"]) > 0.0])
    real_y_c = np.array([float(r["in_contrast"]) for r in aging_rows if float(r["in_entropy"]) > 0.0])
    real_s_c = np.array([float(r["in_contrast"]) for r in rejuv_rows if float(r["in_entropy"]) > 0.0])

    summary = {
        "cohort": {"aging_n": len(aging_rows), "rejuvenation_n": len(rejuv_rows), "total_n": len(records)},
        "real_controls": {
            "young_valid_n": int(len(real_y_h)),
            "young_entropy_mean": float(np.mean(real_y_h)),
            "young_entropy_std": float(np.std(real_y_h)),
            "young_contrast_mean": float(np.mean(real_y_c)),
            "senescent_valid_n": int(len(real_s_h)),
            "senescent_entropy_mean": float(np.mean(real_s_h)),
            "senescent_entropy_std": float(np.std(real_s_h)),
            "senescent_contrast_mean": float(np.mean(real_s_c)),
        },
        "models": {},
    }

    lines = [
        "=" * 95,
        "SHIELD 2 STATISTICAL REPORT: CYTOPLASMIC TEXTURE & SHANNON ENTROPY (processed_v5/test)",
        "Method: 7x7 Elliptical Erosion on Image-Matched Mask R-CNN Masks (4 Models, Seed 2026)",
        f"Real Control Baseline: Young H={np.mean(real_y_h):.3f} +/- {np.std(real_y_h):.3f} bits (C={np.mean(real_y_c):.3f}) | "
        f"Senescent H={np.mean(real_s_h):.3f} +/- {np.std(real_s_h):.3f} bits (C={np.mean(real_s_c):.3f})",
        "=" * 95,
    ]

    for m in MODELS:
        s_ag = _compute_model_texture_stats(aging_rows, m, real_s_h)
        s_rj = _compute_model_texture_stats(rejuv_rows, m, real_y_h)
        summary["models"][m] = {"label": MODEL_LABELS[m], "aging": s_ag, "rejuvenation": s_rj}

        lines.append(f"\n[{MODEL_LABELS[m]}]")
        lines.append(
            f"  AGING (valid={s_ag['n_valid']}/{s_ag['n_total']}): "
            f"H {s_ag['in_entropy_mean']:.3f} -> {s_ag['out_entropy_mean']:.3f} bits (dH={s_ag['delta_entropy_mean']:+.3f}, t={s_ag['t_entropy']:.2f}, p={s_ag['p_entropy']:.3e}) | "
            f"Contrast {s_ag['in_contrast_mean']:.3f} -> {s_ag['out_contrast_mean']:.3f} (dC={s_ag['delta_contrast_mean']:+.3f}, p={s_ag['p_contrast']:.3e})"
        )
        lines.append(
            f"  REJUV (valid={s_rj['n_valid']}/{s_rj['n_total']}): "
            f"H {s_rj['in_entropy_mean']:.3f} -> {s_rj['out_entropy_mean']:.3f} bits (dH={s_rj['delta_entropy_mean']:+.3f}, t={s_rj['t_entropy']:.2f}, p={s_rj['p_entropy']:.3e}) | "
            f"Contrast {s_rj['in_contrast_mean']:.3f} -> {s_rj['out_contrast_mean']:.3f} (dC={s_rj['delta_contrast_mean']:+.3f}, p={s_rj['p_contrast']:.3e})"
        )

    rep_path = os.path.join(results_dir, "texture_statistical_report.txt")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    json_path = os.path.join(results_dir, "shield2_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved Report -> {rep_path}")
    print(f"[OK] Saved JSON   -> {json_path}")

    # 4-Panel Violin Plots
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), dpi=300)

    def _valid(rows_list, col):
        return np.array([float(r[col]) for r in rows_list if float(r["in_entropy"]) > 0.0 and float(r[col]) > 0.0])

    # Panel A: Aging Entropy
    data_a = [real_y_h] + [_valid(aging_rows, f"{m}_entropy") for m in MODELS] + [real_s_h]
    labels_a = ["Young\n(Input)"] + [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS] + ["Senescent\n(Target)"]
    cols_a = ["#3b82f6"] + [MODEL_COLORS[m] for m in MODELS] + ["#ef4444"]
    vp_a = axes[0, 0].violinplot(data_a, showmeans=False, showmedians=True)
    for pc, c in zip(vp_a["bodies"], cols_a):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[0, 0].set_xticks(range(1, len(labels_a) + 1))
    axes[0, 0].set_xticklabels(labels_a, fontsize=9, fontweight="bold")
    axes[0, 0].set_ylabel("Shannon Entropy (bits)", fontweight="bold")
    axes[0, 0].set_title("A) Aging: Cytoplasmic Shannon Entropy", fontweight="bold")

    # Panel B: Rejuv Entropy
    data_b = [real_s_h] + [_valid(rejuv_rows, f"{m}_entropy") for m in MODELS] + [real_y_h]
    labels_b = ["Senescent\n(Input)"] + [MODEL_LABELS[m].replace(" Stage 2", "\nStage 2") for m in MODELS] + ["Young\n(Target)"]
    cols_b = ["#ef4444"] + [MODEL_COLORS[m] for m in MODELS] + ["#3b82f6"]
    vp_b = axes[0, 1].violinplot(data_b, showmeans=False, showmedians=True)
    for pc, c in zip(vp_b["bodies"], cols_b):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[0, 1].set_xticks(range(1, len(labels_b) + 1))
    axes[0, 1].set_xticklabels(labels_b, fontsize=9, fontweight="bold")
    axes[0, 1].set_ylabel("Shannon Entropy (bits)", fontweight="bold")
    axes[0, 1].set_title("B) Rejuvenation: Cytoplasmic Shannon Entropy", fontweight="bold")

    # Panel C: Aging GLCM Contrast
    data_c = [real_y_c] + [_valid(aging_rows, f"{m}_contrast") for m in MODELS] + [real_s_c]
    vp_c = axes[1, 0].violinplot(data_c, showmeans=False, showmedians=True)
    for pc, c in zip(vp_c["bodies"], cols_a):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[1, 0].set_xticks(range(1, len(labels_a) + 1))
    axes[1, 0].set_xticklabels(labels_a, fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("GLCM Contrast", fontweight="bold")
    axes[1, 0].set_title("C) Aging: GLCM High-Frequency Contrast", fontweight="bold")

    # Panel D: Rejuv GLCM Contrast
    data_d = [real_s_c] + [_valid(rejuv_rows, f"{m}_contrast") for m in MODELS] + [real_y_c]
    vp_d = axes[1, 1].violinplot(data_d, showmeans=False, showmedians=True)
    for pc, c in zip(vp_d["bodies"], cols_b):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
    axes[1, 1].set_xticks(range(1, len(labels_b) + 1))
    axes[1, 1].set_xticklabels(labels_b, fontsize=9, fontweight="bold")
    axes[1, 1].set_ylabel("GLCM Contrast", fontweight="bold")
    axes[1, 1].set_title("D) Rejuvenation: GLCM High-Frequency Contrast", fontweight="bold")

    plt.suptitle(
        f"Shield 2: 4-Model Cytoplasmic Texture & Entropy Comparison (processed_v5/test, N={len(records)})",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    out_fig = os.path.join(results_dir, "figure_full_population_texture_violin.png")
    plt.savefig(out_fig, bbox_inches="tight", dpi=300)
    plt.close()
    if artifact_dir and os.path.exists(artifact_dir):
        shutil.copy2(out_fig, os.path.join(artifact_dir, "figure_full_population_texture_violin.png"))
    print(f"[OK] Generated -> {out_fig}")
    print("\n[FINISHED] Shield 2 evaluation complete!")


if __name__ == "__main__":
    main()
