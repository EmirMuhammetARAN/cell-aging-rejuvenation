# -*- coding: utf-8 -*-
"""
CPU-Only 5-Seed Determinism & Consensus Evaluation for LDM v16 Stage 2 MSC
--------------------------------------------------------------------------
Computes cross-seed pixel determinism (seed 42 vs seed 9999 L1, Linf, pairwise SSIM)
and 5-seed classification consensus (5/5 unanimous, >=4/5 supermajority) using
precomputed LDM v16 Stage 2 outputs and CSVs on CPU only (zero GPU usage).
Merges results with `results/generated/three_way_seed_invariance_comparison.json`
to produce `results/generated/four_way_seed_invariance_comparison.json`.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONIOENCODING"] = "utf-8"

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

SEEDS = [42, 1024, 2026, 7777, 9999]
BASE_DIR = Path(__file__).resolve().parents[2]


def load_test_filenames(subdir: str) -> list[str]:
    folder = BASE_DIR / "data" / "processed_v5" / "test" / subdir
    files = sorted(f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return files


def compute_cross_seed_determinism(
    file_list: list[str],
    dir_seed42: Path,
    dir_seed9999: Path,
) -> tuple[float, float, float, float]:
    """Compute max-L1, mean-L1, Linf, and mean pairwise SSIM between seed 42 and seed 9999."""
    if not file_list:
        raise ValueError("Empty file list for cross-seed determinism computation.")
    max_l1 = 0.0
    l1_list = []
    max_linf = 0.0
    ssim_list = []

    for fname in file_list:
        p1 = dir_seed42 / fname
        p2 = dir_seed9999 / fname
        if not p1.exists():
            raise FileNotFoundError(f"Missing seed 42 image: {p1}")
        if not p2.exists():
            raise FileNotFoundError(f"Missing seed 9999 image: {p2}")

        im1 = np.asarray(Image.open(p1).convert("RGB"), dtype=np.float32)
        im2 = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float32)
        diff = np.abs(im1 - im2)
        mean_diff = float(np.mean(diff))
        l1_list.append(mean_diff)
        if mean_diff > max_l1:
            max_l1 = mean_diff
        inf_diff = float(np.max(diff))
        if inf_diff > max_linf:
            max_linf = inf_diff
        ssim_val = float(structural_similarity(im1, im2, channel_axis=2, data_range=255))
        ssim_list.append(ssim_val)

    return max_l1, float(np.mean(l1_list)), max_linf, float(np.mean(ssim_list))


def load_v16_seed_predictions(seed: int, task: str, conf_col: str) -> dict[str, bool]:
    """Load binary ResNet correctness (>= 0.5 confidence) per filename from v16 CSV."""
    csv_path = (
        BASE_DIR
        / "results"
        / "v16_stage2_evaluation"
        / f"epoch_150_clean_seed{seed}"
        / f"{task}_trajectory"
        / f"{task}_trajectory_per_sample.csv"
    )
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing per-sample CSV: {csv_path}")

    preds = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            preds[row["filename"]] = float(row[conf_col]) >= 0.5
    return preds


def compute_consensus(all_seed_preds: dict[int, dict[str, bool]], file_list: list[str]) -> tuple[float, float]:
    """Compute 5/5 unanimous and >=4/5 supermajority consensus rates (%)."""
    n_seeds = len(SEEDS)
    sup_thresh = max(1, n_seeds - 1)
    unanimous = 0
    supermaj = 0

    for fname in file_list:
        correct_count = sum(1 for s in SEEDS if all_seed_preds[s][fname])
        if correct_count == n_seeds:
            unanimous += 1
        if correct_count >= sup_thresh:
            supermaj += 1

    total = len(file_list)
    return (unanimous / total) * 100.0, (supermaj / total) * 100.0


def aggregate_stats(results: list[dict]) -> dict[str, float]:
    keys = [
        "aging_acc",
        "aging_fid",
        "aging_fid_vs_young",
        "aging_delta_p",
        "reju_acc",
        "reju_fid",
        "reju_fid_vs_senes",
        "reju_delta_p",
        "overall_acc",
    ]
    out = {}
    for k in keys:
        vals = [r[k] for r in results]
        out[f"{k}_mean"] = float(np.mean(vals)) if vals else 0.0
        out[f"{k}_std"] = float(np.std(vals)) if vals else 0.0
    return out


def build_v16_per_seed_from_csv(n_aging: int, n_reju: int) -> list[dict]:
    csv_path = BASE_DIR / "results" / "v16_stage2_evaluation" / "5seed_benchmark_v12_vs_v16_clean.csv"
    per_seed = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["Model"] != "LDM_v16_Stage2_Ep150":
                continue
            acc_a = float(row["Aging_ResNet_Acc_pct"])
            conf_a = float(row["Aging_ResNet_Conf_pct"])
            acc_r = float(row["Rejuv_ResNet_Acc_pct"])
            conf_r = float(row["Rejuv_ResNet_Conf_pct"])
            total = n_aging + n_reju
            per_seed.append(
                {
                    "seed": int(row["Seed"]),
                    "aging_acc": acc_a,
                    "aging_conf": conf_a,
                    "aging_fid": float(row["Aging_FID_vs_Senes"]),
                    "aging_fid_vs_senes": float(row["Aging_FID_vs_Senes"]),
                    "aging_fid_vs_young": float(row["Aging_FID_vs_Young"]),
                    "aging_mean_passage": float(row["Aging_Passage_Mean"]),
                    "aging_delta_p": float(row["Aging_Delta_P"]),
                    "reju_acc": acc_r,
                    "reju_conf": conf_r,
                    "reju_fid": float(row["Rejuv_FID_vs_Young"]),
                    "reju_fid_vs_young": float(row["Rejuv_FID_vs_Young"]),
                    "reju_fid_vs_senes": float(row["Rejuv_FID_vs_Senes"]),
                    "reju_mean_passage": float(row["Rejuv_Passage_Mean"]),
                    "reju_delta_p": float(row["Rejuv_Delta_P"]),
                    "overall_acc": float((acc_a * n_aging + acc_r * n_reju) / total),
                    "overall_conf": float((conf_a * n_aging + conf_r * n_reju) / total),
                }
            )
    per_seed.sort(key=lambda r: SEEDS.index(r["seed"]))
    return per_seed


def main():
    young_files = load_test_filenames("young")
    senes_files = load_test_filenames("senescent")
    if len(young_files) != 338 or len(senes_files) != 334:
        raise RuntimeError(f"Unexpected cohort sizes: young={len(young_files)}, senes={len(senes_files)}")

    v16_aging_42 = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed42" / "aging_trajectory" / "gen_step5"
    v16_aging_9999 = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed9999" / "aging_trajectory" / "gen_step5"
    v16_reju_42 = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed42" / "rejuvenation_trajectory" / "gen_step5"
    v16_reju_9999 = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed9999" / "rejuvenation_trajectory" / "gen_step5"

    l1_a, mean_l1_a, linf_a, ssim_a = compute_cross_seed_determinism(young_files, v16_aging_42, v16_aging_9999)
    l1_r, mean_l1_r, linf_r, ssim_r = compute_cross_seed_determinism(senes_files, v16_reju_42, v16_reju_9999)

    preds_a = {}
    preds_r = {}
    print("=== LDM v16 Stage 2 Per-Seed Verification (from per-sample CSVs) ===")
    for s in SEEDS:
        preds_a[s] = load_v16_seed_predictions(s, "aging", "step5_senescent_conf")
        preds_r[s] = load_v16_seed_predictions(s, "rejuvenation", "step5_young_conf")
        acc_a = 100.0 * sum(preds_a[s][f] for f in young_files) / len(young_files)
        acc_r = 100.0 * sum(preds_r[s][f] for f in senes_files) / len(senes_files)
        print(f"  Seed {s:>4d}: aging_acc={acc_a:.2f}% (n={len(young_files)}), rejuv_acc={acc_r:.2f}% (n={len(senes_files)})")

    unan_a, sup_a = compute_consensus(preds_a, young_files)
    unan_r, sup_r = compute_consensus(preds_r, senes_files)

    per_seed_v16 = build_v16_per_seed_from_csv(len(young_files), len(senes_files))
    summary_v16 = aggregate_stats(per_seed_v16)

    v16_entry = {
        "per_seed": per_seed_v16,
        "summary": summary_v16,
        "determinism": {
            "aging_l1_diff": l1_a,
            "aging_mean_l1_diff": mean_l1_a,
            "aging_linf_diff": linf_a,
            "aging_pairwise_ssim": ssim_a,
            "reju_l1_diff": l1_r,
            "reju_mean_l1_diff": mean_l1_r,
            "reju_linf_diff": linf_r,
            "reju_pairwise_ssim": ssim_r,
            "aging_unanimous_5_of_5": unan_a,
            "aging_supermajority_4_of_5": sup_a,
            "reju_unanimous_5_of_5": unan_r,
            "reju_supermajority_4_of_5": sup_r,
        },
        "epoch": 150,
    }

    three_way_path = BASE_DIR / "results" / "generated" / "three_way_seed_invariance_comparison.json"
    four_way = json.loads(three_way_path.read_text(encoding="utf-8"))
    four_way["ldm_v16_stage2_epoch_150"] = v16_entry
    if "ldm_v16_stage2_epoch_150" not in four_way["models_evaluated"]:
        four_way["models_evaluated"].append("ldm_v16_stage2_epoch_150")

    out_path = BASE_DIR / "results" / "generated" / "four_way_seed_invariance_comparison.json"
    out_path.write_text(json.dumps(four_way, indent=2), encoding="utf-8")

    print("\n=== Four-Way Cross-Seed Determinism & Consensus Summary ===")
    header = (
        f"{'Model':<26} | {'Ag 5/5%':>7} {'Ag >=4/5%':>8} {'Ag SSIM':>8} {'Ag MaxL1':>8} | "
        f"{'Rj 5/5%':>7} {'Rj >=4/5%':>8} {'Rj SSIM':>8} {'Rj MaxL1':>8}"
    )
    print(header)
    print("-" * len(header))
    for key in ["cut_gan", "cyclegan_v2", "ldm_v12_epoch_300", "ldm_v16_stage2_epoch_150"]:
        d = four_way[key]["determinism"]
        print(
            f"{key:<26} | {d['aging_unanimous_5_of_5']:7.2f} {d['aging_supermajority_4_of_5']:8.2f} "
            f"{d['aging_pairwise_ssim']:8.4f} {d['aging_l1_diff']:8.2f} | "
            f"{d['reju_unanimous_5_of_5']:7.2f} {d['reju_supermajority_4_of_5']:8.2f} "
            f"{d['reju_pairwise_ssim']:8.4f} {d['reju_l1_diff']:8.2f}"
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
