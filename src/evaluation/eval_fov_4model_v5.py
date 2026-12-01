# -*- coding: utf-8 -*-
"""
CPU-Only 4-Model FOV-Clustered Morphometry & Elongation Analysis (processed_v5/test)
-------------------------------------------------------------------------------------
Computes FOV-level paired shifts (Area, Inertia-Ellipse Aspect Ratio, Eccentricity)
with 95% CI, paired t-test, Wilcoxon signed-rank, and Holm-Bonferroni correction
across all 4 models (CycleGAN v2, CUT GAN, LDM v12, LDM v16 Stage 2) using the
precomputed Mask R-CNN caches (`scratch/mrcnn_masks_v5_*.npy`).
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONIOENCODING"] = "utf-8"

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from skimage.measure import label, regionprops

BASE_DIR = Path(__file__).resolve().parents[2]
SCRATCH = BASE_DIR / "scratch"
OUT_DIR = BASE_DIR / "results" / "morphological_validation"


def load_mask_dict(name: str) -> dict:
    p = SCRATCH / name
    if not p.exists():
        raise FileNotFoundError(f"Missing mask cache: {p}")
    arr = np.load(p, allow_pickle=True)
    return arr.item() if (hasattr(arr, "shape") and arr.ndim == 0) else dict(arr)


def get_props(mask: np.ndarray) -> dict | None:
    m = np.asarray(mask) > 0
    if not np.any(m):
        return None
    props = regionprops(label(m))
    if not props:
        return None
    p = max(props, key=lambda x: x.area)
    if p.minor_axis_length <= 0:
        return None
    return {
        "area": float(p.area),
        "eccentricity": float(p.eccentricity),
        "aspect_ratio": float(p.major_axis_length / p.minor_axis_length),
    }


def get_fov(fname: str) -> str:
    m = re.match(r"^(.*)_[0-9]+\.(?:jpg|jpeg|png)$", fname)
    return m.group(1) if m else fname


def summarize_fov(diff_series: pd.Series) -> dict:
    diff = diff_series.dropna().to_numpy(dtype=np.float64)
    n = len(diff)
    mean_d = float(np.mean(diff))
    t_stat, p_val = stats.ttest_1samp(diff, 0.0)
    try:
        w_res = stats.wilcoxon(diff)
        w_p = float(w_res.pvalue)
    except Exception:
        w_p = 1.0
    ci = stats.t.interval(0.95, n - 1, loc=mean_d, scale=stats.sem(diff))
    return {
        "n_fov": n,
        "df": n - 1,
        "mean_diff": mean_d,
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "t_stat": float(t_stat),
        "p_val": float(p_val),
        "wilcoxon_p": w_p,
    }


def holm_adjust(records: list[dict]) -> None:
    p_vals = [r["p_val"] for r in records]
    order = np.argsort(p_vals)
    m = len(p_vals)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(running_max, (m - rank) * p_vals[idx]))
        running_max = adj
        records[idx]["holm_p"] = float(adj)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    in_masks = {
        "aging": load_mask_dict("mrcnn_masks_v5_input_young.npy"),
        "rejuv": load_mask_dict("mrcnn_masks_v5_input_senescent.npy"),
    }
    model_masks = {
        "cyclegan": {
            "aging": load_mask_dict("mrcnn_masks_v5_cyclegan_aging.npy"),
            "rejuv": load_mask_dict("mrcnn_masks_v5_cyclegan_rejuv.npy"),
        },
        "cut": {
            "aging": load_mask_dict("mrcnn_masks_v5_cut_aging.npy"),
            "rejuv": load_mask_dict("mrcnn_masks_v5_cut_rejuv.npy"),
        },
        "ldm_v12": {
            "aging": load_mask_dict("mrcnn_masks_v5_ldm_v12_aging.npy"),
            "rejuv": load_mask_dict("mrcnn_masks_v5_ldm_v12_rejuv.npy"),
        },
        "ldm_v16": {
            "aging": load_mask_dict("mrcnn_masks_v5_ldm_v16_aging.npy"),
            "rejuv": load_mask_dict("mrcnn_masks_v5_ldm_v16_rejuv.npy"),
        },
    }

    summary = {"models": {}, "real_controls": {}}

    for task in ("aging", "rejuv"):
        in_d = in_masks[task]
        in_props = {fn: get_props(in_d[fn]) for fn in sorted(in_d.keys())}
        valid_in = [v for v in in_props.values() if v is not None]
        summary["real_controls"][task] = {
            "n_valid": len(valid_in),
            "area_mean": float(np.mean([v["area"] for v in valid_in])),
            "area_std": float(np.std([v["area"] for v in valid_in])),
            "ar_mean": float(np.mean([v["aspect_ratio"] for v in valid_in])),
            "ar_std": float(np.std([v["aspect_ratio"] for v in valid_in])),
            "ecc_mean": float(np.mean([v["eccentricity"] for v in valid_in])),
            "ecc_std": float(np.std([v["eccentricity"] for v in valid_in])),
        }

    for m_key, m_dict in model_masks.items():
        summary["models"][m_key] = {}
        holm_pool = []
        for task in ("aging", "rejuv"):
            in_d = in_masks[task]
            out_d = m_dict[task]
            recs = []
            for fn in sorted(in_d.keys()):
                pi = get_props(in_d[fn])
                po = get_props(out_d.get(fn, np.zeros((1, 1))))
                if pi is None or po is None:
                    continue
                recs.append(
                    {
                        "fname": fn,
                        "fov": get_fov(fn),
                        "in_area": pi["area"],
                        "out_area": po["area"],
                        "delta_area": po["area"] - pi["area"],
                        "in_ar": pi["aspect_ratio"],
                        "out_ar": po["aspect_ratio"],
                        "delta_ar": po["aspect_ratio"] - pi["aspect_ratio"],
                        "in_ecc": pi["eccentricity"],
                        "out_ecc": po["eccentricity"],
                        "delta_ecc": po["eccentricity"] - pi["eccentricity"],
                    }
                )
            df = pd.DataFrame(recs)
            fov_df = df.groupby("fov").mean(numeric_only=True)
            st_area = summarize_fov(fov_df["delta_area"])
            st_ar = summarize_fov(fov_df["delta_ar"])
            st_ecc = summarize_fov(fov_df["delta_ecc"])
            holm_pool.extend([st_area, st_ar, st_ecc])

            summary["models"][m_key][task] = {
                "n_valid_cells": int(len(df)),
                "n_fov": int(len(fov_df)),
                "in_ar_mean": float(df["in_ar"].mean()),
                "in_ar_std": float(df["in_ar"].std(ddof=0)),
                "out_ar_mean": float(df["out_ar"].mean()),
                "out_ar_std": float(df["out_ar"].std(ddof=0)),
                "in_ecc_mean": float(df["in_ecc"].mean()),
                "in_ecc_std": float(df["in_ecc"].std(ddof=0)),
                "out_ecc_mean": float(df["out_ecc"].mean()),
                "out_ecc_std": float(df["out_ecc"].std(ddof=0)),
                "fov_delta_area": st_area,
                "fov_delta_ar": st_ar,
                "fov_delta_ecc": st_ecc,
            }
        holm_adjust(holm_pool)

    out_json = OUT_DIR / "fov_4model_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== 4-Model FOV-Clustered Summary (processed_v5/test) ===")
    for m_key in ["cyclegan", "cut", "ldm_v12", "ldm_v16"]:
        for task in ["aging", "rejuv"]:
            d = summary["models"][m_key][task]
            fa = d["fov_delta_area"]
            fr = d["fov_delta_ar"]
            fe = d["fov_delta_ecc"]
            print(
                f"{m_key:<9} {task:<5} (N={d['n_valid_cells']}, {d['n_fov']} FOVs) | "
                f"Area d={fa['mean_diff']:+.1f} (Holm p={fa['holm_p']:.2e}) | "
                f"AR {d['out_ar_mean']:.3f}+/-{d['out_ar_std']:.2f} (d={fr['mean_diff']:+.3f}, Holm p={fr['holm_p']:.2e}) | "
                f"Ecc {d['out_ecc_mean']:.3f}+/-{d['out_ecc_std']:.2f} (d={fe['mean_diff']:+.4f}, Holm p={fe['holm_p']:.2e})"
            )
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
