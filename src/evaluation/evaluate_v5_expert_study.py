# -*- coding: utf-8 -*-
"""Score Responses for the Unified processed_v5 Blind Expert Reader Study.

Evaluates exported Google Form responses against `answer_key_partA_cells.csv` and
`answer_key_partB_trajectories.csv`, reporting both all-rater and credentialed-expert
(>= 1 year bright-field experience) cohorts:
  - Part A (24 single cells): Phenotype ACC by source (Real, LDM v12, LDM v16),
    Turing binary Origin ACC & fool rate (Definitely/Probably Real vs AI),
    4-point Likert ROC-AUC, Fleiss' kappa, and two-sided exact binomial p-values.
  - Part B (6 continuous trajectories): Direction ACC and 1-5 Continuity Likert.

Usage:
    python src/evaluation/evaluate_v5_expert_study.py --responses path/to/responses.csv
"""

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score


LIKERT_REAL_SCORE = {
    "Definitely Real": 4,
    "Probably Real": 3,
    "Probably AI": 2,
    "Definitely AI": 1,
}


def normalize_phenotype(val: str) -> str:
    low = val.lower()
    if "young" in low or "genç" in low:
        return "Young"
    if "senescent" in low or "yaşlı" in low:
        return "Senescent"
    return val.strip()


def normalize_origin_likert(val: str) -> Tuple[str, int]:
    low = val.lower()
    if "definitely real" in low or "kesinlikle gerçek" in low:
        return "Real", LIKERT_REAL_SCORE["Definitely Real"]
    if "probably real" in low or "muhtemelen gerçek" in low:
        return "Real", LIKERT_REAL_SCORE["Probably Real"]
    if "probably ai" in low or "muhtemelen ai" in low:
        return "AI", LIKERT_REAL_SCORE["Probably AI"]
    if "definitely ai" in low or "kesinlikle ai" in low:
        return "AI", LIKERT_REAL_SCORE["Definitely AI"]
    raise ValueError(f"Unrecognized origin response: {val!r}")


def normalize_direction(val: str) -> str:
    low = val.lower()
    if "aging" in low or "yaşlanma" in low:
        return "Aging"
    if "rejuvenation" in low or "gençleşme" in low:
        return "Rejuvenation"
    return val.strip()


def is_experienced_rater(exp_str: str) -> bool:
    low = exp_str.lower()
    return any(tok in low for tok in ("1-3", "1–3", "3-5", "3–5", "> 5", ">5"))


def fleiss_kappa(counts_matrix: np.ndarray) -> Tuple[float, float]:
    """Compute Fleiss' kappa and mean pairwise agreement for NxK rating counts."""
    n_raters = int(counts_matrix[0].sum())
    if n_raters < 2:
        return float("nan"), float("nan")
    p_j = counts_matrix.sum(axis=0) / (counts_matrix.shape[0] * n_raters)
    p_i = (np.sum(counts_matrix ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    p_e = float(np.sum(p_j ** 2))
    kappa = (p_bar - p_e) / (1.0 - p_e) if p_e < 1.0 else 0.0
    return kappa, p_bar


def score_cohort(
    rows: List[List[str]],
    header: List[str],
    key_a: List[dict],
    key_b: List[dict],
) -> dict:
    """Compute full Part A + Part B statistics for a list of response rows."""
    n_raters = len(rows)
    if n_raters == 0:
        return {"n_raters": 0}

    # Locate question columns dynamically by title pattern
    pheno_cols = [i for i, h in enumerate(header) if "[Phenotype" in h]
    origin_cols = [i for i, h in enumerate(header) if "[Origin" in h]
    dir_cols = [i for i, h in enumerate(header) if "[Direction" in h]
    smooth_cols = [i for i, h in enumerate(header) if "[Continuity" in h]

    assert len(pheno_cols) == len(key_a), f"Expected {len(key_a)} phenotype cols, got {len(pheno_cols)}"
    assert len(origin_cols) == len(key_a), f"Expected {len(key_a)} origin cols, got {len(origin_cols)}"
    assert len(dir_cols) == len(key_b), f"Expected {len(key_b)} direction cols, got {len(dir_cols)}"
    assert len(smooth_cols) == len(key_b), f"Expected {len(key_b)} smoothness cols, got {len(smooth_cols)}"

    # Part A accumulators
    y_true_origin_bin: List[int] = []
    y_score_real: List[int] = []
    origin_correct = 0
    origin_total = 0
    pheno_correct = 0
    pheno_total = 0

    stratum_origin: Dict[str, List[int]] = {}
    stratum_pheno: Dict[str, List[int]] = {}
    likert_by_model: Dict[str, List[int]] = {}

    m_pheno = np.zeros((len(key_a), 2), dtype=float)
    m_origin = np.zeros((len(key_a), 2), dtype=float)

    # Part B accumulators
    traj_dir_correct = 0
    traj_dir_total = 0
    traj_smooth_by_dir: Dict[str, List[float]] = {"Aging": [], "Rejuvenation": []}
    m_traj_dir = np.zeros((len(key_b), 2), dtype=float)

    for r in rows:
        for item_idx, item in enumerate(key_a):
            gt_o = item["Ground_Truth_Origin"]
            gt_p = item["Ground_Truth_Phenotype"]
            strat = f"{item['Model_Source']}_{item['Direction']}"

            p_ans = normalize_phenotype(r[pheno_cols[item_idx]])
            o_bin, o_score = normalize_origin_likert(r[origin_cols[item_idx]])

            p_hit = int(p_ans == gt_p)
            o_hit = int(o_bin == gt_o)

            pheno_correct += p_hit
            pheno_total += 1
            origin_correct += o_hit
            origin_total += 1

            y_true_origin_bin.append(1 if gt_o == "Real" else 0)
            y_score_real.append(o_score)

            stratum_pheno.setdefault(strat, []).append(p_hit)
            stratum_origin.setdefault(strat, []).append(int(o_bin == "Real"))  # fraction called Real
            likert_by_model.setdefault(item["Model_Source"], []).append(o_score)

            m_pheno[item_idx, 0 if p_ans == "Young" else 1] += 1
            m_origin[item_idx, 0 if o_bin == "Real" else 1] += 1

        for t_idx, t_item in enumerate(key_b):
            gt_d = t_item["Ground_Truth_Direction"]
            d_ans = normalize_direction(r[dir_cols[t_idx]])
            s_val = float(r[smooth_cols[t_idx]])

            traj_dir_correct += int(d_ans == gt_d)
            traj_dir_total += 1
            traj_smooth_by_dir[gt_d].append(s_val)
            m_traj_dir[t_idx, 0 if d_ans == "Aging" else 1] += 1

    fk_pheno, ag_pheno = fleiss_kappa(m_pheno)
    fk_origin, ag_origin = fleiss_kappa(m_origin)
    fk_traj, ag_traj = fleiss_kappa(m_traj_dir)

    all_smooth = traj_smooth_by_dir["Aging"] + traj_smooth_by_dir["Rejuvenation"]
    roc_auc = float(roc_auc_score(y_true_origin_bin, y_score_real)) if len(set(y_true_origin_bin)) == 2 else float("nan")

    def summarize_stratum(d: Dict[str, List[int]]) -> Dict[str, dict]:
        out = {}
        for k, vals in sorted(d.items()):
            arr = np.asarray(vals, dtype=float)
            out[k] = {"n": int(len(arr)), "rate_pct": round(float(100.0 * arr.mean()), 2)}
        return out

    return {
        "n_raters": n_raters,
        "part_a_single_cells": {
            "total_judgments": origin_total,
            "phenotype_acc_pct": round(100.0 * pheno_correct / pheno_total, 2),
            "phenotype_binom_p": float(binomtest(pheno_correct, pheno_total, 0.5).pvalue),
            "phenotype_fleiss_kappa": round(fk_pheno, 4),
            "phenotype_pairwise_agreement": round(ag_pheno, 4),
            "phenotype_acc_by_stratum": summarize_stratum(stratum_pheno),
            "turing_origin_acc_pct": round(100.0 * origin_correct / origin_total, 2),
            "turing_origin_binom_p": float(binomtest(origin_correct, origin_total, 0.5).pvalue),
            "turing_roc_auc_4pt": round(roc_auc, 4),
            "origin_fleiss_kappa": round(fk_origin, 4),
            "called_real_rate_by_stratum": summarize_stratum(stratum_origin),
            "mean_realism_likert_1to4_by_model": {
                k: {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v, ddof=1)), 3)}
                for k, v in sorted(likert_by_model.items())
            },
        },
        "part_b_trajectories": {
            "total_judgments": traj_dir_total,
            "direction_acc_pct": round(100.0 * traj_dir_correct / traj_dir_total, 2),
            "direction_binom_p": float(binomtest(traj_dir_correct, traj_dir_total, 0.5).pvalue),
            "direction_fleiss_kappa": round(fk_traj, 4),
            "continuity_likert_overall": {
                "mean": round(float(np.mean(all_smooth)), 3),
                "std": round(float(np.std(all_smooth, ddof=1)), 3),
            },
            "continuity_likert_aging": {
                "mean": round(float(np.mean(traj_smooth_by_dir["Aging"])), 3),
                "std": round(float(np.std(traj_smooth_by_dir["Aging"], ddof=1)), 3),
            },
            "continuity_likert_rejuvenation": {
                "mean": round(float(np.mean(traj_smooth_by_dir["Rejuvenation"])), 3),
                "std": round(float(np.std(traj_smooth_by_dir["Rejuvenation"], ddof=1)), 3),
            },
        },
    }


def parse_args():
    p = argparse.ArgumentParser(description="Score exported Google Sheet CSV for the v5 expert reader study.")
    p.add_argument("--responses", required=True, help="Path to exported Google Forms CSV.")
    p.add_argument(
        "--study_dir",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "evaluation_study_v5"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(args.study_dir, "answer_key_partA_cells.csv"), encoding="utf-8") as f:
        key_a = list(csv.DictReader(f))
    with open(os.path.join(args.study_dir, "answer_key_partB_trajectories.csv"), encoding="utf-8") as f:
        key_b = list(csv.DictReader(f))

    with open(args.responses, encoding="utf-8-sig") as f:
        reader = list(csv.reader(f))
    header, rows = reader[0], [r for r in reader[1:] if any(c.strip() for c in r)]

    exp_col = next((i for i, h in enumerate(header) if "microscopy experience" in h.lower()), None)
    expert_rows = [r for r in rows if exp_col is not None and is_experienced_rater(r[exp_col])]

    summary = {
        "all_raters": score_cohort(rows, header, key_a, key_b),
        "verified_experienced_raters_ge_1yr": score_cohort(expert_rows, header, key_a, key_b),
    }

    out_path = os.path.join(args.study_dir, "expert_study_results_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"[OK] Saved summary to: {out_path}")


if __name__ == "__main__":
    main()
