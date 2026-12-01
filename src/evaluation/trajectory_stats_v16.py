"""LDM v16 5-step trajectory statistics with an INDEPENDENT judge, for both control modes.

Modes (all seed 2026, same test crops, same endpoint at step 5):
  * dynamic        : passage target AND SDEdit strength/CFG ramp together (0.35/2.0 -> endpoint)
  * fixed_strength : strength/CFG fixed at the endpoint value, ONLY the target passage ramps
                     -> isolates what the continuous passage conditioning itself does
  * fixed_passage  : target passage fixed at the endpoint, ONLY strength/CFG ramp
                     -> control: how much of the trajectory is explained by edit strength alone

For each crop we score step 0 (real input) .. step 5 with the independent DenseNet clock,
PassageClock v3.5 (circular for v16, reported for reference) and the ResNet-18 classifier,
then report per-step means and the per-crop Spearman(step, passage) with image-level
cluster-bootstrap 95% CIs (resampling the source fields of view).

Outputs -> results/statistics_v5/trajectory_*.csv / .md
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

current_file = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages
from src.evaluation.image_level_stats_v5 import (
    CLS_CKPT, INDEP_CLOCK, IMNET_MEAN, IMNET_STD, TEST, OUT_DIR, DEVICE,
    iter_batches, list_imgs, source_image, cluster_boot, fmt, to_md,
)

MODES = {
    "dynamic": "selected_seed{seed}",
    "fixed_strength": "selected_ablation_seed{seed}_fixed_strength_cfg",
    "fixed_passage": "selected_ablation_seed{seed}_fixed_passage",
}
DIRS = {"aging": ("aging_trajectory", "young"), "rejuv": ("rejuvenation_trajectory", "senescent")}


@torch.no_grad()
def score(folder, files, cls, clk, clk_meta, ind, ind_meta):
    out = {"p_sen": [], "v35": [], "ind": []}
    for x in iter_batches(folder, files):
        xn = (x.to(DEVICE) - IMNET_MEAN.to(DEVICE)) / IMNET_STD.to(DEVICE)
        out["p_sen"].append(F.softmax(cls(xn), dim=1)[:, 0].cpu().numpy())  # {"senescent": 0, "young": 1}
        out["v35"].append(predict_passages(clk, x, device=DEVICE, meta=clk_meta))
        out["ind"].append(predict_passages(ind, x, device=DEVICE, meta=ind_meta))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="v16 trajectory statistics (dynamic vs fixed controls)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    if not os.path.exists(INDEP_CLOCK):
        sys.exit(f"Independent clock missing: {INDEP_CLOCK}")
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(0)

    cls = Classifier(output_size=2).to(DEVICE)
    cls.load_state_dict(torch.load(CLS_CKPT, map_location=DEVICE))
    cls.eval()
    clk, clk_meta = load_passage_clock(get_default_v3_5_ckpt(ROOT), device=DEVICE)
    ind, ind_meta = load_passage_clock(INDEP_CLOCK, device=DEVICE)

    base = os.path.join(ROOT, "results", "v16_stage2_evaluation")
    step_rows, mono_rows = [], []
    for direction, (traj_dir, in_cls) in DIRS.items():
        in_dir = os.path.join(TEST, in_cls)
        files = list_imgs(in_dir)
        groups = [source_image(f) for f in files]
        s0 = score(in_dir, files, cls, clk, clk_meta, ind, ind_meta)
        for mode, pattern in MODES.items():
            root = os.path.join(base, pattern.format(seed=args.seed), traj_dir)
            if not os.path.isdir(root):
                print(f"[SKIP] {root}")
                continue
            steps = [s0]
            for k in range(1, 6):
                d = os.path.join(root, f"gen_step{k}")
                assert list_imgs(d) == files, f"cohort mismatch in {d}"
                steps.append(score(d, files, cls, clk, clk_meta, ind, ind_meta))
            print(f"[*] {direction}/{mode} scored")

            for judge in ("ind", "v35"):
                P = np.stack([s[judge] for s in steps], axis=1)  # (n_crops, 6)
                for k in range(6):
                    b = cluster_boot(lambda r: P[r, k].mean(), groups, args.B, rng)
                    step_rows.append({"direction": direction, "mode": mode, "judge": judge, "step": k,
                                      "mean_passage_95CI": fmt(*b[:3])})
                rho = np.array([spearmanr(np.arange(6), P[i]).correlation for i in range(len(P))])
                rho = np.nan_to_num(rho)
                sign = 1.0 if direction == "aging" else -1.0
                step_diff = np.diff(P, axis=1) * sign
                mono = (step_diff > 0).all(axis=1).astype(float)
                br = cluster_boot(lambda r: rho[r].mean() * sign, groups, args.B, rng)
                bm = cluster_boot(lambda r: mono[r].mean() * 100, groups, args.B, rng)
                bf = cluster_boot(lambda r: (step_diff[r, 0] > 0).mean() * 100, groups, args.B, rng)
                mono_rows.append({
                    "direction": direction, "mode": mode,
                    "judge": "independent DenseNet" if judge == "ind" else "v3.5 (circular)",
                    "mean_signed_spearman_95CI": fmt(*br[:3]),
                    "pct_crops_strictly_monotonic": fmt(*bm[:3], 1),
                    "pct_crops_step1_moves_right_way": fmt(*bf[:3], 1),
                })
            pk = np.stack([s["p_sen"] for s in steps], axis=1)
            for k in range(6):
                tgt = 1 if direction == "aging" else 0
                corr = ((pk[:, k] >= 0.5).astype(int) == tgt).astype(float)
                b = cluster_boot(lambda r: corr[r].mean() * 100, groups, args.B, rng)
                step_rows.append({"direction": direction, "mode": mode, "judge": "classifier_acc_pct",
                                  "step": k, "mean_passage_95CI": fmt(*b[:3], 1)})

    sdf, mdf = pd.DataFrame(step_rows), pd.DataFrame(mono_rows)
    sdf.to_csv(os.path.join(OUT_DIR, f"trajectory_steps_seed{args.seed}.csv"), index=False)
    mdf.to_csv(os.path.join(OUT_DIR, f"trajectory_monotonicity_seed{args.seed}.csv"), index=False)
    wide = sdf.pivot_table(index=["direction", "mode", "judge"], columns="step",
                           values="mean_passage_95CI", aggfunc="first").reset_index()
    with open(os.path.join(OUT_DIR, f"trajectory_seed{args.seed}.md"), "w", encoding="utf-8") as f:
        f.write(f"# LDM v16 trajectories (seed {args.seed}, image-level cluster bootstrap, B={args.B})\n\n")
        f.write("## Monotonicity\n\n" + to_md(mdf) + "\n\n## Per-step values\n\n" + to_md(wide) + "\n")
    print(to_md(mdf))


if __name__ == "__main__":
    main()
