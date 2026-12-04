"""No-prior ablation vs LDM v16 on the TEST split (PROJE_GUNLUGU 12.12 / 12.26; analysis fixed before any result).

Both models: the same test inputs, the same 5 seeds, the same trajectory protocol and settings
(src/inference/ldm/eval_v12_v16_5seed_paired.py); each uses its own val-selected checkpoint and target passages
(same 1-SE rule and order, src/benchmark_config.py V16_* / NOPRIOR_*). Final outputs = gen_step5.

Per seed and direction, for v16 and the no-prior model:
  * dP = independent clock(output) - independent clock(input), mean with a 95% cluster bootstrap over source images;
  * class reached (classifier v2.5, the selection classifier of all four models);
  * FID vs the real test crops of the target class (InceptionV3 pool3), leave-one-source-image-out jackknife SE.
Paired effect of the fibroblast prior: per crop dP(no-prior) - dP(v16), averaged over the 5 seeds, cluster bootstrap.
Nothing is selected here.

  python -u src/evaluation/ablation_noprior_stats.py   -> results/statistics_v5/ablation_noprior_5seed.{csv,json,md}
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import benchmark_config as BC  # noqa: E402
from src.evaluation.image_level_stats_v5 import OUT_DIR, TEST, Scorers, cluster_boot, fmt, to_md  # noqa: E402
from src.evaluation.selection_1se import fid_from_feats  # noqa: E402

SEEDS = (42, 1024, 2026, 7777, 9999)  # = eval_v12_v16_5seed_paired.SEEDS
DIRS = {"aging": ("young", "senescent", "aging_trajectory"),
        "rejuv": ("senescent", "young", "rejuvenation_trajectory")}  # (input class, target class, folder)
RUNS = {"LDM_v16": "selected_seed{seed}", "LDM_v16_noprior": "noprior_seed{seed}"}
EVAL = os.path.join(ROOT, "results", "v16_stage2_evaluation")


def fid_se(g, gg, r, rg):
    """FID and its leave-one-source-image-out jackknife SE (a replicate needs >= 2 images per side)."""
    full = fid_from_feats(g, r)
    groups = [u for u in sorted(set(gg) | set(rg)) if (gg != u).sum() >= 2 and (rg != u).sum() >= 2]
    reps = np.array([fid_from_feats(g[gg != u], r[rg != u]) for u in groups])
    k = len(groups)
    se = float(np.sqrt((k - 1) / k * np.sum((reps - reps.mean()) ** 2))) if k >= 2 else float("nan")
    return full, se


def main(B):
    sc = Scorers()
    real = {}
    for c in ("young", "senescent"):
        s, inc, _ = sc.score_folder(os.path.join(TEST, c))
        real[c] = (s, inc)
    rows, diffs = [], {d: [] for d in DIRS}
    for d, (src, tgt, sub) in DIRS.items():
        rs = real[src][0]
        groups = rs["source_image"]
        gg = np.asarray(groups)
        tgt_inc, tg = real[tgt][1], np.asarray(real[tgt][0]["source_image"])
        for seed in SEEDS:
            dp = {}
            for model, run in RUNS.items():
                folder = os.path.join(EVAL, run.format(seed=seed), sub, "gen_step5")
                s, inc, _ = sc.score_folder(folder)
                assert s["file"] == rs["file"], f"{folder}: files differ from the test inputs"
                dp[model] = s["passage_indep"] - rs["passage_indep"]
                reached = (s["p_senescent"] >= 0.5) if d == "aging" else (s["p_senescent"] < 0.5)
                a = cluster_boot(lambda i, x=dp[model]: x[i].mean(), groups, B, np.random.default_rng(0))
                f, se = fid_se(inc, gg, tgt_inc, tg)
                rows.append({"direction": d, "seed": seed, "model": model, "n": len(groups),
                             "dP_indep": fmt(*a[:3]), "class_reached_pct": round(float(reached.mean() * 100), 1),
                             "FID_vs_real_target": f"{f:.2f} (SE {se:.2f})"})
                print(rows[-1], flush=True)
            diffs[d].append(dp["LDM_v16_noprior"] - dp["LDM_v16"])
    paired = []
    for d in DIRS:
        x = np.mean(diffs[d], axis=0)  # per crop, mean over the 5 seeds
        groups = real[DIRS[d][0]][0]["source_image"]
        q = cluster_boot(lambda i: x[i].mean(), groups, B, np.random.default_rng(0))
        paired.append({"direction": d, "n_crops": len(groups), "n_source_images": len(set(groups)),
                       "dP_noprior_minus_v16": fmt(*q[:3])})
        print(paired[-1], flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, "ablation_noprior_5seed")
    df = pd.DataFrame(rows)
    df.to_csv(base + ".csv", index=False)
    cfg = {"v16": {"ckpt": os.path.basename(BC.V16_CKPT), "aging_p": BC.V16_AGING_P, "rejuv_p": BC.V16_REJUV_P},
           "noprior": {"ckpt": os.path.basename(BC.NOPRIOR_CKPT or ""), "aging_p": BC.NOPRIOR_AGING_P,
                       "rejuv_p": BC.NOPRIOR_REJUV_P},
           "decoder": BC.VAE_DECODER, "jpeg_quality": BC.OUTPUT_JPEG_QUALITY, "B": B}
    json.dump({"config": cfg, "rows": rows, "paired": paired}, open(base + ".json", "w"), indent=2, default=str)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write("# No-prior ablation vs LDM v16 (test, 5 seeds; PROJE_GUNLUGU 12.12 / 12.26)\n\n"
                f"Config: {json.dumps(cfg, default=str)}\n\n"
                "dP = independent clock, output - input, mean [95% cluster-bootstrap CI over source images].\n\n"
                + to_md(df) + "\n\n## Paired effect of the fibroblast prior (per crop, mean of 5 seeds)\n\n"
                + to_md(pd.DataFrame(paired)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="No-prior ablation vs LDM v16 (test, 5 seeds)")
    ap.add_argument("--B", type=int, default=2000)
    main(ap.parse_args().B)
