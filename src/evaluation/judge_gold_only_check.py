"""Sensitivity check for the ResNet-18 judge: does it matter that it learned from Mask R-CNN pseudo-labels?

Classifier v2.5 (the paper's in-domain judge) was trained on processed_v5/train = 923 expert-annotated (VIA)
crops + 5,270 crops pseudo-labelled by the pretrained Mask R-CNN. The generators were trained on the same crops,
so judge and generators share one label source. This script compares v2.5 with a judge trained by the identical
recipe on the 923 expert-annotated crops only (train_classifier_v2_5_resnet.py --gold_only):

  1. both judges on the real val and test crops (expert labels): accuracy with image-level (FOV) cluster
     bootstrap CIs, balanced accuracy, ROC-AUC, and how often the two judges agree;
  2. target-class conversion of every model's benchmark outputs (generation seed 2026) under both judges,
     the paired difference (gold-only minus v2.5) with an image-level cluster-bootstrap CI, and agreement.

Nothing here selects or tunes anything; it only reports. Outputs -> results/statistics_v5/judge_gold_only_check.*
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.classifier.classifier import Classifier  # noqa: E402
from src.evaluation.image_level_stats_v5 import (IMNET_MEAN, IMNET_STD, cluster_boot, fmt, iter_batches,  # noqa: E402
                                                 list_imgs, model_dirs, source_image, to_md)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CK = os.path.join(ROOT, "checkpoints", "classifier")
JUDGES = {"v2.5 (expert + pseudo)": os.path.join(CK, "classifier_v2_5_resnet.pth"),
          "gold-only (expert)": os.path.join(CK, "classifier_v2_5_resnet_goldonly.pth")}
DATA = os.path.join(ROOT, "data", "processed_v5")
OUT_DIR = os.path.join(ROOT, "results", "statistics_v5")


def load_judge(path):
    if not os.path.exists(path):
        sys.exit(f"[STOP] judge checkpoint missing: {path} (run train_classifier_v2_5_resnet.py --gold_only first)")
    m = Classifier(output_size=2).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m.eval()


@torch.no_grad()
def p_senescent(models, folder, files):
    """{judge: P(senescent) per crop}; ImageFolder mapping {'senescent': 0, 'young': 1}."""
    out = {k: [] for k in models}
    for x in iter_batches(folder, files):
        xn = (x.to(DEVICE) - IMNET_MEAN.to(DEVICE)) / IMNET_STD.to(DEVICE)
        for k, m in models.items():
            out[k].append(F.softmax(m(xn), dim=1)[:, 0].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description="ResNet judge sensitivity: v2.5 vs expert-labels-only")
    ap.add_argument("--seed", type=int, default=2026, help="generation seed folder (benchmark outputs)")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true", help="one val batch with v2.5 as both judges; print peak VRAM")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    if args.smoke:
        m = load_judge(JUDGES["v2.5 (expert + pseudo)"])
        torch.cuda.reset_peak_memory_stats()
        files = list_imgs(os.path.join(DATA, "val", "young"))[:24]
        p_senescent({"a": m, "b": m}, os.path.join(DATA, "val", "young"), files)
        print(f"[SMOKE] peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GB | "
              f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB")
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    models = {k: load_judge(p) for k, p in JUDGES.items()}
    names = list(models)
    rows, real_tab, gen_tab = [], [], []

    # ---- 1) real crops with expert labels
    for split in ["val", "test"]:
        y, files_all, groups, ps = [], [], [], {k: [] for k in names}
        for cls_name, lab in [("senescent", 0), ("young", 1)]:
            d = os.path.join(DATA, split, cls_name)
            files = list_imgs(d)
            sc = p_senescent(models, d, files)
            y += [lab] * len(files)
            files_all += files
            groups += [source_image(f) for f in files]
            for k in names:
                ps[k].append(sc[k])
        y = np.asarray(y)
        preds = {}
        for k in names:
            p = np.concatenate(ps[k])
            pred = (p < 0.5).astype(int)  # 1 = young
            preds[k] = pred
            correct = (pred == y).astype(float)
            a = cluster_boot(lambda r: correct[r].mean() * 100, groups, args.B, rng)
            real_tab.append({"split": split, "judge": k, "n_crops": len(y), "n_source_images": len(set(groups)),
                             "acc_pct [95% CI, image-level]": fmt(*a[:3], 1),
                             "balanced_acc_pct": f"{balanced_accuracy_score(y, pred) * 100:.1f}",
                             "roc_auc": f"{roc_auc_score(y, 1 - p):.4f}"})
            rows.append(pd.DataFrame({"split": split, "file": files_all, "source_image": groups, "label_young": y,
                                      "judge": k, "p_senescent": p}))
        agree = float(np.mean(preds[names[0]] == preds[names[1]]) * 100)
        real_tab.append({"split": split, "judge": "agreement between judges", "n_crops": len(y),
                         "n_source_images": len(set(groups)), "acc_pct [95% CI, image-level]": f"{agree:.1f}% same class",
                         "balanced_acc_pct": "-",
                         "roc_auc": f"kappa {cohen_kappa_score(preds[names[0]], preds[names[1]]):.3f}"})

    # ---- 2) generated benchmark outputs: target-class conversion under both judges
    for model, dirs in model_dirs(args.seed).items():
        for cond, target_young in [("aging", 0), ("rejuv", 1)]:
            d = dirs[cond]
            if not os.path.isdir(d):
                sys.exit(f"[STOP] generated folder missing: {d}")
            files = list_imgs(d)
            groups = [source_image(f) for f in files]
            sc = p_senescent(models, d, files)
            conv = {k: ((sc[k] < 0.5).astype(int) == target_young).astype(float) for k in names}
            a0 = cluster_boot(lambda r: conv[names[0]][r].mean() * 100, groups, args.B, rng)
            a1 = cluster_boot(lambda r: conv[names[1]][r].mean() * 100, groups, args.B, rng)
            dd = cluster_boot(lambda r: (conv[names[1]][r].mean() - conv[names[0]][r].mean()) * 100, groups, args.B, rng)
            gen_tab.append({"model": model, "direction": cond, "n_crops": len(files),
                            "n_source_images": len(set(groups)),
                            f"conversion_pct {names[0]}": fmt(*a0[:3], 1),
                            f"conversion_pct {names[1]}": fmt(*a1[:3], 1),
                            "difference gold - v2.5 (pp)": fmt(*dd[:3], 1),
                            "same_decision_pct": f"{np.mean(conv[names[0]] == conv[names[1]]) * 100:.1f}"})
            for k in names:
                rows.append(pd.DataFrame({"split": f"gen_{model}_{cond}", "file": files, "source_image": groups,
                                          "label_young": target_young, "judge": k, "p_senescent": sc[k]}))
            print(f"  {model:9s} {cond:5s} v2.5={fmt(*a0[:3], 1)} gold={fmt(*a1[:3], 1)} diff={fmt(*dd[:3], 1)}")

    real_df, gen_df = pd.DataFrame(real_tab), pd.DataFrame(gen_tab)
    for cond in ["aging", "rejuv"]:  # model ranking under each judge (point estimates)
        sub = gen_df[gen_df.direction == cond]
        for k in names:
            col = f"conversion_pct {k}"
            order = sub.assign(v=sub[col].str.split(" ").str[0].astype(float)).sort_values("v", ascending=False)
            print(f"  ranking {cond:5s} [{k}]: {' > '.join(order.model)}")

    pd.concat(rows, ignore_index=True).to_csv(os.path.join(OUT_DIR, "judge_gold_only_per_crop.csv"), index=False)
    md = ["# ResNet-18 judge sensitivity: v2.5 (expert + Mask R-CNN pseudo-labels) vs expert labels only", "",
          "Same recipe (train_classifier_v2_5_resnet.py), only the training crops differ. 95% CIs resample source",
          "images (fields of view), B = %d. Generated outputs: generation seed %d." % (args.B, args.seed), "",
          "## Real crops (expert labels)", "", to_md(real_df), "",
          "## Target-class conversion of generated outputs", "", to_md(gen_df), ""]
    with open(os.path.join(OUT_DIR, "judge_gold_only_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(OUT_DIR, "judge_gold_only_check.json"), "w", encoding="utf-8") as f:
        json.dump({"real": real_tab, "generated": gen_tab, "seed": args.seed, "B": args.B}, f, indent=2)
    print(f"[ok] -> {os.path.join(OUT_DIR, 'judge_gold_only_check.md')}")


if __name__ == "__main__":
    main()
