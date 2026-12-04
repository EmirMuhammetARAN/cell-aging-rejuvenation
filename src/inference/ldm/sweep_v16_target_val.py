"""Select LDM v16's target passages on the VALIDATION split (test never touched).

Diagnostics (results/diagnostics_v16_val) showed that v16's passage axis can age MSCs strongly
(P20/P30 targets), but the benchmark target P14.5 (= median of the rank-calibrated senescent
pseudo-labels) barely moves cells beyond the shared VAE reconstruction shift. The target passage is
a v16-only inference hyperparameter, so it is chosen here with the SAME 1-SE rule used for epoch
selection of all four models (src/evaluation/selection_1se.py; no passage clock is used for
selection -> the independent clock stays an unbiased judge):

    per direction: among targets with target-class acc >= 60%, keep those whose FID vs the real val
    target class is within 1 jackknife SE of the lowest FID; choose the highest target-class acc

FP32, seed 2026, 100 DDIM steps, EMA weights, benchmark strength/CFG (aging 0.75/4.0, rejuv 0.65/3.5),
batch 4 (512 px crops; batch 8 overflows 12 GB VRAM on Windows).
Independent-clock and v3.5 passage shifts are reported for transparency only.
Output -> results/generated/v16_target_val_sweep/v16_target_sweep.{json,md}
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from pytorch_fid import fid_score

current_file = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import src.evaluation.diagnose_v16_val as dg
from models.ldm.dataset_v16 import LABEL_SCHEMES, msc_label_anchors
from models.ldm.model_v16 import CELL_MSC
from src.evaluation.image_level_stats_v5 import Scorers, to_md, DEVICE
from src.evaluation import selection_1se as S1

OUT = os.path.join(ROOT, "results", "generated", "v16_target_val_sweep")
AGING_GRID = (14.5, 15.5, 16.5, 17.5, 18.5, 20.0)  # legacy labels: senescent P8.5-20.0, median 14.5
REJUV_GRID = (2.0, 3.5, 5.0, 6.5)  # young labels P2.0-8.5, median 3.5 (identical in every label scheme)
RULE = S1.rule_text("target")


def target_grids(scheme):
    """Target grids derived from a label scheme's ranges alone (fixed before any val result is seen).

    Aging: the legacy grid's relative positions between the senescent-label median and maximum, mapped onto the
    scheme's senescent range (legacy -> 14.5..20.0 unchanged; phase_aligned -> 29.0, 31.4, 33.7, 36.1, 38.5, 42.0).
    Rejuvenation: unchanged, because young labels are the same in every scheme."""
    a, leg = msc_label_anchors(ROOT, scheme), msc_label_anchors(ROOT, "legacy")
    assert a[0] == leg[0], "young label ranges differ between schemes -> define a rejuvenation grid first"
    (_, m0, x0), (_, m1, x1) = leg[1], a[1]
    return tuple(round(m1 + (p - m0) / (x0 - m0) * (x1 - m1), 1) for p in AGING_GRID), REJUV_GRID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best_model_v16_stage2_msc.pt")
    ap.add_argument("--label_scheme", default="legacy", choices=LABEL_SCHEMES,
                    help="label scheme the checkpoint was trained with; sets the target grid")
    ap.add_argument("--sens_name", default="v16 target passage",
                    help="key in selection_sensitivity.json (the no-prior ablation uses its own key)")
    ap.add_argument("--no_sensitivity", action="store_true",
                    help="pilot runs: do not write into the paper's selection_sensitivity.json")
    args = ap.parse_args()
    aging_grid, rejuv_grid = target_grids(args.label_scheme)
    print(f"[grid] {args.label_scheme}: aging {aging_grid} | rejuv {rejuv_grid}", flush=True)
    tag = os.path.splitext(args.ckpt)[0]
    dg.OUT = os.path.join(OUT, tag)  # reuse diagnose_v16_val.run() (same seed / batch / FP32 settings)
    os.makedirs(dg.OUT, exist_ok=True)

    model = dg.load_v16(args.ckpt)
    jobs = []
    for direction, grid, src, s, c in [("aging", aging_grid, "young", 0.75, 4.0),
                                       ("rejuv", rejuv_grid, "senescent", 0.65, 3.5)]:
        for p in grid:
            t = f"{direction}_P{p:g}"
            fn = lambda x, p=p, s=s, c=c: model.translate(x, target_passage=p, cell_type=CELL_MSC, strength=s,
                                                          num_steps=dg.DDIM, guidance_scale=c, use_ema=True)
            jobs.append((direction, p, src, dg.run(t, src, fn)))
    del model
    torch.cuda.empty_cache()

    sc = Scorers()
    real = {c: sc.score_folder(os.path.join(dg.VAL, c))[0] for c in ("young", "senescent")}
    rows = []
    for direction, p, src, folder in jobs:
        s = sc.score_folder(folder)[0]
        r = real[src]
        tgt_cls = "senescent" if direction == "aging" else "young"
        tgt = 1 if direction == "aging" else 0
        fid = fid_score.calculate_fid_given_paths([folder, os.path.join(dg.VAL, tgt_cls)],
                                                  batch_size=32, device=DEVICE, dims=2048, num_workers=0)
        rows.append({"direction": direction, "target_P": p, "n": len(s["file"]),
                     "target_class_acc": round(float(((s["p_senescent"] >= 0.5).astype(int) == tgt).mean() * 100), 1),
                     "FID_vs_val_target": round(float(fid), 2),
                     "dP_indep(report only)": round(float(np.mean(s["passage_indep"] - r["passage_indep"])), 2),
                     "dP_v35(report only)": round(float(np.mean(s["passage_v35"] - r["passage_v35"])), 2)})
        print(rows[-1], flush=True)
    best, picks = S1.target_selection(rows, lambda r: os.path.join(dg.OUT, f"{r['direction']}_P{r['target_P']:g}"))
    if not args.no_sensitivity:
        S1.write_sensitivity(args.sens_name, picks)
    df = pd.DataFrame(rows)
    from src import benchmark_config as BC
    res = {"split": "val", "ckpt": args.ckpt, "label_scheme": args.label_scheme,
           "jpeg_quality": BC.OUTPUT_JPEG_QUALITY, "decoder": BC.VAE_DECODER,
           "grids": {"aging": aging_grid, "rejuv": rejuv_grid}, "selection_rule": RULE, "best_target_passage": best,
           "best_target_passage_0se": {k: v["k0"] for k, v in picks.items()},
           "best_target_passage_2se": {k: v["k2"] for k, v in picks.items()}, "results": rows}
    json.dump(res, open(os.path.join(OUT, f"v16_target_sweep_{tag}.json"), "w"), indent=2)
    with open(os.path.join(OUT, f"v16_target_sweep_{tag}.md"), "w", encoding="utf-8") as f:
        f.write(f"# v16 target-passage selection (VAL, {args.ckpt})\n\nRule: {RULE}\n\nSelected: {best}\n\n"
                + to_md(df) + "\n")
    print("SELECTED", best)


if __name__ == "__main__":
    main()
