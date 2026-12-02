"""LDM v16 label-scheme pilot: apply the PRE-REGISTERED decision rule (validation split only).

Question: should Stage 2 use 'phase_aligned' MSC labels (senescent MSCs on the fibroblast senescent phase, P20-42)
instead of the 'legacy' labels (senescent P8.5-20, the fibroblast intermediate phase)? Young labels are identical.

Both runs use the identical recipe (150-epoch cosine schedule, seed 2026) and are compared at epoch 45:
  legacy : checkpoint_v16_stage2_msc_epoch_45.pt        (original run)
  new    : checkpoint_v16_stage2_msc_phase_epoch_45.pt  (pilot, --stop_after_epoch 45)
Each run's target passages are chosen by the same 1-SE target rule over a grid derived from its own label ranges
(src/inference/ldm/sweep_v16_target_val.py --label_scheme ...). This script only reads those sweeps.

Rule (written 2026-12-02 before any pilot result existed; PROJE_GUNLUGU 12.10). Adopt the new labels only if ALL hold:
  (1) aging: mean passage shift on the independent DenseNet clock, new - old, is > 0 and the image-level 95% CI of
      that paired difference excludes 0 (same val young inputs; cluster bootstrap over source fields of view);
  (2) aging FID vs real val senescent (selected targets) is at most 1 SE worse than the old run's
      (SE = old run's leave-one-source-image-out jackknife SE at its selected target);
  (3) rejuvenation: the paired independent-clock difference new - old is not significantly worse, i.e. its 95% CI
      does not lie entirely above 0 (higher passage = less rejuvenated).
Edge case, fixed together with the rule: a run with no admissible target (acc floor) in a direction fails that
direction. If only the old run fails a direction, the new run passes the criteria for that direction; if the new run
fails one, the new labels are not adopted.

Outputs: results/v16_label_pilot/decision.{json,md}, per_crop_clock.csv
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

from src.evaluation.image_level_stats_v5 import Scorers, cluster_boot, fmt  # noqa: E402

SWEEP = os.path.join(ROOT, "results", "generated", "v16_target_val_sweep")
VAL = os.path.join(ROOT, "data", "processed_v5", "val")
OUT = os.path.join(ROOT, "results", "v16_label_pilot")
RUNS = {"old": ("checkpoint_v16_stage2_msc_epoch_45", "legacy"),
        "new": ("checkpoint_v16_stage2_msc_phase_epoch_45", "phase_aligned")}
SRC = {"aging": "young", "rejuv": "senescent"}


def load_sweep(tag, scheme):
    path = os.path.join(SWEEP, f"v16_target_sweep_{tag}.json")
    if not os.path.exists(path):
        sys.exit(f"[STOP] missing target sweep: {path}")
    d = json.load(open(path, encoding="utf-8"))
    assert d["split"] == "val" and d.get("label_scheme", "legacy") == scheme, (path, d.get("label_scheme"))
    return d


def row_at(d, direction, p):
    return next(r for r in d["results"] if r["direction"] == direction and float(r["target_P"]) == float(p))


def main():
    ap = argparse.ArgumentParser(description="v16 label-scheme pilot decision (val only)")
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(OUT, exist_ok=True)

    sw = {k: load_sweep(tag, scheme) for k, (tag, scheme) in RUNS.items()}
    sel = {k: sw[k]["best_target_passage"] for k in RUNS}
    print(f"selected targets: {sel}", flush=True)

    sc = Scorers()
    real = {d: sc.score_folder(os.path.join(VAL, c))[0] for d, c in SRC.items()}
    res, per_crop = {"selected_targets": sel, "label_schemes": {k: v[1] for k, v in RUNS.items()},
                     "checkpoints": {k: v[0] + ".pt" for k, v in RUNS.items()}, "B": args.B}, []
    for direction in ("aging", "rejuv"):
        r = real[direction]
        info = {}
        if sel["new"][direction] is None:
            info["note"] = "new run has no admissible target -> fails this direction"
        elif sel["old"][direction] is None:
            info["note"] = "old run has no admissible target -> new run passes this direction's criteria"
        else:
            sc_run = {}
            for k, (tag, _) in RUNS.items():
                p = sel[k][direction]
                s = sc.score_folder(os.path.join(SWEEP, tag, f"{direction}_P{p:g}"))[0]
                assert s["file"] == r["file"], f"{k} {direction}: generated files do not match the val inputs"
                sc_run[k] = s
                row = row_at(sw[k], direction, p)
                shift = s["passage_indep"] - r["passage_indep"]
                b = cluster_boot(lambda i: shift[i].mean(), r["source_image"], args.B, rng)
                info[k] = {"target_P": p, "target_class_acc": row["target_class_acc"],
                           "FID": row["FID_vs_val_target"], "FID_se": row["FID_se"],
                           "dP_indep_vs_input": [round(float(v), 3) for v in b[:3]]}
                per_crop.append(pd.DataFrame({"direction": direction, "run": k, "target_P": p, "file": s["file"],
                                              "source_image": s["source_image"], "P_indep_input": r["passage_indep"],
                                              "P_indep_output": s["passage_indep"]}))
            diff = sc_run["new"]["passage_indep"] - sc_run["old"]["passage_indep"]
            b = cluster_boot(lambda i: diff[i].mean(), r["source_image"], args.B, rng)
            info["paired_diff_new_minus_old"] = [round(float(v), 3) for v in b[:3]]
            info["n_crops"], info["n_source_images"] = len(diff), len(set(r["source_image"]))
            print(f"  {direction}: old P{info['old']['target_P']} dP {fmt(*info['old']['dP_indep_vs_input'])} "
                  f"FID {info['old']['FID']:.2f}+-{info['old']['FID_se']:.2f} | new P{info['new']['target_P']} "
                  f"dP {fmt(*info['new']['dP_indep_vs_input'])} FID {info['new']['FID']:.2f}+-"
                  f"{info['new']['FID_se']:.2f} | new-old {fmt(*b[:3])}", flush=True)
        res[direction] = info

    crit = {}
    a, rj = res["aging"], res["rejuv"]
    if sel["new"]["aging"] is None:
        crit["1_aging_shift"] = crit["2_aging_fid"] = False
    elif sel["old"]["aging"] is None:
        crit["1_aging_shift"] = crit["2_aging_fid"] = True
    else:
        est, lo, _ = a["paired_diff_new_minus_old"]
        crit["1_aging_shift"] = bool(est > 0 and lo > 0)
        crit["2_aging_fid"] = bool(a["new"]["FID"] <= a["old"]["FID"] + a["old"]["FID_se"])
    if sel["new"]["rejuv"] is None:
        crit["3_rejuv_not_worse"] = False
    elif sel["old"]["rejuv"] is None:
        crit["3_rejuv_not_worse"] = True
    else:
        crit["3_rejuv_not_worse"] = bool(rj["paired_diff_new_minus_old"][1] <= 0)
    res["criteria"] = crit
    res["adopt_phase_aligned"] = all(crit.values())
    print(f"criteria {crit} -> adopt phase_aligned labels: {res['adopt_phase_aligned']}", flush=True)

    if per_crop:
        pd.concat(per_crop, ignore_index=True).to_csv(os.path.join(OUT, "per_crop_clock.csv"), index=False)
    json.dump(res, open(os.path.join(OUT, "decision.json"), "w", encoding="utf-8"), indent=2)
    md = ["# LDM v16 label-scheme pilot (epoch 45, VALIDATION only)", "", __doc__.split("Outputs:")[0].strip(), "",
          "## Result", "", "```", json.dumps(res, indent=2), "```", "",
          f"**Decision: {'ADOPT phase_aligned labels' if res['adopt_phase_aligned'] else 'KEEP legacy labels'}**", ""]
    open(os.path.join(OUT, "decision.md"), "w", encoding="utf-8").write("\n".join(md))
    print(f"[ok] -> {os.path.join(OUT, 'decision.md')}")


if __name__ == "__main__":
    main()
