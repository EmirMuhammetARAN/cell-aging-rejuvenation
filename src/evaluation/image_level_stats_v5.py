"""Image-level (cluster-aware) statistics for the processed_v5 4-model benchmark.

Why this exists
---------------
The 672 test crops come from only 30 source images (fields of view). Crops cut from the same
image share illumination, focus, density and neighbouring cells, so they are not independent.
Treating them as N = 672 i.i.d. samples makes confidence intervals far too narrow and p-values
far too small. This script therefore:

  1. Scores every crop once (cached) with
       - Classifier v2.5 (ResNet-18, binary young/senescent)          -> independent of all generators
       - PassageClock v3.5 (ConvNeXt-S)                               -> CIRCULAR for LDM v16 (it made v16's labels)
       - PassageClock v3.5 on neutral-gray masked crops               -> same preprocessing as v16's label generation
       - Independent PassageClock (DenseNet-121, fibroblast-only)     -> independent of all generators
       - InceptionV3 pool3 (KID) and DINOv2-S features (FD_DINOv2)
  2. Computes all summary metrics with a cluster bootstrap that resamples SOURCE IMAGES
     (not crops), B = 2000, giving honest 95% CIs.
  3. Compares models pairwise on the same crops with an image-level paired bootstrap.

Outputs -> results/statistics_v5/
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

current_file = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.classifier.classifier import Classifier
from models.classifier.passage_clock import get_default_v3_5_ckpt, load_passage_clock, predict_passages

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = os.path.join(ROOT, "results", "statistics_v5")
TEST = os.path.join(ROOT, "data", "processed_v5", "test")
INDEP_CLOCK = os.path.join(ROOT, "checkpoints", "classifier", "passage_clock_indep_densenet121.pth")
CLS_CKPT = os.path.join(ROOT, "checkpoints", "classifier", "classifier_v2_5_resnet.pth")
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def model_dirs(seed):
    g = os.path.join(ROOT, "results", "generated")
    v16 = os.path.join(ROOT, "results", "v16_stage2_evaluation", f"epoch_150_clean_seed{seed}")
    return {
        "CUT": {"aging": os.path.join(g, "cut_seed_sweep", f"seed_{seed}", "aging"),
                "rejuv": os.path.join(g, "cut_seed_sweep", f"seed_{seed}", "rejuv")},
        "CycleGAN": {"aging": os.path.join(g, "cyclegan_seed_sweep", f"seed_{seed}", "aging"),
                     "rejuv": os.path.join(g, "cyclegan_seed_sweep", f"seed_{seed}", "rejuv")},
        "LDM_v12": {"aging": os.path.join(g, "seed_sweep", f"seed_{seed}", "aging"),
                    "rejuv": os.path.join(g, "seed_sweep", f"seed_{seed}", "rejuv")},
        "LDM_v16": {"aging": os.path.join(v16, "aging_trajectory", "gen_step5"),
                    "rejuv": os.path.join(v16, "rejuvenation_trajectory", "gen_step5")},
    }


MASK_CACHE = {
    ("REAL", "young"): "mrcnn_masks_v5_input_young.npy", ("REAL", "senescent"): "mrcnn_masks_v5_input_senescent.npy",
    ("CUT", "aging"): "mrcnn_masks_v5_cut_aging.npy", ("CUT", "rejuv"): "mrcnn_masks_v5_cut_rejuv.npy",
    ("CycleGAN", "aging"): "mrcnn_masks_v5_cyclegan_aging.npy", ("CycleGAN", "rejuv"): "mrcnn_masks_v5_cyclegan_rejuv.npy",
    ("LDM_v12", "aging"): "mrcnn_masks_v5_ldm_v12_aging.npy", ("LDM_v12", "rejuv"): "mrcnn_masks_v5_ldm_v12_rejuv.npy",
    ("LDM_v16", "aging"): "mrcnn_masks_v5_ldm_v16_aging.npy", ("LDM_v16", "rejuv"): "mrcnn_masks_v5_ldm_v16_rejuv.npy",
}


def load_masks(model, cond):
    """Mask R-CNN cell masks (scratch/*.npy, {filename: bool HxW}); {} if missing."""
    p = os.path.join(ROOT, "scratch", MASK_CACHE[(model, cond)])
    if not os.path.exists(p):
        print(f"[WARN] mask cache missing: {p} -> masked v3.5 will be NaN")
        return {}
    a = np.load(p, allow_pickle=True)
    return a.item() if a.ndim == 0 else dict(a)


def neutral_gray(x, files, masks):
    """Same preprocessing as compute_neutral_masked_ages.py: grayscale, background (outside mask) = 128/255."""
    g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand(-1, 3, -1, -1).clone()
    ok = np.zeros(len(files), dtype=bool)
    for i, f in enumerate(files):
        m = masks.get(f)
        if m is not None and m.sum() > 0:
            g[i][:, ~torch.from_numpy(np.asarray(m, dtype=bool))] = 128.0 / 255.0
            ok[i] = True
    return g, ok


def source_image(fname):
    """senescent_MSCs_10040_81.jpg -> senescent_MSCs_10040 (the field of view the crop was cut from)."""
    return os.path.splitext(fname)[0].rsplit("_", 1)[0]


def list_imgs(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg")))


def iter_batches(folder, files, bs=24, with_names=False):
    for i in range(0, len(files), bs):
        if with_names:
            yield files[i:i + bs], torch.stack([TF.to_tensor(Image.open(os.path.join(folder, f)).convert("RGB")) for f in files[i:i + bs]])
            continue
        yield torch.stack([TF.to_tensor(Image.open(os.path.join(folder, f)).convert("RGB")) for f in files[i:i + bs]])


class Scorers:
    def __init__(self):
        self.cls = Classifier(output_size=2).to(DEVICE)
        self.cls.load_state_dict(torch.load(CLS_CKPT, map_location=DEVICE))
        self.cls.eval()
        self.clock, self.clock_meta = load_passage_clock(get_default_v3_5_ckpt(ROOT), device=DEVICE)
        self.indep, self.indep_meta = (None, None)
        if os.path.exists(INDEP_CLOCK):
            self.indep, self.indep_meta = load_passage_clock(INDEP_CLOCK, device=DEVICE)
        else:
            print(f"[WARN] Independent clock not found ({INDEP_CLOCK}); its columns will be NaN.")
        from pytorch_fid.inception import InceptionV3
        self.inc = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(DEVICE).eval()
        import timm
        self.dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                      num_classes=0, img_size=224).to(DEVICE).eval()

    @torch.no_grad()
    def score_folder(self, folder, masks=None):
        files = list_imgs(folder)
        masks = masks or {}
        p_sen, pas_v35, pas_v35m, pas_ind, f_inc, f_dino = [], [], [], [], [], []
        for names, x in iter_batches(folder, files, with_names=True):
            xd = x.to(DEVICE)
            xn = (xd - IMNET_MEAN.to(DEVICE)) / IMNET_STD.to(DEVICE)
            # Classifier v2.5 was trained with ImageFolder: {"senescent": 0, "young": 1}
            p_sen.append(F.softmax(self.cls(xn), dim=1)[:, 0].cpu().numpy())
            pas_v35.append(predict_passages(self.clock, x, device=DEVICE, meta=self.clock_meta))
            xm, ok = neutral_gray(x, names, masks)
            pm = predict_passages(self.clock, xm, device=DEVICE, meta=self.clock_meta)
            pm[~ok] = np.nan
            pas_v35m.append(pm)
            if self.indep is not None:
                pas_ind.append(predict_passages(self.indep, x, device=DEVICE, meta=self.indep_meta))
            f_inc.append(self.inc(xd)[0].squeeze(-1).squeeze(-1).cpu().numpy())
            x224 = F.interpolate(xn, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
            f_dino.append(self.dino(x224).cpu().numpy())
        n = len(files)
        return {
            "file": files,
            "source_image": [source_image(f) for f in files],
            "p_senescent": np.concatenate(p_sen),
            "passage_v35": np.concatenate(pas_v35),
            "passage_v35_masked": np.concatenate(pas_v35m),
            "passage_indep": np.concatenate(pas_ind) if pas_ind else np.full(n, np.nan),
        }, np.concatenate(f_inc), np.concatenate(f_dino)


def kid(fx, fy):
    """Unbiased KID (polynomial kernel, degree 3), Binkowski et al. 2018. Returns x1000."""
    d = fx.shape[1]
    kxx = (fx @ fx.T / d + 1) ** 3
    kyy = (fy @ fy.T / d + 1) ** 3
    kxy = (fx @ fy.T / d + 1) ** 3
    m, n = len(fx), len(fy)
    mmd = (kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2 * kxy.mean()
    return float(mmd * 1000.0)


def frechet(fx, fy):
    """Frechet distance between Gaussian fits (FD_DINOv2, Stein et al. 2023 when fed DINOv2 features)."""
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(fx.mean(0), np.cov(fx, rowvar=False), fy.mean(0), np.cov(fy, rowvar=False)))


def cluster_indices(groups):
    uniq = sorted(set(groups))
    idx = {g: np.where(np.asarray(groups) == g)[0] for g in uniq}
    return uniq, idx


def cluster_boot(stat_fn, groups, B, rng):
    """stat_fn(row_indices) -> float. Resamples source images with replacement."""
    uniq, idx = cluster_indices(groups)
    point = stat_fn(np.arange(len(groups)))
    vals = np.empty(B)
    for b in range(B):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        rows = np.concatenate([idx[uniq[k]] for k in pick])
        vals[b] = stat_fn(rows)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return point, lo, hi, vals


def to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def cluster_jackknife(stat_fn, groups):
    """Leave-one-source-image-out jackknife 95% CI. Used for distribution metrics (KID, FD) because
    bootstrap resampling WITH replacement duplicates crops, which biases these metrics upward."""
    uniq, idx = cluster_indices(groups)
    n = len(groups)
    point = stat_fn(np.arange(n))
    thetas = np.array([stat_fn(np.setdiff1d(np.arange(n), idx[u])) for u in uniq])
    k = len(uniq)
    se = np.sqrt((k - 1) / k * np.sum((thetas - thetas.mean()) ** 2))
    return point, point - 1.96 * se, point + 1.96 * se, thetas


def fmt(p, lo, hi, nd=2):
    return f"{p:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser(description="Image-level cluster-bootstrap statistics (processed_v5 test)")
    ap.add_argument("--seed", type=int, default=2026, help="generation seed folder to analyse")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--rescore", action="store_true", help="ignore cached per-crop scores")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(0)

    cache = os.path.join(OUT_DIR, f"per_crop_scores_v2_seed{args.seed}.pkl")
    if os.path.exists(cache) and not args.rescore:
        store = pd.read_pickle(cache)
        if "passage_v35_masked" not in store["rows"] or (os.path.exists(INDEP_CLOCK) and store["rows"]["passage_indep"].isna().all()):
            print("[*] Cache lacks independent clock scores -> rescoring.")
            store = None
    else:
        store = None

    if store is None:
        sc = Scorers()
        rows, feats = [], {}
        jobs = [("REAL", "young", os.path.join(TEST, "young")), ("REAL", "senescent", os.path.join(TEST, "senescent"))]
        for m, d in model_dirs(args.seed).items():
            jobs += [(m, "aging", d["aging"]), (m, "rejuv", d["rejuv"])]
        for model, cond, folder in jobs:
            print(f"[*] Scoring {model}/{cond}: {folder}")
            s, fi, fd = sc.score_folder(folder, load_masks(model, cond))
            df = pd.DataFrame(s)
            df["model"], df["cond"] = model, cond
            rows.append(df)
            feats[(model, cond)] = (fi, fd)
        store = {"rows": pd.concat(rows, ignore_index=True), "feats": feats}
        pd.to_pickle(store, cache)

    R, FEATS = store["rows"], store["feats"]
    real_y = R[(R.model == "REAL") & (R.cond == "young")].set_index("file")
    real_s = R[(R.model == "REAL") & (R.cond == "senescent")].set_index("file")

    summary, per_model_boot = [], {}
    # ---- Real-data reference (how well the judges separate the real classes, image-level CIs)
    for name, df, target in [("REAL young", real_y, 0), ("REAL senescent", real_s, 1)]:
        g = df["source_image"].tolist()
        correct = ((df["p_senescent"].values >= 0.5).astype(int) == target).astype(float)
        a = cluster_boot(lambda r: correct[r].mean() * 100, g, args.B, rng)
        p1 = cluster_boot(lambda r: df["passage_v35"].values[r].mean(), g, args.B, rng)
        p2 = cluster_boot(lambda r: np.nanmean(df["passage_indep"].values[r]), g, args.B, rng)
        p3 = cluster_boot(lambda r: np.nanmean(df["passage_v35_masked"].values[r]), g, args.B, rng)
        summary.append({"model": name, "direction": "-", "n_crops": len(df), "n_source_images": len(set(g)),
                        "classifier_acc_pct": fmt(*a[:3], 1), "passage_v35": fmt(*p1[:3]),
                        "passage_indep": fmt(*p2[:3]), "passage_v35_masked": fmt(*p3[:3])})

    # ---- Generated outputs
    for model in ["CUT", "CycleGAN", "LDM_v12", "LDM_v16"]:
        for cond, inp, target, ref_key in [("aging", real_y, 1, ("REAL", "senescent")),
                                           ("rejuv", real_s, 0, ("REAL", "young"))]:
            gen = R[(R.model == model) & (R.cond == cond)].set_index("file")
            common = sorted(set(gen.index) & set(inp.index))
            gen, src = gen.loc[common], inp.loc[common]
            g = gen["source_image"].tolist()
            correct = ((gen["p_senescent"].values >= 0.5).astype(int) == target).astype(float)
            d35 = gen["passage_v35"].values - src["passage_v35"].values
            dind = gen["passage_indep"].values - src["passage_indep"].values
            d35m = gen["passage_v35_masked"].values - src["passage_v35_masked"].values

            fi_all, fd_all = FEATS[(model, cond)]
            gfiles = R[(R.model == model) & (R.cond == cond)]["file"].tolist()
            pos = {f: i for i, f in enumerate(gfiles)}
            order = np.array([pos[f] for f in common])
            fi, fd = fi_all[order], fd_all[order]
            ri, rd = FEATS[ref_key]

            a = cluster_boot(lambda r: correct[r].mean() * 100, g, args.B, rng)
            b35 = cluster_boot(lambda r: d35[r].mean(), g, args.B, rng)
            bind = cluster_boot(lambda r: np.nanmean(dind[r]), g, args.B, rng)
            b35m = cluster_boot(lambda r: np.nanmean(d35m[r]), g, args.B, rng)
            ki = cluster_jackknife(lambda r: kid(fi[r], ri), g)
            kd = cluster_jackknife(lambda r: frechet(fd[r], rd), g)
            per_model_boot[(model, cond)] = {"correct": correct, "d35": d35, "d35m": d35m, "dind": dind, "groups": g, "files": common}
            summary.append({
                "model": model, "direction": cond, "n_crops": len(common), "n_source_images": len(set(g)),
                "classifier_acc_pct": fmt(*a[:3], 1),
                "delta_passage_v35 (circular for v16)": fmt(*b35[:3]),
                "delta_passage_indep": fmt(*bind[:3]),
                "delta_passage_v35_masked (label-consistent)": fmt(*b35m[:3]),
                "n_masked_pairs": int(np.isfinite(d35m).sum()),
                "KID_inception_x1e3": fmt(*ki[:3]),
                "FD_dinov2": fmt(*kd[:3]),
            })
            print(f"  {model:9s} {cond:5s} acc={fmt(*a[:3], 1)} dP_indep={fmt(*bind[:3])} KIDinc={fmt(*ki[:3])}")

    # ---- Paired image-level comparisons: LDM_v16 vs every other model, same crops
    paired = []
    for cond in ["aging", "rejuv"]:
        ref = per_model_boot[("LDM_v16", cond)]
        for other in ["CUT", "CycleGAN", "LDM_v12"]:
            o = per_model_boot[(other, cond)]
            assert ref["files"] == o["files"], "crop cohorts differ between models"
            g = ref["groups"]
            for metric, x, y in [("classifier_acc_pct", ref["correct"] * 100, o["correct"] * 100),
                                 ("delta_passage_indep", ref["dind"], o["dind"]),
                                 ("delta_passage_v35", ref["d35"], o["d35"]),
                                 ("delta_passage_v35_masked", ref["d35m"], o["d35m"])]:
                diff = x - y
                pt, lo, hi, vals = cluster_boot(lambda r: np.nanmean(diff[r]), g, args.B, rng)
                p = 2 * min((vals <= 0).mean(), (vals >= 0).mean())
                paired.append({"direction": cond, "comparison": f"LDM_v16 - {other}", "metric": metric,
                               "diff_mean_95CI": fmt(pt, lo, hi), "p_cluster_bootstrap": round(max(p, 1 / args.B), 4)})

    pd.DataFrame(summary).to_csv(os.path.join(OUT_DIR, f"image_level_summary_seed{args.seed}.csv"), index=False)
    pd.DataFrame(paired).to_csv(os.path.join(OUT_DIR, f"paired_tests_seed{args.seed}.csv"), index=False)
    with open(os.path.join(OUT_DIR, f"image_level_summary_seed{args.seed}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Image-level statistics (seed {args.seed}, cluster bootstrap over source images, B={args.B})\n\n")
        f.write(to_md(pd.DataFrame(summary)) + "\n\n## Paired comparisons (same crops)\n\n")
        f.write(to_md(pd.DataFrame(paired)) + "\n")
    with open(os.path.join(OUT_DIR, "README_methods.json"), "w", encoding="utf-8") as f:
        json.dump({"unit_of_resampling": "source image (field of view)", "B": args.B, "ci": "percentile 95% (cluster bootstrap) for acc/passage; leave-one-image-out jackknife for KID/FD",
                   "kid": "unbiased MMD^2, cubic polynomial kernel, x1000 (Inception)", "fd_dinov2": "Frechet distance on DINOv2-S CLS features", "seed_folder": args.seed,
                   "independent_clock": INDEP_CLOCK}, f, indent=2)
    print(f"[OK] Wrote results to {OUT_DIR}")


if __name__ == "__main__":
    main()
