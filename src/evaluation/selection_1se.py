"""One-standard-error (1-SE) model selection on the VALIDATION split, shared by all four models.

Why: the earlier rule (min FID among admissible checkpoints) treats every FID difference as real.
On ~350 val crops from ~35 fields of view, FID differences of 1-2 points are within sampling noise,
yet the rule traded ~10 points of translation accuracy for them. The 1-SE rule (Breiman et al. 1984,
CART; Hastie, Tibshirani & Friedman, ESL 2nd ed. Sec. 7.10; glmnet's lambda.1se) only prefers a lower
FID when the difference exceeds one standard error.

Rule (identical for CUT, CycleGAN, LDM v12, LDM v16 epochs and v16 target passages):
  1. admissible = candidates passing the accuracy floor (epochs: overall acc >= 75 and both
     directions >= 60; v16 targets: target-class acc >= 60) -- unchanged from before;
  2. best = admissible candidate with the lowest FID;
  3. pool = admissible candidates with FID <= FID(best) + k * SE(best), k = 1;
  4. choose the candidate in the pool with the highest classifier accuracy (tie -> lower FID).
k = 0 reproduces the old rule; k = 0 and k = 2 are stored for the sensitivity table.

SE: leave-one-source-image-out jackknife. Crops cut from the same field of view are not independent,
so each replicate drops ALL crops of one source image from every set entering the statistic
(generated outputs AND real references, both directions for the mean FID). This captures the
correlation between the aging and rejuvenation FIDs instead of assuming independence.

FID uses pytorch_fid's InceptionV3 pool3 (2048-d) activations, identical to the sweeps. The trace term
is computed exactly as tr sqrt(S1 S2) = ||A1 A2^T||_* / sqrt((n1-1)(n2-1)) (A = centred activations),
which equals scipy.linalg.sqrtm's value without its numerical instability for n << 2048.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

VAL = os.path.join(ROOT, "data", "processed_v5", "val")
OUT = os.path.join(ROOT, "results", "selection_1se")
CACHE = os.path.join(OUT, "feature_cache")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K_MAIN = 1.0
K_SENS = (0.0, 1.0, 2.0)
IMG_EXT = (".png", ".jpg", ".jpeg")

_INC = None


def source_image(fname):
    return os.path.splitext(fname)[0].rsplit("_", 1)[0]


def list_imgs(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def _inception():
    global _INC
    if _INC is None:
        from pytorch_fid.inception import InceptionV3
        _INC = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(DEVICE).eval()
    return _INC


def features(folder, files=None):
    """pool3 activations (float64, N x 2048) for `files` in `folder`, cached on disk."""
    from pytorch_fid import fid_score
    folder = os.path.abspath(folder)
    files = list(files) if files is not None else list_imgs(folder)
    paths = [os.path.join(folder, f) for f in files]
    sig = hashlib.sha1(("|".join(files) + f"|{max(os.path.getmtime(p) for p in paths):.3f}").encode()).hexdigest()[:12]
    rel = os.path.relpath(folder, ROOT).replace(os.sep, "__").replace(":", "")
    cpath = os.path.join(CACHE, f"{rel}.npz")
    if os.path.exists(cpath):
        z = np.load(cpath, allow_pickle=False)
        if str(z["sig"]) == sig:
            return z["feats"].astype(np.float64)
    act = fid_score.get_activations(paths, _inception(), batch_size=32, dims=2048, device=DEVICE, num_workers=0)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(cpath, feats=act.astype(np.float32), sig=np.array(sig))
    return act.astype(np.float64)


def fid_from_feats(x1, x2):
    mu1, mu2 = x1.mean(0), x2.mean(0)
    a1, a2 = x1 - mu1, x2 - mu2
    n1, n2 = len(x1), len(x2)
    tr1 = float((a1 * a1).sum()) / (n1 - 1)
    tr2 = float((a2 * a2).sum()) / (n2 - 1)
    nuc = float(np.linalg.svd(a1 @ a2.T, compute_uv=False).sum()) / np.sqrt((n1 - 1) * (n2 - 1))
    return float(((mu1 - mu2) ** 2).sum() + tr1 + tr2 - 2.0 * nuc)


class Pair:
    """One FID term: generated folder (named after its val inputs) vs a real val reference class."""

    def __init__(self, gen_dir, ref_class, gen_files=None):
        self.ref_files = list_imgs(os.path.join(VAL, ref_class))
        self.gen_files = list(gen_files) if gen_files is not None else list_imgs(gen_dir)
        self.g = features(gen_dir, self.gen_files)
        self.r = features(os.path.join(VAL, ref_class), self.ref_files)
        self.gg = np.array([source_image(f) for f in self.gen_files])
        self.rg = np.array([source_image(f) for f in self.ref_files])

    def fid(self, drop=None):
        if drop is None:
            return fid_from_feats(self.g, self.r)
        return fid_from_feats(self.g[self.gg != drop], self.r[self.rg != drop])


def fid_and_se(pairs):
    """Mean FID over `pairs` and its leave-one-source-image-out jackknife SE."""
    full = float(np.mean([p.fid() for p in pairs]))
    groups = sorted(set().union(*[set(p.gg) | set(p.rg) for p in pairs]))
    reps = np.array([np.mean([p.fid(g) for p in pairs]) for g in groups])
    G = len(groups)
    se = float(np.sqrt((G - 1) / G * np.sum((reps - reps.mean()) ** 2)))
    return full, se, G


def select(cands, k):
    """cands: dicts with id, fid, se, acc, admissible. Returns the chosen id (None if none admissible)."""
    adm = [c for c in cands if c["admissible"]]
    if not adm:
        return None
    best = min(adm, key=lambda c: c["fid"])
    thr = best["fid"] + k * best["se"]
    pool = [c for c in adm if c["fid"] <= thr + 1e-9]
    return max(pool, key=lambda c: (c["acc"], -c["fid"]))["id"]


def rule_text(kind):
    floor = ("overall_acc >= 75 and min(aging_acc, reju_acc) >= 60" if kind == "epoch"
             else "target-class acc >= 60")
    return (f"1-SE: among candidates with {floor}, take best = min FID; pool = FID <= FID(best) + 1*SE(best) "
            f"(leave-one-source-image-out jackknife over val fields of view, all sets jointly); "
            f"choose highest classifier accuracy in the pool (tie -> lower FID)")


def epoch_admissible(r):
    return r["overall_acc"] >= 75.0 and min(r["aging_acc"], r["reju_acc"]) >= 60.0


def _finish(cands, kind):
    picks = {f"k{k:g}": select(cands, k) for k in K_SENS}
    return picks[f"k{K_MAIN:g}"], picks


def _check(stored, recomputed, label):
    if stored is not None and abs(stored - recomputed) > 0.05:
        print(f"  [warn] {label}: stored FID {stored:.3f} vs recomputed {recomputed:.3f}", flush=True)


def epoch_selection(records, dir_fn, label):
    """records: sweep rows with epoch/aging_acc/reju_acc/overall_acc[/aging_fid/reju_fid].
    dir_fn(rec) -> (aging_dir, reju_dir). Adds fid fields to each record in place."""
    cands = []
    for r in records:
        a_dir, r_dir = dir_fn(r)
        pa, pr = Pair(a_dir, "senescent"), Pair(r_dir, "young")
        fa, fr = pa.fid(), pr.fid()
        _check(r.get("aging_fid"), fa, f"{label} ep{r['epoch']} aging")
        _check(r.get("reju_fid"), fr, f"{label} ep{r['epoch']} reju")
        m, se, G = fid_and_se([pa, pr])
        r.update(aging_fid=fa, reju_fid=fr, mean_fid=m, mean_fid_se=se, jackknife_groups=G)
        cands.append({"id": r["epoch"], "fid": m, "se": se, "acc": r["overall_acc"], "admissible": epoch_admissible(r)})
        print(f"  {label} ep{r['epoch']:>3}: mean FID {m:6.2f} +- {se:4.2f} (G={G}) | acc {r['overall_acc']:5.1f} "
              f"(Ag {r['aging_acc']:5.1f} Rj {r['reju_acc']:5.1f}) {'ok' if cands[-1]['admissible'] else '--'}", flush=True)
    return _finish(cands, "epoch")


def target_selection(rows, dir_fn):
    """rows: v16 target-sweep rows (direction, target_P, target_class_acc, FID_vs_val_target)."""
    out = {}
    picks_all = {}
    for d, ref in (("aging", "senescent"), ("rejuv", "young")):
        cands = []
        for r in [x for x in rows if x["direction"] == d]:
            p = Pair(dir_fn(r), ref)
            f, se, G = fid_and_se([p])
            _check(r.get("FID_vs_val_target"), f, f"v16 {d} P{r['target_P']:g}")
            r.update(FID_vs_val_target=round(f, 3), FID_se=round(se, 3), jackknife_groups=G)
            cands.append({"id": float(r["target_P"]), "fid": f, "se": se, "acc": r["target_class_acc"],
                          "admissible": r["target_class_acc"] >= 60.0})
            print(f"  v16 {d} P{r['target_P']:>4g}: FID {f:6.2f} +- {se:4.2f} | acc {r['target_class_acc']:5.1f}", flush=True)
        out[d], picks_all[d] = _finish(cands, "target")
    return out, picks_all


def _sens_md(title, picks):
    return f"| {title} | " + " | ".join(str(picks[f"k{k:g}"]) for k in K_SENS) + " |\n"


def write_sensitivity(name, picks, extra=""):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "selection_sensitivity.json")
    allp = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    allp[name] = picks
    json.dump(allp, open(path, "w", encoding="utf-8"), indent=2)
    with open(os.path.join(OUT, "selection_sensitivity.md"), "w", encoding="utf-8") as f:
        f.write("# Validation selection: sensitivity to the SE multiplier k\n\n"
                "k = 0 is the old min-FID rule, k = 1 is the rule used in the paper.\n\n"
                "| selection | k=0 | k=1 | k=2 |\n|---|---|---|---|\n")
        for n, p in allp.items():
            if isinstance(p, dict) and "k1" in p:
                f.write(_sens_md(n, p))
            else:
                for d, pp in p.items():
                    f.write(_sens_md(f"{n} ({d})", pp))


# ---------------------------------------------------------------- re-selection of existing sweeps
def reselect_gan(json_path, gen_root, reju_name):
    d = json.load(open(json_path, encoding="utf-8"))
    assert d.get("split") == "val", json_path
    label = os.path.basename(gen_root)
    best, picks = epoch_selection(
        d["results"], lambda r: (os.path.join(gen_root, f"epoch_{r['epoch']}", "aging"),
                                 os.path.join(gen_root, f"epoch_{r['epoch']}", reju_name)), label)
    d.update(best_epoch=best, best_epoch_0se=picks["k0"], best_epoch_2se=picks["k2"],
             selection_rule=rule_text("epoch"), best_record=next(r for r in d["results"] if r["epoch"] == best))
    json.dump(d, open(json_path, "w", encoding="utf-8"), indent=2)
    write_sensitivity(label, picks)
    print(f"[{label}] 1-SE epoch {best} (0-SE {picks['k0']}, 2-SE {picks['k2']})", flush=True)
    return best


def reselect_v16_target(json_path):
    d = json.load(open(json_path, encoding="utf-8"))
    assert d.get("split") == "val", json_path
    root = os.path.dirname(json_path)
    tag = os.path.splitext(d["ckpt"])[0]
    best, picks = target_selection(
        d["results"], lambda r: os.path.join(root, tag, f"{r['direction']}_P{r['target_P']:g}"))
    d.update(best_target_passage=best, best_target_passage_0se={k: v["k0"] for k, v in picks.items()},
             best_target_passage_2se={k: v["k2"] for k, v in picks.items()}, selection_rule=rule_text("target"))
    json.dump(d, open(json_path, "w", encoding="utf-8"), indent=2)
    write_sensitivity("v16 target passage", picks)
    print(f"[v16 targets] 1-SE {best} | sensitivity {picks}", flush=True)
    return best


def reselect_ldm(json_path, family):
    d = json.load(open(json_path, encoding="utf-8"))
    assert d.get("split") == "val", json_path
    img_root = os.path.join(os.path.dirname(json_path), "images")
    recs = [r for r in d["results"] if r["model"] == family]
    best, picks = epoch_selection(
        recs, lambda r: (os.path.join(img_root, f"{family}_epoch_{r['epoch']}", "aging"),
                         os.path.join(img_root, f"{family}_epoch_{r['epoch']}", "reju")), family)
    for key, val in (("best_epoch", best), ("best_epoch_0se", picks["k0"]), ("best_epoch_2se", picks["k2"])):
        d.setdefault(key, {})
        if not isinstance(d[key], dict):
            d[key] = {}
        d[key][family] = val
    d["selection_rule"] = rule_text("epoch")
    json.dump(d, open(json_path, "w", encoding="utf-8"), indent=2)
    write_sensitivity(f"{family} epoch ({os.path.basename(os.path.dirname(json_path))})", picks)
    print(f"[{family}] 1-SE epoch {best} (0-SE {picks['k0']}, 2-SE {picks['k2']})", flush=True)
    return best


def main():
    ap = argparse.ArgumentParser(description="1-SE re-selection of existing validation sweeps")
    ap.add_argument("what", choices=["cut", "cyclegan", "v16_target", "ldm"])
    ap.add_argument("--json", help="sweep JSON (v16_target / ldm)")
    ap.add_argument("--family", help="ldm_v12 or ldm_v16 (ldm)")
    a = ap.parse_args()
    gen = os.path.join(ROOT, "results", "generated")
    if a.what == "v16_target":
        reselect_v16_target(a.json or os.path.join(gen, "v16_target_val_sweep",
                                                    "v16_target_sweep_best_model_v16_stage2_msc.json"))
    elif a.what == "ldm":
        reselect_ldm(a.json, a.family)
    elif a.what == "cut":
        reselect_gan(os.path.join(gen, "cut_sweep", "cut_sweep_metrics.json"), os.path.join(gen, "cut_sweep"),
                     "rejuvenation")
    else:
        reselect_gan(os.path.join(gen, "cyclegan_v2_sweep", "cyclegan_v2_val_sweep_metrics.json"),
                     os.path.join(gen, "cyclegan_v2_sweep"), "rejuvenation")


if __name__ == "__main__":
    main()
