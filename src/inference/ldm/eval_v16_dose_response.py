"""LDM v16 dose-response: one input cell -> five outputs at increasing (aging) / decreasing (rejuvenation) targets.

PRE-REGISTERED on 2026-12-03 before any result (PROJE_GUNLUGU 12.21). Nothing is selected from this test: every
target is reported. The benchmark table uses ONE output per direction (the val-selected operating point, aging
P15.5 / rejuvenation P2.0) so that v16 is compared fairly with the GANs; this test shows the continuous control
beyond that point and its realism cost.

  aging  (test young inputs):     P15.5 (selected), 20, 25, 30, 35   (selected point + fibroblast senescent phase)
  rejuv  (test senescent inputs): P10, 8, 6, 4, 2.0 (selected)       (from just above the senescent label floor)

Settings: identical to the benchmark (src/benchmark_config.py: v16 checkpoint, strength/CFG per direction, DDIM
steps, decoder, output JPEG quality); seed 2026, re-seeded for every target so all targets of a cell start from the
same noise (paired across targets). FP32, TF32 off, deterministic cuDNN, batch 4 + VAE slicing + empty_cache.

Metrics per target: independent DenseNet clock shift (output - input; cluster bootstrap over source images),
PassageClock v3.5 shift, target-class % (classifier v2.5), FID vs the real target class and vs all real MSCs of the
split (realism), both with leave-one-source-image-out jackknife SE. Per cell: least-squares slope of the independent
clock over the five targets (clock passages per target passage), mean with cluster-bootstrap CI.
Example figure: 6 cells drawn at random (seed 2026), input + 5 outputs; no hand-picking.

  python -u src/inference/ldm/eval_v16_dose_response.py                 # test split (final round)
  python -u src/inference/ldm/eval_v16_dose_response.py --smoke         # VRAM check on 4 val crops, saves nothing
"""

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.utils import make_grid, save_image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import benchmark_config as BC  # noqa: E402
from src.utils.image_io import save_jpeg, stale  # noqa: E402

PREREG = {"aging": (15.5, 20.0, 25.0, 30.0, 35.0), "rejuv": (10.0, 8.0, 6.0, 4.0, 2.0)}  # 12.21, fixed


def _with_selected(direction):
    """12.26 (written before any q95 result): if the q95 val re-selection moves the operating point off the grid, it
    is added as an extra, marked point. The pre-registered grid itself, and the slope computed on it alone, stay."""
    sel = float(BC.V16_AGING_P if direction == "aging" else BC.V16_REJUV_P)
    return tuple(sorted(set(PREREG[direction]) | {sel}, reverse=direction == "rejuv"))


GRID = {d: _with_selected(d) for d in PREREG}
SRC = {"aging": "young", "rejuv": "senescent"}
TGT = {"aging": "senescent", "rejuv": "young"}
SEED, BS = 2026, 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ("young", "senescent")

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def list_imgs(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg")))


def source_image(fname):
    return os.path.splitext(fname)[0].rsplit("_", 1)[0]


def free():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def load_v16():
    from models.ldm.model_v16 import CellLDM_v16
    m = CellLDM_v16().to(DEVICE)
    m.load_state_dicts(torch.load(BC.V16_CKPT, map_location="cpu"))
    from models.ldm.vae_decoder import apply_benchmark_decoder
    apply_benchmark_decoder(m.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    m.vae.enable_slicing()  # decode one image at a time (512 px batch decodes spill 12 GB VRAM on Windows)
    return m.eval()


@torch.no_grad()
def generate(model, split_dir, out_root, direction, targets, files):
    from models.ldm.model_v16 import CELL_MSC
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    strength, cfg = (BC.AGING_STRENGTH, BC.AGING_CFG) if direction == "aging" else (BC.REJUV_STRENGTH, BC.REJUV_CFG)
    src = os.path.join(split_dir, SRC[direction])
    for p in targets:
        out = os.path.join(out_root, f"{direction}_P{p:g}")
        if os.path.isdir(out) and not any(stale(os.path.join(out, f), BC.OUTPUT_JPEG_QUALITY) for f in files):
            print(f"  [skip] {direction} P{p:g} (complete, current format)", flush=True)
            continue
        if os.path.isdir(out):
            shutil.rmtree(out)  # partial folder from an interrupted run: regenerate the target whole (same seed)
        os.makedirs(out)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        np.random.seed(SEED)
        for i in range(0, len(files), BS):
            x = torch.stack([norm(Image.open(os.path.join(src, f)).convert("RGB")) for f in files[i:i + BS]]).to(DEVICE)
            y = model.translate(x, target_passage=torch.full((len(x),), p, device=DEVICE), cell_type=CELL_MSC,
                                strength=strength, num_steps=BC.DDIM_STEPS, guidance_scale=cfg, use_ema=True)
            for f, im in zip(files[i:i + BS], y.float().cpu().clamp(0, 1)):
                save_jpeg(im, os.path.join(out, f), BC.OUTPUT_JPEG_QUALITY)
            del x, y
            free()
        print(f"  [gen] {direction} P{p:g}: {len(files)}", flush=True)


def fid_se(gen_dir, gen_files, ref):
    """FID of gen vs ref [(dir, files), ...] with leave-one-source-image-out jackknife SE."""
    from src.evaluation.selection_1se import features, fid_from_feats
    g = features(gen_dir, gen_files)
    gg = np.array([source_image(f) for f in gen_files])
    r = np.concatenate([features(d, fs) for d, fs in ref])
    rg = np.array([source_image(f) for _, fs in ref for f in fs])
    full = fid_from_feats(g, r)
    # a replicate needs >= 2 images per side (never binds on the real splits; only in tiny debug runs)
    groups = [u for u in sorted(set(gg) | set(rg)) if (gg != u).sum() >= 2 and (rg != u).sum() >= 2]
    reps = np.array([fid_from_feats(g[gg != u], r[rg != u]) for u in groups])
    k = len(groups)
    if k < 2:
        return full, float("nan")
    return full, float(np.sqrt((k - 1) / k * np.sum((reps - reps.mean()) ** 2)))


def score(split, split_dir, out_root, files_by_dir, B, stats_dir):
    from src.evaluation.image_level_stats_v5 import Scorers, cluster_boot, fmt, to_md
    sc = Scorers()

    def scored(folder, files):
        s, _, _ = sc.score_folder(folder)
        idx = {f: i for i, f in enumerate(s["file"])}
        sel = [idx[f] for f in files]
        return {k: np.asarray(v)[sel] for k, v in s.items() if k in ("p_senescent", "passage_v35", "passage_indep")}

    real_all = [(os.path.join(split_dir, c), list_imgs(os.path.join(split_dir, c))) for c in CLASSES]
    rows, slopes = [], {}
    for direction, files in files_by_dir.items():
        groups = [source_image(f) for f in files]
        r = scored(os.path.join(split_dir, SRC[direction]), files)
        clock = []
        for p in GRID[direction]:
            out = os.path.join(out_root, f"{direction}_P{p:g}")
            s = scored(out, files)
            clock.append(s["passage_indep"])
            di = s["passage_indep"] - r["passage_indep"]
            d35 = s["passage_v35"] - r["passage_v35"]
            tgt = (s["p_senescent"] >= 0.5) if direction == "aging" else (s["p_senescent"] < 0.5)
            a = cluster_boot(lambda i: di[i].mean(), groups, B, np.random.default_rng(0))
            b = cluster_boot(lambda i: d35[i].mean(), groups, B, np.random.default_rng(0))
            t = os.path.join(split_dir, TGT[direction])
            f_t, se_t = fid_se(out, files, [(t, list_imgs(t))])
            f_a, se_a = fid_se(out, files, real_all)
            rows.append({"direction": direction, "target_P": p, "selected": p == (BC.V16_AGING_P if direction == "aging"
                                                                                 else BC.V16_REJUV_P),
                         "preregistered_grid": p in PREREG[direction],
                         "n": len(files), "dP_indep": fmt(*a[:3]), "dP_v35": fmt(*b[:3]),
                         "target_class_pct": round(float(tgt.mean() * 100), 1),
                         "FID_vs_target_class": f"{f_t:.2f} (SE {se_t:.2f})", "FID_vs_all_MSC": f"{f_a:.2f} (SE {se_a:.2f})"})
            print(rows[-1], flush=True)
        keep = [p in PREREG[direction] for p in GRID[direction]]  # slope on the pre-registered grid only
        c = np.stack(clock, 1)[:, keep]  # (cells, targets)
        x = np.asarray(PREREG[direction], dtype=float)
        sl = ((c - c.mean(1, keepdims=True)) * (x - x.mean())).sum(1) / ((x - x.mean()) ** 2).sum()
        q = cluster_boot(lambda i: sl[i].mean(), groups, B, np.random.default_rng(0))
        slopes[direction] = fmt(*q[:3])
    df = pd.DataFrame(rows)
    os.makedirs(stats_dir, exist_ok=True)
    base = os.path.join(stats_dir, f"v16_dose_response_{split}")
    df.to_csv(base + ".csv", index=False)
    json.dump({"grid": GRID, "preregistered_grid": PREREG, "slope_indep_clock_per_target_passage": slopes,
               "decoder": BC.VAE_DECODER,
               "jpeg_quality": BC.OUTPUT_JPEG_QUALITY, "rows": rows}, open(base + ".json", "w"), indent=2, default=str)
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write(f"# LDM v16 dose-response ({split}; pre-registered grid, PROJE_GUNLUGU 12.21; nothing selected)\n\n"
                 f"Per-cell slope of the independent clock per target passage: {slopes}\n\n" + to_md(df) + "\n")


def figure(split, split_dir, out_root, files_by_dir, fig_dir):
    for direction, files in files_by_dir.items():
        pick = sorted(np.random.default_rng(SEED).choice(len(files), size=min(6, len(files)), replace=False))
        tiles = []
        for k in pick:
            f = files[k]
            tiles.append(TF.to_tensor(Image.open(os.path.join(split_dir, SRC[direction], f)).convert("RGB")))
            for p in GRID[direction]:
                tiles.append(TF.to_tensor(Image.open(os.path.join(out_root, f"{direction}_P{p:g}", f)).convert("RGB")))
        g = make_grid(torch.stack(tiles), nrow=1 + len(GRID[direction]), padding=4, pad_value=1.0)
        d = fig_dir
        os.makedirs(d, exist_ok=True)
        save_image(torch.nn.functional.interpolate(g[None], scale_factor=0.5, mode="area")[0],
                   os.path.join(d, f"v16_dose_response_{split}_{direction}.png"))


def main():
    ap = argparse.ArgumentParser(description="LDM v16 dose-response (pre-registered, nothing selected)")
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--skip_generation", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="VRAM check: 4 val crops, first target per direction")
    ap.add_argument("--limit", type=int, default=0, help="debug only: first N inputs per direction")
    ap.add_argument("--out_root", default=None, help="debug only: override the output folder")
    args = ap.parse_args()
    split = "val" if args.smoke else args.split
    split_dir = os.path.join(ROOT, "data", "processed_v5", split)
    out_root = args.out_root or os.path.join(ROOT, "results", "generated", "v16_dose_response", split)
    if args.smoke:
        out_root = os.path.join(ROOT, "results", "generated", "_smoke_v16_dose_response")
    limit = BS if args.smoke else args.limit
    files_by_dir = {d: list_imgs(os.path.join(split_dir, SRC[d]))[:limit or None] for d in GRID}
    if not args.skip_generation:
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = load_v16()
        for d in GRID:
            generate(model, split_dir, out_root, d, GRID[d][:1] if args.smoke else GRID[d], files_by_dir[d])
        del model
        free()
        if args.smoke:
            peak = torch.cuda.max_memory_reserved() / 1024 ** 3 if DEVICE == "cuda" else float("nan")
            shutil.rmtree(out_root, ignore_errors=True)
            print(f"[SMOKE] v16 dose-response generation peak reserved {peak:.2f} GB", flush=True)
            return
    dbg = args.out_root is not None  # debug runs keep their tables/figure next to their images
    score(split, split_dir, out_root, files_by_dir, args.B,
          out_root if dbg else os.path.join(ROOT, "results", "statistics_v5"))
    figure(split, split_dir, out_root, files_by_dir, out_root if dbg else os.path.join(ROOT, "results", "figures"))
    print("[done] dose-response", flush=True)


if __name__ == "__main__":
    main()
