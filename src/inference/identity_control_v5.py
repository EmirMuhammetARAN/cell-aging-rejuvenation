"""In-domain identity control for all four models (processed_v5 test, seed 2026, FP32).

Question: how much of a model's passage shift is real translation, and how much is a
side effect of simply re-generating the image (e.g. SDEdit smoothing that a clock reads as "younger")?

Control: run each DIRECTION's generator on cells that are ALREADY in the target domain,
with exactly the same inference parameters as the benchmark:
  * aging generator  on real SENESCENT cells  (ideal: no change)
  * rejuv generator  on real YOUNG cells      (ideal: no change)

  CUT / CycleGAN : aging_G / G_AB and reju_G / G_BA (same checkpoints as the benchmark)
  LDM v12        : SDEdit, target label senescent (aging) / young (rejuv), strength+CFG as benchmark
  LDM v16        : SDEdit, val-selected target passages (src/benchmark_config.py), strength+CFG as benchmark

The passage shift measured on these outputs (independent clock, masked/unmasked v3.5) is the
"regeneration bias" to compare against the benchmark translation shift. Outputs:
  results/generated/identity_control/<model>/{aging_on_senescent,rejuv_on_young}/
  results/statistics_v5/identity_control_seed2026.{csv,md}
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

current_file = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.cut.generator import CUTGenerator
from models.cyclegan.cyclegan_gan_model import CycleGANModel
from models.cyclegan.discriminator import Discriminator
from models.cyclegan.generator_resnet import GeneratorResNet
from models.ldm.model_lpips import CellLDM
from models.ldm.model_v16 import CELL_MSC, CellLDM_v16
from src.evaluation.image_level_stats_v5 import (
    Scorers, cluster_boot, fmt, to_md, list_imgs, source_image, TEST, OUT_DIR, DEVICE,
)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False

SEED = 2026
BS = 8
DDIM = 100
from src.benchmark_config import V12_CKPT, V16_CKPT, V16_AGING_P, V16_REJUV_P
from src.benchmark_config import OUTPUT_JPEG_QUALITY  # 12.26: q95 = the real crops' format
from models.ldm.vae_decoder import apply_benchmark_decoder
from src.utils.image_io import save_jpeg

AGING = dict(strength=0.75, cfg=4.0, v12_label=1, v16_p=V16_AGING_P)
REJUV = dict(strength=0.65, cfg=3.5, v12_label=0, v16_p=V16_REJUV_P)
OUT_BASE = os.path.join(ROOT, "results", "generated", "identity_control")
CK = os.path.join(ROOT, "checkpoints")


def best_epoch(path):
    """Val-selected (1-SE) epoch from the sweep JSON; fails loudly instead of guessing."""
    return int(json.load(open(path, encoding="utf-8"))["best_epoch"])


def set_seed(s):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)


def load_dir(d, norm):
    files = list_imgs(d)
    return files, [norm(Image.open(os.path.join(d, f)).convert("RGB")) for f in files]


@torch.no_grad()
def run_gan(name, g_aging, g_rejuv, norm):
    for tag, gen, src in [("aging_on_senescent", g_aging, "senescent"), ("rejuv_on_young", g_rejuv, "young")]:
        out = os.path.join(OUT_BASE, name, tag)
        os.makedirs(out, exist_ok=True)
        files, xs = load_dir(os.path.join(TEST, src), norm)
        for f, x in zip(files, xs):
            y = gen(x.unsqueeze(0).to(DEVICE))
            save_jpeg((y.squeeze(0).float().cpu() * 0.5 + 0.5).clamp(0, 1), os.path.join(out, f), OUTPUT_JPEG_QUALITY)
        print(f"  [{name}] {tag}: {len(files)}")


@torch.no_grad()
def run_ldm(name, model, norm):
    for tag, p, src in [("aging_on_senescent", AGING, "senescent"), ("rejuv_on_young", REJUV, "young")]:
        out = os.path.join(OUT_BASE, name, tag)
        os.makedirs(out, exist_ok=True)
        files, xs = load_dir(os.path.join(TEST, src), norm)
        set_seed(SEED)
        for i in range(0, len(files), BS):
            bx = torch.stack(xs[i:i + BS]).to(DEVICE)
            b = len(bx)
            if name == "LDM_v12":
                y = model.translate(bx, target_labels=torch.full((b,), p["v12_label"], device=DEVICE, dtype=torch.long),
                                    strength=p["strength"], num_steps=DDIM, guidance_scale=p["cfg"], use_ema=True)
            else:
                y = model.translate(bx, target_passage=torch.full((b,), p["v16_p"], device=DEVICE),
                                    cell_type=CELL_MSC, strength=p["strength"], num_steps=DDIM,
                                    guidance_scale=p["cfg"], use_ema=True)
            for f, im in zip(files[i:i + BS], y.float().cpu().clamp(0, 1)):
                save_jpeg(im, os.path.join(out, f), OUTPUT_JPEG_QUALITY)
            del bx, y
            torch.cuda.empty_cache()  # 512px crops: avoid WDDM VRAM spill to system RAM (does not change outputs)
        print(f"  [{name}] {tag}: {len(files)}")


def generate():
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    gen = os.path.join(ROOT, "results", "generated")

    cut_ep = best_epoch(os.path.join(gen, "cut_sweep", "cut_sweep_metrics.json"))
    ck = torch.load(os.path.join(CK, "cut", f"cut_epoch_{cut_ep}.pth"), map_location=DEVICE)
    ga, gr = CUTGenerator(num_residual_blocks=9), CUTGenerator(num_residual_blocks=9)
    ga.load_state_dict(ck["aging_G"]); gr.load_state_dict(ck["reju_G"])
    run_gan("CUT", ga.to(DEVICE).eval(), gr.to(DEVICE).eval(), norm)
    del ga, gr, ck

    cg_ep = best_epoch(os.path.join(gen, "cyclegan_v2_sweep", "cyclegan_v2_val_sweep_metrics.json"))
    m = CycleGANModel(GeneratorResNet, Discriminator, DEVICE, use_lpips=False)
    ck = torch.load(os.path.join(CK, "cyclegan", f"cyclegan_v2_epoch_{cg_ep}.pth"), map_location=DEVICE)
    m.load_state_dict(ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck)
    m.to(DEVICE).eval()
    run_gan("CycleGAN", m.G_AB, m.G_BA, norm)
    del m, ck

    v12 = CellLDM(num_classes=2).to(DEVICE)
    ck = torch.load(V12_CKPT, map_location="cpu")
    sd = ck["ema_unet_state_dict"] if "ema_unet_state_dict" in ck else ck["unet_state_dict"]
    w = sd["class_embedding.weight"]
    if w.shape[0] == 2:
        sd["class_embedding.weight"] = torch.cat([w, torch.zeros(1, w.shape[1])], dim=0)
    v12.unet.load_state_dict(sd)
    apply_benchmark_decoder(v12.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    v12.vae.enable_slicing()  # decode one image at a time, as in the benchmark (512px batch-8 decode spills 12 GB VRAM)
    v12.eval()
    run_ldm("LDM_v12", v12, norm)
    del v12, ck
    torch.cuda.empty_cache()

    v16 = CellLDM_v16().to(DEVICE)
    v16.load_state_dicts(torch.load(V16_CKPT, map_location="cpu"))
    apply_benchmark_decoder(v16.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    v16.vae.enable_slicing()  # same as the benchmark trajectories (avoids WDDM VRAM spill)
    v16.eval()
    run_ldm("LDM_v16", v16, norm)
    del v16
    torch.cuda.empty_cache()


def analyse(B):
    sc = Scorers()
    rng = np.random.default_rng(0)
    from src.evaluation.image_level_stats_v5 import load_masks
    real = {c: sc.score_folder(os.path.join(TEST, c), load_masks("REAL", c))[0] for c in ("young", "senescent")}
    rows = []
    for model in ["CUT", "CycleGAN", "LDM_v12", "LDM_v16"]:
        for tag, src, tgt in [("aging_on_senescent", "senescent", 1), ("rejuv_on_young", "young", 0)]:
            d = os.path.join(OUT_BASE, model, tag)
            s, _, _ = sc.score_folder(d)  # masks of these outputs are not extracted -> masked v3.5 is NaN
            r = real[src]
            assert s["file"] == r["file"]
            g = [source_image(f) for f in s["file"]]
            dind = s["passage_indep"] - r["passage_indep"]
            d35 = s["passage_v35"] - r["passage_v35"]
            keep = ((s["p_senescent"] >= 0.5).astype(int) == tgt).astype(float)
            a = cluster_boot(lambda q: dind[q].mean(), g, B, rng)
            b = cluster_boot(lambda q: d35[q].mean(), g, B, rng)
            c = cluster_boot(lambda q: keep[q].mean() * 100, g, B, rng)
            rows.append({"model": model, "control": tag, "n": len(g),
                         "delta_passage_indep_95CI": fmt(*a[:3]), "delta_passage_v35_95CI": fmt(*b[:3]),
                         "class_kept_pct_95CI": fmt(*c[:3], 1)})
            print(rows[-1])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, f"identity_control_seed{SEED}.csv"), index=False)
    with open(os.path.join(OUT_DIR, f"identity_control_seed{SEED}.md"), "w", encoding="utf-8") as f:
        f.write("# In-domain identity control (ideal: delta = 0, class kept = 100%)\n\n" + to_md(df) + "\n")


def main():
    ap = argparse.ArgumentParser(description="In-domain identity control")
    ap.add_argument("--skip_generation", action="store_true")
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    if not args.skip_generation:
        generate()
    analyse(args.B)


if __name__ == "__main__":
    main()
