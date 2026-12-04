"""Why does LDM v16 under-age? Diagnostics on the VALIDATION split only (test is never touched).

Every config translates val crops with FP32, 100 DDIM steps, seed 2026, and is scored with
Classifier v2.5, the independent DenseNet clock, PassageClock v3.5 and KID (Inception) vs val targets.

  vae_recon            : encode -> decode only (no diffusion). Shared by v12/v16 -> isolates VAE texture loss.
  v12_aging            : reference, benchmark params (strength 0.75, CFG 4.0)
  v16_aging_P{p}       : target passage sweep (14.5 = benchmark, 20, 30, 40) -> is the passage axis able to age at all?
  v16_aging_cfg{c}     : CFG sweep at P14.5 (2.0, 7.0)
  v16ep60_aging_P{p}   : val-selected epoch 60 (vs benchmark epoch 150)
  stage1_aging_P{p}    : fibroblast-only Stage 1 model on MSC (no MSC fine-tuning) -> does the prior itself age MSCs?
  v12_rejuv / v16_rejuv: rejuvenation reference at benchmark params

Outputs -> results/diagnostics_v16_val/summary.{csv,md}
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

current_file = os.path.abspath(__file__)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.ldm.model_lpips import CellLDM
from models.ldm.model_v16 import CELL_MSC, CellLDM_v16
from src.evaluation.image_level_stats_v5 import Scorers, kid, list_imgs, to_md, DEVICE
from models.ldm.vae_decoder import apply_benchmark_decoder
from src.benchmark_config import OUTPUT_JPEG_QUALITY  # 12.26: q95 = the real crops' format
from src.utils.image_io import jpeg_quality_matches, save_jpeg

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False

VAL = os.path.join(ROOT, "data", "processed_v5", "val")
OUT = os.path.join(ROOT, "results", "diagnostics_v16_val")
CK = os.path.join(ROOT, "checkpoints", "ldm")
SEED, BS, DDIM = 2026, 4, 100  # BS 4: 512px crops at BS 8 overflow 12 GB VRAM on Windows (WDDM spill)
NORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])


def load_v12():
    m = CellLDM(num_classes=2).to(DEVICE)
    ck = torch.load(os.path.join(CK, "checkpoint_v12_v5_data_lpips_last.pt"), map_location="cpu")
    sd = ck["ema_unet_state_dict"] if "ema_unet_state_dict" in ck else ck["unet_state_dict"]
    w = sd["class_embedding.weight"]
    if w.shape[0] == 2:
        sd["class_embedding.weight"] = torch.cat([w, torch.zeros(1, w.shape[1])], dim=0)
    m.unet.load_state_dict(sd)
    apply_benchmark_decoder(m.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    return m.eval()


def load_v16(name):
    m = CellLDM_v16().to(DEVICE)
    m.load_state_dicts(torch.load(os.path.join(CK, name), map_location="cpu"))
    apply_benchmark_decoder(m.vae)  # adopted decoder of pilot A (no-op while benchmark_config.VAE_DECODER is None)
    return m.eval()


@torch.no_grad()
def run(tag, src_cls, fn):
    out = os.path.join(OUT, tag)
    files = list_imgs(os.path.join(VAL, src_cls))
    if (os.path.isdir(out) and len(list_imgs(out)) == len(files)
            and jpeg_quality_matches(os.path.join(out, files[0]), OUTPUT_JPEG_QUALITY)):
        return out  # complete and in the current output format (an old q75 folder is regenerated)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED)
    for i in range(0, len(files), BS):
        bx = torch.stack([NORM(Image.open(os.path.join(VAL, src_cls, f)).convert("RGB")) for f in files[i:i + BS]]).to(DEVICE)
        y = fn(bx)
        for f, im in zip(files[i:i + BS], y.float().cpu().clamp(0, 1)):
            save_jpeg(im, os.path.join(out, f), OUTPUT_JPEG_QUALITY)
        del bx, y
        torch.cuda.empty_cache()
    torch.cuda.empty_cache()  # 512px val crops: release cached blocks, otherwise WDDM spills VRAM to system RAM (~50x slower)
    print(f"[gen] {tag}", flush=True)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = []  # (tag, direction, src_cls, folder)

    v16 = load_v16("best_model_v16_stage2_msc.pt")
    jobs.append(("vae_recon_young", "aging", "young",
                 run("vae_recon_young", "young", lambda x: (v16.decode(v16.encode(x)).clamp(-1, 1) + 1) / 2)))
    jobs.append(("vae_recon_senescent", "rejuv", "senescent",
                 run("vae_recon_senescent", "senescent", lambda x: (v16.decode(v16.encode(x)).clamp(-1, 1) + 1) / 2)))

    def v16_tr(model, p, s, c):
        return lambda x: model.translate(x, target_passage=p, cell_type=CELL_MSC, strength=s,
                                         num_steps=DDIM, guidance_scale=c, use_ema=True)

    for p in (14.5, 20.0, 30.0, 40.0):
        t = f"v16_aging_P{p:g}"
        jobs.append((t, "aging", "young", run(t, "young", v16_tr(v16, p, 0.75, 4.0))))
    for c in (2.0, 7.0):
        t = f"v16_aging_P14.5_cfg{c:g}"
        jobs.append((t, "aging", "young", run(t, "young", v16_tr(v16, 14.5, 0.75, c))))
    jobs.append(("v16_rejuv", "rejuv", "senescent", run("v16_rejuv", "senescent", v16_tr(v16, 3.5, 0.65, 3.5))))
    del v16; torch.cuda.empty_cache()

    # epoch 60 = checkpoint selected by the shared val rule (min mean FID); does under-aging get worse with training?
    v60 = load_v16("checkpoint_v16_stage2_msc_epoch_60.pt")
    for p in (14.5, 30.0):
        t = f"v16ep60_aging_P{p:g}"
        jobs.append((t, "aging", "young", run(t, "young", v16_tr(v60, p, 0.75, 4.0))))
    del v60; torch.cuda.empty_cache()

    st1 = load_v16("best_model_v16_fibroblast_passage.pt")
    for p in (14.5, 30.0):
        t = f"stage1_aging_P{p:g}"
        jobs.append((t, "aging", "young", run(t, "young", v16_tr(st1, p, 0.75, 4.0))))
    del st1; torch.cuda.empty_cache()

    v12 = load_v12()
    lab = lambda k, n: torch.full((n,), k, dtype=torch.long, device=DEVICE)
    jobs.append(("v12_aging", "aging", "young", run("v12_aging", "young", lambda x: v12.translate(
        x, target_labels=lab(1, len(x)), strength=0.75, num_steps=DDIM, guidance_scale=4.0, use_ema=True))))
    jobs.append(("v12_rejuv", "rejuv", "senescent", run("v12_rejuv", "senescent", lambda x: v12.translate(
        x, target_labels=lab(0, len(x)), strength=0.65, num_steps=DDIM, guidance_scale=3.5, use_ema=True))))
    del v12; torch.cuda.empty_cache()

    sc = Scorers()
    real = {c: sc.score_folder(os.path.join(VAL, c)) for c in ("young", "senescent")}
    rows = []
    for tag, direction, src, folder in jobs:
        s, fi, _ = sc.score_folder(folder)
        r, _, _ = real[src]
        ref_feats = real["senescent" if direction == "aging" else "young"][1]
        tgt = 1 if direction == "aging" else 0
        rows.append({
            "config": tag, "direction": direction, "n": len(s["file"]),
            "target_class_pct": round(float(((s["p_senescent"] >= 0.5).astype(int) == tgt).mean() * 100), 1),
            "dP_indep": round(float(np.mean(s["passage_indep"] - r["passage_indep"])), 2),
            "dP_v35": round(float(np.mean(s["passage_v35"] - r["passage_v35"])), 2),
            "KID_x1e3_vs_target": round(kid(fi, ref_feats), 2),
        })
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# v16 diagnostics (VAL split only)\n\n" + to_md(df) + "\n")


if __name__ == "__main__":
    main()
