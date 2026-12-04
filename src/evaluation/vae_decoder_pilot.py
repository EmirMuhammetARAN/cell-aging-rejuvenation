"""Decoder pilot A: validation-only checkpoint selection and the PRE-REGISTERED adoption rule (PROJE_GUNLUGU 12.17).

The rule below was written on 2026-12-03, before any decoder had been trained (before this code existed).
Test data are never read here.

Decoders: orig = stabilityai/sd-vae-ft-mse (D0); l1lpips (D1) and gan (D2) = fine-tuned decoders from
src/training/vae/train_vae_decoder.py. The encoder is frozen, so all decoders decode the SAME val latents
(posterior mean + std * eps, eps seeded per crop with 2026 + index): every comparison is paired.

select --variant V (per arm; same 1-SE rule as the four models, src/evaluation/selection_1se.py):
  for each saved decoder snapshot: reconstruct the 346 val crops; rFID = mean of FID(recon young, real val young)
  and FID(recon senescent, real val senescent), leave-one-source-image-out jackknife SE; class kept = classifier v2.5
  accuracy on the reconstructions w.r.t. their true class. Admissible: overall >= 75 and each class >= 60.
  Choose the highest class-kept accuracy among admissible snapshots within 1 SE of the lowest rFID (k = 0, 2 kept as
  sensitivity). The independent clock is NOT used for selection.

decide (adoption; val, paired with D0):
  b_c = mean independent-clock shift (recon - real) over class c; bias magnitude B = (|b_young| + |b_senescent|) / 2;
  R = B(D0) - B(Dk). Adopt Dk only if ALL hold:
    (1) R > 0 and the 95% cluster-bootstrap CI of R (source images, B = 2000) excludes 0;
    (2) rFID(Dk) <= rFID(D0) + 1 SE(D0);
    (3) class-kept accuracy difference Dk - D0 is not significantly worse (its 95% CI is not entirely below 0).
  If both arms pass: the larger R (tie -> l1lpips, the simpler arm). If none passes: keep the original decoder.
  Secondary (reported, not decisive): PassageClock v3.5 bias, FD_DINOv2, PSNR, LPIPS.
  Secondary control row 'jpeg75_only' (added 3 Dec, before any result): real crops re-saved as JPEG q75 like all
  generated outputs, no VAE -> the share of the bias that comes from the file format, not the decoder.
  Output format (user decision 4 Dec, before any decoder result, PROJE_GUNLUGU 12.26): every image written here uses
  benchmark_config.OUTPUT_JPEG_QUALITY (95 = the real crops' own format); row 'jpeg95_only' (real crops re-saved at
  q95, no VAE) is the format-only baseline for that, 'jpeg75_only' is kept to show the old format's effect.

downstream (secondary, reported): LDM v12 and v16 val translations with the frozen benchmark settings
(src/benchmark_config.py); the final latents of each translation are captured once and decoded by D0, D1 and D2,
so any difference is due to the decoder alone. Tests the hypothesis that the VAE bias absorbs v16's aging (12.16).

smoke: VRAM check (latents, one reconstruction batch, one v16 translation batch); writes only to the scratch tag.

Outputs: results/vae_decoder_pilot/{select_<arm>, decision, downstream}.{json,md}, per_crop.csv;
         images under results/generated/vae_decoder_pilot/.
"""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.ldm.vae_decoder import build_vae  # noqa: E402
from src import benchmark_config as BC  # noqa: E402
from src.utils.image_io import jpeg_quality_matches, save_jpeg  # noqa: E402
from src.evaluation.selection_1se import K_SENS, Pair, fid_and_se, list_imgs, select, source_image  # noqa: E402
from src.evaluation.image_level_stats_v5 import (  # noqa: E402
    CLS_CKPT, IMNET_MEAN, IMNET_STD, Scorers, cluster_boot, fmt, frechet, to_md,
)

VAL = os.path.join(ROOT, "data", "processed_v5", "val")
OUT = os.path.join(ROOT, "results", "vae_decoder_pilot")
GEN = os.path.join(ROOT, "results", "generated", "vae_decoder_pilot")
CKPT_ROOT = os.path.join(ROOT, "checkpoints", "vae_decoder")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED, BS = 2026, 4  # BS 4 + VAE slicing + empty_cache: 512 px decodes above that spill 12 GB VRAM (WDDM)
VARIANTS = ("l1lpips", "gan")  # order = tie-break preference (simpler arm first)
Q = int(BC.OUTPUT_JPEG_QUALITY)  # JPEG quality of every image written here (12.26)
CLASSES = ("young", "senescent")
ACC_FLOOR_ALL, ACC_FLOOR_CLASS = 75.0, 60.0
_DBG = os.environ.get("VAE_PILOT_DEBUG_DIR")  # debug only (CPU code test): redirect inputs/outputs to a scratch tree
if _DBG:
    VAL, OUT, GEN, CKPT_ROOT = (os.path.join(_DBG, d) for d in ("val", "out", "gen", "ckpt"))

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def free():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def val_items():
    return [(c, f) for c in CLASSES for f in list_imgs(os.path.join(VAL, c))]


def load_m11(path):
    return TF.to_tensor(Image.open(path).convert("RGB")) * 2.0 - 1.0


@torch.no_grad()
def val_latents(items=None, path=None):
    """Unscaled VAE latents of the val crops (posterior mean + std * eps; eps seeded per crop), cached."""
    items = items or val_items()
    path = path or os.path.join(OUT, "val_latents.pt")
    if os.path.exists(path):
        z = torch.load(path, map_location="cpu")
        if z["items"] == items:
            return z["lat"]
    vae = build_vae(DEVICE)
    vae.enable_slicing()
    lat = []
    for i in range(0, len(items), BS):
        x = torch.stack([load_m11(os.path.join(VAL, c, f)) for c, f in items[i:i + BS]]).to(DEVICE)
        post = vae.encode(x).latent_dist
        eps = torch.stack([torch.randn(tuple(post.mean.shape[1:]), generator=torch.Generator().manual_seed(SEED + i + j))
                           for j in range(len(x))]).to(DEVICE)
        lat.append((post.mean + post.std * eps).float().cpu())
        del x, post, eps
        free()
    del vae
    free()
    lat = torch.cat(lat)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"items": items, "lat": lat}, path)
    return lat


def _complete(out, items, quality=None):
    """All files present AND written in the expected JPEG format (an old-format folder is regenerated, never reused)."""
    if not all(os.path.exists(os.path.join(out, c, f)) for c, f in items):
        return False
    c, f = items[0]
    return jpeg_quality_matches(os.path.join(out, c, f), Q if quality is None else quality)


@torch.no_grad()
def recon(tag, decoder_path, items=None, lat=None):
    """Decode the cached val latents with one decoder -> GEN/<tag>/<class>/<file> (same names as the val crops)."""
    items = items or val_items()
    out = os.path.join(GEN, tag)
    if _complete(out, items):
        return out
    if os.path.isdir(out):
        shutil.rmtree(out)  # an interrupted run left a partial folder: regenerate it whole
    lat = val_latents() if lat is None else lat
    vae = build_vae(DEVICE, decoder_path)
    vae.enable_slicing()
    for c in CLASSES:
        os.makedirs(os.path.join(out, c), exist_ok=True)
    for i in range(0, len(items), BS):
        y = vae.decode(lat[i:i + BS].to(DEVICE)).sample
        y = ((y.clamp(-1, 1) + 1) / 2).float().cpu()
        for (c, f), im in zip(items[i:i + BS], y):
            save_jpeg(im, os.path.join(out, c, f), Q)
        del y
        free()
    del vae
    free()
    print(f"  [recon] {tag}", flush=True)
    return out


def jpeg_only(items=None, quality=75):
    """Secondary control (added 3 Dec, before any decoder result): the real val crops re-saved as JPEG `quality`
    exactly like a generated output, no VAE. q75 = the old output format (torchvision save_image default); q95 = the
    real crops' own format, used for every output since 4 Dec (12.26). Shows how much of the 'regeneration bias' is
    the output file format rather than the decoder."""
    items = items or val_items()
    out = os.path.join(GEN, f"jpeg{int(quality)}_only")
    if _complete(out, items, quality):
        return out
    for c in CLASSES:
        os.makedirs(os.path.join(out, c), exist_ok=True)
    for c, f in items:
        save_jpeg(TF.to_tensor(Image.open(os.path.join(VAL, c, f)).convert("RGB")), os.path.join(out, c, f), quality)
    return out


_CLS = None


@torch.no_grad()
def class_kept(root, items=None):
    """Per crop: classifier v2.5 (the selection classifier of all four models) keeps the true class (1/0).
    Same preprocessing as Scorers.score_folder; v2.5 was trained with ImageFolder {senescent: 0, young: 1}."""
    global _CLS
    if _CLS is None:
        from models.classifier.classifier import Classifier
        _CLS = Classifier(output_size=2).to(DEVICE)
        _CLS.load_state_dict(torch.load(CLS_CKPT, map_location=DEVICE))
        _CLS.eval()
    items = items or val_items()
    kept = []
    for i in range(0, len(items), 24):
        x = torch.stack([TF.to_tensor(Image.open(os.path.join(root, c, f)).convert("RGB")) for c, f in items[i:i + 24]])
        x = (x.to(DEVICE) - IMNET_MEAN.to(DEVICE)) / IMNET_STD.to(DEVICE)
        p_sen = F.softmax(_CLS(x), dim=1)[:, 0].cpu().numpy()
        kept += [float((p >= 0.5) == (c == "senescent")) for p, (c, _) in zip(p_sen, items[i:i + 24])]
    return np.array(kept)


def rfid(root):
    return fid_and_se([Pair(os.path.join(root, c), c) for c in CLASSES])


def snapshots(variant):
    return sorted(glob.glob(os.path.join(CKPT_ROOT, variant, "decoder_step_*.pt")))


def step_of(path):
    return int(os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[1])


# ----------------------------------------------------------------------------------------------------- select
def cmd_select(variant):
    if not os.path.exists(os.path.join(CKPT_ROOT, variant, "done.json")):
        raise SystemExit(f"[STOP] {variant}: training not finished (no done.json)")
    items = val_items()
    is_y = np.array([c == "young" for c, _ in items])
    cands = []
    for p in snapshots(variant):
        s = step_of(p)
        root = recon(f"{variant}_step{s:05d}", p, items)
        fid, se, G = rfid(root)
        k = class_kept(root, items)
        acc, acc_y, acc_s = k.mean() * 100, k[is_y].mean() * 100, k[~is_y].mean() * 100
        cands.append({"id": s, "path": os.path.relpath(p, ROOT), "fid": round(fid, 3), "se": round(se, 3),
                      "acc": round(acc, 2), "acc_young": round(acc_y, 2), "acc_senescent": round(acc_s, 2),
                      "admissible": bool(acc >= ACC_FLOOR_ALL and min(acc_y, acc_s) >= ACC_FLOOR_CLASS),
                      "n_groups": G})
        print(f"  {variant} step {s}: rFID {fid:.2f} (SE {se:.2f}) | kept {acc:.1f} (y {acc_y:.1f}, s {acc_s:.1f})",
              flush=True)
    picks = {f"k{k:g}": select(cands, k) for k in K_SENS}
    main = picks["k1"]
    rec = {"variant": variant, "rule": f"admissible: kept >= {ACC_FLOOR_ALL:g} and each class >= {ACC_FLOOR_CLASS:g}; "
                                       "1-SE on mean rFID (jackknife over source images); highest kept accuracy",
           "candidates": cands, "picks": picks, "selected_step": main, "jpeg_quality": Q,
           "selected_path": next((c["path"] for c in cands if c["id"] == main), None)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(os.path.join(OUT, f"select_{variant}.json"), "w"), indent=2)
    md = pd.DataFrame(cands).drop(columns=["path"])
    with open(os.path.join(OUT, f"select_{variant}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Decoder pilot: {variant} snapshot selection (val)\n\n{rec['rule']}\n\n{to_md(md)}\n\n"
                f"picks (k=0/1/2): {picks}; **selected step: {main}**\n")
    print(f"[select] {variant}: picks {picks} -> step {main}")


# ----------------------------------------------------------------------------------------------------- decide
def _score(sc, root):
    """Per-crop independent / v3.5 clock and class kept, in val_items() order; plus DINO features per class."""
    rows, dino = [], {}
    for c in CLASSES:
        s, _, fd = sc.score_folder(os.path.join(root, c))
        dino[c] = fd
        for f, pi, p35, ps in zip(s["file"], s["passage_indep"], s["passage_v35"], s["p_senescent"]):
            rows.append({"cls": c, "file": f, "indep": pi, "v35": p35, "kept": float((ps >= 0.5) == (c == "senescent"))})
    return pd.DataFrame(rows), dino


@torch.no_grad()
def fidelity(root, items):
    """PSNR and LPIPS(VGG) of each reconstruction vs its real val crop."""
    import lpips
    lp = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()
    psnr, lps = [], []
    for i in range(0, len(items), BS):
        r = torch.stack([load_m11(os.path.join(VAL, c, f)) for c, f in items[i:i + BS]]).to(DEVICE)
        g = torch.stack([load_m11(os.path.join(root, c, f)) for c, f in items[i:i + BS]]).to(DEVICE)
        mse = (((r - g) / 2) ** 2).flatten(1).mean(1)
        psnr += (10 * torch.log10(1.0 / mse.clamp_min(1e-12))).cpu().tolist()
        lps += lp(g, r).flatten().cpu().tolist()
        del r, g
        free()
    del lp
    free()
    return np.array(psnr), np.array(lps)


def cmd_decide(B):
    items = val_items()
    groups = [source_image(f) for _, f in items]
    is_y = np.array([c == "young" for c, _ in items])
    roots, sel = {"jpeg75_only": jpeg_only(items, 75)}, {}
    if Q != 75:
        roots[f"jpeg{Q}_only"] = jpeg_only(items, Q)
    roots["orig"] = recon("orig", None, items)
    for v in VARIANTS:
        sel[v] = json.load(open(os.path.join(OUT, f"select_{v}.json"), encoding="utf-8"))
        if sel[v]["selected_step"] is not None:
            roots[v] = recon(f"{v}_step{sel[v]['selected_step']:05d}", os.path.join(ROOT, sel[v]["selected_path"]), items)
    sc = Scorers()
    real, real_dino = _score(sc, VAL)
    assert list(real["file"]) == [f for _, f in items]
    per, stats = {}, {}
    for d, root in roots.items():
        s, dino = _score(sc, root)
        assert list(s["file"]) == list(real["file"])
        psnr, lps = fidelity(root, items)
        fid, se, _ = rfid(root)
        per[d] = {"shift_indep": s["indep"].values - real["indep"].values,
                  "shift_v35": s["v35"].values - real["v35"].values, "kept": s["kept"].values, "psnr": psnr, "lpips": lps}
        st = {"rFID": round(fid, 3), "rFID_se": round(se, 3),
              "FD_dinov2": round(float(np.mean([frechet(dino[c], real_dino[c]) for c in CLASSES])), 3),
              "kept_pct": round(float(per[d]["kept"].mean() * 100), 2),
              "psnr": round(float(psnr.mean()), 3), "lpips": round(float(lps.mean()), 4)}
        for key in ("shift_indep", "shift_v35"):
            for c, m in (("young", is_y), ("senescent", ~is_y)):
                x = per[d][key]
                b = cluster_boot(lambda i, x=x, m=m: x[i][m[i]].mean() if m[i].any() else np.nan, groups, B,
                                 np.random.default_rng(0))
                st[f"{key}_{c}"] = [round(float(v), 3) for v in b[:3]]
        stats[d] = st

    def bias_mag(x, i):
        i = np.asarray(i)
        y, s = x[i][is_y[i]], x[i][~is_y[i]]
        return (abs(y.mean()) + abs(s.mean())) / 2 if len(y) and len(s) else np.nan

    crit, best = {}, None
    for v in VARIANTS:
        if v not in roots:
            crit[v] = {"pass": False, "reason": "no admissible snapshot"}
            continue
        r = cluster_boot(lambda i: bias_mag(per["orig"]["shift_indep"], i) - bias_mag(per[v]["shift_indep"], i),
                         groups, B, np.random.default_rng(0))
        a = cluster_boot(lambda i: (per[v]["kept"][i].mean() - per["orig"]["kept"][i].mean()) * 100,
                         groups, B, np.random.default_rng(0))
        c1 = bool(r[0] > 0 and r[1] > 0)
        c2 = bool(stats[v]["rFID"] <= stats["orig"]["rFID"] + stats["orig"]["rFID_se"])
        c3 = bool(not a[2] < 0)
        crit[v] = {"R_bias_reduction": [round(float(x), 3) for x in r[:3]],
                   "kept_diff_pct": [round(float(x), 2) for x in a[:3]],
                   "1_bias_reduced": c1, "2_rfid_not_worse": c2, "3_kept_not_worse": c3, "pass": c1 and c2 and c3}
        if crit[v]["pass"] and (best is None or r[0] > crit[best]["R_bias_reduction"][0]):
            best = v
    dec = {"B": B, "n_crops": len(items), "n_source_images": len(set(groups)), "jpeg_quality": Q,
           "selected_steps": {v: sel[v]["selected_step"] for v in VARIANTS}, "stats": stats, "criteria": crit,
           "adopted": best or "orig",
           "adopted_path": sel[best]["selected_path"] if best else None}
    json.dump(dec, open(os.path.join(OUT, "decision.json"), "w"), indent=2)
    rows = [{"decoder": d, **{k: (fmt(*v) if isinstance(v, list) else v) for k, v in st.items()}} for d, st in stats.items()]
    crows = [{"arm": v, **{k: (fmt(*x) if isinstance(x, list) else x) for k, x in c.items()}} for v, c in crit.items()]
    with open(os.path.join(OUT, "decision.md"), "w", encoding="utf-8") as f:
        f.write("# Decoder pilot A: pre-registered decision (val only)\n\n"
                f"Shift = clock(recon) - clock(real), mean [95% cluster-bootstrap CI]; ideal 0. "
                f"All reconstructions saved as JPEG q{Q} (real crops: q95).\n\n"
                f"{to_md(pd.DataFrame(rows))}\n\n## Criteria\n\n{to_md(pd.DataFrame(crows))}\n\n"
                f"**Adopted decoder: {dec['adopted']}**\n")
    pc = pd.DataFrame({"cls": [c for c, _ in items], "file": [f for _, f in items], "source_image": groups,
                       "indep_real": real["indep"].values, "v35_real": real["v35"].values})
    for d in per:
        for k in ("shift_indep", "shift_v35", "kept", "psnr", "lpips"):
            pc[f"{d}_{k}"] = per[d][k]
    pc.to_csv(os.path.join(OUT, "per_crop.csv"), index=False)
    print(json.dumps({"criteria": crit, "adopted": dec["adopted"]}, indent=2))


# ------------------------------------------------------------------------------------------------- downstream
def _load_ldm(name):
    from src.benchmark_config import V12_CKPT, V16_CKPT
    if name == "LDM_v12":
        from models.ldm.model_lpips import CellLDM
        m = CellLDM(num_classes=2).to(DEVICE)
        ck = torch.load(V12_CKPT, map_location="cpu")
        sd = ck["ema_unet_state_dict"] if "ema_unet_state_dict" in ck else ck["unet_state_dict"]
        w = sd["class_embedding.weight"]
        if w.shape[0] == 2:
            sd["class_embedding.weight"] = torch.cat([w, torch.zeros(1, w.shape[1])], dim=0)
        m.unet.load_state_dict(sd)
        del ck
    else:
        from models.ldm.model_v16 import CellLDM_v16
        m = CellLDM_v16().to(DEVICE)
        m.load_state_dicts(torch.load(V16_CKPT, map_location="cpu"))
    m.vae.enable_slicing()
    return m.eval()


@torch.no_grad()
def capture_latents(model, name, direction, files, src_cls, limit=None):
    """Run the benchmark translation and capture the final (scaled) latents instead of decoding them."""
    from models.ldm.model_v16 import CELL_MSC
    from src import benchmark_config as BC
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    strength, cfg = (BC.AGING_STRENGTH, BC.AGING_CFG) if direction == "aging" else (BC.REJUV_STRENGTH, BC.REJUV_CFG)
    got = []

    def grab(z):
        got.append(z.detach().float().cpu())
        return torch.zeros(z.shape[0], 3, z.shape[2] * 8, z.shape[3] * 8, device=z.device)

    model.decode = grab  # instance attribute shadows the method: translate() hands us its final latents
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    files = files[:limit] if limit else files
    try:
        for i in range(0, len(files), BS):
            x = torch.stack([norm(Image.open(os.path.join(VAL, src_cls, f)).convert("RGB")) for f in files[i:i + BS]])
            x = x.to(DEVICE)
            b = len(x)
            if name == "LDM_v12":
                model.translate(x, target_labels=torch.full((b,), 1 if direction == "aging" else 0, device=DEVICE,
                                                            dtype=torch.long),
                                strength=strength, num_steps=BC.DDIM_STEPS, guidance_scale=cfg, use_ema=True)
            else:
                p = BC.V16_AGING_P if direction == "aging" else BC.V16_REJUV_P
                model.translate(x, target_passage=torch.full((b,), p, device=DEVICE), cell_type=CELL_MSC,
                                strength=strength, num_steps=BC.DDIM_STEPS, guidance_scale=cfg, use_ema=True)
            del x
            free()
    finally:
        del model.decode
    return torch.cat(got), model.scaling_factor


@torch.no_grad()
def decode_to(lat, scale, files, out, decoder_path):
    if (os.path.isdir(out) and all(os.path.exists(os.path.join(out, f)) for f in files)
            and jpeg_quality_matches(os.path.join(out, files[0]), Q)):
        return out
    os.makedirs(out, exist_ok=True)
    vae = build_vae(DEVICE, decoder_path)
    vae.enable_slicing()
    for i in range(0, len(files), BS):
        y = vae.decode(lat[i:i + BS].to(DEVICE) / scale).sample
        for f, im in zip(files[i:i + BS], ((y.clamp(-1, 1) + 1) / 2).float().cpu()):
            save_jpeg(im, os.path.join(out, f), Q)
        del y
        free()
    del vae
    free()
    return out


def cmd_downstream(B):
    dec = json.load(open(os.path.join(OUT, "decision.json"), encoding="utf-8"))
    sel = {v: json.load(open(os.path.join(OUT, f"select_{v}.json"), encoding="utf-8")) for v in VARIANTS}
    decoders = {"orig": None}
    decoders.update({v: os.path.join(ROOT, sel[v]["selected_path"]) for v in VARIANTS if sel[v]["selected_path"]})
    jobs = [(m, d, src) for m in ("LDM_v16", "LDM_v12") for d, src in (("aging", "young"), ("rejuv", "senescent"))]
    dd = os.path.join(OUT, "downstream_latents")
    os.makedirs(dd, exist_ok=True)
    for m in ("LDM_v16", "LDM_v12"):
        todo = [(d, src) for mm, d, src in jobs if mm == m and not os.path.exists(os.path.join(dd, f"{m}_{d}.pt"))]
        if not todo:
            continue
        model = _load_ldm(m)
        for d, src in todo:
            files = list_imgs(os.path.join(VAL, src))
            lat, scale = capture_latents(model, m, d, files, src)
            torch.save({"files": files, "lat": lat, "scale": scale}, os.path.join(dd, f"{m}_{d}.pt"))
            print(f"  [latents] {m} {d}: {len(files)}", flush=True)
        del model
        free()
    sc = Scorers()
    real = {c: sc.score_folder(os.path.join(VAL, c))[0] for c in CLASSES}
    rows, shifts = [], {}
    for m, d, src in jobs:
        z = torch.load(os.path.join(dd, f"{m}_{d}.pt"), map_location="cpu")
        files = z["files"]
        groups = [source_image(f) for f in files]
        tgt_cls = "senescent" if d == "aging" else "young"
        for name, path in decoders.items():
            out = decode_to(z["lat"], z["scale"], files, os.path.join(GEN, "downstream", f"{m}_{d}_{name}"), path)
            s, _, _ = sc.score_folder(out)
            assert s["file"] == real[src]["file"]
            sh = s["passage_indep"] - real[src]["passage_indep"]
            shifts[(m, d, name)] = sh
            tgt = (s["p_senescent"] >= 0.5).astype(float) if d == "aging" else (s["p_senescent"] < 0.5).astype(float)
            b = cluster_boot(lambda i: sh[i].mean(), groups, B, np.random.default_rng(0))
            fid, se, _ = fid_and_se([Pair(out, tgt_cls)])
            row = {"model": m, "direction": d, "decoder": name, "n": len(files), "dP_indep": fmt(*b[:3]),
                   "target_class_pct": round(float(tgt.mean() * 100), 1), "FID_vs_real_target": f"{fid:.2f} (SE {se:.2f})"}
            if name != "orig":
                diff = sh - shifts[(m, d, "orig")]
                q = cluster_boot(lambda i: diff[i].mean(), groups, B, np.random.default_rng(0))
                row["dP_minus_orig"] = fmt(*q[:3])
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "downstream.csv"), index=False)
    with open(os.path.join(OUT, "downstream.md"), "w", encoding="utf-8") as f:
        f.write("# Decoder pilot A, secondary: benchmark translations on val decoded by each decoder\n\n"
                "Same captured latents for every decoder (paired). dP = independent clock, output - input; "
                f"adopted decoder (decision.json): **{dec['adopted']}**. Outputs saved as JPEG q{Q}. "
                "Reported, not used for any decision.\n\n"
                + to_md(df) + "\n")


# ------------------------------------------------------------------------------------------------------ smoke
def cmd_smoke():
    """VRAM check of the evaluation code paths on 2 batches of val crops (scratch outputs, deleted afterwards)."""
    scratch = os.path.join(OUT, "_smoke")
    items = val_items()[:BS] + val_items()[-BS:]
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    lat = val_latents(items, os.path.join(scratch, "lat.pt"))
    global GEN
    gen_saved, GEN = GEN, scratch
    try:
        root = recon("orig", None, items, lat)
        k = class_kept(root, items)
        psnr, lps = fidelity(root, items)
        model = _load_ldm("LDM_v16")
        files = list_imgs(os.path.join(VAL, "young"))[:BS]
        z, scale = capture_latents(model, "LDM_v16", "aging", files, "young")
        del model
        free()
        decode_to(z, scale, files, os.path.join(scratch, "v16_aging"), None)
    finally:
        GEN = gen_saved
    peak = torch.cuda.max_memory_reserved() / 1024 ** 3 if DEVICE == "cuda" else float("nan")
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"[SMOKE] eval kept={k.mean():.2f} psnr={psnr.mean():.2f} lpips={lps.mean():.4f} "
          f"peak reserved {peak:.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Decoder pilot A (validation only)")
    ap.add_argument("cmd", choices=("select", "decide", "downstream", "smoke"))
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--B", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.cmd == "select":
        if not args.variant:
            raise SystemExit("--variant is required for select")
        cmd_select(args.variant)
    elif args.cmd == "decide":
        cmd_decide(args.B)
    elif args.cmd == "downstream":
        cmd_downstream(args.B)
    else:
        cmd_smoke()


if __name__ == "__main__":
    main()
