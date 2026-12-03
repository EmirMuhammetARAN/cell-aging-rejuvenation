"""Decoder pilot A: fine-tune the SD VAE decoder on MSC train crops (PROJE_GUNLUGU 12.17).

Why: the frozen SD VAE alone (encode -> decode, no diffusion) makes val MSCs read ~1.5-2 passages YOUNGER on the
independent clock (diagnose_v16_val). Every LDM output passes through this decoder, so the bias is shared by v12, v16
and the ablation. Fine-tuning only the decoder keeps the latent space (and all trained UNets) unchanged.

Arms (one run each; the rule and recipe were written before any result, PROJE_GUNLUGU 12.17):
  l1lpips : L1 + 1.0 * LPIPS(VGG)                                          (D1)
  gan     : L1 + 1.0 * LPIPS + hinge PatchGAN, adaptive weight x 0.5,
            discriminator from step 1000 (taming / SD autoencoder loss)   (D2)
Recipe: processed_v5/train only (6193 crops); random 256 px crop + h-flip + rot90; batch 4; Adam (0.5, 0.9),
lr = 4.5e-6 x batch (SD autoencoder scaling rule); 15000 steps; decoder snapshot every 2500 steps (selection
candidates). Seed 2026. Training FP32 with TF32 matmul/conv (like the v16 training); cudnn.benchmark off (its
algorithm search briefly reserved up to ~10 GB on this card). Decoder gradient checkpointing on.
The independent clock is NOT used here (only in the val decision rule).

Resumable: <ckpt_dir>/last.pt every 250 steps (and at the end). Data order and augmentations are a pure function of
(seed, epoch, index), and posterior noise of (seed, step), so a resumed run sees the same batches.

  python -u src/training/vae/train_vae_decoder.py --variant gan            # full run (auto-resumes)
  python -u src/training/vae/train_vae_decoder.py --variant gan --smoke 6  # VRAM/speed smoke test, saves nothing
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import functional as TF

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.ldm.vae_decoder import VAE_ID, decoder_state  # noqa: E402

TRAIN = os.path.join(ROOT, "data", "processed_v5", "train")
VAL = os.path.join(ROOT, "data", "processed_v5", "val")
CKPT_ROOT = os.path.join(ROOT, "checkpoints", "vae_decoder")
IMG_EXT = (".png", ".jpg", ".jpeg")
CLASSES = ("young", "senescent")


def list_files(root):
    return [os.path.join(root, c, f) for c in CLASSES
            for f in sorted(os.listdir(os.path.join(root, c))) if f.lower().endswith(IMG_EXT)]


class CropSet(Dataset):
    """Random crop + h-flip + rot90. Indexed by (index, epoch): augmentation depends only on (seed, epoch, index)."""

    def __init__(self, files, crop, seed):
        self.files, self.crop, self.seed = files, crop, seed

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        idx, epoch = key
        rng = np.random.default_rng([self.seed, epoch, idx])
        img = Image.open(self.files[idx]).convert("RGB")
        w, h = img.size
        x0, y0 = int(rng.integers(0, w - self.crop + 1)), int(rng.integers(0, h - self.crop + 1))
        t = TF.to_tensor(img.crop((x0, y0, x0 + self.crop, y0 + self.crop)))
        if rng.random() < 0.5:
            t = t.flip(-1)
        t = torch.rot90(t, int(rng.integers(0, 4)), dims=(1, 2))
        return t * 2.0 - 1.0


class EpochSampler(Sampler):
    """Seeded permutation per epoch (drop_last); can start `offset` batches into the epoch (resume)."""

    def __init__(self, n, batch, seed):
        self.n, self.batch, self.seed, self.epoch, self.offset = n, batch, seed, 0, 0

    def steps_per_epoch(self):
        return self.n // self.batch

    def __iter__(self):
        perm = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        for i in perm[self.offset * self.batch: self.steps_per_epoch() * self.batch]:
            yield (i, self.epoch)

    def __len__(self):
        return (self.steps_per_epoch() - self.offset) * self.batch


class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator as in pix2pix / taming-transformers (n_layers=3, 70x70 receptive field)."""

    def __init__(self, in_ch=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = mult, min(2 ** n, 8)
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * mult),
                       nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1, bias=False), nn.BatchNorm2d(ndf * mult),
                   nn.LeakyReLU(0.2, True), nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        self.main = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.main(x)


def adaptive_weight(nll, g_loss, last_layer):
    """taming-transformers VQLPIPSWithDiscriminator.calculate_adaptive_weight."""
    gn = torch.autograd.grad(nll, last_layer, retain_graph=True)[0].norm()
    gg = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0].norm()
    return (gn / (gg + 1e-4)).clamp(0.0, 1e4).detach()


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def gb(x):
    return x / 1024 ** 3


def main():
    ap = argparse.ArgumentParser(description="SD VAE decoder fine-tuning (decoder pilot A)")
    ap.add_argument("--variant", choices=("l1lpips", "gan"), required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--save_every", type=int, default=2500, help="decoder snapshot (selection candidate) interval")
    ap.add_argument("--resume_every", type=int, default=250)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr_base", type=float, default=4.5e-6, help="lr = lr_base x batch (SD autoencoder rule)")
    ap.add_argument("--perceptual_weight", type=float, default=1.0)
    ap.add_argument("--disc_weight", type=float, default=0.5)
    ap.add_argument("--disc_start", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--smoke", type=int, default=0,
                    help="run N steps (discriminator active from step 0) + one 512 px val decode; save nothing")
    ap.add_argument("--max_files", type=int, default=0, help="debug only: use the first N train files")
    ap.add_argument("--ckpt_dir", default=None, help="debug only: override checkpoints/vae_decoder/<variant>")
    ap.add_argument("--stop_at", type=int, default=0, help="debug only: exit after this step (resume test)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_gan = args.variant == "gan"
    disc_start = 0 if args.smoke else args.disc_start
    lr = args.lr_base * args.batch

    from diffusers import AutoencoderKL
    import lpips
    vae = AutoencoderKL.from_pretrained(VAE_ID, local_files_only=True).to(device)
    vae.requires_grad_(False)
    vae.eval()
    for m in (vae.decoder, vae.post_quant_conv):
        m.requires_grad_(True)
        m.train()
    if not args.no_grad_ckpt:
        vae.enable_gradient_checkpointing()  # only active under grad, i.e. in the decoder (encoder runs in no_grad)
    params = list(vae.decoder.parameters()) + list(vae.post_quant_conv.parameters())
    opt = torch.optim.Adam(params, lr=lr, betas=(0.5, 0.9))
    last_layer = vae.decoder.conv_out.weight

    lp = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    lp.requires_grad_(False)

    disc = opt_d = None
    if use_gan:
        disc = NLayerDiscriminator().to(device).train()
        opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.9))

    files = list_files(TRAIN)
    if args.max_files:
        files = files[:args.max_files]
    ds = CropSet(files, args.crop, args.seed)
    sampler = EpochSampler(len(ds), args.batch, args.seed)
    spe = sampler.steps_per_epoch()

    ckdir = args.ckpt_dir or os.path.join(CKPT_ROOT, args.variant)
    last_path = os.path.join(ckdir, "last.pt")
    meta = {"variant": args.variant, "steps": args.steps, "batch": args.batch, "crop": args.crop, "lr": lr,
            "perceptual_weight": args.perceptual_weight, "disc_weight": args.disc_weight if use_gan else 0.0,
            "disc_start": args.disc_start if use_gan else None, "seed": args.seed, "n_train": len(files),
            "vae": VAE_ID}
    step = 0
    if not args.smoke:
        os.makedirs(ckdir, exist_ok=True)
        if os.path.exists(last_path):
            ck = torch.load(last_path, map_location="cpu")
            if ck["meta"] != meta:
                raise SystemExit(f"[STOP] {last_path} was written with different settings:\n  {ck['meta']}\n  now {meta}")
            vae.decoder.load_state_dict(ck["decoder"])
            vae.post_quant_conv.load_state_dict(ck["post_quant_conv"])
            opt.load_state_dict(ck["opt"])
            if use_gan:
                disc.load_state_dict(ck["disc"])
                opt_d.load_state_dict(ck["opt_d"])
            step = int(ck["step"])
            print(f"[resume] {args.variant} at step {step}/{args.steps}", flush=True)
            del ck
        json.dump(meta, open(os.path.join(ckdir, "meta.json"), "w"), indent=2)
    if step >= args.steps and not args.smoke:
        print(f"[done] {args.variant}: already at step {step}")
        return

    print(f"[*] variant={args.variant} device={device} train crops={len(files)} steps/epoch={spe} "
          f"total steps={args.steps} lr={lr:.2e} batch={args.batch} crop={args.crop} "
          f"grad_ckpt={not args.no_grad_ckpt} gan={use_gan} disc_start={disc_start}", flush=True)

    def save_resume():
        st = {"decoder": vae.decoder.state_dict(), "post_quant_conv": vae.post_quant_conv.state_dict(),
              "opt": opt.state_dict(), "step": step, "meta": meta}
        if use_gan:
            st["disc"], st["opt_d"] = disc.state_dict(), opt_d.state_dict()
        atomic_save(st, last_path)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    n_run = args.smoke if args.smoke else args.steps - step
    t0, done, hist = time.time(), 0, []
    while done < n_run:
        sampler.epoch, sampler.offset = step // spe, step % spe
        loader = DataLoader(ds, batch_size=args.batch, sampler=sampler, num_workers=args.num_workers,
                            drop_last=True, pin_memory=(device == "cuda"))
        for x in loader:
            x = x.to(device, non_blocking=True)
            with torch.no_grad():
                post = vae.encode(x).latent_dist
                g = torch.Generator(device=device).manual_seed(args.seed * 1_000_003 + step)
                z = post.mean + post.std * torch.randn(post.mean.shape, generator=g, device=device)
            xr = vae.decode(z).sample
            rec = (x - xr).abs().mean()
            per = lp(xr, x).mean()
            nll = rec + args.perceptual_weight * per
            loss, gl, dw, dl = nll, torch.zeros(()), torch.zeros(()), torch.zeros(())
            gan_on = use_gan and step >= disc_start
            if gan_on:  # discriminator stays in train mode for the generator pass, exactly as in taming
                gl = -disc(xr).mean()
                dw = adaptive_weight(nll, gl, last_layer) * args.disc_weight
                loss = nll + dw * gl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if gan_on:
                d_real, d_fake = disc(x), disc(xr.detach())
                dl = 0.5 * (F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean())
                opt_d.zero_grad(set_to_none=True)
                dl.backward()
                opt_d.step()
            step += 1
            done += 1
            if done == 1:
                t1 = time.time()  # speed estimate excludes start-up and the first (warm-up) step
            hist.append([rec.item(), per.item(), gl.item(), dw.item(), dl.item()])
            if step % 50 == 0 or args.smoke:
                h = np.mean(hist, axis=0)
                hist = []
                el = time.time() - t0
                print(f"step {step}/{args.steps} | L1 {h[0]:.4f} | lpips {h[1]:.4f} | g {h[2]:+.3f} | w {h[3]:.3f} | "
                      f"d {h[4]:.3f} | {done / el:.2f} it/s"
                      + (f" | peak reserved {gb(torch.cuda.max_memory_reserved()):.2f} GB" if device == "cuda" else ""),
                      flush=True)
            if not args.smoke:
                if step % args.save_every == 0 or step == args.steps:
                    atomic_save(decoder_state(vae, dict(meta, step=step)),
                                os.path.join(ckdir, f"decoder_step_{step:05d}.pt"))
                    print(f"    [save] decoder_step_{step:05d}.pt", flush=True)
                if step % args.resume_every == 0 or step == args.steps:
                    save_resume()
            if done >= n_run or (args.stop_at and step >= args.stop_at):
                break
        del loader
        if args.stop_at and step >= args.stop_at:
            save_resume()
            print(f"[stop_at] {step}", flush=True)
            return

    t_train_end = time.time()
    if args.smoke:
        # one 512 px val decode exactly as in the evaluation (no grad, VAE slicing, FP32 without TF32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        vae.eval()
        vae.enable_slicing()
        if device == "cuda":
            torch.cuda.empty_cache()
        vf = list_files(VAL)[:args.batch]
        xv = torch.stack([TF.to_tensor(Image.open(f).convert("RGB")) * 2 - 1 for f in vf]).to(device)
        with torch.no_grad():
            xr = vae.decode(vae.encode(xv).latent_dist.mean).sample
            vl = lp(xr, xv).mean().item()
        per_step = (t_train_end - t1) / max(args.smoke - 1, 1)
        peak = gb(torch.cuda.max_memory_reserved()) if device == "cuda" else float("nan")
        alloc = gb(torch.cuda.max_memory_allocated()) if device == "cuda" else float("nan")
        print(f"[SMOKE] variant={args.variant} steps={args.smoke} val512 lpips={vl:.4f} "
              f"time/step={per_step:.3f}s est_full={per_step * args.steps / 3600:.2f} h "
              f"peak reserved {peak:.2f} GB (allocated {alloc:.2f} GB)", flush=True)
        return
    json.dump(dict(meta, finished=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(ckdir, "done.json"), "w"), indent=2)
    print(f"[done] {args.variant}: {step} steps", flush=True)


if __name__ == "__main__":
    main()
