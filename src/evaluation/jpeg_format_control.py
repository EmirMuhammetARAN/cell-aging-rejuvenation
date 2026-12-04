"""File-format control (validation only; found 3 Dec 2026, PROJE_GUNLUGU 12.18).

Every generated image in this project (CUT, CycleGAN, LDM v12, LDM v16; tests, sweeps, identity control) is written
with torchvision save_image to a .jpg name, i.e. PIL's default JPEG quality 75. The real crops are JPEG quality ~95.
So every metric against real images (FID, clock shift, classifier) also contains a q75-vs-q95 difference.
It is the same for all four models (the model comparison is fair), but absolute numbers -- and the 'VAE bias' that
decoder pilot A targets -- may partly be the file format.

Control: the real val crops re-saved exactly like the generated outputs, no model. Ideal: no change.
Reports the independent-clock and v3.5 shifts (cluster bootstrap over source images), class kept, and FID vs the
original crops (jackknife SE). Diagnostic only; nothing is selected from it.
Since 4 Dec 2026 every output is saved as q95, the real crops' own format (user decision, 12.26); --quality 95 gives
the matching control (re-saving a q95 file at q95 is not bit-exact, so it is measured, not assumed to be zero).

  python -u src/evaluation/jpeg_format_control.py               -> results/diagnostics_v16_val/jpeg_format_control.{json,md}
  python -u src/evaluation/jpeg_format_control.py --quality 95  -> .../jpeg_format_control_q95.{json,md}
"""

import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.evaluation.image_level_stats_v5 import Scorers, cluster_boot, fmt, list_imgs, source_image, to_md  # noqa: E402
from src.evaluation.selection_1se import Pair, fid_and_se  # noqa: E402
from src.utils.image_io import save_jpeg, stale  # noqa: E402

VAL = os.path.join(ROOT, "data", "processed_v5", "val")
OUT = os.path.join(ROOT, "results", "diagnostics_v16_val")
GEN = os.path.join(ROOT, "results", "generated", "jpeg_format_control")
CLASSES = ("young", "senescent")


def main(B=2000, quality=75):
    gen = GEN if quality == 75 else f"{GEN}_q{quality}"
    name = "jpeg_format_control" if quality == 75 else f"jpeg_format_control_q{quality}"
    os.makedirs(OUT, exist_ok=True)
    for c in CLASSES:
        os.makedirs(os.path.join(gen, c), exist_ok=True)
        for f in list_imgs(os.path.join(VAL, c)):
            dst = os.path.join(gen, c, f)
            if stale(dst, quality):  # save_jpeg at q75 is byte-identical to the old save_image output
                save_jpeg(TF.to_tensor(Image.open(os.path.join(VAL, c, f)).convert("RGB")), dst, quality)
    q = Image.open(os.path.join(gen, c, f)).quantization[0]
    qr = Image.open(os.path.join(VAL, c, f)).quantization[0]
    sc = Scorers()
    rows = []
    for c in CLASSES:
        r, _, _ = sc.score_folder(os.path.join(VAL, c))
        g, _, _ = sc.score_folder(os.path.join(gen, c))
        assert r["file"] == g["file"]
        groups = [source_image(f) for f in r["file"]]
        di = g["passage_indep"] - r["passage_indep"]
        d35 = g["passage_v35"] - r["passage_v35"]
        kept_r = ((r["p_senescent"] >= 0.5) == (c == "senescent")).astype(float)
        kept_g = ((g["p_senescent"] >= 0.5) == (c == "senescent")).astype(float)
        a = cluster_boot(lambda i: di[i].mean(), groups, B, np.random.default_rng(0))
        b = cluster_boot(lambda i: d35[i].mean(), groups, B, np.random.default_rng(0))
        fid, se, _ = fid_and_se([Pair(os.path.join(gen, c), c)])
        rows.append({"class": c, "n": len(groups), "dP_indep": fmt(*a[:3]), "dP_v35": fmt(*b[:3]),
                     "kept_real_pct": round(kept_r.mean() * 100, 1), f"kept_q{quality}_pct": round(kept_g.mean() * 100, 1),
                     f"FID_q{quality}_vs_real": f"{fid:.2f} (SE {se:.2f})"})
        print(rows[-1], flush=True)
    rec = {"quality": quality, "luma_qtable_mean": {"real": round(sum(qr) / 64, 2), "saved_like_outputs": round(sum(q) / 64, 2)},
           "rows": rows}
    json.dump(rec, open(os.path.join(OUT, f"{name}.json"), "w"), indent=2)
    import pandas as pd
    with open(os.path.join(OUT, f"{name}.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# File-format control (val): real crops re-saved as JPEG q{quality}, no model\n\n"
                 f"Mean luma quantization step: real {rec['luma_qtable_mean']['real']}, "
                 f"outputs {rec['luma_qtable_mean']['saved_like_outputs']} (PIL q95 = 5.77, q75 = 29.03).\n\n"
                 "dP = clock(re-saved) - clock(real), mean [95% cluster-bootstrap CI]; ideal 0.\n\n"
                 + to_md(pd.DataFrame(rows)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="JPEG file-format control on the val crops (no model)")
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    main(a.B, a.quality)
