# -*- coding: utf-8 -*-
"""
Generate Editable draw.io Architecture Schematic + Matching 300 DPI PNG for Figure 3.5
-------------------------------------------------------------------------------------
Produces both:
  1. results/figures/figure_3_5_v16_two_stage_architecture.drawio (editable XML with embedded thumbnails)
  2. results/figures/figure_3_5_v16_two_stage_architecture.png    (300 DPI matching Times New Roman render)
Zero GPU required.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONIOENCODING"] = "utf-8"

import base64
import html
import io
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[2]
OUT_DIR = BASE_DIR / "results" / "figures"

CANVAS_W = 1600
CANVAS_H = 880

# Exact Fig 3.3 / Fig 3.4 palette
PALETTE = {
    "green": ("#d5e8d4", "#82b366", "#14532d"),
    "blue": ("#dae8fc", "#6c8ebf", "#1e3a8a"),
    "purple": ("#e1d5e7", "#9673a6", "#4c1d95"),
    "red": ("#f8cecc", "#b85450", "#7f1d1d"),
    "orange": ("#ffe6cc", "#d79b00", "#7c2d12"),
    "cream": ("#fff2cc", "#d6b656", "#374151"),
    "container": ("#ffffff", "#1e293b", "#0f172a"),
    "neutral": ("#f8fafc", "#64748b", "#1e293b"),
}


@dataclass
class BoxSpec:
    id: str
    x: float
    y: float
    w: float
    h: float
    title: str
    lines: list[str]
    theme: str
    is_container: bool = False
    dashed: bool = False
    italic: bool = False
    title_size: float = 10.5
    body_size: float = 9.0


@dataclass
class ThumbSpec:
    id: str
    x: float
    y: float
    w: float
    h: float
    caption: str
    img_path: Path
    border_color: str = "#334155"


@dataclass
class ArrowSpec:
    src: tuple[float, float]
    dst: tuple[float, float]
    label: str = ""
    label_pos: tuple[float, float] | None = None
    color: str = "#1e293b"
    lw: float = 2.2
    dashed: bool = False
    rad: float = 0.0


def build_diagram_spec():
    fib_img = BASE_DIR / "deneme" / "processed_tiles" / "images" / "tile_img0000_hFB1-m_P10_r0_c0.jpg"
    msc_in = BASE_DIR / "data" / "processed_v5" / "test" / "young" / "senescent_MSCs_10005_13.jpg"
    msc_t3 = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed2026" / "aging_trajectory" / "gen_step3" / "senescent_MSCs_10005_13.jpg"
    msc_t5 = BASE_DIR / "results" / "v16_stage2_evaluation" / "epoch_150_clean_seed2026" / "aging_trajectory" / "gen_step5" / "senescent_MSCs_10005_13.jpg"

    for p in (fib_img, msc_in, msc_t3, msc_t5):
        if not p.exists():
            raise FileNotFoundError(f"Missing diagram thumbnail image: {p}")

    containers = [
        BoxSpec(
            id="cont_stage1",
            x=25,
            y=25,
            w=475,
            h=705,
            title="STAGE 1: FIBROBLAST PRIOR PRETRAINING (cell_type = 0, 60 Ep)",
            lines=[],
            theme="container",
            is_container=True,
            title_size=9.2,
        ),
        BoxSpec(
            id="cont_bridge",
            x=535,
            y=25,
            w=475,
            h=440,
            title="BRIDGE: NEUTRAL-MASKED PSEUDO-PASSAGE DISTILLATION",
            lines=[],
            theme="container",
            is_container=True,
            title_size=9.2,
        ),
        BoxSpec(
            id="cont_stage2",
            x=1045,
            y=25,
            w=530,
            h=705,
            title="STAGE 2: MSC ADAPTATION & TRAJECTORY (cell_type = 1, 150 Ep)",
            lines=[],
            theme="container",
            is_container=True,
            title_size=9.2,
        ),
    ]

    boxes = [
        # --- STAGE 1 NODES ---
        BoxSpec(
            id="s1_vae",
            x=235,
            y=82,
            w=245,
            h=96,
            title="Frozen SD VAE Encoder",
            lines=[
                "stabilityai/sd-vae-ft-mse",
                "512×512 → 64×64×4 latent",
                "f = 8, scaling = 0.18215",
            ],
            theme="green",
        ),
        BoxSpec(
            id="s1_noise",
            x=235,
            y=210,
            w=245,
            h=92,
            title="DDPM Forward Noising",
            lines=[
                "z_t = √(ᾱ_t) z₀ + √(1 − ᾱ_t) ε",
                "T = 1000, scaled-linear schedule",
            ],
            theme="orange",
        ),
        BoxSpec(
            id="s1_loss",
            x=45,
            y=258,
            w=168,
            h=94,
            title="Training Objective",
            lines=[
                "L_ε + 0.1 L_x0",
                "AdamW lr = 1e-4, bf16",
                "From scratch (0 MSC)",
            ],
            theme="red",
        ),
        BoxSpec(
            id="s1_unet",
            x=115,
            y=385,
            w=365,
            h=132,
            title="Denoising U-Net (Stage 1 Prior)",
            lines=[
                "• Resolution: 64 → 32 → 16 → 8 → 64",
                "• Channels: 160–320–512–512 + Attn L2–L4",
                "• Predicts noise ε_θ | EMA decay 0.999",
            ],
            theme="blue",
        ),
        BoxSpec(
            id="s1_cond",
            x=45,
            y=556,
            w=435,
            h=150,
            title="PassageConditioner (Continuous Age + Cell Type)",
            lines=[
                "• p_norm = clamp((P − 1) / 41, −0.05, 1.10)  [P1–P42]",
                "• 256-d Sinusoidal → 2-Layer SiLU MLP (640-d)",
                "• Summed with cell_type_emb(0 = Fibroblast)",
                "• 10% CFG null_vec replaces passage embedding only",
            ],
            theme="purple",
        ),
        # --- BRIDGE NODES ---
        BoxSpec(
            id="br_msc",
            x=560,
            y=82,
            w=425,
            h=78,
            title="MSC Training Corpus (No True Passage Labels)",
            lines=[
                "data/processed_v5/train (6,193 bright-field crops)",
                "47 manually annotated + 179 pseudo-labeled plates",
            ],
            theme="green",
        ),
        BoxSpec(
            id="br_mask",
            x=560,
            y=188,
            w=425,
            h=82,
            title="Mask R-CNN Background Neutralization",
            lines=[
                "Extract cell silhouette → mask background pixels to",
                "neutral gray (128) to strip plate brightness bias",
            ],
            theme="red",
        ),
        BoxSpec(
            id="br_clock",
            x=560,
            y=298,
            w=425,
            h=92,
            title="PassageClock v3.5 Pseudo-Passage Distillation",
            lines=[
                "ConvNeXt-Small (IN22k), calibrated on v5/val (9.43P)",
                "Outputs continuous pseudo-passage P* (Picard scale)",
            ],
            theme="red",
        ),
        BoxSpec(
            id="br_note",
            x=560,
            y=406,
            w=425,
            h=40,
            title="Zero-Leakage Cross-Domain Label Bridge",
            lines=["Test split (672 crops) & donor hFB14 remain strictly unseen"],
            theme="neutral",
            body_size=8.5,
            title_size=9.5,
        ),
        # --- WEIGHT TRANSFER BOX ---
        BoxSpec(
            id="xfer_box",
            x=545,
            y=512,
            w=455,
            h=126,
            title="Cross-Cell-Type Weight & Prior Transfer",
            lines=[
                "• Load Best Stage 1 Checkpoint (UNet + Conditioner + EMA)",
                "• Preserve learned senescence morphology & passage manifold",
                "• Fine-tune on unmasked MSC crops (lr 4e-5 → 1e-6, 150 ep)",
                "• 50/50 class-balanced sampler, zero 90° rotation mismatch",
            ],
            theme="orange",
        ),
        # --- STAGE 2 NODES ---
        BoxSpec(
            id="s2_in",
            x=1070,
            y=82,
            w=480,
            h=86,
            title="Stage 2 Unmasked MSC Input + Frozen SD VAE",
            lines=[
                "Unmasked processed_v5/train crops paired with distilled P*",
                "Encoded by frozen VAE (64×64×4); latent L_x0 weight = 0.1",
            ],
            theme="green",
        ),
        BoxSpec(
            id="s2_unet",
            x=1070,
            y=198,
            w=480,
            h=120,
            title="Fine-Tuned Stage 2 Denoising U-Net (MSC Adapted)",
            lines=[
                "• Initialized from Stage 1 prior; joint UNet + Conditioner EMA",
                "• Learns MSC-specific texture & hypertrophy/contraction remodeling",
                "• Validated across 5 stochastic seeds on frozen test set (N = 672)",
            ],
            theme="blue",
        ),
        BoxSpec(
            id="s2_cond",
            x=1070,
            y=346,
            w=480,
            h=102,
            title="MSC Trajectory Conditioning (cell_type = 1)",
            lines=[
                "PassageConditioner(P_target, cell_type = 1) + CFG (null_vec)",
                "Aging ramp: P6.0 → P8.5 → P11.5 → P14.5 → P17.5/20.0",
                "Rejuvenation ramp: P14.5 → P11.5 → P8.5 → P6.0 → P3.5",
            ],
            theme="purple",
        ),
        BoxSpec(
            id="s2_traj_hdr",
            x=1070,
            y=476,
            w=480,
            h=232,
            title="100-Step DDIM SDEdit Counterfactual Trajectory Output (t1..t5)",
            lines=["Default Progressive (str/CFG ramp) decoded by Frozen VAE to 512×512:"],
            theme="orange",
        ),
        # --- BOTTOM CALLOUT ---
        BoxSpec(
            id="bottom_callout",
            x=535,
            y=756,
            w=1040,
            h=96,
            title="Phase 3 Decoupled Trajectory Control Verification (Seed 2026, N = 672)",
            lines=[
                "Control 1 locks SDEdit noise strength and CFG scale at terminal values across steps 1–5 while varying only continuous target passage P,",
                "proving that learned passage conditioning — not noise amplitude alone — drives monotonic biological progression (Rejuv ACC: 13.5% → 90.7%, Clock: 13.00P → 1.54P).",
            ],
            theme="cream",
            dashed=True,
            italic=True,
            title_size=10.0,
            body_size=9.2,
        ),
    ]

    thumbs = [
        ThumbSpec(
            id="th_fib",
            x=45,
            y=82,
            w=155,
            h=150,
            caption="Fibroblast Prior\n(14,820 tiles, P1–P42\nhFB14 held out)",
            img_path=fib_img,
            border_color="#82b366",
        ),
        ThumbSpec(
            id="th_msc_in",
            x=1092,
            y=545,
            w=125,
            h=142,
            caption="Input Young MSC\n(4.3P Baseline)",
            img_path=msc_in,
            border_color="#475569",
        ),
        ThumbSpec(
            id="th_msc_t3",
            x=1248,
            y=545,
            w=125,
            h=142,
            caption="Mid t3 (P11.5)\n(Intermediate Shift)",
            img_path=msc_t3,
            border_color="#d97706",
        ),
        ThumbSpec(
            id="th_msc_t5",
            x=1404,
            y=545,
            w=125,
            h=142,
            caption="Terminal t5 (P17.5/20)\n(Senescent Target)",
            img_path=msc_t5,
            border_color="#b91c1c",
        ),
    ]

    arrows = [
        # Stage 1 internal arrows
        ArrowSpec(src=(200, 140), dst=(235, 130), label="", color="#1e293b"),
        ArrowSpec(src=(357, 178), dst=(357, 210), label="z₀", label_pos=(372, 194), color="#1e293b"),
        ArrowSpec(src=(357, 302), dst=(357, 385), label="z_t", label_pos=(375, 344), color="#b85450"),
        ArrowSpec(src=(129, 385), dst=(129, 352), label="pred ε_θ", label_pos=(165, 368), color="#b85450"),
        ArrowSpec(src=(262, 556), dst=(262, 517), label="inject emb.", label_pos=(310, 536), color="#6b21a8", dashed=True),
        # Bridge internal arrows
        ArrowSpec(src=(772, 160), dst=(772, 188), color="#1e293b"),
        ArrowSpec(src=(772, 270), dst=(772, 298), color="#b85450"),
        # Stage 1 -> Weight Transfer -> Stage 2 U-Net
        ArrowSpec(src=(480, 451), dst=(545, 575), label="weights", label_pos=(510, 502), color="#d79b00", lw=2.8, rad=-0.12),
        ArrowSpec(src=(1000, 575), dst=(1070, 268), label="init UNet+EMA", label_pos=(1018, 468), color="#d79b00", lw=2.8, rad=-0.14),
        # Bridge PassageClock P* -> Stage 2
        ArrowSpec(src=(985, 344), dst=(1070, 125), label="distilled P*", label_pos=(1018, 224), color="#b85450", lw=2.4, rad=-0.10),
        ArrowSpec(src=(985, 356), dst=(1070, 397), label="P* labels", label_pos=(1026, 378), color="#6b21a8", lw=2.2, dashed=True),
        # Stage 2 internal arrows
        ArrowSpec(src=(1310, 168), dst=(1310, 198), color="#1e293b"),
        ArrowSpec(src=(1310, 346), dst=(1310, 318), label="inject (P, c=1)", label_pos=(1372, 332), color="#6b21a8", dashed=True),
        ArrowSpec(src=(1310, 448), dst=(1310, 476), label="DDIM SDEdit", label_pos=(1368, 462), color="#d79b00", lw=2.4),
        # Trajectory thumbnail arrows
        ArrowSpec(src=(1217, 608), dst=(1248, 608), color="#d79b00", lw=2.0),
        ArrowSpec(src=(1373, 608), dst=(1404, 608), color="#b91c1c", lw=2.0),
    ]

    legend_items = [
        ("Frozen SD VAE / Raw Data", "green"),
        ("Denoising U-Net", "blue"),
        ("PassageConditioner", "purple"),
        ("Mask R-CNN / Clock / Loss", "red"),
        ("Transfer / SDEdit Output", "orange"),
    ]

    return containers, boxes, thumbs, arrows, legend_items


def check_overlaps(boxes: list[BoxSpec], thumbs: list[ThumbSpec]):
    rects = [(b.id, b.x, b.y, b.x + b.w, b.y + b.h) for b in boxes if b.id != "s2_traj_hdr"]
    rects += [(t.id, t.x, t.y, t.x + t.w, t.y + t.h) for t in thumbs]
    for i in range(len(rects)):
        id1, x1a, y1a, x2a, y2a = rects[i]
        for j in range(i + 1, len(rects)):
            id2, x1b, y1b, x2b, y2b = rects[j]
            if x1a < x2b - 2 and x2a > x1b + 2 and y1a < y2b - 2 and y2a > y1b + 2:
                raise RuntimeError(f"Layout overlap detected between {id1} and {id2}!")


def img_to_base64_jpeg(path: Path, size: tuple[int, int] = (200, 200)) -> str:
    im = Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_drawio(containers, boxes, thumbs, arrows, legend_items, out_path: Path):
    mxfile = ET.Element(
        "mxfile",
        host="app.diagrams.net",
        modified="2026-11-29T20:25:00.000Z",
        agent="CellAgingRejuvenation",
        version="24.0.0",
        type="device",
    )
    diagram = ET.SubElement(mxfile, "diagram", id="cellldm_v16_two_stage", name="CellLDM_v16_Architecture")
    model = ET.SubElement(
        diagram,
        "mxGraphModel",
        dx="1600",
        dy="900",
        grid="1",
        gridSize="10",
        guides="1",
        tooltips="1",
        connect="1",
        arrows="1",
        fold="1",
        page="1",
        pageScale="1",
        pageWidth=str(CANVAS_W),
        pageHeight=str(CANVAS_H),
        background="#ffffff",
        math="0",
        shadow="0",
    )
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    def add_geom(cell, x, y, w, h):
        ET.SubElement(cell, "mxGeometry", x=str(int(x)), y=str(int(y)), width=str(int(w)), height=str(int(h)), **{"as": "geometry"})

    # Containers
    for c in containers:
        fill, stroke, txt = PALETTE[c.theme]
        style = (
            f"swimlane;whiteSpace=wrap;html=1;startSize=38;fontFamily=Times New Roman;"
            f"fontStyle=1;fontSize=10;fillColor={fill};strokeColor={stroke};strokeWidth=2;fontColor={txt};rounded=0;"
        )
        cell = ET.SubElement(root, "mxCell", id=c.id, value=c.title, style=style, vertex="1", parent="1")
        add_geom(cell, c.x, c.y, c.w, c.h)

    # Boxes
    for b in boxes:
        fill, stroke, txt = PALETTE[b.theme]
        body_html = f"<b>{html.escape(b.title)}</b>"
        if b.lines:
            joined = "<br/>".join(html.escape(ln) for ln in b.lines)
            body_html += f"<br/><span style='font-size:10px;font-weight:normal;'>{joined}</span>"
        dash_s = "dashed=1;dashPattern=6 4;" if b.dashed else ""
        font_st = "fontStyle=2;" if b.italic else ""
        valign = "verticalAlign=top;spacingTop=8;" if b.id == "s2_traj_hdr" else "verticalAlign=middle;"
        style = (
            f"rounded=1;whiteSpace=wrap;html=1;fontFamily=Times New Roman;fontSize=11;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth=1.6;fontColor={txt};{dash_s}{font_st}{valign}"
        )
        cell = ET.SubElement(root, "mxCell", id=b.id, value=body_html, style=style, vertex="1", parent="1")
        add_geom(cell, b.x, b.y, b.w, b.h)

    # Embedded Thumbnails
    for idx, th in enumerate(thumbs):
        b64 = img_to_base64_jpeg(th.img_path)
        img_h = th.h - 40
        img_cell = ET.SubElement(
            root,
            "mxCell",
            id=th.id,
            value="",
            style=f"shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/jpeg,{b64};strokeColor={th.border_color};strokeWidth=1.5;",
            vertex="1",
            parent="1",
        )
        add_geom(img_cell, th.x + 6, th.y + 4, th.w - 12, img_h)

        cap_text = "<br/>".join(html.escape(ln) for ln in th.caption.split("\n"))
        cap_cell = ET.SubElement(
            root,
            "mxCell",
            id=f"{th.id}_cap_{idx}",
            value=cap_text,
            style="text;html=1;align=center;verticalAlign=top;whiteSpace=wrap;fontFamily=Times New Roman;fontSize=9.5;fontColor=#1e293b;",
            vertex="1",
            parent="1",
        )
        add_geom(cap_cell, th.x, th.y + img_h + 4, th.w, 40)

    # Arrows
    for i, ar in enumerate(arrows):
        dash_s = "dashed=1;dashPattern=5 4;" if ar.dashed else ""
        style = (
            f"endArrow=classic;html=1;rounded=1;fontFamily=Times New Roman;fontSize=10;"
            f"strokeColor={ar.color};strokeWidth={ar.lw};{dash_s}labelBackgroundColor=#ffffff;"
        )
        ecell = ET.SubElement(root, "mxCell", id=f"edge_{i}", value=html.escape(ar.label), style=style, edge="1", parent="1")
        geom = ET.SubElement(ecell, "mxGeometry", relative="1", **{"as": "geometry"})
        ET.SubElement(geom, "mxPoint", x=str(int(ar.src[0])), y=str(int(ar.src[1])), **{"as": "sourcePoint"})
        ET.SubElement(geom, "mxPoint", x=str(int(ar.dst[0])), y=str(int(ar.dst[1])), **{"as": "targetPoint"})

    # Legend Box & Items
    leg_box = ET.SubElement(
        root,
        "mxCell",
        id="legend_frame",
        value="<b>Legend</b>",
        style="rounded=1;whiteSpace=wrap;html=1;verticalAlign=top;align=left;spacingLeft=10;spacingTop=6;fontFamily=Times New Roman;fontSize=11;fillColor=#ffffff;strokeColor=#94a3b8;strokeWidth=1.2;",
        vertex="1",
        parent="1",
    )
    add_geom(leg_box, 25, 756, 475, 96)

    for idx, (lbl, theme) in enumerate(legend_items):
        fill, stroke, txt = PALETTE[theme]
        col = idx % 2
        row = idx // 2
        lx = 38 + col * 228
        ly = 782 + row * 22
        lcell = ET.SubElement(
            root,
            "mxCell",
            id=f"leg_{idx}",
            value=html.escape(lbl),
            style=f"rounded=1;whiteSpace=wrap;html=1;fontFamily=Times New Roman;fontSize=9.5;fillColor={fill};strokeColor={stroke};fontColor={txt};",
            vertex="1",
            parent="1",
        )
        add_geom(lcell, lx, ly, 215, 19)

    xml_str = ET.tostring(mxfile, encoding="unicode")
    ET.fromstring(xml_str)  # strict XML parse check
    out_path.write_text(xml_str, encoding="utf-8")


def render_png(containers, boxes, thumbs, arrows, legend_items, out_path: Path):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
        }
    )
    fig, ax = plt.subplots(figsize=(CANVAS_W / 100.0, CANVAS_H / 100.0), dpi=300)
    ax.set_xlim(0, CANVAS_W)
    ax.set_ylim(CANVAS_H, 0)  # y=0 at top, matching draw.io coordinates!
    ax.axis("off")

    # 1. Outer stage containers
    for c in containers:
        fill, stroke, txt = PALETTE[c.theme]
        rect = patches.Rectangle((c.x, c.y), c.w, c.h, facecolor=fill, edgecolor=stroke, linewidth=1.8, zorder=1)
        ax.add_patch(rect)
        # Header band line
        ax.plot([c.x, c.x + c.w], [c.y + 38, c.y + 38], color=stroke, linewidth=1.2, zorder=2)
        ax.text(
            c.x + c.w / 2.0,
            c.y + 19,
            c.title,
            ha="center",
            va="center",
            fontsize=c.title_size,
            fontweight="bold",
            color=txt,
            zorder=3,
        )

    # 2. Inner boxes
    for b in boxes:
        fill, stroke, txt = PALETTE[b.theme]
        ls = "--" if b.dashed else "-"
        box_patch = FancyBboxPatch(
            (b.x, b.y),
            b.w,
            b.h,
            boxstyle="round,pad=0,rounding_size=10",
            facecolor=fill,
            edgecolor=stroke,
            linewidth=1.5,
            linestyle=ls,
            zorder=4,
        )
        ax.add_patch(box_patch)

        style_kw = {"style": "italic"} if b.italic else {}
        if b.id == "s2_traj_hdr":
            ax.text(b.x + b.w / 2.0, b.y + 18, b.title, ha="center", va="center", fontsize=b.title_size, fontweight="bold", color=txt, zorder=5)
            ax.text(b.x + b.w / 2.0, b.y + 39, b.lines[0], ha="center", va="center", fontsize=b.body_size, color=txt, zorder=5)
        else:
            n_lines = len(b.lines)
            total_h = 16 + n_lines * 16
            top_y = b.y + (b.h - total_h) / 2.0 + 6
            ax.text(
                b.x + b.w / 2.0,
                top_y,
                b.title,
                ha="center",
                va="center",
                fontsize=b.title_size,
                fontweight="bold",
                color=txt,
                zorder=5,
                **style_kw,
            )
            for idx, ln in enumerate(b.lines):
                ax.text(
                    b.x + b.w / 2.0,
                    top_y + 19 + idx * 16,
                    ln,
                    ha="center",
                    va="center",
                    fontsize=b.body_size,
                    color=txt,
                    zorder=5,
                    **style_kw,
                )

    # 3. Microscopy Thumbnails
    for th in thumbs:
        im = Image.open(th.img_path).convert("RGB")
        img_h = th.h - 40
        pad_x = 8
        x0, x1 = th.x + pad_x, th.x + th.w - pad_x
        y0, y1 = th.y + 4, th.y + 4 + img_h
        ax.imshow(im, extent=(x0, x1, y1, y0), aspect="auto", zorder=6)
        frame = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=th.border_color, linewidth=1.5, zorder=7)
        ax.add_patch(frame)
        ax.text(
            th.x + th.w / 2.0,
            y1 + 6,
            th.caption,
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color="#1e293b",
            linespacing=1.18,
            zorder=7,
        )

    # 4. Arrows
    for ar in arrows:
        ls = "--" if ar.dashed else "-"
        arrow = FancyArrowPatch(
            ar.src,
            ar.dst,
            connectionstyle=f"arc3,rad={ar.rad}",
            arrowstyle="-|>,head_length=7,head_width=4.5",
            color=ar.color,
            linewidth=ar.lw,
            linestyle=ls,
            zorder=8,
        )
        ax.add_patch(arrow)
        if ar.label and ar.label_pos:
            ax.text(
                ar.label_pos[0],
                ar.label_pos[1],
                ar.label,
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=ar.color,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor="none", alpha=0.92),
                zorder=9,
            )

    # 5. Legend Box (Bottom-Left, matching Fig 3.3)
    leg_rect = FancyBboxPatch((25, 756), 475, 96, boxstyle="round,pad=0,rounding_size=8", facecolor="#ffffff", edgecolor="#94a3b8", linewidth=1.2, zorder=4)
    ax.add_patch(leg_rect)
    ax.text(38, 770, "Legend", ha="left", va="center", fontsize=10.5, fontweight="bold", color="#0f172a", zorder=5)

    for idx, (lbl, theme) in enumerate(legend_items):
        fill, stroke, txt = PALETTE[theme]
        col = idx % 2
        row = idx // 2
        lx = 38 + col * 226
        ly = 784 + row * 22
        pill = FancyBboxPatch((lx, ly), 214, 18, boxstyle="round,pad=0,rounding_size=4", facecolor=fill, edgecolor=stroke, linewidth=1.1, zorder=5)
        ax.add_patch(pill)
        ax.text(lx + 107, ly + 9, lbl, ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt, zorder=6)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    containers, boxes, thumbs, arrows, legend_items = build_diagram_spec()
    check_overlaps(boxes, thumbs)

    drawio_path = OUT_DIR / "figure_3_5_v16_two_stage_architecture.drawio"
    png_path = OUT_DIR / "figure_3_5_v16_two_stage_architecture.png"

    write_drawio(containers, boxes, thumbs, arrows, legend_items, drawio_path)
    render_png(containers, boxes, thumbs, arrows, legend_items, png_path)

    print(f"Saved editable draw.io XML -> {drawio_path} ({drawio_path.stat().st_size} B)")
    print(f"Saved matching 300 DPI PNG -> {png_path} ({png_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
