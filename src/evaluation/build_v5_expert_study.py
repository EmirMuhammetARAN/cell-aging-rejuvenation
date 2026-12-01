# -*- coding: utf-8 -*-
"""Build the Unified Blind Expert Reader Study Package for processed_v5.

Constructs a single ~6-7 minute bilingual (English/Turkish) blinded study from
the strictly plate-disjoint `data/processed_v5` cohort (`Seed 2026`):
  - 2 calibration references from `data/processed_v5/val` (never overlapping test)
  - Part A: 24 blinded 512x512 single-cell crops (6 Real Young, 6 Real Senescent,
    3 LDM v12 Aging, 3 LDM v12 Rejuv, 3 LDM v16 Stage 2 Aging, 3 LDM v16 Rejuv)
  - Part B: 6 continuous 5-frame trajectory strips (`Step 0 -> Step 2..5`) from
    LDM v16 Stage 2 MSC (3 Aging + 3 Rejuvenation), strictly disjoint from Part A

Outputs to `results/evaluation_study_v5/`:
  - `images/` (32 standardized RGB JPEG images with stripped EXIF)
  - `v5_expert_study_images.zip` (flat ZIP of the 32 images, zero answer keys)
  - `answer_key_partA_cells.csv` & `answer_key_partB_trajectories.csv`
  - `study_manifest.json`
  - `create_v5_expert_form.gs` (ready-to-run Google Apps Script)
  - `email_templates_tr_en.md` (ready-to-send TR & EN outreach templates)
"""

import argparse
import csv
import datetime
import json
import os
import random
import re
import sys
import zipfile
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

current_file = os.path.abspath(__file__)
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)


VALID_EXTS = (".jpg", ".jpeg", ".png")
TRAJ_FRAMES = ["step0", "gen_step2", "gen_step3", "gen_step4", "gen_step5"]


def extract_fov(filename: str) -> str:
    """Return plate/FOV stem by stripping trailing cell index."""
    return re.sub(r"_\d+\.(?:jpg|jpeg|png)$", "", filename, flags=re.IGNORECASE)


def list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing required directory: {folder}")
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(VALID_EXTS))
    if not files:
        raise RuntimeError(f"No images found in: {folder}")
    return files


def load_mask_areas(mask_cache_path: str) -> Dict[str, float]:
    """Load foreground pixel area per filename if a Mask R-CNN cache is present."""
    if not os.path.exists(mask_cache_path):
        return {}
    loaded = np.load(mask_cache_path, allow_pickle=True)
    data = loaded.item() if (hasattr(loaded, "shape") and loaded.ndim == 0) else dict(loaded)
    return {k: float(np.sum(np.asarray(v, dtype=bool))) for k, v in data.items() if v is not None}


def pick_diverse_samples(
    candidates: List[str],
    n_select: int,
    rng: random.Random,
    used_sources: Set[str],
    area_map: Optional[Dict[str, float]] = None,
    min_area: float = 0.0,
    max_area: float = 1e12,
) -> List[str]:
    """Select n_select unique source files while maximizing FOV diversity."""
    pool = [f for f in candidates if f not in used_sources]
    if area_map:
        filtered = [f for f in pool if min_area <= area_map.get(f, -1.0) <= max_area]
        if len(filtered) >= n_select:
            pool = filtered

    if len(pool) < n_select:
        raise RuntimeError(f"Insufficient unused candidates ({len(pool)} < {n_select}).")

    shuffled = list(pool)
    rng.shuffle(shuffled)

    selected: List[str] = []
    seen_fovs: Set[str] = set()
    # First pass: strictly one cell per unseen FOV
    for fname in shuffled:
        fov = extract_fov(fname)
        if fov not in seen_fovs:
            selected.append(fname)
            seen_fovs.add(fov)
            used_sources.add(fname)
            if len(selected) == n_select:
                return selected

    # Fallback pass if fewer distinct FOVs exist than n_select
    for fname in shuffled:
        if fname not in selected:
            selected.append(fname)
            used_sources.add(fname)
            if len(selected) == n_select:
                return selected
    return selected


def save_uniform_cell_jpeg(src_path: str, dst_path: str, size: int = 512) -> None:
    """Save a 512x512 RGB JPEG with uniform compression and zero metadata."""
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.Resampling.LANCZOS)
        rgb.save(dst_path, format="JPEG", quality=95, subsampling=0)


def load_font(size: int) -> ImageFont.ImageFont:
    for font_name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def compose_trajectory_strip(
    frame_paths: List[str],
    dst_path: str,
    tile_size: int = 320,
    gap: int = 24,
    header_h: int = 44,
    pad: int = 14,
) -> None:
    """Compose a blinded 5-frame horizontal trajectory strip (t1..t5) with directional arrows."""
    n_frames = len(frame_paths)
    width = 2 * pad + n_frames * tile_size + (n_frames - 1) * gap
    height = pad + header_h + tile_size + pad

    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_lbl = load_font(22)
    font_arr = load_font(24)

    for idx, fpath in enumerate(frame_paths):
        x0 = pad + idx * (tile_size + gap)
        y0 = pad + header_h
        with Image.open(fpath) as im:
            tile = im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_size - 1, y0 + tile_size - 1], outline=(210, 214, 220), width=1)

        label = f"t{idx + 1}"
        bbox = draw.textbbox((0, 0), label, font=font_lbl)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((x0 + (tile_size - tw) // 2, pad + (header_h - th) // 2 - 2), label, fill=(27, 54, 93), font=font_lbl)

        if idx < n_frames - 1:
            ax = x0 + tile_size + gap // 2
            ay = y0 + tile_size // 2
            draw.line([(ax - 7, ay), (ax + 7, ay)], fill=(70, 80, 95), width=3)
            draw.polygon([(ax + 8, ay), (ax + 1, ay - 5), (ax + 1, ay + 5)], fill=(70, 80, 95))

    canvas.save(dst_path, format="JPEG", quality=95, subsampling=0)


APPS_SCRIPT_TEMPLATE = r'''/**
 * ============================================================================
 * MSC SENESCENCE & CONTINUOUS TRAJECTORY EXPERT EVALUATION (processed_v5)
 * ============================================================================
 * Bilingual (English / Türkçe) Unified Google Form Builder:
 *   - Page 1: Brief Reviewer Screening + 2-Image Validation Calibration
 *   - Page 2: Part A — 24 Blinded Single Cells (Phenotype + 4-pt Origin Likert)
 *   - Page 3: Part B — 6 Continuous 5-Step LDM v16 Trajectories (Direction + Smoothness)
 *
 * SETUP:
 *   1. Upload `v5_expert_study_images.zip` into a Google Drive folder named
 *      `v5_expert_study_images` (or directly in your My Drive root).
 *   2. Open https://script.google.com -> New Project -> paste this file.
 *   3. Select `createV5ExpertStudyForm` and click Run.
 *   4. Copy the Edit URL and Published Share URL from the Execution Log.
 */

function createV5ExpertStudyForm() {
  var folderName = "v5_expert_study_images";
  var zipName = "v5_expert_study_images.zip";
  Logger.log("Searching Google Drive for " + folderName + " / " + zipName + "...");

  var blobs = getImagesFromFolderOrZip(folderName, zipName);
  if (blobs.length === 0) {
    Logger.log("ERROR: No images found in folder '" + folderName + "' or ZIP '" + zipName + "'.");
    return;
  }

  var calibBlobs = [];
  var cellBlobs = [];
  var trajBlobs = [];

  for (var i = 0; i < blobs.length; i++) {
    var baseName = getBaseName(blobs[i].getName()).toLowerCase();
    if (baseName.indexOf("calib_") === 0) {
      calibBlobs.push(blobs[i]);
    } else if (baseName.indexOf("cell_") === 0) {
      cellBlobs.push(blobs[i]);
    } else if (baseName.indexOf("traj_") === 0) {
      trajBlobs.push(blobs[i]);
    }
  }

  sortBlobsByName(calibBlobs);
  sortBlobsByName(cellBlobs);
  sortBlobsByName(trajBlobs);

  Logger.log("Found: " + calibBlobs.length + " calibration, " + cellBlobs.length + " single-cell, " + trajBlobs.length + " trajectory images.");
  if (cellBlobs.length === 0 || trajBlobs.length === 0) {
    Logger.log("ERROR: Expected both cell_* and traj_* images in ZIP!");
    return;
  }

  var form = FormApp.create("MSC Senescence Morphology & Trajectory Expert Evaluation / Kök Hücre Yaşlanma Uzman Değerlendirmesi");
  form.setTitle("MSC Senescence & Trajectory Expert Study / Kök Hücre Yaşlanma Uzman Değerlendirmesi");
  form.setDescription(
    "Dear Colleague / Değerli Araştırmacı,\n\n" +
    "Thank you for taking ~6-7 minutes to evaluate bright-field mesenchymal stem cell (MSC) images and simulated aging/rejuvenation trajectories.\n" +
    "Bu kısa (~6-7 dk) çalışmada, bright-field mezenkimal kök hücre (MSC) görüntülerini ve yapay zeka tabanlı sürekli yaşlanma/gençleşme yörüngelerini kör olarak değerlendirmenizi rica ediyoruz.\n\n" +
    "Structure / Yapı:\n" +
    "• Calibration / Kalibrasyon: 2 verified real bright-field MSC crops (1 Young, 1 Senescent) to calibrate your eye to the 512x512 crop optics.\n" +
    "• Part A (24 single cells): Phenotype (Young vs. Senescent) + Origin realism (4-point scale).\n" +
    "• Part B (6 trajectories): Transition direction + morphological smoothness/plausibility (1-5).\n\n" +
    "All items in Part A and Part B are blinded and randomly ordered. Named contributors can be acknowledged in the manuscript (optional)."
  );
  form.setCollectEmail(false);
  form.setShowLinkToRespondAgain(false);
  form.setProgressBar(true);

  // --- PAGE 1: SCREENING & CALIBRATION ---
  form.addSectionHeaderItem()
      .setTitle("Reviewer Background / Katılımcı Bilgisi")
      .setHelpText("Used only to stratify microscopy expertise and, if desired, list your name in Manuscript Acknowledgments.");

  form.addTextItem()
      .setTitle("Name & Affiliation / Adınız ve Kurumunuz (Optional / İsteğe bağlı)")
      .setRequired(false);

  var expItem = form.addMultipleChoiceItem();
  expItem.setTitle("Primary Expertise / Uzmanlık Alanınız")
         .setChoices([
           expItem.createChoice("Stem Cell / MSC Biology (Kök Hücre Biyolojisi)"),
           expItem.createChoice("Cell Biology / Histology / Aging (Hücre Biyolojisi / Histoloji / Yaşlanma)"),
           expItem.createChoice("Microscopy / Bioimage Analysis (Mikroskopi / Biyogörüntü Analizi)"),
           expItem.createChoice("Medicine / Biomedical Engineering (Tıp / Biyomedikal)"),
           expItem.createChoice("Other (Diğer)")
         ])
         .setRequired(true);

  var yrsItem = form.addMultipleChoiceItem();
  yrsItem.setTitle("Bright-field cell microscopy experience / Bright-field hücre mikroskobisi deneyimi")
         .setChoices([
           yrsItem.createChoice("< 1 year (< 1 yıl)"),
           yrsItem.createChoice("1-3 years (1-3 yıl)"),
           yrsItem.createChoice("3-5 years (3-5 yıl)"),
           yrsItem.createChoice("> 5 years (> 5 yıl)")
         ])
         .setRequired(true);

  if (calibBlobs.length >= 2) {
    form.addSectionHeaderItem()
        .setTitle("Optics Calibration Reference / Gerçek Görüntü Kalibrasyonu")
        .setHelpText(
          "Please inspect these TWO VERIFIED REAL microscopy crops from our held-out validation set before starting.\n" +
          "Lütfen başlamadan önce aşağıdaki İKİ GERÇEK mikroskop kırpımını referans olarak inceleyiniz " +
          "(genç MSC'ler iğsi ve pürüzsüz, yaşlı/senescent MSC'ler genişlemiş ve yayılmış görünümdedir)."
        );

    form.addImageItem()
        .setImage(calibBlobs[0])
        .setTitle("Calibration Reference 1 — VERIFIED REAL YOUNG MSC (Gerçek Genç MSC)")
        .setAlignment(FormApp.Alignment.CENTER);

    form.addImageItem()
        .setImage(calibBlobs[1])
        .setTitle("Calibration Reference 2 — VERIFIED REAL SENESCENT MSC (Gerçek Yaşlı / Senescent MSC)")
        .setAlignment(FormApp.Alignment.CENTER);
  }

  // --- PAGE 2: PART A (24 SINGLE CELLS) ---
  form.addPageBreakItem()
      .setTitle("Part A: Single-Cell Blind Evaluation (24 Images) / Tekil Hücre Kör Değerlendirmesi")
      .setHelpText("For each cell crop below, judge BOTH (1) its morphological phenotype and (2) whether it is real microscopy or AI-generated.");

  for (var c = 0; c < cellBlobs.length; c++) {
    var cellNum = (c + 1 < 10 ? "0" : "") + (c + 1);
    form.addImageItem()
        .setImage(cellBlobs[c])
        .setTitle("Cell " + cellNum + " / Hücre " + cellNum)
        .setAlignment(FormApp.Alignment.CENTER);

    var qPheno = form.addMultipleChoiceItem();
    qPheno.setTitle("Cell " + cellNum + " [Phenotype / Fenotip]: Is this cell morphologically Young or Senescent? (Genç mi, Yaşlı mı?)")
          .setChoices([
            qPheno.createChoice("Young (Genç)"),
            qPheno.createChoice("Senescent (Yaşlı)")
          ])
          .setRequired(true);

    var qOrigin = form.addMultipleChoiceItem();
    qOrigin.setTitle("Cell " + cellNum + " [Origin / Gerçekçilik]: Is this a real microscopy image or AI-generated? (Gerçek mi, Yapay Zeka mı?)")
           .setChoices([
             qOrigin.createChoice("Definitely Real (Kesinlikle Gerçek)"),
             qOrigin.createChoice("Probably Real (Muhtemelen Gerçek)"),
             qOrigin.createChoice("Probably AI (Muhtemelen AI)"),
             qOrigin.createChoice("Definitely AI (Kesinlikle AI)")
           ])
           .setRequired(true);
  }

  // --- PAGE 3: PART B (6 TRAJECTORIES) ---
  form.addPageBreakItem()
      .setTitle("Part B: Continuous Morphological Trajectories (6 Sequences) / Sürekli Geçiş Yörüngeleri")
      .setHelpText(
        "Each strip shows 5 steps (t1 -> t5) from left to right. Judge the biological direction and transition smoothness.\n" +
        "Her şeritte soldan sağa 5 adım (t1 -> t5) gösterilmektedir. Gözlenen geçiş yönünü ve morfolojik akıcılığı puanlayınız."
      );

  for (var t = 0; t < trajBlobs.length; t++) {
    var trajNum = (t + 1 < 10 ? "0" : "") + (t + 1);
    form.addImageItem()
        .setImage(trajBlobs[t])
        .setTitle("Trajectory " + trajNum + " / Yörünge " + trajNum + " (t1 -> t2 -> t3 -> t4 -> t5)")
        .setAlignment(FormApp.Alignment.CENTER);

    var qDir = form.addMultipleChoiceItem();
    qDir.setTitle("Trajectory " + trajNum + " [Direction / Yön]: Which transition does t1 -> t5 depict?")
        .setChoices([
          qDir.createChoice("Aging: Young -> Senescent (Yaşlanma)"),
          qDir.createChoice("Rejuvenation: Senescent -> Young (Gençleşme)")
        ])
        .setRequired(true);

    var qSmooth = form.addScaleItem();
    qSmooth.setTitle("Trajectory " + trajNum + " [Continuity / Akıcılık]: How smooth and biologically plausible is the progression?")
           .setBounds(1, 5)
           .setLabels("1 = Abrupt / Artificial (Yapay/Kopuk)", "5 = Smooth / Biologically Plausible (Akıcı/İnandırıcı)")
           .setRequired(true);
  }

  Logger.log("====================================================");
  Logger.log("SUCCESS! Form created.");
  Logger.log("Edit URL:      " + form.getEditUrl());
  Logger.log("Published URL: " + form.getPublishedUrl());
  Logger.log("====================================================");
}

function getBaseName(path) {
  var parts = path.split("/");
  return parts[parts.length - 1];
}

function getImagesFromFolderOrZip(folderName, defaultZipName) {
  var blobs = [];
  var folders = DriveApp.getFoldersByName(folderName);
  var targetFolder = folders.hasNext() ? folders.next() : null;

  if (targetFolder) {
    var files = targetFolder.getFiles();
    while (files.hasNext()) {
      var f = files.next();
      var fname = f.getName().toLowerCase();
      if (fname.endsWith(".zip")) {
        Logger.log("Found ZIP in folder: " + f.getName());
        return extractImagesFromZipBlob(f.getBlob());
      }
      if (fname.endsWith(".jpg") || fname.endsWith(".jpeg") || fname.endsWith(".png")) {
        blobs.push(f.getBlob());
      }
    }
    if (blobs.length > 0) {
      return sortBlobsByName(blobs);
    }
  }

  var zipFiles = DriveApp.getFilesByName(defaultZipName);
  if (zipFiles.hasNext()) {
    Logger.log("Found ZIP in Drive root: " + defaultZipName);
    return extractImagesFromZipBlob(zipFiles.next().getBlob());
  }
  return [];
}

function extractImagesFromZipBlob(zipBlob) {
  var unzipped = Utilities.unzip(zipBlob);
  var imgBlobs = [];
  for (var i = 0; i < unzipped.length; i++) {
    var name = unzipped[i].getName().toLowerCase();
    if (name.endsWith(".jpg") || name.endsWith(".jpeg") || name.endsWith(".png")) {
      imgBlobs.push(unzipped[i]);
    }
  }
  return sortBlobsByName(imgBlobs);
}

function sortBlobsByName(blobs) {
  blobs.sort(function(a, b) {
    return getBaseName(a.getName()).localeCompare(getBaseName(b.getName()), undefined, {numeric: true, sensitivity: "base"});
  });
  return blobs;
}
'''


EMAIL_TEMPLATES_MD = r"""# Expert Reader Study Outreach Templates (v5 Unified Study)

Replace `[FORM_LINK]` with the published URL logged by `createV5ExpertStudyForm()` in Google Apps Script.

---

## Template 1A (TR) — Önceki Formu Dolduran Hocalara Sıcak Takip Maili
**Kime:** Prof. Ayşen Günel Özcan, Fatima Aerts Kaya, Tülin Yanık
**Konu:** Kök Hücre Yapay Zeka Çalışmamız Hakkında Kısa Bir Takip (~6 dk nihai kör test)

Sayın Hocam,

Geçtiğimiz haftalarda mezenkimal kök hücre (MSC) yaşlanması üzerine yürüttüğümüz görüntü üretimi çalışmamızın ilk pilot formuna değerli vaktinizi ayırıp katkıda bulunduğunuz için tekrar çok teşekkür ederiz.

Hakem ve dergi (Q1) standartlarına uygun olarak çalışmayı sıfır veri sızıntılı (plaka bazlı tamamen ayrıştırılmış) test setine taşıdık ve artık **sürekli pasaj koşullu (continuous trajectory)** yeni difüzyon modelimiz (`LDM v16 Stage 2`) ile önceki modelimizi (`LDM v12`) aynı anda değerlendirecek nihai uzman formunu hazırladık.

Makalemizin "Blinded Expert Reader Study" bölümünde kullanacağımız bu **tek ve son form** yaklaşık **6–7 dakika** sürmektedir:
- Başlangıçta 2 adet gerçek mikroskop referans örneği (kalibrasyon),
- **Bölüm A:** 24 tekil hücre kırpımı (Genç/Yaşlı fenotip + Gerçek/AI derecelendirmesi),
- **Bölüm B:** 6 adet 5 adımlık sürekli geçiş şeridi (gözlenen yön + biyolojik akıcılık puanı).

**Form Linki:** `[FORM_LINK]`

Dilerseniz formun ilk sorusuna adınızı/kurumunuzu yazmanız halinde makalenin **Acknowledgments (Teşekkür)** bölümünde katkınıza yer vermekten onur duyarız.

Değerli destekleriniz için şimdiden çok teşekkür ederim.

Saygılarımla,
**Emir Muhammet ARAN**
Gazi Üniversitesi, Bilgisayar Mühendisliği Bölümü
[CONTACT_EMAIL]

---

## Template 1B (TR) — Yeni Türk Akademisyen & Araştırmacılara Davet Maili
**Kime:** Kök Hücre, Histoloji/Embriyoloji, Moleküler Biyoloji ve Yaşlanma Biyolojisi akademisyenleri / doktora sonrası araştırmacıları
**Konu:** Mezenkimal Kök Hücre Yaşlanma Morfolojisi Üzerine Kör Uzman Değerlendirmesi (~6 dk)

Sayın [Unvan/Ad] Hocam,

Gazi Üniversitesi Bilgisayar Mühendisliği Bölümü'nde **bright-field mezenkimal kök hücre (MSC) mikroskopi görüntülerinde boyasız (SA-β-gal gerektirmeyen) hücresel yaşlanma ve morfolojik gençleşme simülasyonu** üzerine yürüttüğümüz Q1 yayın hedefli çalışmamız kapsamında çok kısa bir kör uzman değerlendirmesi yürütüyoruz.

Üretilen sentetik hücrelerin ve sürekli morfolojik geçiş yörüngelerinin gerçek mikroskobik fenotiple ne kadar örtüştüğünü doğrulamak amacıyla yalnızca **6–7 dakikanızı** alacak anonim bir Google Form hazırladık:
- 24 rastgele tekil MSC hücresi (fenotip + gerçekçilik oylaması),
- 6 adet 5 adımlık sürekli morfolojik geçiş sekansı (yön + biyolojik inandırıcılık puanı).

**Form Linki:** `[FORM_LINK]`

Katkı sağlamanız çalışmamızın biyolojik geçerliliği açısından büyük önem taşımaktadır. İsterseniz form başında adınızı/kurumunuzu belirterek makalenin **Acknowledgments** kısmında yer alabilirsiniz.

İlginiz ve vaktiniz için çok teşekkür ederim.

Saygılarımla,
**Emir Muhammet ARAN**
Gazi Üniversitesi, Bilgisayar Mühendisliği Bölümü
[CONTACT_EMAIL]

---

## Template 2 (EN) — International MSC / Senescence Researchers & Cited Authors
**To:** Authors of Çelebi et al. (2024), Weber et al. (2023), Wang et al. (2025), Tong et al. (2024), ICSA & MSC bioimage researchers
**Subject:** 6-minute blinded expert evaluation: Bright-field MSC senescence morphology & diffusion trajectories

Dear Dr. [Last Name],

I am writing from the Department of Computer Engineering at Gazi University (Ankara, Turkey). We are finalizing a manuscript on **continuous passage-conditioned latent diffusion for label-free bright-field mesenchymal stem cell (MSC) senescence and morphological rejuvenation simulation** (built on the bright-field MSC dataset introduced by Çelebi et al.).

To rigorously validate whether our diffusion trajectories capture biologically plausible bright-field MSC morphology beyond automated classifiers and FID metrics, we are conducting a brief (~6–7 minute) **blinded expert reader study**:
- **2 calibration examples** (verified real young and senescent bright-field crops),
- **Part A:** 24 blinded single-cell crops (Young vs. Senescent phenotype + 4-point real-vs-AI rating),
- **Part B:** 6 continuous 5-step transition sequences (direction + 1–5 biological continuity score).

**Survey Link:** `[FORM_LINK]`

Responses are anonymous by default; if you optionally leave your name and affiliation on Page 1, we would be honored to acknowledge your contribution in the manuscript.

Thank you very much for your time and expertise.

Best regards,
**Emir Muhammet ARAN**
Department of Computer Engineering, Gazi University, Ankara, Turkey
[CONTACT_EMAIL]

---

## Day-5 Polite Reminder (TR / EN)
- **TR:** Sayın Hocam, birkaç gün önce ilettiğim mezenkimal kök hücre (MSC) yapay zeka değerlendirme formumuzu (~6 dk) henüz tamamlama fırsatınız olduysa çok seviniriz; bu hafta içi analizleri kapatmayı planlıyoruz: `[FORM_LINK]`. Teşekkürler!
- **EN:** Dear Dr. [Last Name], a gentle follow-up on our 6-minute blinded MSC microscopy expert survey (`[FORM_LINK]`). We are closing data collection later this week and would deeply value your assessment if your schedule permits. Thank you!
"""


def parse_args():
    p = argparse.ArgumentParser(description="Build unified processed_v5 blind expert study package.")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out_dir", default=os.path.join(root_dir, "results", "evaluation_study_v5"))
    return p.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    out_dir = args.out_dir
    img_out_dir = os.path.join(out_dir, "images")
    os.makedirs(img_out_dir, exist_ok=True)

    # Paths
    val_young_dir = os.path.join(root_dir, "data", "processed_v5", "val", "young")
    val_senes_dir = os.path.join(root_dir, "data", "processed_v5", "val", "senescent")
    test_young_dir = os.path.join(root_dir, "data", "processed_v5", "test", "young")
    test_senes_dir = os.path.join(root_dir, "data", "processed_v5", "test", "senescent")

    v12_ag_dir = os.path.join(root_dir, "results", "generated", "seed_sweep", "seed_2026", "aging")
    v12_rj_dir = os.path.join(root_dir, "results", "generated", "seed_sweep", "seed_2026", "rejuv")
    v16_ag_root = os.path.join(root_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "aging_trajectory")
    v16_rj_root = os.path.join(root_dir, "results", "v16_stage2_evaluation", "epoch_150_clean_seed2026", "rejuvenation_trajectory")

    # 1. Calibration references from val/ (strictly disjoint from test/)
    val_y_areas = load_mask_areas(os.path.join(root_dir, "scratch", "mrcnn_masks_val_young.npy"))
    val_s_areas = load_mask_areas(os.path.join(root_dir, "scratch", "mrcnn_masks_val_senescent.npy"))
    calib_used: Set[str] = set()
    calib_y_file = pick_diverse_samples(
        list_images(val_young_dir), 1, rng, calib_used, area_map=val_y_areas, min_area=25000, max_area=45000
    )[0]
    calib_s_file = pick_diverse_samples(
        list_images(val_senes_dir), 1, rng, calib_used, area_map=val_s_areas, min_area=55000, max_area=90000
    )[0]

    calib_names = ["calib_01_real_young.jpg", "calib_02_real_senescent.jpg"]
    save_uniform_cell_jpeg(os.path.join(val_young_dir, calib_y_file), os.path.join(img_out_dir, calib_names[0]))
    save_uniform_cell_jpeg(os.path.join(val_senes_dir, calib_s_file), os.path.join(img_out_dir, calib_names[1]))

    # 2. Sample test cells across all strata with zero shared source filenames
    test_young_files = list_images(test_young_dir)
    test_senes_files = list_images(test_senes_dir)
    v12_ag_files = list_images(v12_ag_dir)
    v12_rj_files = list_images(v12_rj_dir)
    v16_ag_files = list_images(os.path.join(v16_ag_root, "gen_step5"))
    v16_rj_files = list_images(os.path.join(v16_rj_root, "gen_step5"))

    # Filter generated lists to intersection with test inputs
    young_pool = sorted(set(test_young_files) & set(v12_ag_files) & set(v16_ag_files))
    senes_pool = sorted(set(test_senes_files) & set(v12_rj_files) & set(v16_rj_files))

    area_y = load_mask_areas(os.path.join(root_dir, "scratch", "mrcnn_masks_v5_input_young.npy"))
    area_s = load_mask_areas(os.path.join(root_dir, "scratch", "mrcnn_masks_v5_input_senescent.npy"))

    used_sources: Set[str] = set()
    real_y_pick = pick_diverse_samples(young_pool, 6, rng, used_sources, area_map=area_y, min_area=12000, max_area=85000)
    real_s_pick = pick_diverse_samples(senes_pool, 6, rng, used_sources, area_map=area_s, min_area=20000, max_area=160000)
    v12_ag_pick = pick_diverse_samples(young_pool, 3, rng, used_sources, area_map=area_y, min_area=12000, max_area=85000)
    v12_rj_pick = pick_diverse_samples(senes_pool, 3, rng, used_sources, area_map=area_s, min_area=20000, max_area=160000)
    v16_ag_pick = pick_diverse_samples(young_pool, 3, rng, used_sources, area_map=area_y, min_area=12000, max_area=85000)
    v16_rj_pick = pick_diverse_samples(senes_pool, 3, rng, used_sources, area_map=area_s, min_area=20000, max_area=160000)

    # Part A items (24 cells)
    part_a_records = []
    for f in real_y_pick:
        part_a_records.append((os.path.join(test_young_dir, f), "Real", "Young", "Real_Young", "Real", f))
    for f in real_s_pick:
        part_a_records.append((os.path.join(test_senes_dir, f), "Real", "Senescent", "Real_Senescent", "Real", f))
    for f in v12_ag_pick:
        part_a_records.append((os.path.join(v12_ag_dir, f), "AI", "Senescent", "LDM_v12", "Aging", f))
    for f in v12_rj_pick:
        part_a_records.append((os.path.join(v12_rj_dir, f), "AI", "Young", "LDM_v12", "Rejuvenation", f))
    for f in v16_ag_pick:
        part_a_records.append((os.path.join(v16_ag_root, "gen_step5", f), "AI", "Senescent", "LDM_v16_Stage2", "Aging", f))
    for f in v16_rj_pick:
        part_a_records.append((os.path.join(v16_rj_root, "gen_step5", f), "AI", "Young", "LDM_v16_Stage2", "Rejuvenation", f))

    rng.shuffle(part_a_records)

    key_a_path = os.path.join(out_dir, "answer_key_partA_cells.csv")
    with open(key_a_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["Cell_ID", "Filename", "Ground_Truth_Origin", "Ground_Truth_Phenotype", "Model_Source", "Direction", "Source_Filename", "Source_FOV"])
        for idx, (src_path, origin, pheno, model_src, direction, src_fname) in enumerate(part_a_records, 1):
            cell_id = f"cell_{idx:02d}"
            out_name = f"{cell_id}.jpg"
            save_uniform_cell_jpeg(src_path, os.path.join(img_out_dir, out_name))
            w.writerow([cell_id, out_name, origin, pheno, model_src, direction, src_fname, extract_fov(src_fname)])

    # 3. Part B items (6 continuous 5-frame trajectories, disjoint from Part A)
    traj_ag_pick = pick_diverse_samples(young_pool, 3, rng, used_sources, area_map=area_y, min_area=12000, max_area=85000)
    traj_rj_pick = pick_diverse_samples(senes_pool, 3, rng, used_sources, area_map=area_s, min_area=20000, max_area=160000)

    part_b_records = []
    for f in traj_ag_pick:
        frames = [
            os.path.join(test_young_dir, f),
            os.path.join(v16_ag_root, "gen_step2", f),
            os.path.join(v16_ag_root, "gen_step3", f),
            os.path.join(v16_ag_root, "gen_step4", f),
            os.path.join(v16_ag_root, "gen_step5", f),
        ]
        part_b_records.append((frames, "Aging", "LDM_v16_Stage2", f))
    for f in traj_rj_pick:
        frames = [
            os.path.join(test_senes_dir, f),
            os.path.join(v16_rj_root, "gen_step2", f),
            os.path.join(v16_rj_root, "gen_step3", f),
            os.path.join(v16_rj_root, "gen_step4", f),
            os.path.join(v16_rj_root, "gen_step5", f),
        ]
        part_b_records.append((frames, "Rejuvenation", "LDM_v16_Stage2", f))

    rng.shuffle(part_b_records)

    key_b_path = os.path.join(out_dir, "answer_key_partB_trajectories.csv")
    with open(key_b_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["Traj_ID", "Filename", "Ground_Truth_Direction", "Model_Source", "Frames", "Source_Filename", "Source_FOV"])
        for idx, (frames, direction, model_src, src_fname) in enumerate(part_b_records, 1):
            for fp in frames:
                if not os.path.exists(fp):
                    raise FileNotFoundError(f"Missing trajectory frame: {fp}")
            traj_id = f"traj_{idx:02d}"
            out_name = f"{traj_id}.jpg"
            compose_trajectory_strip(frames, os.path.join(img_out_dir, out_name))
            w.writerow([traj_id, out_name, direction, model_src, "|".join(TRAJ_FRAMES), src_fname, extract_fov(src_fname)])

    # 4. Flat ZIP archive (32 images ONLY)
    zip_path = os.path.join(out_dir, "v5_expert_study_images.zip")
    image_files = sorted(os.listdir(img_out_dir))
    assert len(image_files) == 32, f"Expected 32 images, got {len(image_files)}"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in image_files:
            zf.write(os.path.join(img_out_dir, fn), arcname=fn)

    # 5. Google Apps Script & Email Templates
    gs_path = os.path.join(out_dir, "create_v5_expert_form.gs")
    with open(gs_path, "w", encoding="utf-8") as gf:
        gf.write(APPS_SCRIPT_TEMPLATE.strip() + "\n")

    mail_path = os.path.join(out_dir, "email_templates_tr_en.md")
    with open(mail_path, "w", encoding="utf-8") as mf:
        mf.write(EMAIL_TEMPLATES_MD.strip() + "\n")

    # 6. Study Manifest
    part_a_sources = {r[5] for r in part_a_records}
    part_b_sources = {r[3] for r in part_b_records}
    assert len(part_a_sources) == 24
    assert len(part_b_sources) == 6
    assert len(part_a_sources & part_b_sources) == 0

    manifest = {
        "created_at": datetime.datetime.now().isoformat(),
        "seed": args.seed,
        "dataset_split": "data/processed_v5",
        "calibration": {
            "source_split": "data/processed_v5/val",
            "calib_01_real_young": calib_y_file,
            "calib_02_real_senescent": calib_s_file,
        },
        "part_a_single_cells": {
            "total": 24,
            "counts": {
                "Real_Young": 6,
                "Real_Senescent": 6,
                "LDM_v12_Aging": 3,
                "LDM_v12_Rejuvenation": 3,
                "LDM_v16_Stage2_Aging": 3,
                "LDM_v16_Stage2_Rejuvenation": 3,
            },
            "unique_test_sources": len(part_a_sources),
        },
        "part_b_trajectories": {
            "total": 6,
            "model": "LDM_v16_Stage2 (Epoch 150, Seed 2026)",
            "frames": TRAJ_FRAMES,
            "counts": {"Aging": 3, "Rejuvenation": 3},
            "unique_test_sources": len(part_b_sources),
        },
        "zero_source_overlap_partA_vs_partB": len(part_a_sources & part_b_sources) == 0,
        "zip_image_count": len(image_files),
    }
    with open(os.path.join(out_dir, "study_manifest.json"), "w", encoding="utf-8") as jf:
        json.dump(manifest, jf, indent=2)

    print(f"[OK] Built v5 expert study package in: {out_dir}")
    print(f"     ZIP archive: {zip_path} ({len(image_files)} images)")
    print(f"     Apps Script: {gs_path}")
    print(f"     Mail pack:   {mail_path}")


if __name__ == "__main__":
    main()
