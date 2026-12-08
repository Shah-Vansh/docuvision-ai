# Phase 2 — Image preprocessing and page orientation

Phase 2 added a configurable clean-up stage in front of OCR: perspective correction for
photos, page orientation, deskew, denoising, contrast enhancement and binarization. Every
step was then **measured** on real scans with synthetic damage. The measured results are in
[reports/phase-02-preprocessing.md](../reports/phase-02-preprocessing.md); this note explains
the ideas behind them.

For each topic: what we used, how it works, the versions, the alternatives we did not
choose, the benefits, common mistakes and interview questions.

---

## Versions used

| Area | Package / model | Version |
|---|---|---|
| Image processing | OpenCV (opencv-python-headless) | 5.1 |
| Arrays | NumPy | 2.5 |
| Inference | ONNX Runtime (CPU) | 1.32 |
| Orientation model | PaddlePaddle PP-LCNet x1.0 doc_ori (ONNX, Apache-2.0) | pinned revision `7330ab7` |
| Model cards | PyYAML | 6.0 |
| Edit distance | rapidfuzz | 3.14 |

---

## 1. Two kinds of preprocessing step

**What:** *Geometric* steps (perspective, orient, deskew) move pixels. *Photometric* steps
(denoise, contrast, binarize) only change pixel values.

**How it works here:** geometric output becomes the **stored page image**, so OCR boxes line
up with what the user sees. Photometric output is fed to OCR only; the user still sees the
colour page. Steps always run in a fixed order (`perspective → orient → deskew → denoise →
contrast → binarize`), set with `PREPROCESS_STEPS`.

**Why the order matters:** deskew assumes text is roughly horizontal, so orientation must
come first; orientation and deskew work better on the flattened sheet, so perspective comes
first of all. Thresholding a noisy image amplifies noise, so denoise comes before binarize.

**Common mistakes**
- Drawing OCR boxes from a corrected image on top of the original image.
- Assuming a step helps because it "looks cleaner". Neural OCR was trained on natural
  greyscale images; binarization can remove the anti-aliasing it relies on. Measure.

**Interview questions**
- Why should the stored image be the geometrically corrected one?
- Give an example of a preprocessing step that can make a deep-learning OCR model worse.

---

## 2. Deskew: the projection-profile method

**What:** estimate the small angle (up to ±15°) a scan is tilted by, and rotate it back.

**How it works:**
1. Downscale to ~1200 px (the angle does not depend on size) and binarize with Otsu so ink
   is 1 and paper is 0.
2. For each candidate angle, rotate and sum each row: the **horizontal projection profile**.
3. When lines are horizontal, rows alternate sharply between "full of ink" and "empty", so
   the profile has tall peaks and deep valleys. Score sharpness as the sum of squared
   differences between neighbouring rows.
4. Search coarse (1° steps), then fine (0.1° around the best).
5. Skip tiny corrections (< 0.3°): resampling blurs text more than the skew hurts.
6. Rotate the full image with an **enlarged canvas** so corners are not cut off.

**Alternatives:**
- **Hough transform** on edges: finds straight lines and votes on their angle. Good for
  ruled forms, confused by pictures.
- **minAreaRect** on all ink pixels: fast, but one stray mark or a photo changes the box.
- **Text-line detection angle** (from an OCR detector): accurate, needs a model run.
- Projection profile works for any script; the Devanagari headline makes the peaks sharper.

**Common mistakes**
- Rotating without expanding the canvas (text in the corners disappears).
- Using deskew to fix 90° or 180° rotations: the profile is equally sharp at 90°, so the
  method cannot tell sideways from upright. That is orientation's job.
- Estimating on a blank or photo-heavy page (we skip pages with too little or too much ink).

**Interview questions**
- Why does the projection profile become "sharper" when text lines are horizontal?
- Why can't deskew detect a page that is upside down?

---

## 3. Thresholding (binarization)

**What:** turn a greyscale page into pure black text on white.

**How it works:**
- **Otsu (global):** picks one threshold that best separates the histogram into two
  classes (minimises within-class variance). Perfect for evenly lit scans; fails under a
  shadow, because the shadowed paper is darker than the threshold.
- **Adaptive (local mean or Gaussian):** each pixel is compared with the mean of its
  neighbourhood minus a constant.
- **Sauvola (local):** `T = mean × (1 + k × (std / R − 1))`. Where the window is flat (plain
  paper, low std) the threshold drops below the mean, so faint noise stays white; where
  there is text (high std) it rises toward the mean. Computed efficiently with box filters
  (integral images), independent of window size.
- The window should cover a few character heights: we use ~0.15 × DPI pixels.

**Alternatives:** Niblack (Sauvola's ancestor, noisier on blank paper), Wolf-Jolion,
learned binarization (DocEnTr, U-Net models from DIBCO competitions).

**Common mistakes**
- Global thresholds on photos with uneven light.
- A window smaller than the stroke width (letters become hollow) or much larger than a line
  (it behaves like a global threshold).
- Binarizing before a neural OCR model. Classic engines (old Tesseract) needed it; models
  trained on greyscale photos lose information from it. Our benchmark: word F1 fell by
  0.13–0.25 on every kind of page, so it is off by default.

**Interview questions**
- Explain why Otsu fails on a page with a shadow and Sauvola does not.
- How do integral images make local-mean filters cost the same for any window size?

---

## 4. Denoising and contrast

**Denoise — non-local means:** each pixel is replaced by a weighted average of pixels whose
*surrounding patch* looks similar, searched in a window. Repeated textures (paper grain,
strokes) average out noise while edges survive. Cost grows with window sizes: OpenCV's
defaults (7 / 21) took ~10 s on an A4 page on our CPU, so we use 5 / 9 (~1.7 s).
Alternatives: median filter (great for salt-and-pepper, cheap), Gaussian blur (blurs edges),
bilateral filter (edge-preserving, cheaper than NLM), learned denoisers.

**Contrast — CLAHE (Contrast-Limited Adaptive Histogram Equalization):** the image is split
into tiles, each tile's histogram is equalised, and a **clip limit** caps how much any grey
level can be stretched (so paper noise is not amplified into speckles). Tiles are blended
bilinearly to avoid seams. Alternatives: global histogram equalisation (over-amplifies
noise), gamma correction, simple min–max stretching.

**Common mistakes**
- Running expensive denoising on every page "just in case".
- Testing CLAHE on a perfectly two-tone synthetic image: there is nothing to redistribute,
  so it seems to do nothing. Real scans have a continuous histogram.

**Interview questions**
- Why is non-local means better at keeping edges than a Gaussian blur?
- What does the "clip limit" in CLAHE prevent?

---

## 5. Page orientation: a CNN classifier plus a script cue

**What:** decide whether a page is upright, turned 90° / 270°, or upside down, and turn it
back with a lossless quarter-turn.

**How it works:**
- **PP-LCNet document orientation model:** a lightweight CNN (PP-LCNet x1.0) with 4 outputs.
  Input recipe from the model's `inference.yml`: resize the short side to 256, centre-crop
  224, scale to 0–1, normalise with ImageNet mean/std, CHW float32. Output: probabilities for
  0 / 90 / 180 / 270 (the clockwise rotation shown).
- **The model misreads Devanagari.** Devanagari draws a continuous **headline (shirorekha)**
  along the top of each word. A model trained mostly on Chinese and Latin documents can take
  it for a Latin baseline, i.e. "this text is upside down".
- **Headline check:** first remove any small tilt (the same projection-profile skew search,
  ±5°), then split the page into text-line bands by horizontal projection. Bands under 16 px
  are skipped (in tiny Latin text the baseline row is as dense as a headline). In each band,
  find the densest row; if it covers ≥ 65% of the band's inked columns *and* is ≥ 1.8× the
  band's average, it is a headline. At least 3 lines, and at least 40% of all text lines,
  must show one; if ≥ 75% of those have it near the top, the page is upright; near the
  bottom, upside down. This overrides the model's 0-vs-180 answer.
- **Decision:** model answer → if sideways, turn and ask again → headline check if present,
  else the model's 0/180 answer.

**What the measurements changed** (see the report):
- On rendered pages the model failed on Hindi; on real scanned Hindi pages it did much
  better (~91%). Synthetic tests can mislead in both directions.
- Confidence bars ("only flip above 0.8") rejected more correct answers than wrong ones, so
  they were removed.
- The headline thresholds were tuned on **validation** pages and reported on separate
  **test** pages, so tuning does not simply memorise the pages being scored.
- Test runs exposed three flaws that validation had missed: form **underlines** and
  dashed separators look like a headline at the bottom of a line (it flipped upright English
  forms); a **1–2° tilt** smears lines together so most real Hindi headlines were
  invisible; and in **low-resolution** forms (10–15 px lines) the Latin baseline row looks
  like a headline. The fixes were general rules (a minimum share of headline lines; level
  the page first; a minimum line height), not threshold tweaks, and were checked on validation pages again before the final
  test run. Looking at test errors and then rerunning the test is still a mild form of
  tuning on test; the report says so.

**Alternatives:** Tesseract OSD (needs per-script data, weak on Indic), running OCR at four
rotations and keeping the most confident (accurate but 4× the OCR cost), a text-line 0/180
classifier (RapidOCR's got upright Hindi backwards with 0.93 confidence in our test).

**Common mistakes**
- Rotating by arbitrary angles with interpolation when only quarter turns are needed
  (`transpose` is lossless and instant).
- Mixing up clockwise and counter-clockwise conventions: PIL's `ROTATE_90` turns
  counter-clockwise; a label of "90" here means the content shows a 90° clockwise turn.
- Feeding a classifier higher-resolution crops than it was trained on: accuracy *dropped*
  for Hindi and Gujarati when we tried tiles.
- Running a row-profile rule on an unlevelled page: profiles only work on horizontal lines.
- Trusting a per-line vote without asking "how many lines voted?": three underlined lines
  out of thirty are not evidence about the page.

**Interview questions**
- Why must inference preprocessing match training preprocessing exactly?
- How would you detect orientation for a script your model was never trained on?
- What is softmax "confidence" and why is it not a calibrated probability?

---

## 6. Perspective correction (homography)

**What:** a phone photo shows the sheet as a quadrilateral; map its four corners to a
rectangle.

**How it works:**
1. Downscale, blur, **Canny** edge detection, dilate to close gaps.
2. Find external contours; approximate each with a polygon (`approxPolyDP`, tolerance 2% of
   the perimeter); keep convex 4-gons covering 20–95% of the image.
3. **Contrast guard:** the inside must be ≥ 25 grey levels brighter than the outside.
   Without it a big table border on a white page looks like "a sheet" and gets cropped.
4. Order corners (top-left has the smallest x+y, bottom-right the largest, top-right the
   smallest y−x), compute the 3×3 **homography** with `getPerspectiveTransform`, and warp
   to a rectangle sized by the longest opposite edges.

**Alternatives:** document dewarping models (UVDoc, DocTr) that also flatten curved pages;
learned corner detectors; asking the user to adjust corners in the UI.

**Common mistakes**
- Wrong corner order (the page comes out mirrored or twisted).
- Firing on flat scans and cropping real content (the benchmark checks this: 0% on scans).

**Interview questions**
- How many point correspondences define a homography, and why?
- Why does a homography fix perspective but not a curled page?

---

## 7. Model registry: cards, pinned revisions and checksums

**What:** every model has `models/<name>/card.yaml` (tracked) and a weights file (ignored).
The card records the source repository, the **exact revision**, the SHA-256, licence, input
recipe and labels. `python -m docuvision.inference.fetch` downloads and verifies; the worker
refuses to start if weights are missing or do not match.

**Why:** reproducibility (everyone runs the same bytes), supply-chain safety (a swapped file
is refused), and documentation (input format and licence live next to the model).

**Common mistakes:** downloading "latest" (silently changes under you), committing large
weights to git, loading models from paths found in untrusted input, YAML turning an
all-digit checksum into a number (quote it).

**Interview questions**
- What goes into a model card, and who reads it?
- How do you make model downloads reproducible in CI?

---

## 8. Benchmark methodology

**What:** `ml/evaluation/preprocess_benchmark.py` measures each step against the damage it
targets, plus "does it hurt clean pages?".

**How it works:**
- **Real pages:** SROIE receipts and FUNSD forms (English, with ground-truth text); Mozhi
  word images from scanned Hindi and Gujarati books laid out into pages (orientation only:
  our OCR cannot read Indic scripts until Phase 4).
- **Synthetic damage**, deterministic per page: skew, quarter-turn rotation, noise + blur,
  faded print under uneven light, photo on a desk at an angle.
- **Metrics:** word F1 (multiset of words, order-independent, the primary metric) and CER
  (Levenshtein distance / reference length, sensitive to reading order). Text is NFC
  normalised, case-folded and whitespace-collapsed first.
- **Discipline:** thresholds tuned on validation pages, reported on test pages; results are
  append-only JSON lines so a long run can resume; every number states its dataset and
  hardware.

**Common mistakes**
- Tuning on the test set (the reported number becomes optimistic).
- Judging OCR by CER alone when line order differs between configurations.
- Measuring time while other heavy processes run (we note the machine state).

**Interview questions**
- CER vs WER vs word F1: when is each the right metric?
- Why use synthetic damage instead of collecting real damaged scans? What are the risks?

---

## Phase 2 summary

| Built | Key idea |
|---|---|
| Preprocessing stage | Geometric output is stored; photometric output feeds OCR only |
| Deskew | Projection-profile sharpness search, enlarged canvas |
| Binarize / contrast / denoise | Sauvola vs Otsu, CLAHE clip limit, non-local means cost |
| Orientation | CNN classifier + Devanagari headline check, tuned on validation pages |
| Perspective | Contour quadrilateral + contrast guard + homography |
| Model registry | Pinned revision, SHA-256, fail-fast worker |
| Benchmark | Real pages, targeted damage, word F1 / CER, val/test separation |

Measured results (details in the report):

| Step | Effect | Default |
|---|---|---|
| perspective | Photos: CER 0.265 → 0.133; no false fires on 180 flat scans | on |
| orient | Rotated pages: CER 0.768 → 0.203; Hindi 91.7% → 97.5% with the headline check | on |
| deskew | Skewed pages: CER 0.318 → 0.130; no effect on straight pages | on |
| denoise / contrast | No measurable OCR gain | off |
| binarize | Word F1 down 0.13–0.25 | off |

Next: Phase 3 — layout detection (YOLO) trained on IndicDLP and DocLayNet.
