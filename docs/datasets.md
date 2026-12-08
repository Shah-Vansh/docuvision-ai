# Datasets

Status: **selection approved (Phase 0)**. Preparation scripts are added in the phases that use
each dataset; until then this document records sources, licenses and handling rules.

## Handling rules

- Datasets live **outside the repository** under `DATA_ROOT` (development machine:
  `D:\Dataset_project`). Nothing from them is committed.
- Layout under `DATA_ROOT`:
  - `raw/<dataset>/` — downloads exactly as published; never modified.
  - `processed/<dataset>/` — outputs of preparation scripts.
  - `splits/` — train/validation/test lists.
- Every preparation script is deterministic (fixed seeds) and writes a manifest with file
  counts and checksums so any machine can reproduce the same data.
- **Test splits are never used for training or tuning.** Our own test set (below) is never
  used for training at all.
- Datasets are uploaded to Kaggle only as **private** datasets for training.
- Each dataset's citation is reproduced in published reports that use it.

## Selected datasets

### Layout detection

| Dataset | Content | Scripts | License | Use | Status |
|---|---|---|---|---|---|
| DocLayNet-base ([source](https://huggingface.co/datasets/pierreguillou/DocLayNet-base), subset of [DocLayNet](https://github.com/DS4SD/DocLayNet)) | ~10% random sample of DocLayNet's 80K pages, 11 classes, 6 domains | Mostly English | CDLA-Permissive-1.0 (DocLayNet) | Layout training/evaluation | Downloaded |
| [IndicDLP](https://huggingface.co/datasets/IndicDLP/IndicDLP-dataset) ([project](https://indicdlp.github.io)) | ~120K pages, 12 languages, 42 labels, 12 domains; YOLO format | Includes Hindi and Gujarati (~8.6% each) | MIT | Hindi/Gujarati subset for layout training | Downloaded (14.1 GB): 20,608 pages, train/val/test 16,477 / 2,067 / 2,064 |

DocLayNet-base is a community subset, not the official release; the full DocLayNet core
archive (28 GiB) did not fit the available disk. The subset was built from text lines, so
regions **without text are missing** (about half of all pictures, most logos). Its images
are therefore paired with the **official DocLayNet COCO annotations** (96 MB, read out of
the official archive with HTTP range requests by `ml/data_prep/doclaynet_coco.py`), matched
by page hash: all 8,057 pages match, in the same splits.

IndicDLP is stored as parquet and shuffled across languages, so `ml/data_prep/indicdlp_subset.py`
reads only the page-name column of each row group and downloads row groups that hold Hindi
or Gujarati pages. Parquet cannot fetch single rows, so row groups with fewer than 5 wanted
pages are skipped: this drops 40 scattered pages and 3 GB of download (17.1 GB to 14.1 GB).

Both datasets are mapped to the project's own class set (see [models.md](models.md)).

Converted layout data (YOLO format, `DATA_ROOT/processed/layout/<source>`):

| Source | Pages train / val / test | Boxes train / val / test |
|---|---|---|
| DocLayNet-base + official boxes | 6,910 / 648 / 499 | 93,272 / 9,917 / 6,489 |
| IndicDLP Hindi + Gujarati | 16,477 / 2,067 / 2,064 (half each language) | 205,614 / 25,885 / 26,280 |

IndicDLP training boxes per class: paragraph 90,510, list-item 28,205, header 20,905,
section-heading 17,314, figure 16,812, footer 13,936, title 6,477, table 3,839, caption
3,742, footnote 2,257, formula 1,617. For Kaggle, `ml/data_prep/layout_kaggle.py` shrinks
pages to at most 1280 px (JPEG, quality 90); labels are unchanged.

### Printed OCR

| Dataset | Content | License | Use | Status |
|---|---|---|---|---|
| [Mozhi-Gujarati](https://ilocr.iiit.ac.in/dataset/5/) (IIIT Hyderabad) | 100,016 word images from 1,000 scanned book pages (600 DPI); train/val/test 79,910 / 10,016 / 10,090 | CC BY 4.0 | Gujarati recognizer training and benchmark; Phase 2 orientation benchmark (word images laid out into pages) | Downloaded |
| [Mozhi-Hindi](https://ilocr.iiit.ac.in/dataset/7/) (IIIT Hyderabad) | Printed Hindi word images with transcriptions | CC BY 4.0 | Devanagari recognizer benchmark / fine-tuning; Phase 2 orientation benchmark | Downloaded |
| Synthetic printed text (generated) | Wikipedia sentences rendered with Noto fonts plus augmentation | Text: CC BY-SA ([guwiki](https://dumps.wikimedia.org/guwiki/), [hiwiki](https://dumps.wikimedia.org/hiwiki/)); fonts: OFL | Additional recognizer training data | Sources downloaded |

### Handwriting

| Dataset | Content | License | Use | Status |
|---|---|---|---|---|
| [IAM-line](https://huggingface.co/datasets/Teklia/IAM-line) (mirror of the [IAM Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-handwriting-database)) | English handwritten lines; train/val/test 6,482 / 976 / 2,915; height 128 px | Mirror labelled MIT; original IAM terms apply (non-commercial research, citation required) | TrOCR fine-tuning and evaluation | Downloaded |
| IAM full pages (official site) | Full form images | Non-commercial research, registration | Page → line segmentation training | Site unreachable from the development network; retry later |
| [IIIT-INDIC-HW-WORDS Gujarati](https://ilocr.iiit.ac.in/dataset/16/) | 116,696 word images, 17 writers; train/val/test 82,563 / 17,643 / 16,490 | CC BY 4.0 | Gujarati CRNN-CTC | To download |
| [IIIT-INDIC-HW-WORDS Hindi](https://ilocr.iiit.ac.in/dataset/18/) | 95,431 word images, 12 writers; train/val/test 69,853 / 12,708 / 12,870 | CC BY 4.0 | Hindi CRNN-CTC | To download |
| Synthetic handwritten pages (generated) | Word images composed into lines and pages with known boxes | Inherits source licenses | Handwriting segmentation training | Generated in Phase 5 |

### Field extraction and validation

| Dataset | Content | License | Use | Status |
|---|---|---|---|---|
| [SROIE](https://rrc.cvc.uab.es/?ch=13) (copy: [ICDAR-2019-SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE)) | ~1,000 English receipts; text boxes and key fields (company, date, address, total) | ICDAR competition terms (research); repository code MIT | Receipt field extraction evaluation; Phase 2 preprocessing benchmark (OCR and orientation) | Downloaded |
| [CORD v2](https://github.com/clovaai/cord) | ~1,000 receipts with line items; 800 / 100 / 100 | CC BY 4.0 (per repository; to be confirmed from its LICENSE file) | Line items and total-consistency validation | Downloaded |
| [FUNSD](https://guillaumejaume.github.io/FUNSD/) | 199 scanned forms with question–answer links | Non-commercial, research and educational use | Form key–value extraction; Phase 2 preprocessing benchmark (test split) | Downloaded |

### Search and Q&A

No suitable public multilingual dataset. We write 100–150 question–answer pairs over our own
test documents across English, Hindi and Gujarati, including questions whose correct answer is
"not in the documents".

### Our own test set

60–100 real-world documents: English, Hindi and Gujarati invoices, bills, receipts,
application forms and handwritten forms. Sources: the developer's own documents with personal
details redacted, public government forms, and generated synthetic invoices. Annotated with
Label Studio (layout boxes, text, fields). **Never used for training.** All end-to-end metrics
are reported on this set.

## Datasets considered and not used

| Dataset | Reason |
|---|---|
| PubLayNet | ~100 GB, medical papers only — not our document types |
| RVL-CDIP | Only needed for a deep document classifier; rules + a light classifier suffice |
| PubTables-1M, FinTabNet | A pretrained table-structure model is used instead of training one |
| XFUND | Multilingual forms but no Indic languages |
| DocVQA | English only, registration required; our own Q&A set covers our languages |

## Citations

Required citations (IAM, IIIT-INDIC-HW-WORDS, Mozhi, IndicDLP, DocLayNet, FUNSD, SROIE, CORD)
are collected here as datasets are prepared and included in every report that uses them.
