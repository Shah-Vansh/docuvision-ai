"""Text accuracy metrics shared by every OCR evaluation.

- **CER** (character error rate): edit distance / reference length on whole-page text with
  lines in reading order. Sensitive to reading-order mistakes as well as misread characters.
- **Word F1**: words matched as a multiset, ignoring order. The fairer score when line order
  differs (rotated pages, multi-column forms); our primary metric for preprocessing.

Both normalise first: Unicode NFC, case-folded, whitespace collapsed.
"""

import unicodedata
from collections import Counter

from rapidfuzz.distance import Levenshtein


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def cer(prediction: str, reference: str) -> float:
    reference = normalize(reference)
    prediction = normalize(prediction)
    if not reference:
        return 0.0 if not prediction else 1.0
    return Levenshtein.distance(prediction, reference) / len(reference)


def word_f1(prediction: str, reference: str) -> float:
    predicted = Counter(normalize(prediction).split())
    expected = Counter(normalize(reference).split())
    if not predicted and not expected:
        return 1.0
    matched = sum((predicted & expected).values())
    if matched == 0:
        return 0.0
    precision = matched / sum(predicted.values())
    recall = matched / sum(expected.values())
    return 2 * precision * recall / (precision + recall)


def reading_order(lines: list[tuple[str, tuple[float, float, float, float]]]) -> str:
    """Join (text, box) lines top-to-bottom, then left-to-right within a row.

    Lines whose vertical centres are closer than half a typical line height share a row.
    """
    if not lines:
        return ""
    heights = sorted(max(1.0, box[3] - box[1]) for _, box in lines)
    tolerance = heights[len(heights) // 2] / 2
    ordered = sorted(lines, key=lambda line: (line[1][1] + line[1][3]) / 2)
    rows: list[list[tuple[str, tuple[float, float, float, float]]]] = []
    row_centre = None
    for line in ordered:
        centre = (line[1][1] + line[1][3]) / 2
        if row_centre is None or centre - row_centre > tolerance:
            rows.append([])
            row_centre = centre
        rows[-1].append(line)
    return "\n".join(
        " ".join(text for text, _ in sorted(row, key=lambda line: line[1][0])) for row in rows
    )
