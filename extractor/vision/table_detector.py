"""Microsoft Table Transformer (TATR) wrapper.

Two models:
  - microsoft/table-transformer-detection
      Input : full page image
      Output: bbox of each table on the page
      Labels: {table, table rotated}

  - microsoft/table-transformer-structure-recognition-v1.1-all
      Input : cropped table image
      Output: bboxes of rows, columns, headers, spanning cells
      Labels: {table, table column, table row, table column header,
               table projected row header, table spanning cell}

Both are DETR-based (28.8M params), MIT licensed, load from HuggingFace
on first use and cache locally. Run on CPU; a page takes ~0.5-2s
depending on input size.

Usage:
    from extractor.vision.table_detector import detect_tables, detect_rows
    from PIL import Image
    page = Image.open("page5.png")
    tables = detect_tables(page)     # [TableBox(bbox=..., score=..., label=...)]
    for t in tables:
        crop = page.crop(t.bbox)
        rows = detect_rows(crop)     # [RowBox(bbox=..., score=...)]
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)

DETECTION_MODEL = "microsoft/table-transformer-detection"
STRUCTURE_MODEL = "microsoft/table-transformer-structure-recognition-v1.1-all"

# DETR-style thresholds. 0.7 is conservative; TATR scores are well-calibrated.
DEFAULT_DETECTION_THRESHOLD = 0.7
DEFAULT_STRUCTURE_THRESHOLD = 0.5


@dataclass
class TableBox:
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) in image pixels
    score: float
    label: str  # 'table' or 'table rotated'


@dataclass
class RowBox:
    bbox: tuple[int, int, int, int]
    score: float
    is_header: bool = False
    label: str = "table row"


@dataclass
class TableStructure:
    """All structural elements detected inside a table crop."""
    rows: list["RowBox"]                      # all rows, top-to-bottom, is_header marked
    columns: list[tuple[int, int, int, int]]  # column bboxes
    header_bbox: tuple[int, int, int, int] | None  # column-header band, if any


@lru_cache(maxsize=1)
def _detector():
    """Load (and cache) the detection model + processor."""
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    logger.info("loading TATR detection model (%s)", DETECTION_MODEL)
    proc = AutoImageProcessor.from_pretrained(DETECTION_MODEL)
    model = TableTransformerForObjectDetection.from_pretrained(DETECTION_MODEL)
    model.eval()
    return proc, model


def warmup() -> None:
    """Pre-load both TATR models on the current thread.

    Call this on the main thread BEFORE launching a ThreadPoolExecutor
    that will call detect_tables / detect_structure in parallel. The
    lazy `from transformers import ...` inside `_detector`/`_structurer`
    is not thread-safe: if two workers hit it concurrently the losing
    thread can observe a half-initialized `transformers` module and
    raise `ImportError: cannot import name 'AutoImageProcessor'`.
    Warming under the GIL on one thread avoids the race entirely.
    """
    _detector()
    _structurer()


@lru_cache(maxsize=1)
def _structurer():
    """Load (and cache) the structure-recognition model + processor.

    The v1.1-all checkpoint ships a config that sets only `longest_edge`,
    which newer transformers versions reject. We explicitly override with
    a `shortest_edge`+`longest_edge` pair (standard DETR defaults).
    """
    from transformers import AutoImageProcessor, TableTransformerForObjectDetection
    logger.info("loading TATR structure model (%s)", STRUCTURE_MODEL)
    proc = AutoImageProcessor.from_pretrained(
        STRUCTURE_MODEL,
        size={"shortest_edge": 800, "longest_edge": 1333},
    )
    model = TableTransformerForObjectDetection.from_pretrained(STRUCTURE_MODEL)
    model.eval()
    return proc, model


def _to_image(src: Image.Image | Path | str) -> Image.Image:
    if isinstance(src, Image.Image):
        return src.convert("RGB")
    return Image.open(src).convert("RGB")


def detect_tables(
    page: Image.Image | Path | str,
    threshold: float = DEFAULT_DETECTION_THRESHOLD,
) -> list[TableBox]:
    """Find all tables on a page image. Returns them sorted top-to-bottom.

    `page` may be a PIL Image, a Path, or a string path. The image is
    auto-converted to RGB. Returned bboxes are in the input image's
    pixel coordinate space.
    """
    import torch

    img = _to_image(page)
    proc, model = _detector()

    inputs = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([img.size[::-1]])  # (H, W)
    results = proc.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes,
    )[0]

    id2label = model.config.id2label
    boxes: list[TableBox] = []
    for score, label_id, box in zip(
        results["scores"], results["labels"], results["boxes"],
    ):
        x0, y0, x1, y1 = [int(round(v.item())) for v in box]
        boxes.append(TableBox(
            bbox=(x0, y0, x1, y1),
            score=float(score.item()),
            label=id2label[int(label_id.item())],
        ))
    boxes.sort(key=lambda b: b.bbox[1])
    logger.info("detect_tables: %d candidates @ threshold=%.2f", len(boxes), threshold)
    return boxes


def detect_structure(
    table: Image.Image | Path | str,
    threshold: float = DEFAULT_STRUCTURE_THRESHOLD,
    min_iou_suppress: float = 0.4,
) -> TableStructure:
    """Find row, column, and header bboxes inside a table crop.

    TATR's structure model returns overlapping row predictions plus
    separate 'table column header' boxes that span the header band.
    We:
      - keep all 'table row' predictions
      - dedupe by y-center (simple NMS)
      - mark rows that overlap a 'table column header' as is_header=True
      - also return the column bboxes and the header band bbox
    """
    import torch

    img = _to_image(table)
    proc, model = _structurer()

    inputs = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([img.size[::-1]])
    results = proc.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes,
    )[0]

    id2label = model.config.id2label
    all_rows: list[RowBox] = []
    columns: list[tuple[int, int, int, int]] = []
    header_bboxes: list[tuple[int, int, int, int]] = []

    for score, label_id, box in zip(
        results["scores"], results["labels"], results["boxes"],
    ):
        label = id2label[int(label_id.item())]
        x0, y0, x1, y1 = [int(round(v.item())) for v in box]
        bbox = (x0, y0, x1, y1)
        if label == "table row":
            all_rows.append(RowBox(bbox=bbox, score=float(score.item())))
        elif label == "table column":
            columns.append(bbox)
        elif label == "table column header":
            header_bboxes.append(bbox)

    all_rows.sort(key=lambda r: r.bbox[1])

    # NMS: drop rows whose y-center overlaps heavily with a kept row.
    kept: list[RowBox] = []
    for r in all_rows:
        y0, y1 = r.bbox[1], r.bbox[3]
        cy = (y0 + y1) / 2
        height = max(1, y1 - y0)
        dup = False
        for k in kept:
            ky0, ky1 = k.bbox[1], k.bbox[3]
            kcy = (ky0 + ky1) / 2
            kheight = max(1, ky1 - ky0)
            if abs(cy - kcy) < min_iou_suppress * min(height, kheight):
                dup = True
                break
        if not dup:
            kept.append(r)

    # Mark header rows: any row whose y-center lies inside a
    # 'table column header' band is a header row (not data).
    header_bbox = None
    if header_bboxes:
        header_bboxes.sort(key=lambda b: (b[1], b[3]))
        hx0 = min(b[0] for b in header_bboxes)
        hy0 = min(b[1] for b in header_bboxes)
        hx1 = max(b[2] for b in header_bboxes)
        hy1 = max(b[3] for b in header_bboxes)
        header_bbox = (hx0, hy0, hx1, hy1)
        for r in kept:
            ry_c = (r.bbox[1] + r.bbox[3]) / 2
            if hy0 - 5 <= ry_c <= hy1 + 5:
                r.is_header = True

    columns.sort(key=lambda b: b[0])

    logger.info(
        "detect_structure: %d rows (%d header), %d cols, header_bbox=%s",
        len(kept), sum(1 for r in kept if r.is_header),
        len(columns), header_bbox,
    )
    return TableStructure(rows=kept, columns=columns, header_bbox=header_bbox)


def detect_rows(
    table: Image.Image | Path | str,
    threshold: float = DEFAULT_STRUCTURE_THRESHOLD,
    data_only: bool = True,
) -> list[RowBox]:
    """Convenience wrapper around detect_structure that returns just rows.

    If `data_only` (default), drops rows flagged as column header.
    """
    struct = detect_structure(table, threshold=threshold)
    if data_only:
        return [r for r in struct.rows if not r.is_header]
    return struct.rows
