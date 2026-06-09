"""Patent-aware loader.

Wraps `extractor.loader.load_paper` (which already handles long PDFs:
lazy text caching, on-demand 400 DPI rendering) and adds a section
index built by `sections.find_sections`.

Use this so vision agents can ask "what pages are in EXAMPLES?" without
re-scanning the whole document each time.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..loader import Paper, load_paper
from .sections import SectionIndex, find_sections

logger = logging.getLogger(__name__)


@dataclass
class PatentPaper:
    """Bundle of a `Paper` + its section index. Same interface as Paper for
    consumers that don't need sections.
    """
    paper: Paper
    sections: SectionIndex

    # Pass-through properties for convenience
    @property
    def filename(self) -> str:
        return self.paper.filename

    @property
    def n_pages(self) -> int:
        return self.paper.n_pages

    @property
    def stem(self) -> str:
        return self.paper.stem

    @property
    def work_dir(self) -> Path:
        return self.paper.work_dir

    def page_text(self, page_num: int) -> str:
        return self.paper.page_text(page_num)

    def full_text(self) -> str:
        return self.paper.full_text()

    def page_image(self, page_num: int, dpi: int = 400) -> Path:
        return self.paper.page_image(page_num, dpi=dpi)

    def crop_image(self, page_num, bbox, dpi=400, tag="crop") -> Path:
        return self.paper.crop_image(page_num, bbox, dpi=dpi, tag=tag)

    def close(self) -> None:
        self.paper.close()


def load_patent(
    pdf_path: Path,
    work_dir: Path,
    *,
    scan_workers: int = 8,
    ocr_lang: str | None = None,
) -> PatentPaper:
    """Open a patent PDF and build its section index in one shot.

    Section discovery pulls text from every page. For image-only PDFs that
    triggers Tesseract OCR per page; we parallelize across `scan_workers`
    threads since the bottleneck is the OCR subprocess (releases the GIL).
    OCR results land in the on-disk text cache, so subsequent calls are
    instant. `ocr_lang` (e.g. 'chi_sim+eng') is forwarded to the OCR
    fallback for Chinese-language patents.
    """
    paper = load_paper(pdf_path, work_dir=work_dir, ocr_lang=ocr_lang)
    logger.info(
        "scanning %d pages for section anchors (workers=%d)",
        paper.n_pages, scan_workers,
    )

    import concurrent.futures as cf
    page_texts: dict[int, str] = {}
    with cf.ThreadPoolExecutor(max_workers=scan_workers) as ex:
        for page_num, text in ex.map(
            lambda p: (p, paper.page_text(p)),
            range(1, paper.n_pages + 1),
        ):
            page_texts[page_num] = text

    pairs = ((p, page_texts[p]) for p in range(1, paper.n_pages + 1))
    idx = find_sections(pairs, n_pages=paper.n_pages)
    return PatentPaper(paper=paper, sections=idx)
