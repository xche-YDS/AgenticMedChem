"""PDF loader — renders pages to PNG (pymupdf) and extracts text (pdfplumber).

Usage:
    paper = load_paper(Path("paper.pdf"), work_dir=Path("work/paper_x"))
    paper.page_text(4)           # 1-indexed page text
    paper.page_image(4, dpi=400) # renders on demand, cached in work_dir

The work_dir holds rendered PNGs so they're addressable by @filename in
subsequent vision calls. We keep files on disk because the Claude CLI
needs file paths, not bytes.

**OCR fallback** (`EXTRACTOR_OCR=1`, default on): when a page has no text
layer (common for patent-office PDFs), we render the page to a PNG and
call the `tesseract` binary as a subprocess. Subprocess calls give us
true thread parallelism (leptonica isn't thread-safe inside one process).
Each OCR result lands in `work_dir/text/{stem}_p{NN}.txt` so subsequent
loads of the same patent skip the work entirely.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # pymupdf

logger = logging.getLogger(__name__)

DEFAULT_DPI = 400  # required for R-group legibility; see EXPLORATION.md §4

# OCR controls. Turn off by setting EXTRACTOR_OCR=0.
_OCR_ENABLED = os.environ.get("EXTRACTOR_OCR", "1") == "1"
_OCR_MIN_CHARS = 20      # pages with fewer chars than this trigger OCR
_OCR_DPI = 300           # 300 is plenty for English; 600 is slow + diminishing returns
# Default tesseract language(s). Override globally with EXTRACTOR_OCR_LANG
# (e.g. "chi_sim+eng" for Chinese patents) or per-paper via load_paper(ocr_lang=).
_OCR_LANGUAGE = os.environ.get("EXTRACTOR_OCR_LANG", "eng")


def _find_tessdata() -> str | None:
    """Locate Tesseract's tessdata directory. Tries env, conda envs, brew."""
    env = os.environ.get("TESSDATA_PREFIX")
    if env and Path(env).is_dir() and (Path(env) / "eng.traineddata").exists():
        return env
    candidates: list[Path] = []
    # Dedicated conda env (we ship the install under `ocr`)
    for base in (
        Path.home() / "opt" / "anaconda3" / "envs" / "ocr",
        Path.home() / "anaconda3" / "envs" / "ocr",
        Path.home() / "miniconda3" / "envs" / "ocr",
    ):
        candidates.append(base / "share" / "tessdata")
    # Conda base envs
    for base in (
        Path.home() / "opt" / "anaconda3",
        Path.home() / "anaconda3",
        Path.home() / "miniconda3",
    ):
        candidates.append(base / "share" / "tessdata")
    # Homebrew
    candidates += [
        Path("/opt/homebrew/share/tessdata"),
        Path("/usr/local/share/tessdata"),
    ]
    for c in candidates:
        if c.is_dir() and (c / "eng.traineddata").exists():
            return str(c)
    # Last resort: walk through PATH for `tesseract` and infer its sibling
    tess = shutil.which("tesseract")
    if tess:
        prefix = Path(tess).resolve().parent.parent
        c = prefix / "share" / "tessdata"
        if c.is_dir() and (c / "eng.traineddata").exists():
            return str(c)
    return None


_TESSDATA: str | None = _find_tessdata() if _OCR_ENABLED else None


def _find_tesseract_bin() -> str | None:
    """Locate the tesseract binary. Mirrors _find_tessdata's search order."""
    candidates = [
        Path.home() / "opt" / "anaconda3" / "envs" / "ocr" / "bin" / "tesseract",
        Path.home() / "anaconda3" / "envs" / "ocr" / "bin" / "tesseract",
        Path.home() / "miniconda3" / "envs" / "ocr" / "bin" / "tesseract",
        Path("/opt/homebrew/bin/tesseract"),
        Path("/usr/local/bin/tesseract"),
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return shutil.which("tesseract")


_TESSERACT_BIN: str | None = _find_tesseract_bin() if _OCR_ENABLED else None


@dataclass
class Paper:
    pdf_path: Path
    work_dir: Path
    n_pages: int
    _fitz_doc: "fitz.Document" = field(repr=False)
    _text_cache: dict[int, str] = field(default_factory=dict, repr=False)
    ocr_lang: str = _OCR_LANGUAGE  # tesseract -l value; CN patents use 'chi_sim+eng'

    @property
    def filename(self) -> str:
        return self.pdf_path.name

    @property
    def stem(self) -> str:
        return self.pdf_path.stem

    def page_text(self, page_num: int) -> str:
        """1-indexed text extraction via pymupdf's built-in extractor.

        Falls back to Tesseract OCR when the page has no text layer (common
        on patent-office PDFs). On-disk cache under
        `work_dir/text/{stem}_p{NN}.txt` so re-runs skip the OCR.
        Controlled by `EXTRACTOR_OCR=1` (default).
        """
        if page_num in self._text_cache:
            return self._text_cache[page_num]
        if not 1 <= page_num <= self.n_pages:
            raise ValueError(f"page {page_num} out of range [1,{self.n_pages}]")

        # On-disk text cache for OCR'd pages
        text_dir = self.work_dir / "text"
        cache_file = text_dir / f"{self.stem}_p{page_num:03d}.txt"
        if cache_file.exists():
            text = cache_file.read_text()
            self._text_cache[page_num] = text
            return text

        page = self._fitz_doc[page_num - 1]
        text = page.get_text()
        ran_ocr = False
        if (
            _OCR_ENABLED
            and _TESSERACT_BIN is not None
            and _TESSDATA is not None
            and len(text.strip()) < _OCR_MIN_CHARS
        ):
            try:
                # Render this page to a PNG at OCR DPI (cached in
                # work_dir as `{stem}_p{NN}_dpi{DPI}.png` by page_image)
                png = self.page_image(page_num, dpi=_OCR_DPI)
                env = dict(os.environ)
                env["TESSDATA_PREFIX"] = _TESSDATA
                r = subprocess.run(
                    [_TESSERACT_BIN, str(png), "stdout", "-l", self.ocr_lang],
                    capture_output=True, text=True, env=env, timeout=180,
                )
                if r.returncode == 0 and len(r.stdout.strip()) > len(text.strip()):
                    text = r.stdout
                    ran_ocr = True
                elif r.returncode != 0:
                    logger.warning(
                        "tesseract exit %d on p%d: %s",
                        r.returncode, page_num, r.stderr[:200],
                    )
            except subprocess.TimeoutExpired:
                logger.warning("tesseract timeout on p%d", page_num)
            except Exception as e:
                logger.warning("OCR failed on p%d: %s", page_num, e)

        self._text_cache[page_num] = text
        if ran_ocr:
            text_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(text)
        return text

    def full_text(self) -> str:
        return "\n\n".join(self.page_text(p) for p in range(1, self.n_pages + 1))

    def page_image(self, page_num: int, dpi: int = DEFAULT_DPI) -> Path:
        """Render and cache page to PNG. Returns the PNG path.

        Filename pattern: {stem}_p{NN}_dpi{DPI}.png
        Re-used across calls when the file already exists.
        """
        if not 1 <= page_num <= self.n_pages:
            raise ValueError(f"page {page_num} out of range [1,{self.n_pages}]")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        out = self.work_dir / f"{self.stem}_p{page_num:02d}_dpi{dpi}.png"
        if out.exists():
            return out
        pix = self._fitz_doc[page_num - 1].get_pixmap(dpi=dpi)
        pix.save(str(out))
        logger.info("rendered %s (%dx%d)", out.name, pix.width, pix.height)
        return out

    def crop_image(
        self,
        page_num: int,
        bbox: tuple[float, float, float, float],
        dpi: int = DEFAULT_DPI,
        tag: str = "crop",
    ) -> Path:
        """Render a cropped region. bbox is (x0, y0, x1, y1) in PDF points.

        Cropping keeps DPI high while slashing pixel count — essential to
        get SAR table calls under 60s without sacrificing R-group legibility.
        """
        if not 1 <= page_num <= self.n_pages:
            raise ValueError(f"page {page_num} out of range [1,{self.n_pages}]")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        bbox_tag = f"{int(bbox[0])}_{int(bbox[1])}_{int(bbox[2])}_{int(bbox[3])}"
        out = self.work_dir / f"{self.stem}_p{page_num:02d}_{tag}_{bbox_tag}_dpi{dpi}.png"
        if out.exists():
            return out
        rect = fitz.Rect(*bbox)
        pix = self._fitz_doc[page_num - 1].get_pixmap(dpi=dpi, clip=rect)
        pix.save(str(out))
        logger.info("cropped %s (%dx%d)", out.name, pix.width, pix.height)
        return out

    def close(self) -> None:
        self._fitz_doc.close()


def load_paper(
    pdf_path: Path, work_dir: Path, *, ocr_lang: str | None = None
) -> Paper:
    pdf_path = Path(pdf_path).resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)
    doc = fitz.open(str(pdf_path))
    return Paper(
        pdf_path=pdf_path,
        work_dir=Path(work_dir).resolve(),
        n_pages=len(doc),
        _fitz_doc=doc,
        ocr_lang=ocr_lang or _OCR_LANGUAGE,
    )
