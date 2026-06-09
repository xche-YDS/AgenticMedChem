"""Patent section finder.

Scans page text for canonical patent-section anchors and returns
{section_name: (page_start, page_end)} so vision agents can target only
the relevant pages instead of rendering 200+ pages at 400 DPI.

Anchors we look for:
  - CLAIMS         — "What is claimed is:" / "We claim:" / "Claims" / "CLAIM 1"
  - EXAMPLES       — "EXAMPLES" / "EXEMPLIFICATION" / "Example 1"
  - BIOLOGY        — "Biological Activity" / "Biological Examples" / "Assay Results"
  - DESCRIPTION    — "DETAILED DESCRIPTION" / "Detailed Description of the Invention"
  - SUMMARY        — "SUMMARY OF THE INVENTION" / "BRIEF SUMMARY"
  - BACKGROUND     — "BACKGROUND"
  - TABLES         — page mentions "Table N" with N≥1 (collected as a list)
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable

logger = logging.getLogger(__name__)

# Match at start of line (or after whitespace) so we don't catch in-prose
# uses like "in the examples below".
# Each section regex carries an English alternative (anchored at line start
# to avoid in-prose matches) plus a Chinese alternative. Chinese patent
# headers have no word boundaries / reliable line-start after OCR, so the
# CJK alternatives match anywhere. A patent is single-language; whichever
# side fires wins.
_ANCHORS = {
    "CLAIMS": re.compile(
        r"(?im)^\s*(?:what\s+is\s+claimed\s+is|we\s+claim|the\s+claims|claims)\b"
        r"|^\s*claim\s+1\b"
        r"|权\s*利\s*要\s*求"            # 权利要求 / 权利要求书 / 权利要求1
    ),
    "EXAMPLES": re.compile(
        r"(?im)^\s*(?:examples?|exemplification|exemplary\s+compounds)\b"
        r"|^\s*example\s+1\b"
        r"|实\s*施\s*例"                 # 实施例 / 实施例1
    ),
    "BIOLOGY": re.compile(
        r"(?im)^\s*(?:biological\s+(?:activity|examples?|assays?|data)|"
        r"assay\s+results?|in\s+vitro\s+(?:activity|data))\b"
        r"|生\s*物\s*(?:活性|学|测定|实施例|试验)"  # 生物活性/生物学/生物测定…
        r"|药\s*理\s*(?:活性|试验|实施例)"          # 药理活性/药理试验
        r"|活\s*性\s*(?:测定|评价|实验)"            # 活性测定/活性评价
    ),
    "DESCRIPTION": re.compile(
        r"(?im)^\s*(?:detailed\s+description|description\s+of\s+the\s+invention)\b"
        r"|具\s*体\s*实\s*施\s*方\s*式"   # 具体实施方式
        r"|发\s*明\s*详\s*述"            # 发明详述
    ),
    "SUMMARY": re.compile(
        r"(?im)^\s*(?:summary\s+of\s+the\s+invention|brief\s+summary)\b"
        r"|发\s*明\s*内\s*容"            # 发明内容
    ),
    "BACKGROUND": re.compile(
        r"(?im)^\s*background\s+(?:of\s+the\s+)?(?:invention|art)\b"
        r"|背\s*景\s*技\s*术"            # 背景技术
    ),
}

# English "Table N" or Chinese 表N / 表 N (full-width space tolerated).
_TABLE_RE = re.compile(r"(?im)\btable\s+(\d+)\b|表\s*(\d+)")


@dataclass
class SectionIndex:
    sections: dict[str, tuple[int, int]] = field(default_factory=dict)
    table_pages: dict[int, list[int]] = field(default_factory=dict)
    # Map table_number -> list of pages it appears on

    def pages_for(self, *names: str) -> list[int]:
        """Union of page ranges for the named sections, deduped & sorted."""
        out: set[int] = set()
        for n in names:
            r = self.sections.get(n)
            if r is None:
                continue
            out.update(range(r[0], r[1] + 1))
        return sorted(out)

    def table_page_list(self) -> list[int]:
        """All pages containing 'Table N' mentions, sorted."""
        out: set[int] = set()
        for pages in self.table_pages.values():
            out.update(pages)
        return sorted(out)

    def contiguous_table_groups(
        self, max_gap: int = 1
    ) -> list[tuple[int, list[int]]]:
        """Group each table number's pages into CONTIGUOUS runs.

        A multi-page Markush table is one scaffold + many continuation
        pages — so a run of consecutive pages all carrying the same
        "Table N" / "表N" is one extractable unit (scaffold read once on
        the first page, the rest reuse it). Two genuinely different
        "Table 1"s far apart in the document become separate groups
        (page gap > `max_gap`).

        Returns `[(table_number, [p0, p1, …]), …]` ordered by first page.
        """
        groups: list[tuple[int, list[int]]] = []
        for tno, pages in self.table_pages.items():
            ps = sorted(set(pages))
            if not ps:
                continue
            run = [ps[0]]
            for prev, cur in zip(ps, ps[1:]):
                if cur - prev <= max_gap:
                    run.append(cur)
                else:
                    groups.append((tno, run))
                    run = [cur]
            groups.append((tno, run))
        groups.sort(key=lambda g: g[1][0])
        return groups


def find_sections(
    page_texts: Iterable[tuple[int, str]],
    n_pages: int,
) -> SectionIndex:
    """Build a section index from (page_num, text) pairs.

    Each section's range runs from its first-anchor page to the page
    before the next section starts (or to `n_pages` if it's the last
    section). Sections appearing more than once keep only the FIRST
    occurrence — patents sometimes have re-iterations in the claims
    that would otherwise narrow the range incorrectly.
    """
    first_hits: dict[str, int] = {}
    table_pages: dict[int, list[int]] = {}

    for page_num, text in page_texts:
        if not text:
            continue
        for name, regex in _ANCHORS.items():
            if name in first_hits:
                continue
            if regex.search(text):
                first_hits[name] = page_num
        for m in _TABLE_RE.finditer(text):
            # group 1 = English "Table N", group 2 = Chinese 表N
            raw = m.group(1) or m.group(2)
            try:
                tnum = int(raw)
            except (ValueError, TypeError):
                continue
            table_pages.setdefault(tnum, []).append(page_num)

    # Build ranges
    ordered = sorted(first_hits.items(), key=lambda kv: kv[1])
    sections: dict[str, tuple[int, int]] = {}
    for i, (name, start) in enumerate(ordered):
        end = ordered[i + 1][1] - 1 if i + 1 < len(ordered) else n_pages
        end = max(end, start)
        sections[name] = (start, end)

    # Dedupe tables (one page can mention the same table number twice)
    for tnum, pages in table_pages.items():
        table_pages[tnum] = sorted(set(pages))

    logger.info(
        "sections: %s; tables: %s",
        {k: f"p{v[0]}-{v[1]}" for k, v in sections.items()},
        {f"T{k}": v for k, v in table_pages.items()} or "(none)",
    )
    return SectionIndex(sections=sections, table_pages=table_pages)
