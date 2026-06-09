"""Watchlist config — load + validate watchlist.yaml.

The watchlist is fully user-editable; adding a competitor/target/chemotype
is a one-line yaml edit, no code change.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "intel" / "watchlist.yaml"


class WatchlistError(ValueError):
    pass


@dataclass
class Watchlist:
    competitors: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    chemotypes: list[str] = field(default_factory=list)
    cpc_codes: list[str] = field(default_factory=list)
    jurisdictions: list[str] = field(default_factory=lambda: ["WO", "US"])
    lookback_days: int = 180
    max_extract_per_run: int = 25
    since_year: int = 2015          # historical-bootstrap floor (priority year)

    def terms(self) -> list[tuple[str, str]]:
        """Flatten to (term, kind) pairs in crawl order:
        competitors first (most specific), then targets, then chemotypes.
        """
        out: list[tuple[str, str]] = []
        out += [(c, "competitor") for c in self.competitors]
        out += [(t, "target") for t in self.targets]
        out += [(x, "chemotype") for x in self.chemotypes]
        return out

    @property
    def chemotype_query(self) -> str:
        """OR-joined chemotype phrase used to narrow competitor searches.
        Quoted so multi-word phrases stay intact in Google's query parser.
        """
        if not self.chemotypes:
            return ""
        return " OR ".join(f'"{c}"' for c in self.chemotypes)


def _as_str_list(v, field_name: str) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise WatchlistError(f"`{field_name}` must be a list of strings")
    # dedupe preserving order, strip blanks
    seen: set[str] = set()
    out: list[str] = []
    for x in v:
        s = x.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_watchlist(path: str | Path | None = None) -> Watchlist:
    """Parse + validate the watchlist yaml. Raises WatchlistError on a
    malformed file.
    """
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise WatchlistError(f"watchlist not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as e:
        raise WatchlistError(f"invalid YAML in {p}: {e}") from e
    if not isinstance(raw, dict):
        raise WatchlistError(f"{p} must be a YAML mapping at the top level")

    competitors = _as_str_list(raw.get("competitors"), "competitors")
    targets = _as_str_list(raw.get("targets"), "targets")
    chemotypes = _as_str_list(raw.get("chemotypes"), "chemotypes")
    if not (competitors or targets or chemotypes):
        raise WatchlistError(
            "watchlist must define at least one of "
            "competitors / targets / chemotypes"
        )
    cpc = _as_str_list(raw.get("cpc_codes"), "cpc_codes")
    juris = _as_str_list(raw.get("jurisdictions"), "jurisdictions") or ["WO", "US"]
    juris = [j.upper() for j in juris]

    lookback = raw.get("lookback_days", 180)
    max_extract = raw.get("max_extract_per_run", 25)
    since_year = raw.get("since_year", 2015)
    if not isinstance(lookback, int) or lookback <= 0:
        raise WatchlistError("`lookback_days` must be a positive integer")
    if not isinstance(max_extract, int) or max_extract < 0:
        raise WatchlistError("`max_extract_per_run` must be a non-negative integer")
    this_year = _dt.date.today().year
    if not isinstance(since_year, int) or not (1990 <= since_year <= this_year):
        raise WatchlistError(
            f"`since_year` must be an int in 1990..{this_year}"
        )

    return Watchlist(
        competitors=competitors,
        targets=targets,
        chemotypes=chemotypes,
        cpc_codes=cpc,
        jurisdictions=juris,
        lookback_days=lookback,
        max_extract_per_run=max_extract,
        since_year=since_year,
    )
