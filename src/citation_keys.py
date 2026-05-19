"""
citation_keys.py — Generate APA-style citation keys from paper metadata.

Format rules:
  - 1 author:  Bender2021
  - 2 authors: BenderGebru2021
  - 3+ authors: BenderEtAl2021
  - Collisions get lowercase suffix: Smith2024a, Smith2024b (alphabetical by title)
  - Missing year falls back to ND (no date): BenderEtAlND
  - Missing authors falls back to UnknownYYYY

Year parsing: Zotero's 'date' field is free-text. Extract the first 4-digit
year between 1900 and 2099 anywhere in the string. Falls back to ND if no
valid year is found.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv

load_dotenv()

_YEAR_RE = re.compile(r"(19|20)\d{2}")


def _clean_name(name: str) -> str:
    """Strip accents, keep ASCII letters only, capitalize first letter."""
    if not name:
        return ""
    norm = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    letters = re.sub(r"[^A-Za-z]", "", norm)
    return letters.capitalize() if letters else ""


def _last_name(author: str) -> str:
    """Pull the last whitespace-separated token as the surname."""
    if not author:
        return ""
    parts = author.strip().split()
    if not parts:
        return ""
    return _clean_name(parts[-1])


def _parse_year(date_str: str) -> str:
    """Extract a 4-digit year from a free-form Zotero date string, or 'ND' if none."""
    if not date_str:
        return "ND"
    m = _YEAR_RE.search(str(date_str))
    return m.group(0) if m else "ND"


def base_key(authors: list[str], year_str: str) -> str:
    """Build the base APA key (no collision suffix)."""
    clean_authors = [_last_name(a) for a in authors if _last_name(a)]
    y = _parse_year(year_str)

    if not clean_authors:
        return f"Unknown{y}"
    if len(clean_authors) == 1:
        return f"{clean_authors[0]}{y}"
    if len(clean_authors) == 2:
        return f"{clean_authors[0]}{clean_authors[1]}{y}"
    return f"{clean_authors[0]}EtAl{y}"


def build_key_map(records: Iterable[dict]) -> dict[str, dict[str, str]]:
    """Given paper metadata records, produce bidirectional APA<->Zotero key map."""
    candidates: list[tuple[str, str, str]] = []  # (zot_key, base_key, title)
    for r in records:
        zk = r.get("zotero_key")
        if not zk:
            continue
        bk = base_key(r.get("authors") or [], r.get("year") or "")
        candidates.append((zk, bk, r.get("title") or ""))

    groups: dict[str, list[tuple[str, str]]] = {}
    for zk, bk, title in candidates:
        groups.setdefault(bk, []).append((zk, title))

    apa_to_zot: dict[str, str] = {}
    zot_to_apa: dict[str, str] = {}

    for bk, items in groups.items():
        if len(items) == 1:
            zk, _ = items[0]
            apa_to_zot[bk] = zk
            zot_to_apa[zk] = bk
        else:
            for i, (zk, _title) in enumerate(sorted(items, key=lambda x: (x[1] or "").lower())):
                suffix = chr(ord("a") + i) if i < 26 else f"x{i}"
                apa = f"{bk}{suffix}"
                apa_to_zot[apa] = zk
                zot_to_apa[zk] = apa

    return {"apa_to_zot": apa_to_zot, "zot_to_apa": zot_to_apa}


def write_key_map() -> Path:
    meta_path = Path(os.environ.get("META_PATH", "./data/meta.json"))
    records = json.loads(meta_path.read_text())
    mapping = build_key_map(records)
    out_path = Path("./data/key_map.json")
    out_path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False))
    print(f"Wrote {len(mapping['apa_to_zot'])} APA keys to {out_path}")
    return out_path


def load_key_map() -> dict[str, dict[str, str]]:
    p = Path("./data/key_map.json")
    if not p.exists():
        return {"apa_to_zot": {}, "zot_to_apa": {}}
    return json.loads(p.read_text())


def zot_to_apa(zot_key: str, key_map: dict | None = None) -> str:
    km = key_map or load_key_map()
    return km["zot_to_apa"].get(zot_key, zot_key)


def apa_to_zot(apa_key: str, key_map: dict | None = None) -> str:
    km = key_map or load_key_map()
    return km["apa_to_zot"].get(apa_key, apa_key)


if __name__ == "__main__":
    p = write_key_map()
    km = load_key_map()
    print("\nSample mappings:")
    for apa, zot in list(km["apa_to_zot"].items())[:15]:
        print(f"  {apa:30s} -> {zot}")
