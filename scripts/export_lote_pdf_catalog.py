"""Extract title/year/abstract/venue/DOI from PDFs in escrita/lote N and export CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZOTERO_CSV = ROOT / "escrita" / "escrita_consolidado.csv"

YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", re.I)
URL_RE = re.compile(r"https?://[^\s\])>\"']+", re.I)
FILENAME_RE = re.compile(
    r"^(?P<authors>.+?)\s*-\s*(?:(?P<year>\d{4})\s*-\s*)?(?P<title>.+?)\.pdf$",
    re.IGNORECASE,
)
ABSTRACT_HEADERS = (
    r"abstract",
    r"resumo",
    r"summary",
    r"résumé",
    r"resumen",
    r"background\s+and\s+aims?",
)
VENUE_NOISE = re.compile(
    r"^(computing methodologies|applied computing|document management|natural language processing|neural networks).*$",
    re.I,
)
BAD_META_TITLES = re.compile(
    r"^(untitled|microsoft word|template|paper title|title|document|research article|ieee paper template)(\b|\s*\(|$)",
    re.I,
)

MANUAL_ABSTRACTS: dict[str, str] = {
    "Semiadversarial Data Augmentation": (
        "Rapidly increasing adoption of electronic health record (EHR) systems has caused "
        "automated medical specialty classification to become an important research field. "
        "Medical specialty classification not only improves EHR system retrieval efficiency "
        "and helps general practitioners identify urgent patient issues but also is useful "
        "in studying the practice and validity of clinical referral patterns. However, "
        "currently available medical note data are imbalanced and insufficient. In addition, "
        "medical specialty classification is a multicategory problem, and it is not easy to "
        "remove sensitive information from numerous medical notes and tag them. To solve "
        "those problems, we propose a data augmentation method based on adversarial attacks. "
        "The semiadversarial examples generated during the dynamic process of adversarial "
        "attacking are added to the training set as augmented examples, which can effectively "
        "expand the coverage of the training data on the decision space. Besides, as nouns in "
        "medical notes are critical information, we design a classification framework "
        "incorporating probabilistic information of nouns, with confidence recalculation after "
        "the softmax layer. We validate our proposed method on an 18-class dataset with "
        "extremely unbalanced data, and comparison experiments with four benchmarks show that "
        "our method improves accuracy and F1 score to the optimal level, by an average of 14.9%."
    ),
}


def _normalize_title(value: str) -> str:
    value = unicodedata.normalize("NFKD", value or "")
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _title_ratio(a: str, b: str) -> float:
    na, nb = _normalize_title(a), _normalize_title(b)
    if not na or not nb:
        return 0.0
    if na == nb or na in nb or nb in na:
        return 1.0
    return SequenceMatcher(None, na, nb).ratio()


def _load_zotero_index() -> list[dict[str, str]]:
    if not ZOTERO_CSV.is_file():
        return []
    df = pd.read_csv(ZOTERO_CSV, dtype=str, keep_default_na=False)
    rows: list[dict[str, str]] = []
    for _, row in df.iterrows():
        rows.append(
            {
                "title": row.get("Title", ""),
                "venue": row.get("Publication Title", ""),
                "doi": row.get("DOI", "").strip(),
                "url": row.get("Url", "").strip(),
                "cluster": row.get("cluster", "").strip(),
                "item_type": row.get("Item Type", ""),
                "abstract_note": row.get("Abstract Note", "").strip(),
                "year": row.get("Publication Year", "").strip(),
            }
        )
    return rows


def _match_zotero(title: str, zotero_rows: list[dict[str, str]]) -> dict[str, str] | None:
    best: dict[str, str] | None = None
    best_score = 0.0
    for row in zotero_rows:
        score = _title_ratio(title, row["title"])
        if score > best_score:
            best_score = score
            best = row
    if best and best_score >= 0.82:
        return best
    return None


def _manual_abstract(title: str, path: Path) -> str:
    haystack = f"{title} {path.name}".lower()
    for needle, abstract in MANUAL_ABSTRACTS.items():
        if needle.lower() in haystack:
            return abstract
    return ""


def _slug_id(lote: int, rel_path: Path) -> str:
    digest = hashlib.sha1(str(rel_path).encode("utf-8")).hexdigest()[:10]
    return f"lote{lote}_{digest}"


def _parse_filename(path: Path) -> tuple[str | None, str | None]:
    match = FILENAME_RE.match(path.name)
    if not match:
        return None, None
    year = match.group("year")
    title = match.group("title").strip()
    return title or None, year


def _clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[\uf000-\uf0ff]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_year(meta: dict, text: str, filename_year: str | None) -> str:
    if filename_year:
        return filename_year
    for key in ("creationDate", "modDate"):
        value = meta.get(key) or ""
        match = YEAR_RE.search(value)
        if match:
            return match.group(0)
    head = text[:4000]
    match = YEAR_RE.search(head)
    return match.group(0) if match else ""


def _is_bad_title(title: str) -> bool:
    title = (title or "").strip()
    if len(title) < 8:
        return True
    return bool(BAD_META_TITLES.match(title))


def _extract_title_from_text_head(text: str) -> str:
    lines = [_clean_text(line) for line in text.split("\n")[:12]]
    lines = [line for line in lines if line and not re.fullmatch(r"\d+", line)]
    if not lines:
        return ""
    parts: list[str] = []
    for line in lines[:4]:
        if re.search(r"@|orcid\.org|university|department|school of", line, re.I):
            break
        if len(line) < 4:
            continue
        parts.append(line)
        joined = _clean_text(" ".join(parts))
        if len(joined) >= 40:
            return joined[:500]
    return _clean_text(" ".join(parts))[:500] if parts else ""


def _extract_title(meta: dict, filename_title: str | None, text: str) -> str:
    meta_title = (meta.get("title") or "").strip()
    if not _is_bad_title(meta_title):
        title = _clean_text(meta_title)
    elif filename_title and not _is_bad_title(filename_title):
        title = _clean_text(filename_title)
    else:
        text_title = _extract_title_from_text_head(text)
        title = text_title if text_title and not _is_bad_title(text_title) else _clean_text(filename_title or meta_title)

    if filename_title and not _is_bad_title(filename_title):
        if _title_ratio(title, filename_title) < 0.5:
            title = _clean_text(filename_title)
    return title


def _extract_abstract(text: str) -> str:
    normalized = text.replace("\r", "\n")
    normalized = re.sub(r"[\uf000-\uf0ff]", "", normalized)
    header_pattern = "|".join(ABSTRACT_HEADERS)
    pattern = re.compile(
        rf"(?is)\b({header_pattern})\b\s*[:\-]?\s*(.+?)(?=\n\s*(keywords|key words|index terms|introduction|1\.\s*introduction|materials and methods|methods|results)\b|\Z)",
    )
    match = pattern.search(normalized)
    if match:
        body = _clean_text(match.group(2))
        if len(body) >= 80:
            return body[:4000]

    lines = normalized.split("\n")
    for idx, line in enumerate(lines):
        if re.fullmatch(r"\s*abstract\s*", line, flags=re.I):
            chunk = "\n".join(lines[idx + 1 : idx + 25])
            body = _clean_text(chunk)
            if len(body) >= 80:
                return body[:4000]
    return ""


def _extract_doi_from_text(text: str) -> str:
    matches = DOI_RE.findall(text[:12000])
    if not matches:
        return ""
    unique = []
    for doi in matches:
        doi = doi.rstrip(".,;)")
        if doi not in unique:
            unique.append(doi)
    return unique[0]


def _extract_urls(text: str) -> list[str]:
    urls = []
    for url in URL_RE.findall(text[:12000]):
        url = url.rstrip(".,;)")
        if "creativecommons.org" in url.lower():
            continue
        if url not in urls:
            urls.append(url)
    return urls


def _extract_venue_from_meta_subject(subject: str) -> str:
    subject = _clean_text(subject)
    if not subject:
        return ""
    if VENUE_NOISE.match(subject):
        return ""
    if "doi:" in subject.lower():
        subject = re.split(r"\bdoi:\s*", subject, flags=re.I)[0].strip(" ,.")
    if "http" in subject.lower():
        subject = re.split(r"https?://", subject, flags=re.I)[0].strip(" ,.")
    if len(subject) >= 8:
        return subject[:300]
    return ""


def _extract_venue_from_text(text: str) -> str:
    lines = [_clean_text(line) for line in text.split("\n")[:35]]
    for line in lines:
        if re.search(r"\b(international conference|proceedings of|journal of|transactions on)\b", line, re.I):
            if 12 <= len(line) <= 220:
                return line
    return ""


def _is_weak_venue(venue: str) -> bool:
    venue = (venue or "").strip()
    if not venue:
        return True
    if len(venue) < 8:
        return True
    if " " not in venue and venue.islower():
        return True
    return False


def _doi_to_url(doi: str) -> str:
    if not doi:
        return ""
    return f"https://doi.org/{doi}"


def _merge_field(pdf_value: str, zotero_value: str) -> tuple[str, str]:
    pdf_value = (pdf_value or "").strip()
    zotero_value = (zotero_value or "").strip()
    if pdf_value and zotero_value:
        if _normalize_title(pdf_value) == _normalize_title(zotero_value) or pdf_value == zotero_value:
            return pdf_value, "pdf+zotero"
        return zotero_value, "zotero"
    if pdf_value:
        return pdf_value, "pdf"
    if zotero_value:
        return zotero_value, "zotero"
    return "", ""


def _read_pdf(path: Path) -> tuple[dict, str]:
    doc = fitz.open(path)
    try:
        meta = doc.metadata or {}
        pages = min(5, len(doc))
        text = "\n".join(doc[i].get_text() for i in range(pages))
        return meta, _clean_text(text)
    finally:
        doc.close()


def export_lote_catalog(lote: int) -> Path:
    lote_dir = ROOT / "escrita" / f"lote {lote}"
    out_csv = lote_dir / f"lote{lote}_papers_catalog.csv"

    if not lote_dir.is_dir():
        raise SystemExit(f"Directory not found: {lote_dir}")

    zotero_rows = _load_zotero_index()
    rows: list[dict[str, str]] = []

    for pdf_path in sorted(lote_dir.rglob("*.pdf")):
        rel = pdf_path.relative_to(lote_dir)
        filename_title, filename_year = _parse_filename(pdf_path)
        meta, text = _read_pdf(pdf_path)
        title = _extract_title(meta, filename_title, text)
        year = _extract_year(meta, text, filename_year)

        if meta.get("title") and not _is_bad_title(meta.get("title", "")):
            pdf_content_title = meta.get("title", "").strip()
        else:
            pdf_content_title = _extract_title_from_text_head(text)
        content_mismatch = bool(
            filename_title
            and not _is_bad_title(filename_title)
            and meta.get("title")
            and not _is_bad_title(meta.get("title", ""))
            and _title_ratio(filename_title, meta.get("title", "")) < 0.5
        )

        zotero = _match_zotero(title, zotero_rows)
        if not zotero and filename_title and filename_title != title:
            zotero = _match_zotero(filename_title, zotero_rows)
        zotero = zotero or {}

        abstract = _manual_abstract(title, pdf_path) or _extract_abstract(text)
        if content_mismatch and zotero.get("abstract_note"):
            abstract = zotero["abstract_note"]

        pdf_doi = "" if content_mismatch else _extract_doi_from_text(text)
        if not pdf_doi and not content_mismatch:
            pdf_doi = _extract_doi_from_text(meta.get("subject", ""))
        pdf_urls = [] if content_mismatch else _extract_urls(text)
        pdf_url = ""
        for url in pdf_urls:
            if "doi.org" in url.lower() or "ssrn.com" in url.lower() or "jmir.org" in url.lower():
                pdf_url = url
                break
        if not pdf_url:
            pdf_url = pdf_urls[0] if pdf_urls else _doi_to_url(pdf_doi)

        pdf_venue = "" if content_mismatch else _extract_venue_from_meta_subject(meta.get("subject", ""))
        if not pdf_venue and not content_mismatch:
            pdf_venue = _extract_venue_from_text(text)

        if not year and zotero.get("year"):
            year = zotero["year"]
        cluster = rel.parts[0] if len(rel.parts) > 1 else zotero.get("cluster", "")
        venue, venue_src = _merge_field(pdf_venue, zotero.get("venue", ""))
        if _is_weak_venue(venue):
            venue = pdf_venue if pdf_venue else ""
            venue_src = "pdf" if pdf_venue else ""
        if not venue and zotero.get("item_type") == "preprint":
            venue = "arXiv"
            venue_src = venue_src or "zotero"
        doi, doi_src = _merge_field(pdf_doi, zotero.get("doi", ""))
        url, url_src = _merge_field(pdf_url, zotero.get("url", ""))
        if not url and doi:
            url = _doi_to_url(doi)
            url_src = doi_src or "doi"

        rows.append(
            {
                "id": _slug_id(lote, rel),
                "title": title,
                "year": year,
                "cluster": cluster,
                "venue": venue,
                "doi": doi,
                "url": url,
                "venue_source": venue_src,
                "doi_source": doi_src,
                "url_source": url_src,
                "abstract": abstract,
            }
        )

    fieldnames = [
        "id",
        "title",
        "year",
        "cluster",
        "venue",
        "doi",
        "url",
        "venue_source",
        "doi_source",
        "url_source",
        "abstract",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)

    print(
        {
            "lote": lote,
            "output": str(out_csv.relative_to(ROOT)),
            "papers": len(rows),
            "with_abstract": sum(1 for row in rows if row["abstract"]),
            "with_doi": sum(1 for row in rows if row["doi"]),
            "with_url": sum(1 for row in rows if row["url"]),
            "with_venue": sum(1 for row in rows if row["venue"]),
            "with_cluster": sum(1 for row in rows if row["cluster"]),
            "doi_from_pdf": sum(1 for row in rows if row["doi_source"] in {"pdf", "pdf+zotero"}),
            "doi_from_zotero": sum(1 for row in rows if "zotero" in row["doi_source"]),
            "venue_from_zotero": sum(1 for row in rows if "zotero" in row["venue_source"]),
        }
    )
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PDF catalog for escrita/lote N")
    parser.add_argument(
        "--lote",
        type=int,
        default=1,
        help="Lote number (folder: escrita/lote N). Default: 1",
    )
    args = parser.parse_args()
    export_lote_catalog(args.lote)


if __name__ == "__main__":
    main()
