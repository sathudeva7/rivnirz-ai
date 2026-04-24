"""
Judaism Data Loader  —  Jewish Sacred Texts via Sefaria API
============================================================
Downloads Jewish texts and saves them as torah_raw.json.

Sources included (English):
  1. Torah (Pentateuch)     — Genesis, Exodus, Leviticus, Numbers, Deuteronomy
  2. Nevi'im (Prophets)    — Joshua … Malachi  (21 books)
  3. Ketuvim (Writings)    — Psalms … II Chronicles  (13 books)
  4. Pirkei Avot           — Ethics of the Fathers (6 chapters, Mishnah)

All data from Sefaria.org free API — no key required.

API endpoints:
  Texts:  https://www.sefaria.org/api/v3/texts/{Book}.{Chapter}?version=english
  Index:  https://www.sefaria.org/api/index/{Book}

Output:
  data/torah_raw.json              — all entries for chunk_and_embed
  data/sections/judaism_*.json     — per-book section files (checkpoint)
  data/checkpoint_judaism.json     — download progress checkpoint

Usage:
  python data_loader.py              # download all (resumes from checkpoint)
  python data_loader.py --reset      # wipe everything, re-download all
  python data_loader.py --remerge    # re-merge existing files, no download
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "data"
DATA_PATH       = DATA_DIR / "torah_raw.json"
SECTIONS_DIR    = DATA_DIR / "sections"
CHECKPOINT_PATH = DATA_DIR / "checkpoint_judaism.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SECTIONS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────

REQUEST_DELAY   = 1.0        # polite delay between requests
TIMEOUT         = 30
MAX_RETRIES     = 5

_session = requests.Session()
_session.headers.update({
    "User-Agent": "MultiReligiousChatbot/3.0 (educational use)",
})

# ─────────────────────────────────────────────────────────────────────────────
# Tanakh books — exact names as used by Sefaria API
# ─────────────────────────────────────────────────────────────────────────────

TORAH: dict[str, int] = {
    "Genesis": 50, "Exodus": 40, "Leviticus": 27, "Numbers": 36,
    "Deuteronomy": 34,
}

NEVIIM: dict[str, int] = {
    "Joshua": 24, "Judges": 21,
    "I Samuel": 31, "II Samuel": 24,
    "I Kings": 22, "II Kings": 25,
    "Isaiah": 66, "Jeremiah": 52, "Ezekiel": 48,
    "Hosea": 14, "Joel": 4, "Amos": 9, "Obadiah": 1, "Jonah": 4,
    "Micah": 7, "Nahum": 3, "Habakkuk": 3, "Zephaniah": 3,
    "Haggai": 2, "Zechariah": 14, "Malachi": 3,
}

KETUVIM: dict[str, int] = {
    "Psalms": 150, "Proverbs": 31, "Job": 42,
    "Song of Songs": 8, "Ruth": 4, "Lamentations": 5,
    "Ecclesiastes": 12, "Esther": 10, "Daniel": 12,
    "Ezra": 10, "Nehemiah": 13,
    "I Chronicles": 29, "II Chronicles": 36,
}

# Pirkei Avot — Ethics of the Fathers (Mishnah)
MISHNAH: dict[str, int] = {
    "Pirkei Avot": 6,
}

ALL_BOOKS: dict[str, int] = {**TORAH, **NEVIIM, **KETUVIM, **MISHNAH}

CATEGORY_MAP: dict[str, str] = {
    **{book: "Torah" for book in TORAH},
    **{book: "Nevi'im (Prophets)" for book in NEVIIM},
    **{book: "Ketuvim (Writings)" for book in KETUVIM},
    **{book: "Mishnah" for book in MISHNAH},
}

# Sefaria API uses underscores for spaces in book names
def _api_book_name(book: str) -> str:
    return book.replace(" ", "_")

# ─────────────────────────────────────────────────────────────────────────────
# HTTP helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_replace(src: str, dst: str):
    src_p, dst_p = Path(src), Path(dst)
    try:
        src_p.replace(dst_p)
        return
    except PermissionError:
        pass
    try:
        if dst_p.exists():
            dst_p.unlink()
        src_p.rename(dst_p)
        return
    except OSError:
        pass
    try:
        dst_p.write_bytes(src_p.read_bytes())
        src_p.unlink(missing_ok=True)
    except Exception as exc:
        tqdm.write(f"  [warn] _safe_replace failed ({src} -> {dst}): {exc}")


def _get_json(url: str) -> dict | None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = _session.get(url, timeout=TIMEOUT)
            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", 0)) or min(15 * attempt, 120)
                tqdm.write(f"  [429] rate-limited, waiting {wait}s (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            time.sleep(REQUEST_DELAY)
            try:
                return resp.json()
            except Exception:
                return None
        except requests.exceptions.Timeout:
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
        except requests.exceptions.ConnectionError as exc:
            tqdm.write(f"  [connection-error] {exc}")
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
        except requests.exceptions.HTTPError as exc:
            code = exc.response.status_code
            if 500 <= code < 600 and attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
            else:
                return None
        except Exception as exc:
            tqdm.write(f"  [error] {type(exc).__name__}: {exc}")
            return None
    return None

# ─────────────────────────────────────────────────────────────────────────────
# HTML stripping — Sefaria returns text with <i>, <sup>, <b> tags
# ─────────────────────────────────────────────────────────────────────────────

_FOOTNOTE_RE = re.compile(r'<sup[^>]*class="footnote-marker"[^>]*>.*?</sup>', re.DOTALL)
_FOOTNOTE_BODY_RE = re.compile(r'<i[^>]*class="footnote"[^>]*>.*?</i>', re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE = re.compile(r"\s+")


def _strip_html(text: str) -> str:
    """Remove footnotes, HTML tags, and normalize whitespace."""
    # Remove footnote markers and footnote bodies first
    text = _FOOTNOTE_RE.sub("", text)
    text = _FOOTNOTE_BODY_RE.sub("", text)
    # Strip remaining HTML tags
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text)
    return text.strip()

# ─────────────────────────────────────────────────────────────────────────────
# Sefaria text fetcher
# ─────────────────────────────────────────────────────────────────────────────

def fetch_chapter_en(book: str, chapter: int) -> list[str]:
    """
    Fetch a single chapter from Sefaria API v3 and return a list of
    verse strings: ["1 In the beginning...", "2 And the earth was...", ...]
    """
    api_name = _api_book_name(book)
    url = f"https://www.sefaria.org/api/v3/texts/{api_name}.{chapter}?version=english"
    data = _get_json(url)
    if not data:
        return []

    # Extract text from the first English version in "versions" array
    versions = data.get("versions", [])
    text_array = None
    for ver in versions:
        if ver.get("language") == "en" and ver.get("text"):
            text_array = ver["text"]
            break

    if not text_array:
        return []

    verses = []
    for i, verse_text in enumerate(text_array, start=1):
        if not verse_text:
            continue
        # verse_text can be a string or a list (for complex texts)
        if isinstance(verse_text, list):
            # Flatten nested lists (e.g., Pirkei Avot)
            verse_text = " ".join(
                _strip_html(v) for v in verse_text if isinstance(v, str) and v.strip()
            )
        else:
            verse_text = _strip_html(verse_text)

        verse_text = verse_text.strip()
        if verse_text:
            verses.append(f"{i} {verse_text}")

    return verses

# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint & section I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_checkpoint() -> tuple[set[str], dict]:
    if not CHECKPOINT_PATH.exists():
        return set(), {}
    try:
        cp = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        return set(cp.get("completed", [])), cp.get("stats", {})
    except Exception:
        return set(), {}


def save_checkpoint(completed: set[str], stats: dict):
    tmp = str(CHECKPOINT_PATH) + ".tmp"
    Path(tmp).write_text(
        json.dumps({"completed": sorted(completed), "stats": stats},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _safe_replace(tmp, str(CHECKPOINT_PATH))


def _section_path(book: str) -> Path:
    safe_name = book.replace(" ", "_")
    return SECTIONS_DIR / f"judaism_{safe_name}_en.json"


def load_section(book: str) -> list[str]:
    p = _section_path(book)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def save_section(book: str, verses: list[str]):
    p = _section_path(book)
    tmp = str(p) + ".tmp"
    Path(tmp).write_text(
        json.dumps(verses, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _safe_replace(tmp, str(p))

# ─────────────────────────────────────────────────────────────────────────────
# Merge all sections into torah_raw.json
# ─────────────────────────────────────────────────────────────────────────────

def merge_sections() -> list[dict]:
    """Merge all section files into torah_raw.json."""
    all_texts: list[dict] = []
    for book in ALL_BOOKS:
        p = _section_path(book)
        if not p.exists():
            continue
        try:
            verses = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for verse in verses:
            all_texts.append({
                "text":     verse,
                "section":  book,
                "category": CATEGORY_MAP.get(book, "Unknown"),
                "language": "en",
            })

    tmp = str(DATA_PATH) + ".tmp"
    Path(tmp).write_text(
        json.dumps(all_texts, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _safe_replace(tmp, str(DATA_PATH))
    return all_texts

# ─────────────────────────────────────────────────────────────────────────────
# Download pipeline
# ─────────────────────────────────────────────────────────────────────────────

def _download_english(completed: set[str], stats: dict):
    print(f"\n{'═' * 60}")
    print("  Downloading Jewish Texts (English) via Sefaria API")
    print(f"{'═' * 60}")

    for book, num_chapters in tqdm(ALL_BOOKS.items(), desc="Books (EN)", unit="book"):
        category    = CATEGORY_MAP[book]
        book_verses = load_section(book)
        prev        = stats.get(f"{book}:en", {"ok": 0, "warn": 0, "verses": 0})
        ok, warn    = prev.get("ok", 0), prev.get("warn", 0)

        pending = [ch for ch in range(1, num_chapters + 1)
                   if f"{book}:{ch}:en" not in completed]

        if not pending:
            tqdm.write(f"  ✓ {book} ({category}) — already complete")
            continue

        tqdm.write(f"\n── {book}  [{category}]  {num_chapters} chapters")

        for chapter in pending:
            key    = f"{book}:{chapter}:en"
            verses = fetch_chapter_en(book, chapter)
            if verses:
                book_verses.extend(verses)
                ok += 1
            else:
                tqdm.write(f"  [warn] empty: {book} ch{chapter}")
                warn += 1

            completed.add(key)
            stats[f"{book}:en"] = {"ok": ok, "warn": warn, "verses": len(book_verses)}
            save_checkpoint(completed, stats)

        save_section(book, book_verses)
        tqdm.write(f"  → {len(book_verses)} verses saved")


def download_jewish_texts() -> list[dict]:
    """Main entry point — download all texts, resume from checkpoint."""
    completed, stats = load_checkpoint()

    _download_english(completed, stats)

    print(f"\n  Merging all sections → {DATA_PATH} …")
    all_texts = merge_sections()

    # Print summary per category
    print(f"\n{'═' * 60}")
    print("  DOWNLOAD COMPLETE")
    for cat in ["Torah", "Nevi'im (Prophets)", "Ketuvim (Writings)", "Mishnah"]:
        count = sum(1 for t in all_texts if t["category"] == cat)
        print(f"  {cat}: {count:,} verses")
    print(f"  Total:  {len(all_texts):,} entries")
    print(f"  Output: {DATA_PATH}")
    print(f"{'═' * 60}")
    return all_texts


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Judaism Data Loader")
    parser.add_argument("--reset", action="store_true",
                        help="Wipe all data and re-download from scratch")
    parser.add_argument("--remerge", action="store_true",
                        help="Re-merge existing section files without downloading")
    args = parser.parse_args()

    if args.reset:
        print("  Resetting all Judaism data…")
        if CHECKPOINT_PATH.exists():
            CHECKPOINT_PATH.unlink()
        for p in SECTIONS_DIR.glob("judaism_*.json"):
            p.unlink(missing_ok=True)
        if DATA_PATH.exists():
            DATA_PATH.unlink()
        print("  ✓ Reset complete. Re-downloading…\n")

    if args.remerge:
        print("  Re-merging existing section files…")
        all_texts = merge_sections()
        print(f"  ✓ Merged {len(all_texts):,} entries → {DATA_PATH}")
        return

    download_jewish_texts()


if __name__ == "__main__":
    main()
