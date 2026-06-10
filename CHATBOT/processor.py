"""
Converts raw scraped pages into overlapping text chunks for embedding.

Usage:
    python processor.py
Inputs:
    data/raw/scraped_pages.json
Outputs:
    data/chunks.json
"""

import json
import logging
import os
import re

from utils import configure_utf8

configure_utf8()

logger = logging.getLogger(__name__)

RAW_FILE = os.path.join("data", "raw", "scraped_pages.json")
CHUNKS_FILE = os.path.join("data", "chunks.json")

CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 60


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def _trim_to_overlap(parts: list[str], overlap_tokens: int) -> tuple[list[str], int]:
    kept: list[str] = []
    total = 0
    for part in reversed(parts):
        t = estimate_tokens(part)
        if total + t <= overlap_tokens:
            kept.insert(0, part)
            total += t
        else:
            break
    return kept, total


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = estimate_tokens(para)

        if para_tokens > chunk_size:
            for sent in re.split(r"(?<=[.!?])\s+", para):
                sent_tokens = estimate_tokens(sent)
                if current_tokens + sent_tokens > chunk_size and current:
                    chunks.append("\n\n".join(current))
                    current, current_tokens = _trim_to_overlap(current, overlap)
                current.append(sent)
                current_tokens += sent_tokens
            continue

        if current_tokens + para_tokens > chunk_size and current:
            chunks.append("\n\n".join(current))
            current, current_tokens = _trim_to_overlap(current, overlap)

        current.append(para)
        current_tokens += para_tokens

    if current:
        chunks.append("\n\n".join(current))

    return chunks


def process_pages(raw_file: str = RAW_FILE, chunks_file: str = CHUNKS_FILE) -> list[dict]:
    if not os.path.exists(raw_file):
        raise FileNotFoundError(
            f"Raw data not found at '{raw_file}'. Run scraper.py first."
        )

    with open(raw_file, "r", encoding="utf-8") as fh:
        pages: list[dict] = json.load(fh)

    all_chunks: list[dict] = []
    for page in pages:
        title = page.get("title", "")
        full_text = f"{title}\n\n{page['text']}" if title else page["text"]
        raw_chunks = split_text(full_text, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS)
        total = len(raw_chunks)

        for idx, chunk in enumerate(raw_chunks):
            all_chunks.append({
                "id": f"{page['id']}_c{idx}",
                "text": chunk,
                "metadata": {
                    "url": page["url"],
                    "title": title,
                    "chunk_index": idx,
                    "total_chunks": total,
                },
            })

    os.makedirs(os.path.dirname(chunks_file), exist_ok=True)
    with open(chunks_file, "w", encoding="utf-8") as fh:
        json.dump(all_chunks, fh, ensure_ascii=False, indent=2)

    logger.info(f"Processed {len(pages)} pages → {len(all_chunks)} chunks")
    logger.info(f"Saved to {chunks_file}")
    return all_chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    process_pages()
