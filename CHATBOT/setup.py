"""
One-shot setup script — runs the full pipeline in order:
  1. Scrape vistula.edu.pl/en
  2. Process pages into text chunks
  3. Embed chunks and build the ChromaDB index

Usage:
    python setup.py [--max-pages N] [--skip-scrape] [--rebuild-index]
"""

import argparse
import logging
import os
import sys

from utils import configure_utf8

configure_utf8()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RAW_FILE = os.path.join("data", "raw", "scraped_pages.json")
CHUNKS_FILE = os.path.join("data", "chunks.json")


def _banner(label: str) -> None:
    print(f"\n{'=' * 60}\n  {label}\n{'=' * 60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Vistula RAG knowledge base")
    parser.add_argument("--max-pages", type=int, default=250,
                        help="Maximum number of pages to crawl (default: 250)")
    parser.add_argument("--skip-scrape", action="store_true",
                        help="Skip scraping if scraped_pages.json already exists")
    parser.add_argument("--rebuild-index", action="store_true",
                        help="Clear and rebuild the vector index from scratch")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        sys.exit(
            "ERROR: GOOGLE_API_KEY is not set.\n"
            "Copy .env.example to .env and add your Google AI Studio key."
        )

    if args.skip_scrape and os.path.exists(RAW_FILE):
        logger.info(f"Skipping scrape — using existing {RAW_FILE}")
    else:
        _banner("STEP 1 / 3  —  Scraping vistula.edu.pl/en")
        from scraper import VistulaScraper
        pages = VistulaScraper(max_pages=args.max_pages).scrape()
        logger.info(f"Scraped {len(pages)} pages.")

    _banner("STEP 2 / 3  —  Processing pages into chunks")
    from processor import process_pages
    chunks = process_pages(raw_file=RAW_FILE, chunks_file=CHUNKS_FILE)
    logger.info(f"Created {len(chunks)} chunks.")

    _banner("STEP 3 / 3  —  Building ChromaDB vector index")
    from vector_store import VectorStore
    store = VectorStore()
    if args.rebuild_index:
        store.clear_index()
    store.build_index(chunks_file=CHUNKS_FILE)

    _banner("Setup complete! Start the chatbot with:  streamlit run app.py")


if __name__ == "__main__":
    main()
