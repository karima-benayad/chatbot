"""
Web scraper for Vistula University (vistula.edu.pl/en).

Respects robots.txt, rate-limits requests, and extracts clean text
while stripping navigation, footers, and other boilerplate.

Usage:
    python scraper.py
Outputs:
    data/raw/scraped_pages.json
"""

import hashlib
import json
import logging
import os
import time
from collections import deque
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from utils import configure_utf8

configure_utf8()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://vistula.edu.pl/en"
DOMAIN = "vistula.edu.pl"
CRAWL_DELAY = 1.2
MAX_PAGES = 250
RAW_DIR = "data/raw"

BOILERPLATE_SELECTORS = (
    "header", "footer", "nav", ".nav", ".navbar",
    ".navigation", ".menu", "#menu", "#header", "#footer",
    ".social", ".social-links", ".social-media",
    ".cookie", ".cookies", ".cookie-banner", ".cookie-notice",
    ".popup", ".modal", ".overlay",
    ".sidebar", "#sidebar",
    ".breadcrumb", ".breadcrumbs",
    ".pagination",
    ".share-buttons", ".sharing",
    ".newsletter", ".subscribe",
    ".advertisement", ".ads", ".ad-banner",
    "script", "style", "noscript",
    "[aria-hidden='true']",
)

SKIP_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp",
    ".zip", ".rar", ".tar", ".gz",
    ".mp4", ".mp3", ".avi", ".mov",
    ".css", ".js", ".json", ".xml",
}


class VistulaScraper:
    def __init__(
        self,
        base_url: str = BASE_URL,
        max_pages: int = MAX_PAGES,
        crawl_delay: float = CRAWL_DELAY,
    ):
        self.base_url = base_url
        self.max_pages = max_pages
        self.crawl_delay = crawl_delay

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "VistulaChatbotScraper/1.0 "
                "(Educational RAG assistant; contact: admin@vistula.edu.pl)"
            ),
            "Accept-Language": "en-US,en;q=0.9,pl;q=0.8",
        })

        self.visited: set[str] = set()
        self.queue: deque[str] = deque([base_url])
        self.pages: list[dict] = []
        self.robots = self._load_robots()
        os.makedirs(RAW_DIR, exist_ok=True)

    def _load_robots(self) -> RobotFileParser:
        rp = RobotFileParser()
        try:
            rp.set_url(f"https://{DOMAIN}/robots.txt")
            rp.read()
        except Exception as exc:
            logger.warning(f"Could not load robots.txt: {exc} — crawling permissively")
        return rp

    def _allowed(self, url: str) -> bool:
        try:
            return self.robots.can_fetch(self.session.headers["User-Agent"], url)
        except Exception:
            return True

    def _valid_url(self, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.netloc and DOMAIN not in parsed.netloc:
            return False
        if any(parsed.path.lower().endswith(ext) for ext in SKIP_EXTENSIONS):
            return False
        if parsed.path and "/en" not in parsed.path and parsed.path not in ("/", ""):
            return False
        return True

    def _clean_page(self, soup: BeautifulSoup, url: str) -> dict | None:
        for selector in BOILERPLATE_SELECTORS:
            for el in soup.select(selector):
                el.decompose()

        title = ""
        if h1 := soup.find("h1"):
            title = h1.get_text(strip=True)
        elif tag := soup.find("title"):
            title = tag.get_text(strip=True).split("|")[0].strip()

        main = (
            soup.find("main")
            or soup.find(id="main")
            or soup.find(id="content")
            or soup.find(id="main-content")
            or soup.find(class_="entry-content")
            or soup.find(class_="main-content")
            or soup.find(class_="page-content")
            or soup.find("article")
            or soup.find("body")
        )
        if not main:
            return None

        cleaned: list[str] = []
        prev_blank = False
        for line in (l.strip() for l in main.get_text(separator="\n", strip=True).splitlines()):
            if line:
                cleaned.append(line)
                prev_blank = False
            elif not prev_blank:
                cleaned.append("")
                prev_blank = True

        text = "\n".join(cleaned).strip()
        if len(text) < 150:
            return None

        return {
            "id": hashlib.md5(url.encode()).hexdigest(),
            "url": url,
            "title": title,
            "text": text,
        }

    def _extract_links(self, soup: BeautifulSoup, current_url: str) -> set[str]:
        links: set[str] = set()
        for tag in soup.find_all("a", href=True):
            href: str = tag["href"].strip()
            if href.startswith(("#", "mailto:", "tel:", "javascript:")):
                continue
            absolute = urljoin(current_url, href).split("#")[0].rstrip("/")
            if absolute and self._valid_url(absolute) and absolute not in self.visited:
                links.add(absolute)
        return links

    def scrape(self) -> list[dict]:
        logger.info(f"Starting crawl | base={self.base_url} | max_pages={self.max_pages}")

        while self.queue and len(self.visited) < self.max_pages:
            url = self.queue.popleft()
            if url in self.visited:
                continue
            if not self._allowed(url):
                logger.info(f"  [robots] Skipping {url}")
                self.visited.add(url)
                continue

            try:
                logger.info(f"  [{len(self.visited) + 1}/{self.max_pages}] GET {url}")
                resp = self.session.get(url, timeout=20)
                resp.raise_for_status()
            except requests.RequestException as exc:
                logger.warning(f"  Request failed for {url}: {exc}")
                self.visited.add(url)
                continue

            self.visited.add(url)

            if "text/html" not in resp.headers.get("Content-Type", ""):
                continue

            soup = BeautifulSoup(resp.text, "lxml")
            if page := self._clean_page(soup, url):
                self.pages.append(page)

            for link in self._extract_links(soup, url):
                if link not in self.visited and link not in self.queue:
                    self.queue.append(link)

            time.sleep(self.crawl_delay)

        logger.info(f"Crawl complete — {len(self.pages)} pages scraped.")
        self._save()
        return self.pages

    def _save(self) -> None:
        path = os.path.join(RAW_DIR, "scraped_pages.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.pages, fh, ensure_ascii=False, indent=2)
        logger.info(f"Saved → {path}")


if __name__ == "__main__":
    pages = VistulaScraper().scrape()
    print(f"\nTotal pages scraped: {len(pages)}")
