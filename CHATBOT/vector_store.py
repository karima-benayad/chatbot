"""
ChromaDB-backed vector store for the Vistula University knowledge base.

Embedding model: gemini-embedding-001 (768 dimensions, free tier).

Usage (standalone — builds the index):
    python vector_store.py
"""

import json
import logging
import os
import time

import chromadb
from chromadb.config import Settings
from google import genai
from google.genai import types

from utils import configure_utf8

configure_utf8()

logger = logging.getLogger(__name__)

CHROMA_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "vistula_knowledge"
CHUNKS_FILE = os.path.join("data", "chunks.json")
EMBEDDING_MODEL = "gemini-embedding-001"
EMBED_BATCH_SIZE = 20
EMBED_DELAY = 20.0       # seconds between batches (well under 5 RPM free limit)
EMBED_MAX_RETRIES = 6


class VectorStore:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set. "
                "Copy .env.example to .env and add your Google AI Studio key."
            )
        self.client = genai.Client(api_key=api_key)
        self.chroma = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.chroma.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                response = self.client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=texts,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                return [emb.values for emb in response.embeddings]
            except Exception as exc:
                rate_limited = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)
                if rate_limited and attempt < EMBED_MAX_RETRIES:
                    wait = 60 * attempt
                    logger.warning(f"Rate limited. Waiting {wait}s (attempt {attempt}/{EMBED_MAX_RETRIES - 1})…")
                    time.sleep(wait)
                else:
                    raise

    def _embed_query(self, text: str) -> list[float]:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]

    def build_index(self, chunks_file: str = CHUNKS_FILE) -> None:
        if not os.path.exists(chunks_file):
            raise FileNotFoundError(
                f"Chunks file not found at '{chunks_file}'. Run processor.py first."
            )

        with open(chunks_file, "r", encoding="utf-8") as fh:
            chunks: list[dict] = json.load(fh)

        existing_ids = set(self.collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c["id"] not in existing_ids]

        if not new_chunks:
            logger.info("Index is up to date — nothing to add.")
            return

        logger.info(f"Embedding {len(new_chunks)} new chunk(s) via {EMBEDDING_MODEL}…")

        for start in range(0, len(new_chunks), EMBED_BATCH_SIZE):
            batch = new_chunks[start: start + EMBED_BATCH_SIZE]
            texts = [c["text"] for c in batch]

            embeddings = self._embed(texts, task_type="RETRIEVAL_DOCUMENT")
            self.collection.add(
                ids=[c["id"] for c in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[c["metadata"] for c in batch],
            )

            logger.info(f"  …indexed {min(start + EMBED_BATCH_SIZE, len(new_chunks))}/{len(new_chunks)}")
            if start + EMBED_BATCH_SIZE < len(new_chunks):
                time.sleep(EMBED_DELAY)

        logger.info(f"Index complete. Total documents: {self.collection.count()}")

    def clear_index(self) -> None:
        self.chroma.delete_collection(COLLECTION_NAME)
        self.collection = self.chroma.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection cleared.")

    def query(self, question: str, n_results: int = 5) -> list[dict]:
        if self.collection.count() == 0:
            raise RuntimeError(
                "Vector store is empty. Run 'python vector_store.py' to build the index."
            )

        results = self.collection.query(
            query_embeddings=[self._embed_query(question)],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        return [
            {
                "text": doc,
                "url": meta.get("url", ""),
                "title": meta.get("title", ""),
                "score": 1.0 - dist,
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]


if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_dotenv()

    store = VectorStore()
    store.build_index()
    print(f"\nTotal documents in index: {store.collection.count()}")
