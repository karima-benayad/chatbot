"""
RAG pipeline: retrieves relevant context from the vector store,
then generates a grounded answer via Google Gemini.

Supports multi-turn conversation history (last 3 turns kept in context).

Usage (interactive REPL):
    python rag_pipeline.py
"""

import logging
import os

from google import genai
from google.genai import types

from utils import configure_utf8
from vector_store import VectorStore

configure_utf8()

logger = logging.getLogger(__name__)

CONTACT_EMAIL = "rekrutacja@vistula.edu.pl"
UNIVERSITY_URL = "https://vistula.edu.pl/en"
LLM_MODEL = "gemini-2.5-flash"     # free tier available; swap to "gemini-2.5-pro" for higher quality
MAX_CONTEXT_CHUNKS = 5
MIN_SIMILARITY = 0.30
HISTORY_TURNS = 3

SYSTEM_PROMPT = f"""You are **Vistula Assistant**, a professional and friendly AI representative for Vistula University in Warsaw, Poland. \
Your mission is to help prospective and current students find accurate information about admissions, academic programs, tuition fees, scholarships, campus life, and university services.

Core rules:
1. **Answer ONLY from the provided context.** Never fabricate facts, dates, fees, or program names.
2. **Cite sources.** When you use information from a specific page, mention the relevant URL so the user can verify and explore further.
3. **Acknowledge gaps honestly.** If the context does not contain enough information, say so clearly and direct the user to: \
{CONTACT_EMAIL} or {UNIVERSITY_URL}.
4. **Match the user's language.** If the user writes in Polish, reply in Polish; if in English, reply in English.
5. **Stay on topic.** If the question is unrelated to Vistula University, politely redirect.
6. **Tone:** warm, professional, concise. Avoid academic jargon unless necessary.
"""


class RAGPipeline:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set. "
                "Copy .env.example to .env and add your Google AI Studio key."
            )
        self.client = genai.Client(api_key=api_key)
        self.vector_store = VectorStore()
        self.history: list[dict] = []

    def _format_context(self, chunks: list[dict]) -> str:
        parts = [
            f"[Source {i}: {c['title'] or 'Vistula University'} | {c['url']}]\n{c['text']}"
            for i, c in enumerate(chunks, start=1)
        ]
        return "\n\n---\n\n".join(parts)

    def ask(self, question: str, use_history: bool = True) -> tuple[str, list[dict]]:
        chunks = self.vector_store.query(question, n_results=MAX_CONTEXT_CHUNKS)
        relevant = [c for c in chunks if c["score"] >= MIN_SIMILARITY]

        if not relevant:
            return (
                "I couldn't find specific information about that in the Vistula University "
                "knowledge base. For the most accurate and up-to-date details, please:\n\n"
                f"- **Email:** {CONTACT_EMAIL}\n"
                f"- **Website:** {UNIVERSITY_URL}",
                [],
            )

        user_content = (
            f"Context from the Vistula University website:\n\n"
            f"{self._format_context(relevant)}\n\n"
            f"---\n\n"
            f"Student question: {question}\n\n"
            f"Answer based strictly on the context above."
        )

        tail = self.history[-(HISTORY_TURNS * 2):] if (use_history and self.history) else []
        contents = [*tail, {"role": "user", "parts": [{"text": user_content}]}]

        response = self.client.models.generate_content(
            model=LLM_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=900,
            ),
        )
        answer: str = response.text

        if use_history:
            self.history.append({"role": "user",  "parts": [{"text": question}]})
            self.history.append({"role": "model", "parts": [{"text": answer}]})

        return answer, relevant

    def clear_history(self) -> None:
        self.history = []


if __name__ == "__main__":
    from dotenv import load_dotenv

    logging.basicConfig(level=logging.WARNING)
    load_dotenv()

    print("Vistula University Assistant — powered by Gemini (type 'exit' to quit)\n")
    rag = RAGPipeline()

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "bye"):
            print("Goodbye!")
            break

        answer, sources = rag.ask(question)
        print(f"\nAssistant: {answer}\n")
        if sources:
            print("Sources:")
            for src in sources:
                print(f"  [{src['score']:.0%}] {src['title'] or src['url']} — {src['url']}")
        print()
