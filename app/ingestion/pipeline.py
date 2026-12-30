from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

@dataclass(frozen=True)
class ParsedPage:
    text: str
    page_number: int


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int


def parse(file_name: str, content: bytes) -> list[ParsedPage]:
    extension = Path(file_name).suffix.lower()
    if extension not in {".pdf", ".md", ".txt"}:
        raise ValueError(f"Unsupported file type: {extension or 'none'}")

    if not content:
        raise ValueError("Document contains no text")

    if extension == ".pdf":
        reader = PdfReader(BytesIO(content))
        pages = [
            ParsedPage(
                page.extract_text(extraction_mode="layout") or "",
                page_number,
            )
            for page_number, page in enumerate(reader.pages, start=1)
        ]
    else:
        pages = [ParsedPage(content.decode("utf-8"), 1)]

    if not any(page.text.strip() for page in pages):
        raise ValueError("Document contains no text")

    return pages


def chunk(
    pages: Sequence[ParsedPage],
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 100,
) -> list[TextChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return [
        TextChunk(text, page.page_number)
        for page in pages
        for text in splitter.split_text(page.text)
    ]


@lru_cache(maxsize=1)
def _load_embedding_model() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, token=settings.hf_token or None)


def load_model() -> None:
    _load_embedding_model()


def embed(texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []

    vectors = _load_embedding_model().encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vectors.tolist()
