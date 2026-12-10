"""
document_processor.py
---------------------
PDF text extraction and simple retrieval for fashion industry reports.

Long reports do not fit into a prompt, so the text is split into chunks and
the chunks most relevant to a question are selected with a lightweight
keyword-overlap score (a minimal form of Retrieval-Augmented Generation,
without extra libraries or a vector database).
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Union

from pypdf import PdfReader
from pypdf.errors import PdfReadError

import config

PdfSource = Union[str, Path, IO[bytes]]

STOPWORDS = set(
    "the a an and or of to in on for with is are was were be by as at from that this it its which what how "
    "do does did can could should would will our their your we they you i not but if than then so such into "
    "about over more most less also has have had been being these those there here all any each".split()
)


@dataclass
class Document:
    name: str
    text: str
    pages: int

    @property
    def words(self) -> int:
        return len(self.text.split())


def extract_pdf_text(source: PdfSource, name: str = "document.pdf", max_pages: int = 200) -> Document:
    """Extract text from a PDF file path or uploaded file object."""
    try:
        if isinstance(source, (str, Path)):
            name = Path(source).name
            reader = PdfReader(str(source))
        else:
            data = source.read()
            if not data:
                raise ValueError("The uploaded PDF is empty.")
            reader = PdfReader(io.BytesIO(data))
    except PdfReadError as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc
    if reader.is_encrypted:
        raise ValueError("The PDF is password-protected.")

    pages = []
    for page in reader.pages[:max_pages]:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # a single broken page should not stop extraction
            pages.append("")
    text = clean_text("\n".join(pages))
    if len(text) < 200:
        raise ValueError("Almost no text could be extracted. The PDF may be scanned images (OCR would be needed).")
    return Document(name=name, text=text, pages=len(reader.pages))


def clean_text(text: str) -> str:
    """Fix hyphenated line breaks and collapse whitespace."""
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_words: int = 350, overlap: int = 50) -> list[str]:
    """Split text into overlapping word windows."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_words - overlap)
    return [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), step)]


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2]


def retrieve_relevant_chunks(text: str, query: str, top_k: int = 4,
                             max_chars: int | None = None) -> str:
    """Return the chunks that share the most keywords with the query.

    If the query is empty the beginning of the document is returned. The
    result is limited to `max_chars` to keep prompts within budget.
    """
    max_chars = max_chars or config.MAX_DOCUMENT_CHARS
    chunks = chunk_text(text)
    if not chunks:
        return ""
    q = Counter(_tokens(query))
    if not q:
        selected = chunks[:top_k]
    else:
        scored = []
        for idx, chunk in enumerate(chunks):
            c = Counter(_tokens(chunk))
            score = sum(min(c[t], 3) for t in q)  # cap repeats so one word cannot dominate
            scored.append((score, idx))
        best = sorted(scored, key=lambda s: (-s[0], s[1]))[:top_k]
        selected = [chunks[i] for _, i in sorted(best, key=lambda s: s[1])]  # keep document order
    out = "\n[...]\n".join(selected)
    return out[:max_chars]


def load_documents_folder(folder: Path = config.DOCUMENTS_DIR) -> list[Document]:
    """Load every PDF and .txt file placed in /documents."""
    docs: list[Document] = []
    if not folder.exists():
        return docs
    for path in sorted(folder.iterdir()):
        try:
            if path.suffix.lower() == ".pdf":
                docs.append(extract_pdf_text(path))
            elif path.suffix.lower() == ".txt":
                text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
                docs.append(Document(name=path.name, text=text, pages=1))
        except ValueError:
            continue
    return docs
