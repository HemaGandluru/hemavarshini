"""
SmartChunker - Multi-strategy document chunking
Chunking strategy significantly affects retrieval quality.
The right chunk size + overlap for your content type matters.

Strategies:
- semantic:   Split on meaning boundaries (best quality, slower)
- recursive:  Hierarchical splitting — paragraphs → sentences → words
- fixed:      Simple fixed-size windows (fastest, baseline)
- sentence:   Sentence-boundary aware splitting
"""

import re
from typing import List, Optional


class SmartChunker:
    """
    Production chunker supporting multiple strategies.
    Adds metadata to every chunk for provenance tracking.
    """

    def __init__(
        self,
        strategy: str = "recursive",
        chunk_size: int = 512,
        overlap: int = 64,
    ):
        self.strategy = strategy.lower()
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str, metadata: Optional[dict] = None) -> List[dict]:
        """
        Split text into chunks.
        Each chunk: {"text": str, "source": str, "chunk_id": int, ...metadata}
        """
        text = self._clean_text(text)
        meta = metadata or {}

        if self.strategy == "semantic":
            raw_chunks = self._semantic_split(text)
        elif self.strategy == "sentence":
            raw_chunks = self._sentence_split(text)
        elif self.strategy == "recursive":
            raw_chunks = self._recursive_split(text)
        else:  # fixed
            raw_chunks = self._fixed_split(text)

        # Enrich chunks with metadata
        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            if chunk_text.strip():
                chunk = {
                    "text": chunk_text.strip(),
                    "chunk_id": i,
                    "char_count": len(chunk_text),
                    "word_count": len(chunk_text.split()),
                    "strategy": self.strategy,
                    **meta
                }
                if "source" not in chunk:
                    chunk["source"] = meta.get("filename", "document")
                chunks.append(chunk)

        return chunks

    def _clean_text(self, text: str) -> str:
        """Normalize whitespace and encoding."""
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()

    def _fixed_split(self, text: str) -> List[str]:
        """Simple fixed-size character windows with overlap."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            # Try to break at word boundary
            if end < len(text):
                last_space = chunk.rfind(' ')
                if last_space > self.chunk_size * 0.8:
                    chunk = text[start:start + last_space]
                    end = start + last_space
            chunks.append(chunk)
            start = end - self.overlap
        return chunks

    def _recursive_split(self, text: str) -> List[str]:
        """
        Recursive character text splitter (à la LangChain).
        Tries to split on paragraphs → sentences → words → chars.
        """
        separators = ["\n\n", "\n", ". ", "! ", "? ", " ", ""]

        def split_with_sep(text: str, sep: str, next_seps: list) -> List[str]:
            if sep:
                parts = text.split(sep)
            else:
                parts = list(text)

            chunks = []
            current = ""

            for part in parts:
                candidate = current + (sep if current else "") + part
                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > self.chunk_size and next_seps:
                        # Recursively split large parts
                        sub_chunks = split_with_sep(part, next_seps[0], next_seps[1:])
                        chunks.extend(sub_chunks[:-1])
                        current = sub_chunks[-1] if sub_chunks else ""
                    else:
                        current = part

            if current:
                chunks.append(current)
            return chunks

        raw_chunks = split_with_sep(text, separators[0], separators[1:])

        # Add overlap
        result = []
        for i, chunk in enumerate(raw_chunks):
            if i > 0 and self.overlap > 0:
                prev_words = raw_chunks[i-1].split()
                overlap_text = " ".join(prev_words[-self.overlap//5:])
                chunk = overlap_text + " " + chunk
            result.append(chunk)

        return result

    def _sentence_split(self, text: str) -> List[str]:
        """Split on sentence boundaries, aggregate to chunk_size."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        chunks = []
        current = ""

        for sentence in sentences:
            if len(current) + len(sentence) + 1 <= self.chunk_size:
                current = (current + " " + sentence).strip()
            else:
                if current:
                    chunks.append(current)
                # Overlap: carry last sentence
                if self.overlap > 0 and current:
                    last_sent = current.split(". ")[-1] if ". " in current else ""
                    current = (last_sent + " " + sentence).strip()
                else:
                    current = sentence

        if current:
            chunks.append(current)

        return chunks

    def _semantic_split(self, text: str) -> List[str]:
        """
        Semantic splitting: split on paragraph boundaries,
        merge small paragraphs, split large ones.
        Best quality for well-structured documents.
        """
        paragraphs = text.split("\n\n")
        chunks = []
        current = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current) + len(para) + 2 <= self.chunk_size:
                current = (current + "\n\n" + para).strip() if current else para
            else:
                if current:
                    chunks.append(current)
                if len(para) > self.chunk_size:
                    # Large paragraph: fall back to sentence splitting
                    sub = SmartChunker("sentence", self.chunk_size, self.overlap)
                    sub_chunks = sub._sentence_split(para)
                    chunks.extend(sub_chunks[:-1])
                    current = sub_chunks[-1] if sub_chunks else ""
                else:
                    current = para

        if current:
            chunks.append(current)

        return chunks
