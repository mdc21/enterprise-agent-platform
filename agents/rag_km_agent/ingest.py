"""Corpus loader and section-aware Markdown chunker for enterprise policies."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from agents.rag_km_agent.config import DEFAULT_CORPUS_DIR
from agents.rag_km_agent.models import DocumentChunk, DocumentMetadata, EnterpriseDocument

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)
SECTION_HEADING_RE = re.compile(r"^(##\s+.+)$", re.MULTILINE)


def parse_markdown_document(path: Path) -> EnterpriseDocument:
    """Parse a Markdown file with YAML frontmatter into an EnterpriseDocument."""
    raw = path.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(raw)
    if not match:
        raise ValueError(f"Document {path} is missing required YAML frontmatter ('--- ... ---').")

    frontmatter_str, body = match.group(1), match.group(2).strip()
    meta_dict = yaml.safe_load(frontmatter_str) or {}
    meta_dict["source_path"] = str(path)
    if "version" in meta_dict and not isinstance(meta_dict["version"], str):
        meta_dict["version"] = str(meta_dict["version"])
    if "effective_date" in meta_dict:
        meta_dict["effective_date"] = str(meta_dict["effective_date"])
    if "last_updated" in meta_dict:
        meta_dict["last_updated"] = str(meta_dict["last_updated"])

    metadata = DocumentMetadata.model_validate(meta_dict)
    return EnterpriseDocument(metadata=metadata, content=body)


def load_corpus_documents(corpus_dir: Path | None = None) -> list[EnterpriseDocument]:
    """Load all Markdown documents from the enterprise corpus directory."""
    directory = Path(corpus_dir) if corpus_dir is not None else DEFAULT_CORPUS_DIR
    if not directory.exists():
        raise FileNotFoundError(f"Corpus directory not found: {directory}")

    docs: list[EnterpriseDocument] = []
    for md_path in sorted(directory.glob("*.md")):
        docs.append(parse_markdown_document(md_path))
    return docs


def _split_into_sections(markdown_body: str, fallback_heading: str) -> list[tuple[str, str]]:
    """Split Markdown body by level-2 headings (## ), preserving preamble if meaningful."""
    parts = SECTION_HEADING_RE.split(markdown_body)
    sections: list[tuple[str, str]] = []

    preamble = parts[0].strip()
    if preamble:
        # Remove top-level title line if it's the only thing in preamble
        non_title_lines = [
            line for line in preamble.splitlines() if not line.strip().startswith("# ")
        ]
        cleaned_preamble = "\n".join(non_title_lines).strip()
        if cleaned_preamble:
            sections.append((f"{fallback_heading} — Overview", cleaned_preamble))

    idx = 1
    while idx < len(parts):
        heading = parts[idx].lstrip("#").strip()
        body = parts[idx + 1].strip() if idx + 1 < len(parts) else ""
        if body:
            sections.append((heading, body))
        idx += 2

    if not sections and markdown_body.strip():
        sections.append((fallback_heading, markdown_body.strip()))
    return sections


def _window_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split a long section cleanly on paragraph/line boundaries with overlap."""
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
        else:
            # Single paragraph exceeds chunk_size; slice with overlap
            start = 0
            step = max(chunk_size - overlap, 1)
            while start < len(para):
                chunks.append(para[start : start + chunk_size].strip())
                start += step
            current = ""

    if current:
        chunks.append(current)
    return chunks


def chunk_document(
    doc: EnterpriseDocument,
    chunk_size_chars: int = 900,
    chunk_overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Chunk an EnterpriseDocument into section-aware DocumentChunks with contextual headers."""
    meta = doc.metadata
    sections = _split_into_sections(doc.content, fallback_heading=meta.title)

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for heading, section_body in sections:
        header_prefix = (
            f"[{meta.title} | Doc: {meta.doc_id} | v{meta.version} | "
            f"Effective: {meta.effective_date} | Status: {meta.status} | Section: {heading}]"
        )
        effective_budget = max(chunk_size_chars - len(header_prefix) - 2, 200)
        pieces = _window_split(section_body, effective_budget, chunk_overlap_chars)

        for piece in pieces:
            chunk_text = f"{header_prefix}\n{piece}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{meta.doc_id}::chunk_{chunk_idx}",
                    doc_id=meta.doc_id,
                    section_heading=heading,
                    text=chunk_text,
                    chunk_index=chunk_idx,
                    metadata=meta,
                )
            )
            chunk_idx += 1

    return chunks


def chunk_corpus(
    docs: list[EnterpriseDocument],
    chunk_size_chars: int = 900,
    chunk_overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Chunk an entire list of EnterpriseDocuments."""
    all_chunks: list[DocumentChunk] = []
    for doc in docs:
        all_chunks.extend(
            chunk_document(
                doc,
                chunk_size_chars=chunk_size_chars,
                chunk_overlap_chars=chunk_overlap_chars,
            )
        )
    return all_chunks
