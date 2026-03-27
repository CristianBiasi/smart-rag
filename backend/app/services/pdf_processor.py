from dataclasses import dataclass

import fitz


@dataclass
class TextChunk:
    text: str
    page: int
    chunk_index_on_page: int


@dataclass
class PdfPageImage:
    page: int
    image_bytes: bytes
    media_type: str


def render_pdf_pages_to_images(file_bytes: bytes, dpi: int) -> list[PdfPageImage]:
    if dpi <= 0:
        raise ValueError("dpi must be greater than zero")

    pages: list[PdfPageImage] = []
    zoom = dpi / 72.0

    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_idx in range(len(doc)):
            page = doc.load_page(page_idx)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pages.append(
                PdfPageImage(
                    page=page_idx + 1,
                    image_bytes=pixmap.tobytes("png"),
                    media_type="image/png",
                )
            )

    return pages


def build_chunks_from_page_texts(
    page_texts: list[tuple[int, str]],
    max_chunk_chars: int,
    overlap_chars: int,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page_number, raw_text in page_texts:
        page_text = (raw_text or "").strip()
        if not page_text:
            continue

        page_chunks = split_text(page_text, max_chunk_chars, overlap_chars)
        for chunk_idx, chunk_text in enumerate(page_chunks):
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    page=page_number,
                    chunk_index_on_page=chunk_idx,
                )
            )

    return chunks


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(cleaned):
            break
        start += step

    return chunks
