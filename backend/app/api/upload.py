from pathlib import Path
import hashlib
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import settings
from app.schemas import ClearCacheResponse, IndexedPdf, UploadResponse
from app.services.container import bedrock_client, cache_registry, vector_store
from app.services.pdf_processor import build_chunks_from_page_texts, render_pdf_pages_to_images

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
    embedding_model: str | None = Form(default=None),
) -> UploadResponse:
    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Arquivo invalido. Envie um PDF.")

    effective_chunk_size = _resolve_chunk_size(chunk_size)
    effective_chunk_overlap = _resolve_chunk_overlap(chunk_overlap, effective_chunk_size)
    effective_embedding_model = _resolve_embedding_model(embedding_model)

    payload = await file.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Arquivo vazio.")

    file_hash = hashlib.sha256(payload).hexdigest()
    current_signature = _pipeline_signature(
        embedding_model_id=effective_embedding_model,
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_chunk_overlap,
    )
    cached = cache_registry.get(file_hash)
    if cached and cached.get("pipeline_signature") == current_signature:
        return UploadResponse(
            file_name=str(cached.get("file_name", Path(file.filename or "arquivo.pdf").name)),
            chunks_indexed=0,
            total_chunks_indexed=vector_store.total_chunks(),
            cache_hit=True,
            message="PDF ja vetorizado neste cache. Reprocessamento ignorado.",
        )

    safe_name = Path(file.filename or "arquivo.pdf").name
    unique_name = f"{uuid4().hex[:8]}_{safe_name}"
    destination = settings.resolved_uploads_dir / unique_name
    destination.write_bytes(payload)

    try:
        page_images = render_pdf_pages_to_images(payload, dpi=settings.ocr_page_dpi)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Falha ao renderizar PDF em imagens: {exc}") from exc

    page_texts: list[tuple[int, str]] = []
    for page_image in page_images:
        try:
            extracted_text = bedrock_client.extract_text_from_image_with_maverick(
                image_bytes=page_image.image_bytes,
                media_type=page_image.media_type,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Falha no OCR da pagina {page_image.page} com Maverick: {exc}",
            ) from exc
        page_texts.append((page_image.page, extracted_text))

    chunks = build_chunks_from_page_texts(
        page_texts=page_texts,
        max_chunk_chars=effective_chunk_size,
        overlap_chars=effective_chunk_overlap,
    )

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="Nao foi possivel extrair texto das paginas com OCR (Maverick).",
        )

    vectors: list[list[float]] = []
    metadata: list[dict[str, object]] = []

    for chunk in chunks:
        embedding = bedrock_client.embed_text(chunk.text, model_id=effective_embedding_model)
        vectors.append(embedding)
        metadata.append(
            {
                "file_name": safe_name,
                "stored_file_name": unique_name,
                "page": chunk.page,
                "chunk_index_on_page": chunk.chunk_index_on_page,
                "source": "ocr_maverick",
                "indexed_at": _utc_now_iso(),
                "text": chunk.text,
            }
        )

    vector_store.add(vectors=vectors, metadata=metadata)

    cache_registry.upsert(
        file_hash=file_hash,
        payload={
            "file_name": safe_name,
            "stored_file_name": unique_name,
            "chunks_indexed": len(chunks),
            "pipeline_signature": current_signature,
        },
    )

    return UploadResponse(
        file_name=safe_name,
        chunks_indexed=len(chunks),
        total_chunks_indexed=vector_store.total_chunks(),
        cache_hit=False,
        message="PDF processado e vetorizado com sucesso.",
    )


@router.get("/pdfs", response_model=list[IndexedPdf])
def list_indexed_pdfs() -> list[IndexedPdf]:
    return [IndexedPdf(**row) for row in vector_store.list_indexed_files()]


@router.delete("/cache", response_model=ClearCacheResponse)
def clear_cache() -> ClearCacheResponse:
    removed_chunks = vector_store.clear_all()
    cache_registry.clear()

    removed_files = 0
    for file_path in settings.resolved_uploads_dir.iterdir():
        if not file_path.is_file() or file_path.name == ".gitkeep":
            continue
        file_path.unlink(missing_ok=True)
        removed_files += 1

    return ClearCacheResponse(
        cleared_chunks=removed_chunks,
        cleared_files=removed_files,
        message="Cache limpo com sucesso. O proximo upload sera reprocessado.",
    )


def _pipeline_signature(embedding_model_id: str, chunk_size: int, chunk_overlap: int) -> str:
    return "|".join(
        [
            settings.model_id_maverick,
            embedding_model_id,
            str(chunk_size),
            str(chunk_overlap),
            str(settings.ocr_page_dpi),
        ]
    )


def _resolve_chunk_size(chunk_size: int | None) -> int:
    effective_chunk_size = settings.max_chunk_chars if chunk_size is None else int(chunk_size)
    if effective_chunk_size < 200 or effective_chunk_size > 4000:
        raise HTTPException(status_code=422, detail="chunk_size deve estar entre 200 e 4000.")
    return effective_chunk_size


def _resolve_chunk_overlap(chunk_overlap: int | None, chunk_size: int) -> int:
    effective_chunk_overlap = settings.chunk_overlap_chars if chunk_overlap is None else int(chunk_overlap)
    if effective_chunk_overlap < 0 or effective_chunk_overlap > 1000:
        raise HTTPException(status_code=422, detail="chunk_overlap deve estar entre 0 e 1000.")
    if effective_chunk_overlap >= chunk_size:
        raise HTTPException(status_code=422, detail="chunk_overlap deve ser menor que chunk_size.")
    return effective_chunk_overlap


def _resolve_embedding_model(embedding_model: str | None) -> str:
    selected_model = (embedding_model or settings.bedrock_embeddings_model_id).strip()
    if not selected_model:
        raise HTTPException(status_code=422, detail="embedding_model nao pode ser vazio.")
    return selected_model


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()
