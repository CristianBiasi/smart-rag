from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, description="Pergunta do usuario")
    top_k: int = Field(default=5, ge=1, le=15)
    use_rag: bool = Field(default=True, description="Define se usa busca vetorial ou chat direto")
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    max_tokens: int = Field(default=900, ge=100, le=4096)


class SourceChunk(BaseModel):
    file_name: str
    page: int
    score: float
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class UploadResponse(BaseModel):
    file_name: str
    chunks_indexed: int
    total_chunks_indexed: int
    cache_hit: bool = False
    message: str | None = None


class IndexedPdf(BaseModel):
    file_name: str
    chunks_indexed: int
    indexed_at: str | None = None


class ClearCacheResponse(BaseModel):
    cleared_chunks: int
    cleared_files: int
    message: str
