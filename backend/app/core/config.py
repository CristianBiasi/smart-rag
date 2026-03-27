from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _env_file_path() -> Path:
    root_env = _project_root() / ".env"
    backend_env = _project_root() / "backend" / ".env"
    if root_env.exists():
        return root_env
    return backend_env


class Settings(BaseSettings):
    aws_region: str = Field(default="us-east-1", alias="AWS_REGION")
    aws_access_key_id: str | None = Field(default=None, alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str | None = Field(default=None, alias="AWS_SECRET_ACCESS_KEY")
    aws_bearer_token_bedrock: str | None = Field(default=None, alias="AWS_BEARER_TOKEN_BEDROCK")
    bedrock_embeddings_model_id: str = Field(
        default="amazon.titan-embed-text-v2:0", alias="BEDROCK_EMBEDDINGS_MODEL_ID"
    )
    model_id_maverick: str = Field(
        default="us.meta.llama4-maverick-17b-instruct-v1:0", alias="MODEL_ID_MAVERICK"
    )
    bedrock_chat_model_id: str = Field(
        default="anthropic.claude-3-5-sonnet-20240620-v1:0",
        validation_alias=AliasChoices("BEDROCK_MODEL_ID", "BEDROCK_CHAT_MODEL_ID"),
    )
    uploads_dir: Path = Field(default=Path("../data/uploads"), alias="UPLOADS_DIR")
    index_dir: Path = Field(default=Path("../data/index"), alias="INDEX_DIR")
    max_chunk_chars: int = Field(default=1100, alias="MAX_CHUNK_CHARS")
    chunk_overlap_chars: int = Field(default=180, alias="CHUNK_OVERLAP_CHARS")
    ocr_page_dpi: int = Field(default=200, alias="OCR_PAGE_DPI")
    ocr_cleanup_temp_images: bool = Field(default=True, alias="OCR_CLEANUP_TEMP_IMAGES")
    max_context_chunks: int = Field(default=5, alias="MAX_CONTEXT_CHUNKS")
    response_language: str = Field(default="pt-BR", alias="RESPONSE_LANGUAGE")

    model_config = SettingsConfigDict(
        env_file=str(_env_file_path()),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @property
    def project_root(self) -> Path:
        return _project_root()

    @property
    def resolved_uploads_dir(self) -> Path:
        if self.uploads_dir.is_absolute():
            return self.uploads_dir
        return (self.project_root / self.uploads_dir).resolve()

    @property
    def resolved_index_dir(self) -> Path:
        if self.index_dir.is_absolute():
            return self.index_dir
        return (self.project_root / self.index_dir).resolve()


settings = Settings()


def ensure_directories() -> None:
    settings.resolved_uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.resolved_index_dir.mkdir(parents=True, exist_ok=True)
