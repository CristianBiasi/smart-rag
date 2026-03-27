from app.core.config import settings
from app.services.bedrock_client import BedrockClient
from app.services.cache_registry import CacheRegistry
from app.services.rag_pipeline import RagPipeline
from app.services.vector_store import VectorStore

bedrock_client = BedrockClient()
vector_store = VectorStore(index_dir=settings.resolved_index_dir)
cache_registry = CacheRegistry(registry_path=settings.resolved_index_dir / "cache_registry.json")
rag_pipeline = RagPipeline(bedrock=bedrock_client, vector_store=vector_store)
