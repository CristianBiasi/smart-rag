from app.core.config import settings
from app.schemas import SourceChunk
from app.services.bedrock_client import BedrockClient
from app.services.vector_store import VectorStore


class RagPipeline:
    def __init__(self, bedrock: BedrockClient, vector_store: VectorStore) -> None:
        self._bedrock = bedrock
        self._vector_store = vector_store

    def answer_question(
        self,
        question: str,
        top_k: int,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> tuple[str, list[SourceChunk]]:
        query_embedding = self._bedrock.embed_text(question)
        retrieved = self._vector_store.search(query_embedding, min(top_k, settings.max_context_chunks))

        if not retrieved:
            return (
                "Ainda nao ha conteudo indexado suficiente para responder. Faça upload de um PDF primeiro.",
                [],
            )

        context_parts: list[str] = []
        sources: list[SourceChunk] = []

        for idx, item in enumerate(retrieved, start=1):
            file_name = str(item.get("file_name", "desconhecido"))
            page = int(item.get("page", 0))
            score = float(item.get("score", 0.0))
            chunk_text = str(item.get("text", ""))

            context_parts.append(
                f"[{idx}] Arquivo: {file_name} | Pagina: {page}\nTrecho: {chunk_text}"
            )
            sources.append(
                SourceChunk(
                    file_name=file_name,
                    page=page,
                    score=score,
                    excerpt=chunk_text[:260],
                )
            )

        context = "\n\n".join(context_parts)
        prompt = self._build_prompt(question, context)
        answer = self._bedrock.generate_answer(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return answer, sources

    @staticmethod
    def _build_prompt(question: str, context: str) -> str:
        return (
            "Voce e um assistente de RAG que responde em portugues (pt-BR). "
            "Use somente o contexto fornecido, sem inventar dados externos. "
            "Evite respostas curtas demais: entregue uma explicacao completa, clara e pratica. "
            "Estruture em Markdown simples com: Resposta direta, Detalhamento em bullets e Conclusao. "
            "Se faltar evidencia no contexto, diga isso explicitamente e indique o que esta faltando.\n\n"
            f"Contexto recuperado:\n{context}\n\n"
            f"Pergunta: {question}\n\n"
            "Resposta baseada nos trechos acima:"
        )
