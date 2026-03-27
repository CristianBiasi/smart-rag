from fastapi import APIRouter, HTTPException

from app.schemas import ChatRequest, ChatResponse
from app.services.container import bedrock_client, rag_pipeline, vector_store

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def ask_question(payload: ChatRequest) -> ChatResponse:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Pergunta vazia.")

    if not payload.use_rag:
        prompt = (
            "Voce e um assistente especialista e didatico que responde em portugues (pt-BR). "
            "Forneca respostas completas e praticas, evitando respostas curtas demais. "
            "Use Markdown simples e organize a resposta nestas secoes quando fizer sentido: "
            "Resumo rapido, Explicacao detalhada e Proximos passos. "
            "Se houver ambiguidade, explicite suposicoes e apresente alternativas.\n\n"
            f"Pergunta: {question}\n\n"
            "Resposta:"
        )
        answer = bedrock_client.generate_answer(
            prompt,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        return ChatResponse(answer=answer, sources=[])

    if vector_store.total_chunks() == 0:
        return ChatResponse(
            answer="Ainda nao existe nenhum PDF indexado. Faça upload primeiro.",
            sources=[],
        )

    answer, sources = rag_pipeline.answer_question(
        question=question,
        top_k=payload.top_k,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return ChatResponse(answer=answer, sources=sources)
