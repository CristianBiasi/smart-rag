# RAG PDF com FastAPI + Streamlit + Amazon Bedrock

Projeto MVP de RAG para:
- subir multiplos PDFs,
- fazer OCR pagina a pagina com Maverick,
- vetorizar com embeddings do Bedrock (Titan V2),
- buscar trechos por similaridade em FAISS local,
- responder perguntas com Claude 3.5 Sonnet,
- reutilizar cache de vetorizacao para nao reprocessar PDF igual,
- listar PDFs vetorizados e limpar cache quando necessario,
- manter historico de chat persistente no Streamlit,
- exibir fluxo em frontend Streamlit.

## Arquitetura

- Backend API: FastAPI em `backend/app`
- Frontend: Streamlit em `frontend/streamlit_app.py`
- OCR: `MODEL_ID_MAVERICK` (Llama 4 Maverick no Bedrock)
- Embeddings: Amazon Titan Text Embeddings V2
- LLM de resposta: Claude 3.5 Sonnet
- Vector store: FAISS local (persistente em `data/index`)

## Pre requisitos

- Python 3.11+
- Conta AWS com acesso ao Bedrock
- Modelos habilitados no Bedrock:
  - `us.meta.llama4-maverick-17b-instruct-v1:0`
  - `amazon.titan-embed-text-v2:0`
  - seu `BEDROCK_MODEL_ID` (ex.: Sonnet)

## Configuracao

1. Crie e mantenha o arquivo `.env` na raiz do projeto.
2. Configure credenciais AWS (via variaveis no `.env` ou `aws configure`).
3. Defina os modelos com `MODEL_ID_MAVERICK`, `BEDROCK_EMBEDDINGS_MODEL_ID` e `BEDROCK_MODEL_ID`.
4. O backend prioriza o `.env` da raiz e usa `backend/.env` apenas como fallback.

## Executar backend

```bash
pip install -r requirements.txt
cd backend
uvicorn app.main:app --reload --port 8000
```

## Executar frontend

```bash
pip install -r requirements.txt
cd frontend
streamlit run streamlit_app.py --server.port 8501
```

## Fluxo de uso

1. Abra o Streamlit.
2. Faca upload de um PDF.
3. Aguarde indexacao.
4. Pergunte no campo de chat.
5. Veja resposta e fontes retornadas.

## Endpoints

- `GET /health`
- `POST /api/upload` (multipart com campo `file`)
- `GET /api/pdfs` (lista PDFs vetorizados)
- `DELETE /api/cache` (limpa indice, metadados e cache)
- `POST /api/chat` JSON:

```json
{
  "question": "Qual o tema principal do documento?",
  "top_k": 5
}
```

## Observacoes

- O indice FAISS e os metadados ficam em disco e acumulam entre execucoes.
- O upload usa OCR em todas as paginas com imagem a 200 DPI e extracao via Maverick.
- O upload agora usa cache por hash SHA256; se o mesmo PDF subir novamente, o sistema evita reprocessar.
- O botao "Limpar Cache" remove o indice vetorial inteiro para forcar reanalise completa.
- O historico de chat do Streamlit e salvo em `data/history/chat_history.json`.
- OCR multimodal aumenta custo e latencia de ingestao para PDFs grandes.
- Para producao, adicione autenticacao, observabilidade e controle de acesso por usuario.
