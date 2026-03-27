import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st

from services.api_client import ApiClient


def _history_file_path() -> Path:
    project_root = Path(__file__).resolve().parents[1]
    history_dir = project_root / "data" / "history"
    history_dir.mkdir(parents=True, exist_ok=True)
    return history_dir / "chat_history.json"


def _load_history(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if isinstance(raw, list):
        return raw
    return []


def _normalize_history(history: list[dict[str, object]]) -> list[dict[str, object]]:
    normalized: list[dict[str, object]] = []
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            continue
        mode = str(item.get("mode", "rag"))
        if mode not in {"rag", "chat_only"}:
            mode = "rag"

        normalized_item: dict[str, object] = {
            "id": str(item.get("id") or f"legacy_{index}_{uuid4().hex[:8]}"),
            "timestamp": str(item.get("timestamp") or ""),
            "mode": mode,
            "temperature": float(item.get("temperature", 0.2)),
            "top_k": int(item.get("top_k", 5)),
            "max_tokens": int(item.get("max_tokens", 900)),
            "question": str(item.get("question", "")),
            "answer": str(item.get("answer", "")),
            "sources": item.get("sources", []) if isinstance(item.get("sources", []), list) else [],
        }
        normalized.append(normalized_item)
    return normalized


def _save_history(path: Path, history: list[dict[str, object]]) -> None:
    safe_history = _normalize_history(history)
    path.write_text(json.dumps(safe_history, ensure_ascii=True, indent=2), encoding="utf-8")


def _refresh_indexed_pdfs(api_client: ApiClient) -> None:
    try:
        st.session_state.indexed_pdfs = api_client.list_indexed_pdfs()
    except Exception:
        st.session_state.indexed_pdfs = []


def _new_history_item(
    *,
    mode: str,
    question: str,
    answer: str,
    sources: list[dict[str, object]],
    temperature: float,
    top_k: int,
    max_tokens: int,
) -> dict[str, object]:
    return {
        "id": uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "temperature": temperature,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "question": question,
        "answer": answer,
        "sources": sources,
    }


def _find_history_item(history: list[dict[str, object]], selected_id: str | None) -> dict[str, object] | None:
    if not history:
        return None
    if not selected_id:
        return history[-1]
    for item in history:
        if str(item.get("id", "")) == selected_id:
            return item
    return history[-1]


def _render_history_label(item: dict[str, object]) -> str:
    mode = "RAG" if str(item.get("mode", "rag")) == "rag" else "So Chat"
    question = str(item.get("question", "")).strip().replace("\n", " ")
    preview = question[:52] + ("..." if len(question) > 52 else "")
    timestamp = str(item.get("timestamp", ""))
    time_part = timestamp[11:16] if len(timestamp) >= 16 else "--:--"
    return f"[{mode}] {time_part} - {preview or 'Sem pergunta'}"


st.set_page_config(
    page_title="RAG PDF com Bedrock",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("RAG PDF com Amazon Bedrock")
st.caption("Interface renovada para upload, controle de RAG e historico lateral")

client = ApiClient()
history_file = _history_file_path()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = _normalize_history(_load_history(history_file))

if "indexed_pdfs" not in st.session_state:
    st.session_state.indexed_pdfs = []

if "confirm_clear_cache" not in st.session_state:
    st.session_state.confirm_clear_cache = False

if "model_temperature" not in st.session_state:
    st.session_state.model_temperature = 0.2

if "rag_top_k" not in st.session_state:
    st.session_state.rag_top_k = 5

if "model_max_tokens" not in st.session_state:
    st.session_state.model_max_tokens = 900

if "chunk_size" not in st.session_state:
    st.session_state.chunk_size = 1100

if "chunk_overlap" not in st.session_state:
    st.session_state.chunk_overlap = 180

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = "amazon.titan-embed-text-v2:0"

if "selected_history_id" not in st.session_state:
    st.session_state.selected_history_id = None

_refresh_indexed_pdfs(client)

with st.sidebar:
    st.header("Painel")

    action_left, action_right = st.columns(2)
    with action_left:
        if st.button("Novo chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.selected_history_id = None
            _save_history(history_file, st.session_state.chat_history)
            st.success("Conversa reiniciada.")

    with action_right:
        if st.button("Salvar historico", use_container_width=True):
            _save_history(history_file, st.session_state.chat_history)
            st.success("Historico salvo em disco.")

    st.divider()
    st.subheader("Upload de PDF")
    uploaded_file = st.file_uploader("Selecione um PDF", type=["pdf"])

    with st.expander("Configuracao de indexacao", expanded=False):
        st.slider(
            "Chunk size (chars)",
            min_value=200,
            max_value=4000,
            step=50,
            key="chunk_size",
            help="Tamanho de cada bloco de texto criado no OCR.",
        )
        st.slider(
            "Chunk overlap (chars)",
            min_value=0,
            max_value=1000,
            step=10,
            key="chunk_overlap",
            help="Sobreposicao entre chunks para preservar contexto.",
        )
        st.text_input(
            "Embedding model",
            key="embedding_model",
            help="Exemplo: amazon.titan-embed-text-v2:0",
        )
        st.caption("Mudou chunk/embedding? Se necessario, limpe cache e reindexe o PDF.")

    if st.button("Indexar PDF", use_container_width=True):
        if uploaded_file is None:
            st.warning("Selecione um arquivo PDF para continuar.")
        elif int(st.session_state.chunk_overlap) >= int(st.session_state.chunk_size):
            st.warning("Chunk overlap deve ser menor que chunk size.")
        else:
            with st.spinner("Processando PDF e gerando embeddings..."):
                try:
                    embedding_model_value = str(st.session_state.embedding_model).strip()
                    result = client.upload_pdf(
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        chunk_size=int(st.session_state.chunk_size),
                        chunk_overlap=int(st.session_state.chunk_overlap),
                        embedding_model=embedding_model_value,
                    )
                    if result.get("cache_hit"):
                        st.info(result.get("message", "PDF ja estava vetorizado no cache."))
                    else:
                        st.success(
                            f"Arquivo indexado: {result['file_name']} | "
                            f"Chunks novos: {result['chunks_indexed']} | "
                            f"Total: {result['total_chunks_indexed']}"
                        )
                    _refresh_indexed_pdfs(client)
                except Exception as exc:
                    st.error(str(exc))

    if st.button("Atualizar lista de PDFs", use_container_width=True):
        _refresh_indexed_pdfs(client)

    indexed_pdfs = st.session_state.indexed_pdfs
    if indexed_pdfs:
        for item in indexed_pdfs:
            st.markdown(
                f"- **{item.get('file_name', 'desconhecido')}** "
                f"({item.get('chunks_indexed', 0)} chunks)"
            )
    else:
        st.caption("Nenhum PDF vetorizado ainda.")

    st.divider()
    st.subheader("Cache")
    st.checkbox("Confirmo limpar todo o cache vetorial", key="confirm_clear_cache")
    if st.button("Limpar cache", use_container_width=True, type="secondary"):
        if not st.session_state.confirm_clear_cache:
            st.warning("Marque a confirmacao antes de limpar o cache.")
        else:
            try:
                result = client.clear_cache()
                st.success(
                    f"{result.get('message', 'Cache limpo')} | "
                    f"Chunks removidos: {result.get('cleared_chunks', 0)} | "
                    f"Arquivos removidos: {result.get('cleared_files', 0)}"
                )
                st.session_state.confirm_clear_cache = False
                _refresh_indexed_pdfs(client)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("Historico")
    if st.session_state.chat_history:
        if st.button("Ver resposta mais recente", use_container_width=True):
            st.session_state.selected_history_id = None

        visible_items = st.session_state.chat_history[-40:]
        for item in reversed(visible_items):
            item_id = str(item.get("id", ""))
            if st.button(
                _render_history_label(item),
                key=f"history_item_{item_id}",
                use_container_width=True,
            ):
                st.session_state.selected_history_id = item_id
    else:
        st.caption("Sem mensagens no historico.")

st.markdown("### Parametros de chat")

preset_col_1, preset_col_2, preset_col_3 = st.columns(3)
with preset_col_1:
    if st.button("Mais preciso", use_container_width=True):
        st.session_state.model_temperature = 0.1
with preset_col_2:
    if st.button("Balanceado", use_container_width=True):
        st.session_state.model_temperature = 0.3
with preset_col_3:
    if st.button("Mais criativo", use_container_width=True):
        st.session_state.model_temperature = 0.7

control_col_1, control_col_2, control_col_3 = st.columns(3)
with control_col_1:
    st.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="model_temperature",
    )
with control_col_2:
    st.slider(
        "Top K (RAG)",
        min_value=1,
        max_value=15,
        step=1,
        key="rag_top_k",
    )
with control_col_3:
    st.slider(
        "Max tokens",
        min_value=100,
        max_value=4096,
        step=50,
        key="model_max_tokens",
    )

tab_rag, tab_chat_only = st.tabs(["RAG", "So Chat"])

with tab_rag:
    with st.form("chat_form_rag", clear_on_submit=True):
        question_rag = st.text_area("Pergunte algo sobre os PDFs", height=110)
        submitted_rag = st.form_submit_button("Enviar pergunta")

    if submitted_rag:
        cleaned = question_rag.strip()
        if not cleaned:
            st.warning("Digite uma pergunta antes de enviar.")
        else:
            with st.spinner("Consultando base vetorial e gerando resposta..."):
                try:
                    result = client.chat(
                        cleaned,
                        top_k=int(st.session_state.rag_top_k),
                        use_rag=True,
                        temperature=float(st.session_state.model_temperature),
                        max_tokens=int(st.session_state.model_max_tokens),
                    )
                    new_item = _new_history_item(
                        mode="rag",
                        question=cleaned,
                        answer=str(result.get("answer", "")),
                        sources=result.get("sources", []),
                        temperature=float(st.session_state.model_temperature),
                        top_k=int(st.session_state.rag_top_k),
                        max_tokens=int(st.session_state.model_max_tokens),
                    )
                    st.session_state.chat_history.append(new_item)
                    st.session_state.selected_history_id = str(new_item["id"])
                    _save_history(history_file, st.session_state.chat_history)
                    st.success("Resposta gerada e adicionada ao historico.")
                except Exception as exc:
                    st.error(str(exc))

with tab_chat_only:
    with st.form("chat_form_only", clear_on_submit=True):
        question_only = st.text_area("Converse direto com o Sonnet", height=110)
        submitted_only = st.form_submit_button("Enviar mensagem")

    if submitted_only:
        cleaned = question_only.strip()
        if not cleaned:
            st.warning("Digite uma mensagem antes de enviar.")
        else:
            with st.spinner("Gerando resposta com o Sonnet..."):
                try:
                    result = client.chat(
                        cleaned,
                        top_k=int(st.session_state.rag_top_k),
                        use_rag=False,
                        temperature=float(st.session_state.model_temperature),
                        max_tokens=int(st.session_state.model_max_tokens),
                    )
                    new_item = _new_history_item(
                        mode="chat_only",
                        question=cleaned,
                        answer=str(result.get("answer", "")),
                        sources=[],
                        temperature=float(st.session_state.model_temperature),
                        top_k=int(st.session_state.rag_top_k),
                        max_tokens=int(st.session_state.model_max_tokens),
                    )
                    st.session_state.chat_history.append(new_item)
                    st.session_state.selected_history_id = str(new_item["id"])
                    _save_history(history_file, st.session_state.chat_history)
                    st.success("Mensagem respondida e adicionada ao historico.")
                except Exception as exc:
                    st.error(str(exc))

selected_item = _find_history_item(
    st.session_state.chat_history,
    st.session_state.selected_history_id,
)

st.markdown("### Resposta do modelo")
if not selected_item:
    st.info("Use a aba RAG para perguntas sobre PDFs ou a aba So Chat para conversa direta.")
else:
    mode_label = "RAG" if str(selected_item.get("mode", "rag")) == "rag" else "So Chat"
    st.caption(
        f"Modo: {mode_label} | "
        f"Temperatura: {float(selected_item.get('temperature', 0.2)):.2f} | "
        f"Top K: {int(selected_item.get('top_k', 5))} | "
        f"Max tokens: {int(selected_item.get('max_tokens', 900))}"
    )

    st.markdown("#### Pergunta")
    st.markdown(str(selected_item.get("question", "")))

    st.markdown("#### Resposta")
    st.markdown(str(selected_item.get("answer", "")))

    if str(selected_item.get("mode", "rag")) == "rag":
        st.markdown("#### Fontes")
        sources = selected_item.get("sources", [])
        if isinstance(sources, list) and sources:
            for source in sources:
                if not isinstance(source, dict):
                    continue
                st.markdown(
                    f"- Arquivo: {source.get('file_name', 'desconhecido')} | "
                    f"Pagina: {source.get('page', 0)} | "
                    f"Score: {float(source.get('score', 0.0)):.4f}"
                )
                st.caption(str(source.get("excerpt", "")))
        else:
            st.caption("Sem fontes para esta resposta.")
    else:
        st.caption("Resposta do modo So Chat (sem busca vetorial).")
