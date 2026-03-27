import json
from pathlib import Path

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


def _save_history(path: Path, history: list[dict[str, object]]) -> None:
    path.write_text(json.dumps(history, ensure_ascii=True, indent=2), encoding="utf-8")


def _refresh_indexed_pdfs(api_client: ApiClient) -> None:
    try:
        st.session_state.indexed_pdfs = api_client.list_indexed_pdfs()
    except Exception:
        st.session_state.indexed_pdfs = []

st.set_page_config(page_title="RAG PDF com Bedrock", layout="wide")

st.title("RAG PDF com Amazon Bedrock")
st.caption("Upload de PDF, indexacao vetorial e chat com resposta baseada no seu documento")

client = ApiClient()
history_file = _history_file_path()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = _load_history(history_file)

if "indexed_pdfs" not in st.session_state:
    st.session_state.indexed_pdfs = []

if "confirm_clear_cache" not in st.session_state:
    st.session_state.confirm_clear_cache = False

if "model_temperature" not in st.session_state:
    st.session_state.model_temperature = 0.2

_refresh_indexed_pdfs(client)

col_upload, col_chat = st.columns([1, 2])

with col_upload:
    st.subheader("Upload de PDF")
    uploaded_file = st.file_uploader("Selecione um PDF", type=["pdf"])

    if st.button("Indexar PDF", use_container_width=True):
        if uploaded_file is None:
            st.warning("Selecione um arquivo PDF para continuar.")
        else:
            with st.spinner("Processando PDF e gerando embeddings..."):
                try:
                    result = client.upload_pdf(uploaded_file.name, uploaded_file.getvalue())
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

    st.subheader("PDFs Vetorizados")
    if st.button("Atualizar lista", use_container_width=True):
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

    st.subheader("Cache")
    st.checkbox(
        "Confirmo que desejo limpar todo o cache vetorial",
        key="confirm_clear_cache",
    )
    if st.button("Limpar Cache", use_container_width=True, type="secondary"):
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

with col_chat:
    st.subheader("Chat")

    col_chat_actions_left, col_chat_actions_right = st.columns(2)
    with col_chat_actions_left:
        if st.button("Novo Chat", use_container_width=True):
            st.session_state.chat_history = []
            _save_history(history_file, st.session_state.chat_history)
            st.success("Conversa atual reiniciada.")
    with col_chat_actions_right:
        if st.button("Salvar Historico", use_container_width=True):
            _save_history(history_file, st.session_state.chat_history)
            st.success("Historico salvo em disco.")

    st.markdown("### Parametros do modelo")
    temp_preset_col1, temp_preset_col2, temp_preset_col3 = st.columns(3)
    with temp_preset_col1:
        if st.button("Mais preciso", use_container_width=True):
            st.session_state.model_temperature = 0.1
    with temp_preset_col2:
        if st.button("Balanceado", use_container_width=True):
            st.session_state.model_temperature = 0.3
    with temp_preset_col3:
        if st.button("Mais criativo", use_container_width=True):
            st.session_state.model_temperature = 0.7

    st.slider(
        "Temperatura",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="model_temperature",
        help="Valores baixos deixam a resposta mais previsivel. Valores altos aumentam criatividade.",
    )
    temperature = float(st.session_state.model_temperature)

    tab_rag, tab_chat_only = st.tabs(["RAG", "So Chat"])

    with tab_rag:
        with st.form("chat_form_rag", clear_on_submit=True):
            question_rag = st.text_area("Pergunte algo sobre os PDFs", height=100)
            top_k = st.slider("Quantidade de trechos recuperados", min_value=1, max_value=10, value=5)
            submitted_rag = st.form_submit_button("Enviar pergunta")

        if submitted_rag:
            cleaned = question_rag.strip()
            if not cleaned:
                st.warning("Digite uma pergunta antes de enviar.")
            else:
                with st.spinner("Consultando base vetorial e gerando resposta..."):
                    try:
                        result = client.chat(cleaned, top_k=top_k, use_rag=True, temperature=temperature)
                        st.session_state.chat_history.append(
                            {
                                "mode": "rag",
                                "temperature": temperature,
                                "question": cleaned,
                                "answer": result.get("answer", ""),
                                "sources": result.get("sources", []),
                            }
                        )
                        _save_history(history_file, st.session_state.chat_history)
                    except Exception as exc:
                        st.error(str(exc))

    with tab_chat_only:
        with st.form("chat_form_only", clear_on_submit=True):
            question_only = st.text_area("Converse direto com o Sonnet", height=100)
            submitted_only = st.form_submit_button("Enviar mensagem")

        if submitted_only:
            cleaned = question_only.strip()
            if not cleaned:
                st.warning("Digite uma mensagem antes de enviar.")
            else:
                with st.spinner("Gerando resposta com o Sonnet..."):
                    try:
                        result = client.chat(cleaned, use_rag=False, temperature=temperature)
                        st.session_state.chat_history.append(
                            {
                                "mode": "chat_only",
                                "temperature": temperature,
                                "question": cleaned,
                                "answer": result.get("answer", ""),
                                "sources": [],
                            }
                        )
                        _save_history(history_file, st.session_state.chat_history)
                    except Exception as exc:
                        st.error(str(exc))

    st.subheader("Resposta do modelo")
    if not st.session_state.chat_history:
        st.info("Use a aba RAG para perguntas sobre PDFs ou a aba So Chat para conversa direta.")
    else:
        latest = st.session_state.chat_history[-1]
        latest_mode = str(latest.get("mode", "rag"))
        st.markdown(latest["answer"])

        if latest_mode == "rag":
            st.markdown("### Fontes")
            if latest["sources"]:
                for source in latest["sources"]:
                    st.markdown(
                        f"- Arquivo: {source['file_name']} | "
                        f"Pagina: {source['page']} | "
                        f"Score: {source['score']:.4f}"
                    )
                    st.caption(source.get("excerpt", ""))
            else:
                st.caption("Sem fontes para esta resposta.")
        else:
            st.caption("Resposta do modo So Chat (sem busca vetorial).")

    st.subheader("Historico")
    if st.session_state.chat_history:
        for idx, item in enumerate(reversed(st.session_state.chat_history), start=1):
            label = "RAG" if str(item.get("mode", "rag")) == "rag" else "So Chat"
            item_temperature = float(item.get("temperature", 0.2))
            st.markdown(f"**{idx}. [{label}] Pergunta:** {item['question']}")
            st.caption(f"Temperatura: {item_temperature:.2f}")
            st.markdown(f"**Resposta:** {item['answer']}")
            st.divider()
