"""Interfaz documental local. El corpus permanece congelado."""
from pathlib import Path
import json
import os
from urllib.request import urlopen
import streamlit as st
from dotenv import load_dotenv
from rag_app import run_query, list_sources

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
DB_PATH = ROOT / 'data/indice_v2.sqlite3'
st.set_page_config(page_title='Dental AI', page_icon='🦷', layout='wide')
st.title('Dental AI · Consulta documental')
from bedrock_adapter import preflight
remote_state = preflight()
generation_label = ('Configuración remota activa, sujeta a revisión y guardas.' if remote_state['enabled'] and remote_state['economic_authorization_recorded'] else 'La generación real está desactivada.')
st.info('Prototipo educativo sin validación clínica. No introduzcas datos de pacientes. ' + generation_label)
if 'messages' not in st.session_state:
    st.session_state.messages = []
with st.sidebar:
    if st.button('Nueva conversación'):
        st.session_state.messages = []
        st.rerun()
    mode = st.radio('Modo', ['Recuperación documental', 'Comprobar abstención RAG'])
    use_semantic = st.checkbox('Comprensión de consulta experimental con Ollama', value=False)
    if use_semantic:
        st.caption('Variante local opcional: conserva temas ya reconocidos y completa ausencias. Tiene errores documentados; no habilita generación.')
    show_scores = st.checkbox('Mostrar puntuaciones experimentales', value=False)
    replay_pilot = st.checkbox('Ver piloto sintético archivado', value=False)
    use_recorded_nova = st.checkbox('Reproducir comprensión Nova evaluada', value=False)
    if use_recorded_nova:
        st.caption('Solo reproduce las consultas del experimento guardado. No llama a AWS; las consultas nuevas conservan la clasificación local.')
    if st.button('Comprobar Ollama'):
        try:
            # Solo loopback; esta comprobación no envía texto de consultas.
            with urlopen('http://localhost:11434/api/tags', timeout=3) as response:
                models = json.load(response).get('models', [])
            available = any(m.get('name') == 'qwen3-embedding:0.6b' for m in models)
            (st.success if available else st.warning)('Embeddings disponibles' if available else 'Falta el modelo de embeddings')
        except (OSError, ValueError):
            st.warning('Ollama no disponible en localhost:11434')
    st.caption('Corpus congelado; la incorporación de documentos requiere metadatos, procedencia y revisión. No se indexan archivos desde esta demo.')
    try:
        for source in list_sources(DB_PATH):
            st.text(source)
    except Exception:
        st.warning('No se pudo consultar el índice local.')


if replay_pilot:
    from pilot_replay import show_replay
    show_replay(st)


def show_passages(passages, message_key):
    for p in passages:
        with st.expander(f"[{p['ref']}] {p['source']} · página {p['page']}"):
            st.text(p['text'])
            from source_quality import notice_for
            source_notice = notice_for(p.get('source'))
            if source_notice:
                st.warning(source_notice['message'])
                if source_notice['current_source_url']:
                    st.link_button('Consultar versión editorial actual', source_notice['current_source_url'])
            v = p.get('evidence_validation', {})
            st.caption('Documento recuperado: fragmento de una fuente del corpus local.')
            status = v.get('status', 'desconocido')
            label = {'candidate': 'Evidencia candidata: sin autorización para generar', 'requires_review': 'Evidencia pendiente de revisión', 'excluded': 'Evidencia incompatible o excluida'}.get(status, 'Evidencia sin clasificar')
            (st.error if status == 'excluded' else st.warning if status == 'requires_review' else st.info)(label)
            for reason in v.get('rejection_reasons', []) + v.get('review_reasons', []):
                st.text(reason)
            if show_scores:
                st.json({k: p.get(k) for k in ('score', 'rerank_score', 'rrf_score', 'retrieval_method')})
                st.caption('Estas puntuaciones no son probabilidades clínicas.')
            # Solo archivos del corpus local, sin rutas arbitrarias del índice.
            source = p.get('source', '')
            pdf = ROOT / 'data/protocolos' / source
            if Path(source).name == source and pdf.is_file():
                if st.button('Ver página original', key=f"preview-{message_key}-{p['ref']}"):
                    try:
                        from pdf_preview import render_original_page
                        st.image(render_original_page(source, p['page']), caption=f"Página física {p['page']} del PDF original. La numeración impresa puede diferir.")
                    except Exception:
                        st.warning('No se pudo representar esta página. Puedes descargar el PDF original.')
                st.download_button('Descargar PDF original para inspeccionar la página', pdf.read_bytes(),
                                   file_name=source, mime='application/pdf', key=f"pdf-{message_key}-{p['ref']}")


for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message['role']):
        st.text(message['content'])
        show_passages(message.get('passages', []), i)
if question := st.chat_input('Consulta documental odontológica', max_chars=1200):
    st.session_state.messages.append({'role': 'user', 'content': question})
    with st.chat_message('user'):
        st.text(question)
    with st.chat_message('assistant'):
        with st.spinner('Consultando el índice local…'):
            understanding = None
            if use_recorded_nova:
                try:
                    from bedrock_recorded_query import RecordedBedrockQueryUnderstanding
                    understanding = RecordedBedrockQueryUnderstanding()
                except (OSError,ValueError,KeyError):
                    st.warning('No está disponible el experimento Nova guardado. Se conserva la clasificación local.')
            elif use_semantic:
                from query_understanding_semantic import LLMQueryUnderstanding
                from semantic_evaluators import OllamaJudge
                understanding = LLMQueryUnderstanding(OllamaJudge())
            review_store = None
            if os.getenv('DENTAL_REVIEW_STORE'):
                try:
                    from clinical_review_store import ReviewStore
                    review_path = Path(os.environ['DENTAL_REVIEW_STORE']).expanduser()
                    if not review_path.is_absolute():
                        review_path = ROOT / review_path
                    review_store = ReviewStore(review_path, ROOT / 'data/protocolos')
                except (OSError, ValueError):
                    st.warning('El registro de revisión no está disponible. Se mantiene la abstención.')
            result = run_query(question, DB_PATH, understanding=understanding, review_store=review_store, mode='retrieval' if mode == 'Recuperación documental' else 'rag')
        if result.get('status') == 'answer':
            st.info('Respuesta documental en español con revisión vinculada a esta consulta y evidencia. No implica validación clínica general.')
        st.text(result['message'])
        show_passages(result['passages'], len(st.session_state.messages))
        st.session_state.messages.append({'role': 'assistant', 'content': result['message'], 'passages': result['passages']})
