
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from hybrid_retriever import hybrid_retrieve
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from query_utils import (
    classify_query,
    check_ambiguity,
    rewrite_query,
)

from rerank_utils import rerank_passages


# ============================================================
# 1. CONEXION CON OLLAMA
# ============================================================

def _ollama_post(
    endpoint: str,
    payload: dict[str, Any],
) -> dict[str, Any]:

    """Call Ollama's local HTTP API."""

    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    base_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434"
    ).rstrip("/")

    request = Request(
        f"{base_url}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=180) as response:
            return json.loads(
                response.read().decode("utf-8")
            )

    except (HTTPError, URLError, TimeoutError) as exc:

        raise RuntimeError(
            "No se pudo contactar con Ollama. "
            "Comprueba que el servicio esté activo "
            "y que el modelo de embeddings esté descargado."
        ) from exc


# ============================================================
# 2. GENERACION DE EMBEDDINGS
# ============================================================

def embed_texts(
    texts: list[str],
    *,
    is_query: bool = False,
) -> list[list[float]]:

    model = os.getenv(
        "OLLAMA_EMBEDDING_MODEL",
        "qwen3-embedding:0.6b"
    )

    if is_query:

        texts = [
            "Instruct: Encuentra los fragmentos de protocolo "
            "más relevantes para la consulta.\n"
            f"Query: {text}"
            for text in texts
        ]

    result = _ollama_post(
        "/api/embed",
        {
            "model": model,
            "input": texts,
        }
    )

    vectors = result.get("embeddings")

    if not vectors or len(vectors) != len(texts):

        raise RuntimeError(
            "Ollama devolvió embeddings vacíos "
            "o con una cantidad inesperada."
        )

    return vectors


# ============================================================
# 3. CHUNKING
# ============================================================

def _chunks(
    text: str,
    max_chars: int = 1100,
    overlap: int = 150,
) -> list[str]:

    """Split page text into overlapping chunks."""

    paragraphs = [
        part.strip()
        for part in text.splitlines()
        if part.strip()
    ]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:

        while len(paragraph) > max_chars:

            if current:

                chunks.append(current)
                current = ""

            chunks.append(
                paragraph[:max_chars].strip()
            )

            paragraph = paragraph[
                max_chars - overlap:
            ]

        candidate = (
            f"{current}\n{paragraph}".strip()
            if current
            else paragraph
        )

        if len(candidate) <= max_chars:

            current = candidate

        else:

            if current:
                chunks.append(current)

            prefix = (
                current[-overlap:]
                if current
                else ""
            )

            current = (
                f"{prefix}\n{paragraph}".strip()
            )

    if current:
        chunks.append(current)

    return [
        chunk
        for chunk in chunks
        if len(chunk) > 30
    ]


# ============================================================
# 4. CONEXION CON SQLITE
# ============================================================

def _connect(
    db_path: Path,
) -> sqlite3.Connection:

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(db_path)

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL,
            vector TEXT NOT NULL
        )
        """
    )

    return connection


# ============================================================
# 5. INDEXACION DE DOCUMENTOS PDF
# ============================================================

def index_pdf(
    pdf_path: Path,
    db_path: Path,
) -> int:

    reader = PdfReader(str(pdf_path))

    source_hash = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()

    items: list[
        tuple[str, str, int, str]
    ] = []

    for page_num, page in enumerate(
        reader.pages,
        start=1,
    ):

        page_text = page.extract_text() or ""

        for chunk_num, chunk in enumerate(
            _chunks(page_text)
        ):

            chunk_id = hashlib.sha256(
                f"{source_hash}:{page_num}:{chunk_num}"
                .encode("utf-8")
            ).hexdigest()

            items.append(
                (
                    chunk_id,
                    pdf_path.name,
                    page_num,
                    chunk,
                )
            )

    if not items:

        raise ValueError(
            "No se extrajo texto. "
            "Puede ser un PDF escaneado que requiere OCR."
        )

    embeddings: list[list[float]] = []

    for start in range(0, len(items), 32):

        batch = [
            item[3]
            for item in items[start:start + 32]
        ]

        embeddings.extend(
            embed_texts(batch)
        )

    with _connect(db_path) as connection:

        connection.execute(
            "DELETE FROM chunks WHERE source = ?",
            (pdf_path.name,),
        )

        connection.executemany(
            """
            INSERT INTO chunks
            (id, source, page, text, vector)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk_id,
                    source,
                    page,
                    chunk,
                    json.dumps(vector),
                )
                for (
                    chunk_id,
                    source,
                    page,
                    chunk,
                ), vector in zip(
                    items,
                    embeddings
                )
            ],
        )

    return len(items)


# ============================================================
# 6. SIMILITUD COSENO
# ============================================================

def _cosine(
    left: list[float],
    right: list[float],
) -> float:

    if len(left) != len(right):

        raise ValueError(
            "Los embeddings tienen dimensiones diferentes."
        )

    dot = sum(
        a * b
        for a, b in zip(left, right)
    )

    left_norm = sum(
        a * a for a in left
    ) ** 0.5

    right_norm = sum(
        b * b for b in right
    ) ** 0.5

    return (
        dot / (left_norm * right_norm)
        if left_norm and right_norm
        else 0.0
    )


# ============================================================
# 7. CARGA DE METADATOS DOCUMENTALES
# ============================================================

def load_metadata(
    db_path: Path,
) -> dict:

    metadata_path = (
        db_path.parent / "metadata.json"
    )

    if not metadata_path.exists():

        raise FileNotFoundError(
            "No se encuentra data/metadata.json"
        )

    with open(
        metadata_path,
        encoding="utf-8",
    ) as file:

        return json.load(file)


# ============================================================
# 8. FILTRADO DOCUMENTAL
# ============================================================

def filter_source(
    source: str,
    metadata: dict,
    topic: str | list[str] | None = None,
    population: str | None = None,
    dentition: str | None = None,
    clinical_scope: str | None = None,
) -> bool:

    info = metadata.get(source)

    if info is None:
        return False

    # Filtro tematico multiple

    if topic:

        requested_topics = (
            [topic]
            if isinstance(topic, str)
            else topic
        )

        document_topics = info.get(
            "topics",
            []
        )

        if not any(
            t in document_topics
            for t in requested_topics
        ):

            return False

    # Filtro de poblacion

    if population and population != "comparativa":

        if population not in info.get(
            "population",
            []
        ):

            return False

    # Filtro de denticion

    if dentition and dentition != "comparativa":

        if dentition not in info.get(
            "dentition",
            []
        ):

            return False

    # Filtro de ambito clinico

    if clinical_scope:

        if info.get(
            "clinical_scope"
        ) != clinical_scope:

            return False

    return True


# ============================================================
# 9. RECUPERACION SEMANTICA
# ============================================================

def retrieve(
    question: str,
    db_path: Path,
    topic: str | list[str] | None = None,
    population: str | None = None,
    dentition: str | None = None,
    clinical_scope: str | None = None,
    candidate_k: int | None = None,
) -> list[dict[str, Any]]:

    # 1. Cargar metadatos

    metadata = load_metadata(db_path)

    # 2. Configurar numero de candidatos

    if candidate_k is None:

        top_k = max(
            1,
            min(
                int(os.getenv("RAG_TOP_K", "5")),
                10
            )
        )

    else:

        top_k = max(
            1,
            min(candidate_k, 100)
        )

    # 3. Obtener fragmentos de SQLite

    with _connect(db_path) as connection:

        rows = connection.execute(
            """
            SELECT source, page, text, vector
            FROM chunks
            """
        ).fetchall()

    # 4. Filtrar documentos por metadatos

    filtered_rows = [
        row
        for row in rows
        if filter_source(
            source=row[0],
            metadata=metadata,
            topic=topic,
            population=population,
            dentition=dentition,
            clinical_scope=clinical_scope,
        )
    ]

    # 5. Comprobar si existen candidatos

    if not filtered_rows:
        return []

    # 6. Generar embedding de la consulta

    query_vector = embed_texts(
        [question],
        is_query=True
    )[0]

    # 7. Calcular similitud coseno

    ranked = []

    for source, page, text, vector in filtered_rows:

        document_vector = json.loads(vector)

        if len(query_vector) != len(document_vector):

            raise ValueError(
                f"Dimensiones incompatibles: {source}"
            )

        score = _cosine(
            query_vector,
            document_vector
        )

        ranked.append(
            (
                score,
                source,
                page,
                text,
            )
        )

    # 8. Ordenar por similitud

    ranked.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    ranked = ranked[:top_k]

    # 9. Preparar resultados

    results = []

    for rank, (
        score,
        source,
        page,
        text,
    ) in enumerate(
        ranked,
        start=1,
    ):

        results.append({
            "ref": f"F{rank}",
            "source": source,
            "page": page,
            "text": text,
            "score": score,
            "metadata": metadata[source],
        })

    return results


# ============================================================
# 10. RECUPERACION INTELIGENTE CON RERANKING
# ============================================================

def smart_retrieve(
    question: str,
    db_path: Path,
) -> dict[str, Any]:

    # 1. Clasificar la pregunta

    classification = classify_query(question)

    topics = classification["topics"]

    # 2. Detectar consultas no clasificadas

    if not topics:

        return {
            "classification": classification,
            "original_query": question,
            "rewritten_query": None,
            "passages": [],
            "status": "sin_clasificar",
            "message": (
                "No he podido identificar una temática "
                "odontológica. Reformula la pregunta."
            ),
        }

    # 3. Comprobar ambiguedad

    ambiguity = check_ambiguity(
        question,
        classification,
    )

    if ambiguity:

        return {
            "classification": classification,
            "original_query": question,
            "rewritten_query": None,
            "passages": [],
            "status": "requiere_aclaracion",
            "message": ambiguity,
        }

    # 4. Reformular la consulta

    rewritten_question = rewrite_query(
        question,
        classification,
    )

    # 5. Recuperacion hibrida

    candidates = hybrid_retrieve(
        question=question,
        rewritten_question=rewritten_question,
        db_path=db_path,
        classification=classification,
        candidate_k=20,
    )

    # 6. Aplicar reranking

    passages = rerank_passages(
        passages=candidates,
        classification=classification,
        top_k=5,
        question=question,
    )

    # 7. Comprobar resultados

    if not passages:

        return {
            "classification": classification,
            "original_query": question,
            "rewritten_query": rewritten_question,
            "passages": [],
            "status": "sin_resultados",
            "message": (
                "No se han encontrado documentos "
                "compatibles con la consulta."
            ),
        }

    # 8. Devolver resultados

    return {
        "classification": classification,
        "original_query": question,
        "rewritten_query": rewritten_question,
        "candidate_count": len(candidates),
        "passages": passages,
        "status": "ok",
        "message": (
            "Fragmentos recuperados mediante "
            "búsqueda híbrida y reranking."
        ),
    }


# ============================================================
# 11. GENERACION DE RESPUESTAS CON AMAZON BEDROCK
# ============================================================

def answer_question(
    question: str,
    passages: list[dict[str, Any]],
) -> str:
    # Compatibilidad de API histórica, protegida frente a llamadas de pago.
    from generation_utils import generate_answer
    return generate_answer(question, passages)['answer']


def run_query(question: str, db_path: Path, *, mode: str = 'retrieval', understanding=None, review_store=None, remote_config=None, client_factory=None) -> dict[str, Any]:
    """Único flujo de la interfaz: config D congelada + V3 + guard conservador."""
    from collections import Counter
    from abstention import abstain
    from generation_guard import query_gate, decide_generation
    from evidence_utils_v3 import validate_passage
    from semantic_sufficiency import assess_sufficiency

    semantic_classification = understanding.classification_variant(question) if understanding is not None else None
    classification, reason = query_gate(question, semantic_classification)
    base = {'classification': classification, 'original_query': question,
            'passages': [], 'generation_allowed': False, 'mode': mode}
    if reason:
        return {**base, **abstain(reason)}
    if mode not in {'retrieval', 'rag'}:
        return {**base, **abstain('error_tecnico')}
    rewritten = rewrite_query(question, classification)
    try:
        candidates = hybrid_retrieve(question, rewritten, db_path, classification, candidate_k=40)
        requested_org = classification.get('requested_organization')
        if requested_org:
            candidates = [p for p in candidates if p.get('metadata', {}).get('organization') == requested_org]
        ranked = rerank_passages(candidates, classification, top_k=len(candidates), question=question)
        pages, passages = Counter(), []
        for item in ranked:
            key = (item['source'], item['page'])
            if pages[key]:
                continue
            pages[key] += 1
            item['ref'] = f'F{len(passages) + 1}'
            passages.append(validate_passage(item, classification, question))
            if len(passages) == 5:
                break
        sufficiency = assess_sufficiency(question, passages)
        guard = decide_generation(question, passages)
        result = {**base, 'rewritten_query': rewritten, 'candidate_count': len(candidates),
                  'passages': passages, 'sufficiency': sufficiency, 'guard': guard}
        if not passages:
            return {**result, **abstain('fuente_no_disponible' if requested_org else 'evidencia_insuficiente')}
        if mode == 'retrieval':
            return {**result, 'status': 'retrieved', 'message': f'{len(passages)} fragmentos documentales candidatos. No constituyen una respuesta clínica verificada.'}
        if review_store is not None:
            from structured_generation import run_reviewed_case, DraftBlocked
            from bedrock_adapter import RemoteGenerationError
            components=review_store.components_for(question)
            if not components:
                return {**result, **abstain('documentacion_no_verificada')}
            try:
                generated=run_reviewed_case(question,passages,components,review_store,
                    config=remote_config,client_factory=client_factory)
            except DraftBlocked as exc:
                return {**result, **abstain(exc.reason)}
            except RemoteGenerationError:
                return {**result, **abstain('error_tecnico')}
            if generated['release_allowed']:
                return {**result,'status':'answer','message':generated['answer'],
                        'passages':generated['approved_passages'],'structured_answer':generated['payload'],
                        'answer_validation':generated['validation'],'generation_allowed':True,
                        'guard':generated['validation']['guard'],
                        'sufficiency':generated['validation']['guard']['sufficiency'],
                        'note':'Respuesta documental con revisión vinculada; no validación clínica general.'}
            return {**result, **abstain('documentacion_no_verificada'),
                    'answer_validation':generated['validation']}
        return {**result, **abstain(guard['reason'] or 'generacion_desactivada')}
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        return {**base, **abstain('error_tecnico', [type(exc).__name__])}


# ============================================================
# 12. LISTADO DE DOCUMENTOS INDEXADOS
# ============================================================

def list_sources(
    db_path: Path,
) -> list[str]:

    if not db_path.exists():
        return []

    from contextlib import closing
    uri = Path(db_path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as connection:

        rows = connection.execute(
            """
            SELECT
                source,
                COUNT(*),
                MIN(page),
                MAX(page)
            FROM chunks
            GROUP BY source
            ORDER BY source
            """
        ).fetchall()

    return [
        f"{name} ({count} fragmentos, "
        f"páginas {first}–{last})"
        for name, count, first, last in rows
    ]
